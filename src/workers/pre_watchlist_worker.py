"""Pre-watchlist worker - staged evaluation loop for new tokens.

Architecture: central batch-poll loop instead of per-token tasks.

Each new mint is registered with its t_start.  A single poll loop wakes at
a fixed tick interval, collects every mint whose next check is due, fires ONE
batched DexScreener call for all of them, then processes results.

This guarantees DexScreener is never called more than once per tick regardless
of how many tokens are in-flight — no rate-limit spikes at T+1 / T+5 / T+10.
"""

import asyncio
import time
import structlog
from dataclasses import dataclass
from typing import Optional

from src.services.pubsub import EventBus
from src.services.pre_watchlist_store import PreWatchlistStore
from src.services.watchlist_store import WatchlistStore, WatchlistEntry
from src.services.hotlist_store import HotlistStore
from src.services.pre_watchlist_store import PreWatchlistEntry as ServicePreWatchlistEntry
from src.domain.events import NewMintEvent, TokenCandidateDetectedEvent
from src.domain.models import SocialLinks
from src.domain.candidate_factory import from_new_mint_event
from src.infrastructure.dexscreener_client import DexScreenerClient
from src.services.activity_store import ActivityStore

logger = structlog.get_logger(__name__)

# Check schedule (seconds from mint discovery).
DEFAULT_CHECK_SCHEDULE = [60, 300, 600]   # T+1, T+5, T+10

# How often the poll loop wakes to collect due tokens (seconds).
POLL_INTERVAL = 10


@dataclass
class _MintState:
    """Tracks screening state for a single in-flight mint."""
    mint: str
    metadata_uri: str
    t_start: float
    next_check_idx: int = 0          # index into check_schedule
    done: bool = False


class PreWatchlistWorker:
    """
    Listens for NewMintEvent, runs staged gate checks, promotes to WatchlistStore.

    Gate logic (at each check):
    1. ONE batched DexScreener call for ALL mints due at this tick
    2. Raydium pair found?  → DISCARD ("graduated_before_screening")
    3. No pair at all?      → DISCARD ("no_dex_pair")
    4. Non-Raydium pair     → run gates:
       a. has_social (twitter OR telegram OR website in DexScreener OR metadata_uri)
       b. liq_usd >= liq_gate (configurable, default $3000)
       → BOTH pass? → PROMOTE to watchlist
       → partial/fail → continue to next check or DISCARD at T+10
    """

    def __init__(
        self,
        event_bus: EventBus,
        pre_watchlist_store: PreWatchlistStore,
        watchlist_store: WatchlistStore,
        hotlist_store: Optional[HotlistStore],
        dex_client: DexScreenerClient,
        activity_store: ActivityStore | None = None,
        check_schedule: list[int] = None,
        liq_gate_usd: float = 3000.0,
        poll_interval: float = POLL_INTERVAL,
    ):
        self.event_bus = event_bus
        self.pre_store = pre_watchlist_store
        self.watchlist_store = watchlist_store
        self.hotlist_store = hotlist_store
        self.dex_client = dex_client
        self.activity_store = activity_store
        self.check_schedule = check_schedule or DEFAULT_CHECK_SCHEDULE
        self.liq_gate_usd = liq_gate_usd
        self.poll_interval = poll_interval

        # mint → _MintState for all in-flight tokens
        self._registry: dict[str, _MintState] = {}
        self._poll_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Hydrate registry from Valkey and start the poll loop."""
        # 1. Hydrate registry from storage
        try:
            entries = await self.pre_store.get_all_monitoring()
            count = 0
            for e in entries:
                # Use t_admitted as t_start. 
                # next_check_idx = check_count (since check_count 1 means index 1 check is next)
                self._registry[e.mint] = _MintState(
                    mint=e.mint,
                    metadata_uri=e.metadata_uri,
                    t_start=e.t_admitted or time.time(),
                    next_check_idx=e.check_count,
                )
                count += 1
            logger.info("pre_watchlist_worker_hydrated", count=count)
        except Exception as e:
            logger.warning("pre_watchlist_hydration_failed", error=str(e))

        # 2. Subscribe to new mints
        self.event_bus.subscribe("new_mint", self._on_new_mint)
        self._poll_task = asyncio.create_task(self._poll_loop())
        logger.info("pre_watchlist_worker_started", poll_interval=self.poll_interval)

    async def stop(self) -> None:
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        self._registry.clear()
        logger.info("pre_watchlist_worker_stopped")

    # ------------------------------------------------------------------
    # New-mint handler
    # ------------------------------------------------------------------

    async def _on_new_mint(self, event: NewMintEvent) -> None:
        """Register mint for batch screening. Never raises."""
        try:
            # Write service-layer entry to store
            entry = ServicePreWatchlistEntry(
                mint=event.mint,
                metadata_uri=event.uri or "",
                t_admitted=time.time(),
            )
            await self.pre_store.add(entry)

            # Register in local registry for the poll loop
            self._registry[event.mint] = _MintState(
                mint=event.mint,
                metadata_uri=event.uri or "",
                t_start=time.time(),
            )

            await self.event_bus.publish(
                "token_candidate_detected",
                TokenCandidateDetectedEvent(candidate=from_new_mint_event(event)),
            )
            if self.activity_store is not None:
                await self.activity_store.record("pre_watchlist_admitted", event.mint)

            logger.info(
                "token_pre_watchlist_admitted",
                mint=event.mint,
                liq_usd=0.0,
                prescore=0.0,
                reason="new_mint",
            )
        except Exception as e:
            logger.warning("on_new_mint_error", error=str(e), mint=getattr(event, "mint", None))

    # ------------------------------------------------------------------
    # Central batch-poll loop
    # ------------------------------------------------------------------

    async def _poll_loop(self) -> None:
        """
        Wake every poll_interval seconds.
        Collect all mints whose next checkpoint is due.
        Fire ONE DexScreener batch call for all of them.
        Process results.
        """
        while True:
            try:
                await asyncio.sleep(self.poll_interval)
                await self._tick()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("poll_loop_error", error=str(e))

    async def _tick(self) -> None:
        """Collect due mints, batch-fetch, process."""
        now = time.time()

        # Collect mints whose next check is due
        due: list[_MintState] = []
        for state in list(self._registry.values()):
            if state.done:
                del self._registry[state.mint]
                continue
            if state.next_check_idx >= len(self.check_schedule):
                # Exhausted all checks without promotion — discard
                await self.pre_store.mark_discarded(state.mint, "max_checks_reached")
                state.done = True
                del self._registry[state.mint]
                continue
            due_at = state.t_start + self.check_schedule[state.next_check_idx]
            if now >= due_at:
                due.append(state)

        if not due:
            return

        due_mints = [s.mint for s in due]
        logger.info("pre_watchlist_tick", due_count=len(due_mints))

        # ONE batched DexScreener call for all due mints
        try:
            dex_map = await self.dex_client.batch_get_token_data(due_mints)
        except Exception as e:
            logger.warning("pre_watchlist_batch_dex_error", error=str(e), count=len(due_mints))
            # Advance check index so we retry at next checkpoint, don't discard
            for state in due:
                state.next_check_idx += 1
            return

        # Process each due mint with its DexScreener result
        n_promoted = 0
        n_discarded = 0
        n_continued = 0

        for state in due:
            check_num = state.next_check_idx + 1   # 1-indexed for logging
            token_data = dex_map.get(state.mint, {})
            # Log periodic checkpoints for monitoring
            logger.info("pre_watchlist_evaluate", mint=state.mint, check=check_num, liq=token_data.get("liq_usd",0))
            try:
                result = await self._evaluate(state, token_data, check_num)
            except Exception as e:
                logger.warning("pre_watchlist_evaluate_error", mint=state.mint, error=str(e))
                result = "continue"

            if result == "promoted":
                liq_usd = token_data.get("liq_usd", 0.0)
                logger.info(
                    "token_watchlist_admitted",
                    mint=state.mint,
                    liq_usd=liq_usd,
                    cycle=check_num,
                )
                state.done = True
                n_promoted += 1

            elif result.startswith("discard:"):
                reason = result.split(":", 1)[1]
                await self.pre_store.mark_discarded(state.mint, reason)
                liq_usd = token_data.get("liq_usd", 0.0)
                logger.info(
                    "token_pre_watchlist_rejected",
                    mint=state.mint,
                    liq_usd=liq_usd,
                    reason=reason,
                )
                state.done = True
                n_discarded += 1

            else:
                # continue → advance to next checkpoint
                state.next_check_idx += 1
                n_continued += 1
                
                # Persist check_count back to Valkey for hydration on restart
                try:
                    ent = await self.pre_store.get(state.mint)
                    if ent:
                        ent.check_count = state.next_check_idx
                        # Update snapshot to DexScreener values
                        ent.liq_usd_snapshot = token_data.get("liq_usd", 0.0)
                        ent.social_meta_score = token_data.get("social_meta_score", 0.0)
                        ent.twitter = token_data.get("twitter")
                        ent.telegram = token_data.get("telegram")
                        ent.website = token_data.get("website")
                        await self.pre_store.update(ent)
                except Exception as e:
                    logger.debug("pre_watchlist_update_failed", mint=state.mint, error=str(e))

        # Prune done states
        for state in due:
            if state.done:
                self._registry.pop(state.mint, None)

        logger.info(
            "pre_watchlist_tick_done",
            due=len(due),
            promoted=n_promoted,
            discarded=n_discarded,
            continued=n_continued,
            in_flight=len(self._registry),
        )

    # ------------------------------------------------------------------
    # Gate evaluation (pure logic — no DexScreener calls here)
    # ------------------------------------------------------------------

    async def _evaluate(self, state: _MintState, token_data: dict, check_num: int) -> str:
        """
        Evaluate gate logic for one mint given pre-fetched DexScreener data.
        Returns: "promoted" | "discard:{reason}" | "continue"
        check_num: 1-indexed position in check_schedule.
        is_final: True when this is the last check (check_num == len(schedule)).
        Never raises — caller catches.
        """
        is_final = (check_num == len(self.check_schedule))

        # Update snapshot in store
        _entry = await self.pre_store.get(state.mint)
        if _entry is not None:
            _entry.liq_usd_snapshot = token_data.get("liq_usd", 0.0)
            _entry.check_count = check_num

        # Gate 1: graduated to Raydium already → fast discard
        if token_data.get("has_raydium_pair", False):
            return "discard:graduated_before_screening"

        # Gate 2: pair visibility and liquidity knowledge.
        # - No pair at all => discard immediately
        # - Pair exists but DexScreener has not populated liquidity yet => retry until final check
        # - Explicit zero liquidity => treat as no usable pair data
        pairs = token_data.get("pairs", [])
        liq_usd = token_data.get("liq_usd", 0.0)
        liq_known = bool(token_data.get("liq_known", False))
        if not pairs:
            return "discard:no_dex_pair"
        if not liq_known:
            if is_final:
                return "discard:dex_liquidity_unknown"
            return "continue"
        if liq_usd <= 0.0:
            return "discard:no_dex_pair"

        # Gate 3: socials check
        socials = SocialLinks(
            twitter=token_data.get("twitter"),
            telegram=token_data.get("telegram"),
            website=token_data.get("website"),
        )

        # Persist socials to store entry
        has_social = socials.has_any
        if has_social and _entry is not None:
            _entry.twitter = socials.twitter
            _entry.telegram = socials.telegram
            _entry.website = socials.website
            _entry.has_social = True

        # Gate 4: liquidity
        liq_pass = liq_usd >= self.liq_gate_usd

        # Both gates pass → promote
        if has_social and liq_pass:
            await self._promote_to_watchlist(state.mint, state.metadata_uri, token_data)
            return "promoted"

        # Final check: must discard
        if is_final:
            if not has_social:
                return "discard:no_social"
            return "discard:liq_below_gate"

        return "continue"

    # ------------------------------------------------------------------
    # Promotion
    # ------------------------------------------------------------------

    async def _promote_to_watchlist(self, mint: str, metadata_uri: str, dex_data: dict) -> None:
        """
        Build WatchlistEntry and add to watchlist_store.
        Mark pre_watchlist entry as PROMOTED.
        Never raises.
        """
        try:
            pre_entry = await self.pre_store.get(mint)
            if not pre_entry:
                logger.warning("promote_missing_pre_entry", mint=mint)
                return

            # Socials: prefer what we already stored, fall back to DexScreener
            socials = SocialLinks(
                twitter=getattr(pre_entry, "twitter", None),
                telegram=getattr(pre_entry, "telegram", None),
                website=getattr(pre_entry, "website", None),
            )
            if not socials.has_any:
                socials = SocialLinks(
                    twitter=dex_data.get("twitter"),
                    telegram=dex_data.get("telegram"),
                    website=dex_data.get("website"),
                )

            # Presence-only social score. Once captured at promotion, it is not recomputed.
            social_meta_score = socials.score / 100.0
            liq_usd = dex_data.get("liq_usd", 0.0)

            watchlist_entry = WatchlistEntry(
                mint=mint,
                metadata_uri=metadata_uri,
                t_admitted=time.time(),
                social_meta_score=social_meta_score,
                has_social=socials.has_any,
                twitter=socials.twitter,
                telegram=socials.telegram,
                website=socials.website,
                liq_usd_at_admission=liq_usd,
            )

            await self.watchlist_store.add(watchlist_entry)
            await self.pre_store.mark_promoted(mint)
            if self.activity_store is not None:
                await self.activity_store.record("watchlist_promoted", mint)

            backfilled_hotlist = False
            if self.hotlist_store is not None:
                backfilled_hotlist = await self.hotlist_store.backfill_watchlist_context(
                    mint=mint,
                    peak_prescore=watchlist_entry.peak_prescore or watchlist_entry.latest_prescore,
                )

            logger.info(
                "token_promoted",
                mint=mint,
                liq_usd=liq_usd,
                has_social=socials.has_any,
                social_meta_score=round(social_meta_score, 4),
                hotlist_context_backfilled=backfilled_hotlist,
            )
        except Exception as e:
            logger.warning("promote_to_watchlist_error", mint=mint, error=str(e))
