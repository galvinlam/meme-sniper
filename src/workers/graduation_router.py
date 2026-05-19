"""Graduation router - handles graduation and direct-pool events."""

import asyncio
import base64
import aiohttp
import struct
import structlog
import time
from typing import Any
from solders.pubkey import Pubkey
from src.services.pubsub import EventBus
from src.domain.events import (
    GraduationEvent,
    NewRaydiumPoolEvent,
    NewPumpSwapPoolEvent,
    TokenCandidateDetectedEvent,
)
from src.domain.models import SourcePlatform, TradeVenue, DetectionMode
from src.domain.candidate_factory import (
    from_graduation_event,
    from_raydium_pool_event,
    from_pumpswap_pool_event,
    canonical_pool_address,
)
from src.services.pre_watchlist_store import PreWatchlistStore
from src.services.watchlist_store import WatchlistStore
from src.services.hotlist_store import HotlistStore, HotlistEntry
from src.services.candidate_store import CandidateStore, CandidateStatus
from src.utils.pumpswap_pool import decode_pumpswap_pool_account_response

logger = structlog.get_logger(__name__)

# LP safety constants (configurable via constructor)
DEFAULT_MIN_LP_BURN_PCT = 0.90   # 90% LP burn required for organic launches

# Raydium AMM V4 program ID (same as in raydium_watcher)
RAYDIUM_PROGRAM_ID = "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8"
SPL_TOKEN_PROGRAM_ID = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022_PROGRAM_ID = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
MINT_ACCOUNT_LEN = 82
BURN_ADDRESSES = {
    "1nc1nerator11111111111111111111111111111111",
}


def _pumpswap_direct_source_detail(
    *,
    token_safety_pending: bool,
    lp_control_pending: bool,
    creator_controls_lp: bool = False,
) -> str:
    if token_safety_pending and lp_control_pending:
        return "direct_pool_safety_pending"
    if token_safety_pending:
        return "direct_pool_token_safety_pending"
    if lp_control_pending:
        return "direct_pool_lp_control_pending"
    if creator_controls_lp:
        return "direct_pool_creator_controls_lp"
    return "direct_pool"


class GraduationRouter:
    """
    Subscribes to GraduationEvent, NewRaydiumPoolEvent, and NewPumpSwapPoolEvent.

    GraduationEvent (Pump.fun grad):
      → Check watchlist_store.contains(mint) → get peak_prescore
      → pre_boost = min(peak_prescore * 0.25, 0.20)
      → Add to hotlist immediately (no safety checks needed)
      → Mark watchlist entry as graduated

    NewRaydiumPoolEvent (organic Raydium):
      → Safety check 1: LP burn >= min_lp_burn_pct for AMM V4 pools
      → CLMM direct pools skip LP-burn gating at router time
      → Safety check 2: creator != pool_authority (hard discard if equal)
      → Passes both? → Add to hotlist with pre_boost=0.0
      → Fails? → log discard reason, done
    """

    def __init__(
        self,
        event_bus: EventBus,
        pre_watchlist_store: PreWatchlistStore,
        watchlist_store: WatchlistStore,
        hotlist_store: HotlistStore,
        rpc: Any,
        candidate_store: CandidateStore | None = None,
        min_lp_burn_pct: float = DEFAULT_MIN_LP_BURN_PCT,
        use_watchlist_context: bool = True,
        enable_pumpswap_direct_evaluation: bool = False,
        enable_pumpswap_direct_trading: bool = False,
        pumpswap_direct_safety_retry_attempts: int = 3,
        pumpswap_direct_safety_retry_delay_seconds: float = 0.5,
        token_authority_recheck_attempts: int = 5,
        token_authority_recheck_delay_seconds: float = 2.0,
        pumpswap_direct_pending_recheck_interval_seconds: float = 20.0,
        pumpswap_direct_pending_timeout_seconds: float = 180.0,
    ):
        self.event_bus = event_bus
        self.pre_watchlist_store = pre_watchlist_store
        self.watchlist_store = watchlist_store
        self.hotlist_store = hotlist_store
        self.candidate_store = candidate_store
        self.rpc = rpc
        self.min_lp_burn_pct = min_lp_burn_pct
        self.use_watchlist_context = use_watchlist_context
        self.enable_pumpswap_direct_evaluation = enable_pumpswap_direct_evaluation
        self.enable_pumpswap_direct_trading = enable_pumpswap_direct_trading
        self.pumpswap_direct_safety_retry_attempts = max(1, int(pumpswap_direct_safety_retry_attempts))
        self.pumpswap_direct_safety_retry_delay_seconds = max(
            0.0, float(pumpswap_direct_safety_retry_delay_seconds)
        )
        self.token_authority_recheck_attempts = max(1, int(token_authority_recheck_attempts))
        self.token_authority_recheck_delay_seconds = max(
            0.0, float(token_authority_recheck_delay_seconds)
        )
        self.pumpswap_direct_pending_recheck_interval_seconds = max(
            5.0, float(pumpswap_direct_pending_recheck_interval_seconds)
        )
        self.pumpswap_direct_pending_timeout_seconds = max(
            self.pumpswap_direct_pending_recheck_interval_seconds,
            float(pumpswap_direct_pending_timeout_seconds),
        )
        self._pending_recheck_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Subscribe to events on event_bus."""
        self.event_bus.subscribe("graduation", self._on_graduation)
        self.event_bus.subscribe("new_raydium_pool", self._on_organic_pool)
        self.event_bus.subscribe("new_pumpswap_pool", self._on_pumpswap_pool)
        self._pending_recheck_task = asyncio.create_task(self._pending_recheck_loop())
        logger.info("graduation_router_started")

    async def stop(self) -> None:
        """Graceful shutdown - unsubscribe from events."""
        self.event_bus.unsubscribe("graduation", self._on_graduation)
        self.event_bus.unsubscribe("new_raydium_pool", self._on_organic_pool)
        self.event_bus.unsubscribe("new_pumpswap_pool", self._on_pumpswap_pool)
        if self._pending_recheck_task is not None:
            self._pending_recheck_task.cancel()
            try:
                await self._pending_recheck_task
            except asyncio.CancelledError:
                pass
            self._pending_recheck_task = None
        logger.info("graduation_router_stopped")

    async def _on_graduation(self, event: GraduationEvent) -> None:
        """
        Handle Pump.fun graduation.
        1. Get peak_prescore from watchlist_store (0.0 if not found)
        2. pre_boost = min(peak_prescore * 0.25, 0.20)
        3. Build HotlistEntry(source="pump_grad", ...)
        4. hotlist_store.add(entry)
        5. watchlist_store.mark_graduated(event.mint)
        Log: logger.info("pump_grad_routed", mint=..., pre_boost=..., peak_prescore=...)
        Never raises.
        """
        try:
            watchlist_entry = None
            peak_prescore = 0.0
            source_detail = "default_pumpswap_grad"
            pre_boost = 0.0

            if self.use_watchlist_context:
                watchlist_entry = await self.watchlist_store.get(event.mint)
                peak_prescore = watchlist_entry.peak_prescore if watchlist_entry is not None else 0.0
                source_detail = "watchlist_backed"
                if watchlist_entry is None:
                    pre_entry = await self.pre_watchlist_store.get(event.mint)
                    if (
                        pre_entry is not None
                        and pre_entry.discard_reason == "graduated_before_screening"
                    ):
                        source_detail = "graduated_before_screening"
                    else:
                        source_detail = "default_pumpswap_grad"

                # Calculate pre_boost (capped at 0.20)
                pre_boost = min(peak_prescore * 0.25, 0.20)

            # Build HotlistEntry
            entry = HotlistEntry(
                mint=event.mint,
                source="pump_grad",
                pool_address=canonical_pool_address(event.raydium_pool),
                lp_mint=event.lp_mint or "",
                pool_base_token_account=event.pool_base_token_account or "",
                pool_quote_token_account=event.pool_quote_token_account or "",
                source_platform=event.source_platform,
                trade_venue=event.trade_venue,
                detection_mode=event.detection_mode,
                source_detail=source_detail,
                t_added=time.time(),
                peak_prescore=peak_prescore,
                pre_boost=pre_boost,
            )

            # Add to hotlist
            await self.hotlist_store.add(entry)
            candidate = from_graduation_event(event)
            candidate.source_detail = source_detail
            await self.event_bus.publish(
                "token_candidate_detected",
                TokenCandidateDetectedEvent(candidate=candidate),
            )

            # Mark watchlist as graduated when context exists
            if watchlist_entry is not None:
                await self.watchlist_store.mark_graduated(event.mint)

            logger.info(
                "pump_grad_routed",
                mint=event.mint,
                pre_boost=pre_boost,
                peak_prescore=peak_prescore,
                source_detail=source_detail,
                watchlist_context_found=watchlist_entry is not None,
            )
        except Exception as e:
            logger.error("pump_grad_routing_error", mint=event.mint, error=str(e))
            # Never raises

    async def _on_organic_pool(self, event: NewRaydiumPoolEvent) -> None:
        """
        Handle organic Raydium pool.
        1. Check LP burn for Raydium AMM V4 pools: await _check_lp_burn(event.mint) → float (0.0-1.0)
           If < min_lp_burn_pct: log discard, return
           CLMM direct pools skip this gate
        2. Check mint/freeze authorities revoked
        3. Check creator != authority: await _get_pool_authority(event.mint)
           If creator == authority: log discard, return
        4. All pass → HotlistEntry(source="organic_raydium", pre_boost=0.0)
        5. hotlist_store.add(entry)
        Log: logger.info("organic_pool_routed", mint=...) or logger.info("organic_pool_discarded", reason=...)
        Never raises.
        """
        try:
            pool_program = str(event.pool_program or "raydium_amm_v4")
            lp_burn_gate_required = pool_program == "raydium_amm_v4"
            burn_pct: float | None = None

            # Safety check 1: LP burn percentage for AMM pools only.
            if lp_burn_gate_required:
                burn_pct = await self._check_lp_burn(event.mint, pool_address=event.pool_address)
                if burn_pct is None:
                    logger.info(
                        "organic_pool_discarded",
                        mint=event.mint,
                        reason="lp_burn_unknown",
                        burn_pct=None,
                        min_required=self.min_lp_burn_pct,
                        pool_program=pool_program,
                    )
                    return
                if burn_pct < self.min_lp_burn_pct:
                    logger.info(
                        "organic_pool_discarded",
                        mint=event.mint,
                        reason="lp_burn_too_low",
                        burn_pct=burn_pct,
                        min_required=self.min_lp_burn_pct,
                        pool_program=pool_program,
                    )
                    return

            # Safety check 2: mint/freeze authorities must be revoked
            token_safety = await self._check_pumpswap_token_safety(event.mint)
            allow_clmm_freeze_authority = (
                pool_program in {"raydium_clmm", "raydium_cpmm"}
                and token_safety.get("reason") == "freeze_authority_present"
                and not token_safety.get("mint_authority_present")
            )
            if not token_safety.get("ok") and not allow_clmm_freeze_authority:
                logger.info(
                    "organic_pool_discarded",
                    mint=event.mint,
                    reason=token_safety.get("reason"),
                    token_program=token_safety.get("token_program"),
                    mint_authority_present=token_safety.get("mint_authority_present"),
                    freeze_authority_present=token_safety.get("freeze_authority_present"),
                )
                return
            if allow_clmm_freeze_authority:
                logger.info(
                    "organic_pool_freeze_authority_deferred_for_clmm",
                    mint=event.mint,
                    token_program=token_safety.get("token_program"),
                    mint_authority_present=token_safety.get("mint_authority_present"),
                    freeze_authority_present=token_safety.get("freeze_authority_present"),
                )

            # Safety check 3: creator != canonical Raydium AMM authority
            # The Raydium authority is a global PDA — if the pool creator IS the authority,
            # that would be suspicious (shouldn't happen with legit pools, but guard anyway).
            authority = await self._get_pool_authority(event.pool_address)
            if authority is None:
                logger.info(
                    "organic_pool_discarded",
                    mint=event.mint,
                    reason="authority_fetch_failed",
                )
                return

            if event.creator == authority:
                logger.info(
                    "organic_pool_discarded",
                    mint=event.mint,
                    reason="creator_is_authority",
                    creator=event.creator,
                    authority=authority,
                )
                return

            # Both checks pass - add to hotlist
            entry = HotlistEntry(
                mint=event.mint,
                source="organic_raydium",
                pool_address=event.pool_address,
                source_platform=event.source_platform,
                trade_venue=event.trade_venue,
                detection_mode=event.detection_mode,
                source_detail=(
                    "organic_pool_clmm"
                    if pool_program == "raydium_clmm"
                    else "organic_pool_cpmm"
                    if pool_program == "raydium_cpmm"
                    else "organic_pool"
                ),
                t_added=time.time(),
                peak_prescore=0.0,
                pre_boost=0.0,
            )

            await self.hotlist_store.add(entry)
            await self.event_bus.publish(
                "token_candidate_detected",
                TokenCandidateDetectedEvent(candidate=from_raydium_pool_event(event)),
            )
            logger.info(
                "token_hotlist_admitted_organic",
                mint=event.mint,
                burn_pct=burn_pct,
                lp_burn_gate_required=lp_burn_gate_required,
                pool_program=pool_program,
            )

        except Exception as e:
            logger.error("organic_pool_routing_error", mint=event.mint, error=str(e))
            # Never raises

    async def _on_pumpswap_pool(self, event: NewPumpSwapPoolEvent) -> None:
        """
        Handle PumpSwap pool creation.

        Current policy:
        - tx-classified Pump.fun migrations are routed into the graduation path
        - direct/manual PumpSwap pools are non-tradeable by default
        - the direct/manual code path can be left enabled explicitly for audit or experiments
        """
        try:
            resolved_pool_accounts = await self._resolve_pumpswap_pool_accounts(event.pool_address)
            lp_mint = resolved_pool_accounts.get("lp_mint") or event.lp_mint
            pool_base_token_account = (
                resolved_pool_accounts.get("pool_base_token_account") or event.pool_base_token_account
            )
            pool_quote_token_account = (
                resolved_pool_accounts.get("pool_quote_token_account") or event.pool_quote_token_account
            )
            if event.detection_mode == DetectionMode.GRADUATION and event.source_platform == SourcePlatform.PUMPFUN:
                grad_event = GraduationEvent(
                    signature=event.signature or "",
                    mint=event.mint,
                    raydium_pool=event.pool_address,
                    is_pump_migration=True,
                    received_at=event.timestamp,
                    lp_mint=lp_mint,
                    pool_base_token_account=pool_base_token_account,
                    pool_quote_token_account=pool_quote_token_account,
                    initial_sol_reserve=event.initial_sol_reserve,
                    initial_token_reserve=event.initial_token_reserve,
                    migration_timestamp=event.migration_timestamp,
                    source_platform=SourcePlatform.PUMPFUN,
                    trade_venue=TradeVenue.PUMPSWAP,
                    detection_mode=DetectionMode.GRADUATION,
                )
                await self._on_graduation(grad_event)
                logger.info(
                    "pumpswap_migration_routed",
                    mint=event.mint,
                    pool=event.pool_address,
                    signature=event.signature,
                    pool_origin=event.pool_origin,
                )
                return

            if not self.enable_pumpswap_direct_evaluation:
                logger.info(
                    "pumpswap_direct_pool_ignored",
                    mint=event.mint,
                    pool=event.pool_address,
                    signature=event.signature,
                    pool_origin=event.pool_origin,
                    evaluation_enabled=False,
                )
                return

            safety = await self._check_pumpswap_token_safety(event.mint)
            token_safety_pending = False
            if not safety.get("ok"):
                if self._is_transient_pumpswap_direct_token_safety_failure(
                    str(safety.get("reason") or "")
                ):
                    token_safety_pending = True
                    logger.info(
                        "pumpswap_direct_pool_token_safety_pending_evaluation",
                        mint=event.mint,
                        pool=event.pool_address,
                        signature=event.signature,
                        reason=safety.get("reason"),
                    )
                else:
                    logger.info(
                        "pumpswap_direct_pool_discarded",
                        mint=event.mint,
                        pool=event.pool_address,
                        signature=event.signature,
                        reason=safety.get("reason"),
                        token_program=safety.get("token_program"),
                        mint_authority_present=safety.get("mint_authority_present"),
                        freeze_authority_present=safety.get("freeze_authority_present"),
                    )
                    return

            lp_safety = await self._check_pumpswap_lp_control(
                lp_mint=lp_mint,
                creator=event.creator,
            )
            lp_control_pending = False
            creator_controls_lp = False
            if not lp_safety.get("ok"):
                lp_reason = str(lp_safety.get("reason") or "")
                if self._is_transient_pumpswap_direct_lp_failure(lp_reason):
                    lp_control_pending = True
                    logger.info(
                        "pumpswap_direct_pool_lp_control_pending_evaluation",
                        mint=event.mint,
                        pool=event.pool_address,
                        signature=event.signature,
                        reason=lp_reason,
                        lp_mint=lp_mint,
                    )
                elif self._is_nonblocking_pumpswap_direct_lp_risk(lp_reason):
                    creator_controls_lp = True
                    logger.info(
                        "pumpswap_direct_pool_lp_control_risk_relaxed",
                        mint=event.mint,
                        pool=event.pool_address,
                        signature=event.signature,
                        reason=lp_reason,
                        lp_mint=lp_mint,
                        burned_pct=lp_safety.get("burned_pct"),
                        creator_controlled_pct=lp_safety.get("creator_controlled_pct"),
                        mint_revoked=lp_safety.get("mint_revoked"),
                    )
                else:
                    logger.info(
                        "pumpswap_direct_pool_discarded",
                        mint=event.mint,
                        pool=event.pool_address,
                        signature=event.signature,
                        reason=lp_safety.get("reason"),
                        lp_mint=lp_mint,
                        burned_pct=lp_safety.get("burned_pct"),
                        creator_controlled_pct=lp_safety.get("creator_controlled_pct"),
                        mint_revoked=lp_safety.get("mint_revoked"),
                    )
                    return

            source_detail = _pumpswap_direct_source_detail(
                token_safety_pending=token_safety_pending,
                lp_control_pending=lp_control_pending,
                creator_controls_lp=creator_controls_lp,
            )

            entry = HotlistEntry(
                mint=event.mint,
                source="direct_pumpswap",
                pool_address=event.pool_address,
                creator=event.creator,
                lp_mint=lp_mint or "",
                pool_base_token_account=pool_base_token_account or "",
                pool_quote_token_account=pool_quote_token_account or "",
                source_platform=event.source_platform,
                trade_venue=event.trade_venue,
                detection_mode=event.detection_mode,
                source_detail=source_detail,
                t_added=time.time(),
                peak_prescore=0.0,
                pre_boost=0.0,
            )

            await self.hotlist_store.add(entry)
            candidate = from_pumpswap_pool_event(event)
            candidate.source_detail = source_detail
            await self.event_bus.publish(
                "token_candidate_detected",
                TokenCandidateDetectedEvent(candidate=candidate),
            )
            logger.info(
                "pumpswap_direct_pool_routed",
                mint=event.mint,
                pool=event.pool_address,
                signature=event.signature,
                pool_origin=event.pool_origin,
                trading_enabled=self.enable_pumpswap_direct_trading,
                token_program=safety.get("token_program"),
                lp_mint=lp_mint,
                burned_pct=lp_safety.get("burned_pct"),
                creator_controlled_pct=lp_safety.get("creator_controlled_pct"),
                mint_revoked=lp_safety.get("mint_revoked"),
                token_safety_pending=token_safety_pending,
                lp_control_pending=lp_control_pending,
                creator_controls_lp=creator_controls_lp,
            )
        except Exception as e:
            logger.error(
                "pumpswap_direct_pool_routing_error",
                mint=event.mint,
                signature=event.signature,
                error=str(e),
            )

    async def _pending_recheck_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.pumpswap_direct_pending_recheck_interval_seconds)
                await self._recheck_pending_direct_pools()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("pumpswap_direct_pending_recheck_cycle_failed", error=str(e))

    async def _recheck_pending_direct_pools(self) -> None:
        if not self.enable_pumpswap_direct_evaluation:
            return
        entries = await self.hotlist_store.get_all_monitoring()
        pending_entries = [
            entry
            for entry in entries
            if entry.source == "direct_pumpswap"
            and str(entry.source_detail or "").endswith("_pending")
        ]
        if not pending_entries:
            return

        for entry in pending_entries:
            await self._recheck_pending_direct_pool(entry)

    async def _recheck_pending_direct_pool(self, entry: HotlistEntry) -> None:
        age_seconds = max(0.0, time.time() - float(entry.t_added or 0.0))
        resolved_pool_accounts = await self._resolve_pumpswap_pool_accounts(entry.pool_address)
        lp_mint = (
            resolved_pool_accounts.get("lp_mint")
            or entry.lp_mint
        )
        pool_base_token_account = (
            resolved_pool_accounts.get("pool_base_token_account")
            or entry.pool_base_token_account
        )
        pool_quote_token_account = (
            resolved_pool_accounts.get("pool_quote_token_account")
            or entry.pool_quote_token_account
        )
        if resolved_pool_accounts:
            await self.hotlist_store.update_pool_accounts(
                entry.mint,
                lp_mint=lp_mint or None,
                pool_base_token_account=pool_base_token_account or None,
                pool_quote_token_account=pool_quote_token_account or None,
            )

        safety = await self._check_pumpswap_token_safety(entry.mint)
        token_safety_pending = False
        if not safety.get("ok"):
            if self._is_transient_pumpswap_direct_token_safety_failure(
                str(safety.get("reason") or "")
            ):
                token_safety_pending = True
            else:
                await self._discard_pending_direct_pool(entry, reason=str(safety.get("reason") or "token_safety_failed"))
                return

        lp_safety = await self._check_pumpswap_lp_control(
            lp_mint=lp_mint,
            creator=entry.creator,
        )
        lp_control_pending = False
        creator_controls_lp = False
        if not lp_safety.get("ok"):
            lp_reason = str(lp_safety.get("reason") or "")
            if self._is_transient_pumpswap_direct_lp_failure(lp_reason):
                lp_control_pending = True
            elif self._is_nonblocking_pumpswap_direct_lp_risk(lp_reason):
                creator_controls_lp = True
            else:
                await self._discard_pending_direct_pool(entry, reason=lp_reason or "lp_control_failed")
                return

        if token_safety_pending or lp_control_pending:
            pending_source_detail = _pumpswap_direct_source_detail(
                token_safety_pending=token_safety_pending,
                lp_control_pending=lp_control_pending,
                creator_controls_lp=creator_controls_lp,
            )
            if pending_source_detail != str(entry.source_detail or ""):
                await self.hotlist_store.update_source_detail(entry.mint, pending_source_detail)
                if self.candidate_store is not None:
                    record = await self.candidate_store.get(entry.mint)
                    if record is not None:
                        record.candidate.source_detail = pending_source_detail
                        await self.candidate_store.update(record)
            if age_seconds >= self.pumpswap_direct_pending_timeout_seconds:
                logger.info(
                    "pumpswap_direct_pool_pending_timeout_relaxed",
                    mint=entry.mint,
                    age_seconds=round(age_seconds, 2),
                    token_safety_pending=token_safety_pending,
                    lp_control_pending=lp_control_pending,
                    lp_mint=lp_mint,
                    source_detail=pending_source_detail,
                )
            else:
                logger.debug(
                    "pumpswap_direct_pool_pending_recheck_deferred",
                    mint=entry.mint,
                    age_seconds=round(age_seconds, 2),
                    token_safety_pending=token_safety_pending,
                    lp_control_pending=lp_control_pending,
                    lp_mint=lp_mint,
                )
            return

        resolved_source_detail = _pumpswap_direct_source_detail(
            token_safety_pending=False,
            lp_control_pending=False,
            creator_controls_lp=creator_controls_lp,
        )
        await self.hotlist_store.update_source_detail(entry.mint, resolved_source_detail)
        if self.candidate_store is not None:
            record = await self.candidate_store.get(entry.mint)
            if record is not None:
                record.candidate.source_detail = resolved_source_detail
                await self.candidate_store.update(record)
        logger.info(
            "pumpswap_direct_pool_pending_resolved",
            mint=entry.mint,
            age_seconds=round(age_seconds, 2),
            lp_mint=lp_mint,
            burned_pct=lp_safety.get("burned_pct"),
            creator_controlled_pct=lp_safety.get("creator_controlled_pct"),
            mint_revoked=lp_safety.get("mint_revoked"),
            source_detail=resolved_source_detail,
        )

    async def _discard_pending_direct_pool(self, entry: HotlistEntry, *, reason: str) -> None:
        await self.hotlist_store.mark_discarded(entry.mint, reason)
        if self.candidate_store is not None:
            record = await self.candidate_store.get(entry.mint)
            if record is not None and record.status != CandidateStatus.SIGNALED:
                await self.candidate_store.update_status(
                    entry.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason=reason,
                    notes=f"direct_pool_pending_recheck_failed reason={reason}",
                )
        logger.info(
            "pumpswap_direct_pool_pending_discarded",
            mint=entry.mint,
            reason=reason,
        )

    def _is_transient_pumpswap_direct_lp_failure(self, reason: str) -> bool:
        return reason in {
            "lp_mint_missing",
            "lp_mint_not_found",
            "lp_mint_parse_failed",
            "lp_supply_zero",
            "lp_holders_missing",
            "lp_control_fetch_failed",
        }

    def _is_nonblocking_pumpswap_direct_lp_risk(self, reason: str) -> bool:
        return reason in {
            "creator_controls_lp",
        }

    def _is_transient_pumpswap_direct_token_safety_failure(self, reason: str) -> bool:
        return reason in {
            "mint_not_found",
            "mint_fetch_failed",
            "mint_account_too_short",
        }

    async def _resolve_pumpswap_pool_accounts(self, pool_address: str) -> dict:
        if not pool_address:
            return {}
        try:
            resp = await self.rpc.get_account_info(Pubkey.from_string(pool_address), encoding="base64")
            return decode_pumpswap_pool_account_response(resp.value) or {}
        except Exception as e:
            logger.warning(
                "pumpswap_pool_account_decode_failed",
                pool_address=pool_address,
                error=str(e),
            )
            return {}

    async def _check_pumpswap_token_safety(self, mint: str) -> dict:
        """
        Direct PumpSwap launches need standalone token safety checks.

        Current direct-launch checks:
        - mint account must exist and parse
        - token program must be SPL Token or Token-2022
        - mint authority must be absent
        - freeze authority must be absent
        """
        from solders.pubkey import Pubkey

        mint_pubkey = Pubkey.from_string(mint)
        attempts = max(
            self.pumpswap_direct_safety_retry_attempts,
            self.token_authority_recheck_attempts,
        )
        delay_seconds = self.pumpswap_direct_safety_retry_delay_seconds
        authority_delay_seconds = self.token_authority_recheck_delay_seconds
        last_error: str | None = None

        for attempt in range(1, attempts + 1):
            try:
                resp = await self.rpc.get_account_info(mint_pubkey, encoding="base64")
                if resp.value is None:
                    if attempt < attempts:
                        logger.info(
                            "check_pumpswap_token_safety_retrying",
                            mint=mint,
                            reason="mint_not_found",
                            attempt=attempt,
                            retry_attempts=attempts,
                        )
                        if delay_seconds > 0:
                            await asyncio.sleep(delay_seconds)
                        continue
                    return {"ok": False, "reason": "mint_not_found"}

                owner = getattr(resp.value, "owner", None)
                token_program = str(owner) if owner is not None else ""
                if token_program not in {SPL_TOKEN_PROGRAM_ID, TOKEN_2022_PROGRAM_ID}:
                    return {
                        "ok": False,
                        "reason": "unsupported_token_program",
                        "token_program": token_program,
                    }

                raw_data = self._decode_account_data(resp.value.data)
                if len(raw_data) < MINT_ACCOUNT_LEN:
                    if attempt < attempts:
                        logger.info(
                            "check_pumpswap_token_safety_retrying",
                            mint=mint,
                            reason="mint_account_too_short",
                            attempt=attempt,
                            retry_attempts=attempts,
                        )
                        if delay_seconds > 0:
                            await asyncio.sleep(delay_seconds)
                        continue
                    return {
                        "ok": False,
                        "reason": "mint_account_too_short",
                        "token_program": token_program,
                    }

                mint_authority_present = struct.unpack_from("<I", raw_data, 0)[0] != 0
                freeze_authority_present = struct.unpack_from("<I", raw_data, 46)[0] != 0
                result = {
                    "ok": not mint_authority_present and not freeze_authority_present,
                    "reason": None,
                    "token_program": token_program,
                    "mint_authority_present": mint_authority_present,
                    "freeze_authority_present": freeze_authority_present,
                }
                if mint_authority_present:
                    result["reason"] = "mint_authority_present"
                elif freeze_authority_present:
                    result["reason"] = "freeze_authority_present"
                if result["reason"] in {"mint_authority_present", "freeze_authority_present"}:
                    if attempt < attempts:
                        logger.info(
                            "check_pumpswap_token_safety_retrying",
                            mint=mint,
                            reason=result["reason"],
                            attempt=attempt,
                            retry_attempts=attempts,
                            token_program=token_program,
                            mint_authority_present=mint_authority_present,
                            freeze_authority_present=freeze_authority_present,
                        )
                        if authority_delay_seconds > 0:
                            await asyncio.sleep(authority_delay_seconds)
                        continue
                return result
            except Exception as e:
                last_error = str(e)
                if attempt < attempts:
                    logger.info(
                        "check_pumpswap_token_safety_retrying",
                        mint=mint,
                        reason="mint_fetch_failed",
                        attempt=attempt,
                        retry_attempts=attempts,
                        error=last_error,
                    )
                    if delay_seconds > 0:
                        await asyncio.sleep(delay_seconds)
                    continue
                logger.warning("check_pumpswap_token_safety_error", mint=mint, error=last_error)
                return {"ok": False, "reason": "mint_fetch_failed"}

        logger.warning("check_pumpswap_token_safety_error", mint=mint, error=last_error)
        return {"ok": False, "reason": "mint_fetch_failed"}

    async def _check_pumpswap_lp_control(self, *, lp_mint: str | None, creator: str) -> dict:
        """
        Direct PumpSwap pools should not route if the creator still controls most LP.

        Current policy:
        - require an LP mint to be present
        - tolerate LP mint authority still being present
        - reject if creator controls >= 20% of LP supply
        - require burned LP ownership >= 90%
        """
        from solders.pubkey import Pubkey

        if not lp_mint:
            return {"ok": False, "reason": "lp_mint_missing"}

        try:
            mint_value = await self._rpc_get_account_info_base64(lp_mint)
            if mint_value is None:
                return {"ok": False, "reason": "lp_mint_not_found"}
            raw_mint_data = self._decode_account_data(mint_value.get("data"))
            if len(raw_mint_data) < MINT_ACCOUNT_LEN:
                return {"ok": False, "reason": "lp_mint_parse_failed"}
            supply_raw, decimals, mint_revoked = self._parse_token_mint_account(raw_mint_data)
            if supply_raw <= 0:
                return {"ok": False, "reason": "lp_supply_zero", "mint_revoked": mint_revoked}

            largest_accounts = await self._rpc_get_token_largest_accounts(lp_mint)
            if not largest_accounts:
                return {
                    "ok": False,
                    "reason": "lp_holders_missing",
                    "mint_revoked": mint_revoked,
                }

            token_account_pubkeys = []
            holder_amounts: list[int] = []
            for holder in largest_accounts:
                address = getattr(holder, "address", None) or holder.get("address")
                amount = getattr(holder, "amount", None) or holder.get("amount")
                if not address or amount is None:
                    continue
                token_account_pubkeys.append(Pubkey.from_string(str(address)))
                holder_amounts.append(int(amount))

            if not token_account_pubkeys:
                return {
                    "ok": False,
                    "reason": "lp_holders_missing",
                    "mint_revoked": mint_revoked,
                }

            owner_values = await self._rpc_get_multiple_accounts_base64(
                [str(pubkey) for pubkey in token_account_pubkeys]
            )

            burned_raw = 0
            creator_raw = 0
            for amount_raw, acc in zip(holder_amounts, owner_values):
                if acc is None:
                    continue
                owner_raw = self._decode_account_data(acc.get("data"))
                owner = self._parse_token_account_owner(owner_raw)
                if owner is None:
                    continue
                if owner in BURN_ADDRESSES:
                    burned_raw += amount_raw
                if owner == creator:
                    creator_raw += amount_raw

            burned_pct = burned_raw / supply_raw if supply_raw > 0 else 0.0
            creator_controlled_pct = creator_raw / supply_raw if supply_raw > 0 else 0.0
            creator_controlled_pct = creator_raw / supply_raw if supply_raw > 0 else 0.0
            reason = None
            ok = True
            if creator_controlled_pct >= 0.20:
                ok = False
                reason = "creator_controls_lp"
            elif burned_pct < 0.90:
                ok = False
                reason = "lp_not_burned_enough"

            return {
                "ok": ok,
                "reason": reason,
                "lp_mint": lp_mint,
                "decimals": decimals,
                "burned_pct": round(burned_pct, 4),
                "creator_controlled_pct": round(creator_controlled_pct, 4),
                "mint_revoked": mint_revoked,
            }
        except Exception as e:
            logger.warning(
                "check_pumpswap_lp_control_error",
                lp_mint=lp_mint,
                creator=creator,
                error=str(e),
            )
            return {"ok": False, "reason": "lp_control_fetch_failed"}

    def _decode_account_data(self, data) -> bytes:
        if isinstance(data, (bytes, bytearray)):
            return bytes(data)
        if isinstance(data, (list, tuple)) and data:
            encoded = data[0]
            if isinstance(encoded, str):
                return base64.b64decode(encoded)
        if isinstance(data, str):
            return base64.b64decode(data)
        return b""

    def _parse_token_mint_account(self, raw_data: bytes) -> tuple[int, int, bool]:
        if len(raw_data) < MINT_ACCOUNT_LEN:
            raise ValueError("mint_account_too_short")
        supply_raw = struct.unpack_from("<Q", raw_data, 36)[0]
        decimals = int(raw_data[44])
        mint_authority_option = int.from_bytes(raw_data[0:4], "little")
        mint_revoked = mint_authority_option == 0
        return supply_raw, decimals, mint_revoked

    def _parse_token_account_owner(self, raw_data: bytes) -> str | None:
        if len(raw_data) < 64:
            return None
        try:
            return str(Pubkey.from_bytes(raw_data[32:64]))
        except Exception:
            return None

    async def _rpc_request_json(self, method: str, params: list) -> dict:
        if hasattr(self.rpc, "rpc_request"):
            result = await self.rpc.rpc_request(method, params)
            return result or {}

        endpoint = getattr(getattr(self.rpc, "_provider", None), "endpoint_uri", None)
        if not endpoint:
            raise RuntimeError("rpc_endpoint_missing")
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                endpoint,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as response:
                body = await response.json()
        if body.get("error") is not None:
            raise RuntimeError(str(body["error"]))
        return body.get("result") or {}

    async def _rpc_get_account_info_base64(self, pubkey: str) -> dict | None:
        result = await self._rpc_request_json(
            "getAccountInfo",
            [pubkey, {"encoding": "base64"}],
        )
        return result.get("value")

    async def _rpc_get_token_largest_accounts(self, mint: str) -> list[dict]:
        result = await self._rpc_request_json("getTokenLargestAccounts", [mint])
        values = result.get("value") or []
        if isinstance(values, list):
            return values
        return []

    async def _rpc_get_multiple_accounts_base64(self, pubkeys: list[str]) -> list[dict | None]:
        if not pubkeys:
            return []
        result = await self._rpc_request_json(
            "getMultipleAccounts",
            [pubkeys, {"encoding": "base64"}],
        )
        values = result.get("value") or []
        if isinstance(values, list):
            return values
        return []

    async def _check_lp_burn(self, mint: str, pool_address: str = "") -> float | None:
        """
        Check LP burn percentage for a Raydium AMM V4 pool.

        Strategy (per Shyft/Raydium SDK):
          1. Fetch pool account -> slice LP mint (offset 464, 32 bytes) + lpReserve (offset 720, 8 bytes)
          2. Fetch LP mint account (base64) -> currentSupply + decimals
          3. burn_pct = (lpReserve - currentSupply) / max(currentSupply, lpReserve - 1) * 100

        Returns burn fraction 0.0–1.0. Returns None when the pool/LP data
        could not be read, so callers do not confuse unknown data with a
        verified 0% burn.

        Raydium AMM V4 account layout offsets (verified against SDK):
          0x1D0 (464): lpMintAddress  (Pubkey, 32 bytes)
          0x2D0 (720): lpReserve      (u64 LE, 8 bytes)
          0x2F0 (752): layout span/end
        """
        import base64
        import struct
        from solders.pubkey import Pubkey
        from solana.rpc.types import DataSliceOpts

        LP_MINT_OFFSET   = 464   # 0x1D0
        LP_MINT_LEN      = 32
        LP_RESERVE_OFFSET = 720  # 0x2D0
        LP_RESERVE_LEN   = 8

        async def _fetch_pool_bytes(offset: int | None = None, length: int | None = None) -> bytes | None:
            kwargs = {"encoding": "base64"}
            if offset is not None and length is not None:
                kwargs["data_slice"] = DataSliceOpts(offset=offset, length=length)
            resp = await self.rpc.get_account_info(pool_pubkey, **kwargs)
            if resp.value is None:
                return None
            raw_data = resp.value.data
            if isinstance(raw_data, (list, tuple)):
                return base64.b64decode(raw_data[0])
            if isinstance(raw_data, str):
                return base64.b64decode(raw_data)
            return raw_data

        try:
            if not pool_address:
                logger.debug("check_lp_burn_no_pool_address", mint=mint)
                return None

            pool_pubkey = Pubkey.from_string(pool_address)
            full_pool_bytes: bytes | None = None

            # --- Step 1: fetch LP mint pubkey from pool account ---
            lp_mint_bytes = await _fetch_pool_bytes(LP_MINT_OFFSET, LP_MINT_LEN)
            lp_mint_bytes = lp_mint_bytes or b""
            if len(lp_mint_bytes) != LP_MINT_LEN:
                full_pool_bytes = await _fetch_pool_bytes()
                if not full_pool_bytes:
                    logger.warning("check_lp_burn_pool_not_found", mint=mint, pool=pool_address)
                    return None
                lp_mint_bytes = full_pool_bytes[LP_MINT_OFFSET : LP_MINT_OFFSET + LP_MINT_LEN]
            if len(lp_mint_bytes) != LP_MINT_LEN:
                logger.warning("check_lp_burn_bad_lp_mint_slice", mint=mint, got=len(lp_mint_bytes))
                return None

            lp_mint_pubkey = Pubkey.from_bytes(lp_mint_bytes)

            # --- Step 2: fetch lpReserve from pool account ---
            reserve_bytes = await _fetch_pool_bytes(LP_RESERVE_OFFSET, LP_RESERVE_LEN)
            reserve_bytes = reserve_bytes or b""
            if len(reserve_bytes) != LP_RESERVE_LEN:
                if full_pool_bytes is None:
                    full_pool_bytes = await _fetch_pool_bytes()
                if full_pool_bytes:
                    reserve_bytes = full_pool_bytes[LP_RESERVE_OFFSET : LP_RESERVE_OFFSET + LP_RESERVE_LEN]
            if len(reserve_bytes) != LP_RESERVE_LEN:
                logger.warning("check_lp_burn_bad_reserve_slice", mint=mint, got=len(reserve_bytes))
                return None

            lp_reserve_raw = struct.unpack_from("<Q", reserve_bytes)[0]

            # --- Step 3: fetch current LP mint supply + decimals ---
            # Use raw SPL mint layout; jsonParsed can fail on some RPC providers.
            lp_mint_resp = await self.rpc.get_account_info(lp_mint_pubkey, encoding="base64")
            if lp_mint_resp.value is None:
                logger.warning("check_lp_burn_lp_mint_not_found", mint=mint, lp_mint=str(lp_mint_pubkey))
                return None

            lp_mint_data = lp_mint_resp.value.data
            if isinstance(lp_mint_data, (list, tuple)):
                lp_mint_raw = base64.b64decode(lp_mint_data[0])
            elif isinstance(lp_mint_data, str):
                lp_mint_raw = base64.b64decode(lp_mint_data)
            else:
                lp_mint_raw = lp_mint_data
            if len(lp_mint_raw) < 45:
                logger.warning("check_lp_burn_bad_lp_mint_account", mint=mint, lp_mint=str(lp_mint_pubkey), got=len(lp_mint_raw))
                return None
            supply_raw = struct.unpack_from("<Q", lp_mint_raw, 36)[0]
            decimals = int(lp_mint_raw[44])

            if decimals == 0 or lp_reserve_raw == 0:
                logger.warning("check_lp_burn_zero_reserve_or_decimals", mint=mint, lp_reserve=lp_reserve_raw, decimals=decimals)
                return None

            divisor       = 10 ** decimals
            lp_reserve    = lp_reserve_raw / divisor
            actual_supply = supply_raw / divisor

            if actual_supply > lp_reserve:
                # Invalid state — supply exceeded reserve (shouldn't happen)
                logger.warning("check_lp_burn_supply_exceeds_reserve", mint=mint, supply=actual_supply, reserve=lp_reserve)
                return 0.0

            # Shyft formula: burn_pct = (max_lp - actual) / max_lp
            max_lp_supply = max(actual_supply, lp_reserve - (1 / divisor))
            burn_amount   = max_lp_supply - actual_supply
            burn_pct_100  = (burn_amount / max_lp_supply * 100) if max_lp_supply > 0 else 0.0
            burn_frac     = burn_pct_100 / 100.0

            logger.info(
                "check_lp_burn_result",
                mint=mint,
                pool=pool_address,
                lp_mint=str(lp_mint_pubkey),
                lp_reserve=round(lp_reserve, 4),
                actual_supply=round(actual_supply, 4),
                burn_pct=round(burn_pct_100, 2),
            )
            return burn_frac

        except Exception as e:
            logger.warning("check_lp_burn_error", mint=mint, pool=pool_address, error=str(e))
            return None

    async def _get_pool_authority(self, pool_address: str) -> str | None:
        """
        Derive the canonical Raydium AMM V4 authority PDA.

        The authority is a global PDA (same for every pool):
          seeds  = [b"amm authority"]
          program = RAYDIUM_PROGRAM_ID (675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8)

        Returns the authority pubkey string, or None on error.
        """
        try:
            from solders.pubkey import Pubkey

            raydium_program = Pubkey.from_string(RAYDIUM_PROGRAM_ID)
            authority, _ = Pubkey.find_program_address([b"amm authority"], raydium_program)
            authority_str = str(authority)
            logger.debug("get_pool_authority", pool=pool_address, authority=authority_str)
            return authority_str

        except Exception as e:
            logger.warning("_get_pool_authority_error", pool=pool_address, error=str(e))
            return None
