"""Valkey-backed hotlist store with retention tiers and tombstones."""

import json
import time
from dataclasses import dataclass, field, asdict, fields
from enum import Enum
from typing import Optional
import structlog
from src.infrastructure.valkey_client import ValkeyClient
from src.domain.models import SourcePlatform, TradeVenue, DetectionMode
from src.services.hotlist_state_machine import (
    HotlistStateTransitionInput,
    evaluate_hotlist_active_transition,
)
from src.services.tracking_trend_evaluator import (
    evaluate_buys_trend,
    evaluate_ratio_trend,
)
from src.utils.market_identity import normalize_buyer_identity_payload

logger = structlog.get_logger(__name__)

VALKEY_KEY_PREFIX = "hotlist"
VALKEY_INDEX_KEY = "hotlist:index"
VALKEY_COLD_INDEX_KEY = "hotlist:cold"
VALKEY_TRACKING_INDEX_KEY = "hotlist:tracking"
VALKEY_SIGNALED_KEY = "signaled_tokens"
VALKEY_TOMBSTONE_KEY_PREFIX = "hotlist:tombstone"
HOTLIST_DEAD_TOKEN_LIQUIDITY_USD = 5_000.0
HOTLIST_DEAD_TOKEN_ZERO_LIQUIDITY_CHECKS = 4
HOTLIST_DEAD_TOKEN_ZERO_LIQUIDITY_GRACE_SECONDS = 600.0
HOTLIST_TOMBSTONE_TTL_SECONDS = 7 * 86400


class HotlistStatus(str, Enum):
    ACTIVE = "active"
    DORMANT = "dormant"
    COLD = "cold"
    SIGNAL_TRACKING = "signal_tracking"
    SIGNALED = "signaled"
    EXPIRED = "expired"
    DISCARDED = "discarded"


class HotlistLifecycleState(str, Enum):
    DETECTED = "detected"
    LAUNCH_WARMUP = "launch_warmup"
    SCREENING = "screening"
    ARMED = "armed"
    READY_TO_FIRE = "ready_to_fire"
    SIGNALED = "signaled"
    REENTRY_WATCH = "reentry_watch"
    COLD = "cold"
    EXPIRED = "expired"
    DISCARDED = "discarded"


@dataclass
class HotlistEntry:
    mint: str
    source: str  # "pump_grad" | "organic_raydium"
    t_added: float
    t_watch_started: Optional[float] = None
    pool_address: str = ""
    creator: str = ""
    lp_mint: str = ""
    pool_base_token_account: str = ""
    pool_quote_token_account: str = ""
    source_platform: SourcePlatform = SourcePlatform.UNKNOWN
    trade_venue: TradeVenue = TradeVenue.UNKNOWN
    detection_mode: DetectionMode = DetectionMode.UNKNOWN
    source_detail: Optional[str] = None  # "watchlist_backed" | "graduated_before_screening" | "default_pumpswap_grad" | legacy "no_watchlist_context"
    status: HotlistStatus = HotlistStatus.ACTIVE
    lifecycle_state: str = HotlistLifecycleState.DETECTED.value
    lifecycle_reason: Optional[str] = None
    lifecycle_updated_at: Optional[float] = None
    lifecycle_transition_count: int = 0
    peak_prescore: float = 0.0
    pre_boost: float = 0.0  # = min(peak_prescore * 0.25, 0.20)
    latest_conviction: float = 0.0
    peak_conviction: float = 0.0
    conviction_history: list = field(default_factory=list)  # last 5
    latest_momentum_score: float = 0.0
    latest_structure_score: float = 0.0
    latest_maturity_score: float = 0.0
    latest_tradeability_score: float = 0.0
    maturity_delta: float = 0.0
    maturity_phase: str = "noise"
    signal_stage: str = "screening"
    m1_volume_buckets: list = field(default_factory=list)
    ascending_m1_volume_persistence: bool = False
    ascending_m1_volume_fast_track: bool = False
    new_buyers_ratio: float = 0.0
    top_wallet_share_estimate: float = 0.0
    cycle_count: int = 0
    t_signaled: Optional[float] = None
    last_signal_id: Optional[str] = None
    last_signal_ts: Optional[str] = None
    last_tradeable_signal_lane: Optional[str] = None
    last_signal_time_horizon: Optional[str] = None
    last_expected_development_window_seconds: Optional[float] = None
    last_tracking_update: Optional[float] = None
    tracking_inactive_cycles: int = 0
    tracking_end_reason: Optional[str] = None
    t_dormant: Optional[float] = None
    t_cold: Optional[float] = None
    cold_reason: Optional[str] = None
    sellability_status: str = "unknown"
    sellability_attempts: int = 0
    sellability_failures: int = 0
    sellability_last_reason: Optional[str] = None
    sellability_last_checked_at: Optional[float] = None
    pool_base_reserve_raw: int = 0
    pool_quote_reserve_raw: int = 0
    exit_liquidity_status: Optional[str] = None
    exit_liquidity_reason: Optional[str] = None
    market_posture: Optional[str] = None
    posture_reasons: list[str] = field(default_factory=list)
    tracking_peak_volume_m5: float = 0.0
    tracking_peak_m5_buyers: int = 0
    tracking_peak_liq_usd: float = 0.0
    liq_usd_history: list[float] = field(default_factory=list)
    volume_m5_history: list[float] = field(default_factory=list)
    m5_buys_history: list[int] = field(default_factory=list)
    tracking_prev_liq_usd: Optional[float] = None
    tracking_liq_build_streak: int = 0
    tracking_liq_hold_streak: int = 0
    tracking_liq_fade_streak: int = 0
    tracking_volume_build_streak: int = 0
    tracking_volume_hold_streak: int = 0
    tracking_buys_build_streak: int = 0
    tracking_buys_hold_streak: int = 0
    price_usd_history: list[dict] = field(default_factory=list)
    tracking_prev_price_usd: Optional[float] = None
    tracking_peak_price_usd: float = 0.0
    tracking_peak_price_change_m5: float = 0.0
    tracking_prev_price_change_m5: Optional[float] = None
    tracking_lower_high_streak: int = 0
    reentry_signal_count: int = 0
    cached_gecko_snapshot: Optional[dict] = None
    cached_gecko_snapshot_updated_at: Optional[float] = None
    dead_liquidity_zero_streak: int = 0
    dead_liquidity_first_zero_at: Optional[float] = None
    t_expired: Optional[float] = None
    discard_reason: Optional[str] = None


HOTLIST_ENTRY_FIELD_NAMES = {f.name for f in fields(HotlistEntry)}
HOTLIST_LAUNCH_WARMUP_MAX_CYCLES = 8


class HotlistStore:
    """Valkey-backed store for hotlist entries.

    Key schema:
      hotlist:{mint}     → JSON of HotlistEntry
      hotlist:index      → sorted set: score=t_added, member=mint (ACTIVE only)
      signaled_tokens    → set of already-signaled mints (shared dedup across restarts)

    Capacity pressure parks entries into cold storage instead of deleting them.
    TTL is refreshed on every write so active entries do not silently disappear.
    """

    def __init__(self, valkey: ValkeyClient, max_size: int = 200, ttl_seconds: int = 3600):
        self.valkey = valkey
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

    def _key(self, mint: str) -> str:
        return f"{VALKEY_KEY_PREFIX}:{mint}"

    def _tombstone_key(self, mint: str) -> str:
        return f"{VALKEY_TOMBSTONE_KEY_PREFIX}:{mint}"

    def _derive_initial_lifecycle_state(self, entry: HotlistEntry) -> str:
        if entry.status in {HotlistStatus.EXPIRED}:
            return HotlistLifecycleState.EXPIRED.value
        if entry.status in {HotlistStatus.DISCARDED}:
            return HotlistLifecycleState.DISCARDED.value
        if entry.status in {HotlistStatus.COLD}:
            return HotlistLifecycleState.COLD.value
        if entry.status in {HotlistStatus.SIGNAL_TRACKING, HotlistStatus.SIGNALED}:
            return HotlistLifecycleState.SIGNALED.value
        if str(entry.signal_stage or "screening") in {"arming", "confirmed"}:
            return HotlistLifecycleState.ARMED.value
        return HotlistLifecycleState.DETECTED.value

    def _derive_runtime_lifecycle_state(self, entry: HotlistEntry) -> str:
        decision = evaluate_hotlist_active_transition(
            HotlistStateTransitionInput(
                current_state=str(entry.lifecycle_state or ""),
                status=(
                    entry.status.value
                    if isinstance(entry.status, HotlistStatus)
                    else str(entry.status or HotlistStatus.ACTIVE.value)
                ),
                signal_stage=str(entry.signal_stage or "screening"),
                cycle_count=int(entry.cycle_count or 0),
                latest_conviction=float(entry.latest_conviction or 0.0),
                latest_tradeability_score=float(entry.latest_tradeability_score or 0.0),
                warmup_active=self._is_launch_warmup_state(entry),
                reentry_signal_count=int(entry.reentry_signal_count or 0),
            )
        )
        return decision.next_state

    def _is_launch_warmup_state(self, entry: HotlistEntry) -> bool:
        if str(entry.signal_stage or "screening") in {"arming", "confirmed"}:
            return False
        cycle_count = int(entry.cycle_count or 0)
        if cycle_count <= 0 or cycle_count > HOTLIST_LAUNCH_WARMUP_MAX_CYCLES:
            return False
        if list(entry.liq_usd_history or []):
            return False
        if list(entry.volume_m5_history or []):
            return False
        if list(entry.m5_buys_history or []):
            return False
        if list(entry.price_usd_history or []):
            return False
        if float(entry.tracking_peak_liq_usd or 0.0) > 0.0:
            return False
        if float(entry.tracking_peak_volume_m5 or 0.0) > 0.0:
            return False
        if float(entry.tracking_peak_price_usd or 0.0) > 0.0:
            return False
        return True

    def _runtime_lifecycle_reason(
        self,
        *,
        entry: HotlistEntry,
        target_state: str,
        fallback_reason: str,
    ) -> str:
        decision = evaluate_hotlist_active_transition(
            HotlistStateTransitionInput(
                current_state=str(entry.lifecycle_state or ""),
                status=(
                    entry.status.value
                    if isinstance(entry.status, HotlistStatus)
                    else str(entry.status or HotlistStatus.ACTIVE.value)
                ),
                signal_stage=str(entry.signal_stage or "screening"),
                cycle_count=int(entry.cycle_count or 0),
                latest_conviction=float(entry.latest_conviction or 0.0),
                latest_tradeability_score=float(entry.latest_tradeability_score or 0.0),
                warmup_active=self._is_launch_warmup_state(entry),
                reentry_signal_count=int(entry.reentry_signal_count or 0),
            )
        )
        if decision.next_state == target_state and decision.reason not in {"detected", "screening"}:
            return decision.reason
        current_state = str(entry.lifecycle_state or "")
        if target_state == HotlistLifecycleState.LAUNCH_WARMUP.value:
            return "warmup_detected"
        if (
            current_state == HotlistLifecycleState.LAUNCH_WARMUP.value
            and target_state in {
                HotlistLifecycleState.SCREENING.value,
                HotlistLifecycleState.ARMED.value,
            }
        ):
            return "market_data_ready"
        if (
            current_state == HotlistLifecycleState.DETECTED.value
            and target_state == HotlistLifecycleState.SCREENING.value
        ):
            return "screening_started"
        if (
            current_state in {
                HotlistLifecycleState.DETECTED.value,
                HotlistLifecycleState.SCREENING.value,
            }
            and target_state == HotlistLifecycleState.ARMED.value
        ):
            return "arming_started"
        return fallback_reason

    def _ensure_lifecycle_initialized(
        self,
        entry: HotlistEntry,
        *,
        reason: str,
    ) -> None:
        if entry.lifecycle_updated_at is not None and entry.lifecycle_transition_count > 0:
            return
        entry.lifecycle_state = str(
            entry.lifecycle_state or self._derive_initial_lifecycle_state(entry)
        )
        entry.lifecycle_reason = reason
        entry.lifecycle_updated_at = time.time()
        entry.lifecycle_transition_count = max(1, int(entry.lifecycle_transition_count or 0))
        logger.info(
            "hotlist_lifecycle_initialized",
            mint=entry.mint,
            lifecycle_state=entry.lifecycle_state,
            lifecycle_reason=reason,
            status=entry.status.value if isinstance(entry.status, HotlistStatus) else str(entry.status),
            signal_stage=str(entry.signal_stage or "screening"),
            source=entry.source,
            source_detail=entry.source_detail,
            trade_venue=entry.trade_venue.value if hasattr(entry.trade_venue, "value") else entry.trade_venue,
            detection_mode=entry.detection_mode.value if hasattr(entry.detection_mode, "value") else entry.detection_mode,
        )

    def _transition_lifecycle(
        self,
        entry: HotlistEntry,
        *,
        next_state: str,
        reason: str,
        force: bool = False,
        extra: Optional[dict] = None,
    ) -> bool:
        self._ensure_lifecycle_initialized(entry, reason="ingest")
        current_state = str(entry.lifecycle_state or "")
        if not force and current_state == next_state:
            return False
        entry.lifecycle_state = str(next_state)
        entry.lifecycle_reason = reason
        entry.lifecycle_updated_at = time.time()
        entry.lifecycle_transition_count = int(entry.lifecycle_transition_count or 0) + 1
        payload = {
            "mint": entry.mint,
            "from_state": current_state,
            "to_state": next_state,
            "reason": reason,
            "status": entry.status.value if isinstance(entry.status, HotlistStatus) else str(entry.status),
            "signal_stage": str(entry.signal_stage or "screening"),
            "source": entry.source,
            "source_detail": entry.source_detail,
            "trade_venue": entry.trade_venue.value if hasattr(entry.trade_venue, "value") else entry.trade_venue,
            "detection_mode": entry.detection_mode.value if hasattr(entry.detection_mode, "value") else entry.detection_mode,
            "cycle_count": int(entry.cycle_count or 0),
        }
        if extra:
            payload.update(extra)
        logger.info("hotlist_lifecycle_transition", **payload)
        return True

    def _sync_runtime_lifecycle(
        self,
        entry: HotlistEntry,
        *,
        reason: str,
        extra: Optional[dict] = None,
        ) -> bool:
        target_state = self._derive_runtime_lifecycle_state(entry)
        transition_reason = self._runtime_lifecycle_reason(
            entry=entry,
            target_state=target_state,
            fallback_reason=reason,
        )
        return self._transition_lifecycle(
            entry,
            next_state=target_state,
            reason=transition_reason,
            extra=extra,
        )

    async def add(self, entry: HotlistEntry) -> None:
        """Add entry. Skip if already in signaled set. Park oldest active entry if over max_size."""
        try:
            # Check if already signaled
            is_sig = await self.is_signaled(entry.mint)
            if is_sig:
                logger.debug("hotlist_add_skipped_signaled", mint=entry.mint)
                return

            self._ensure_lifecycle_initialized(entry, reason="ingest")

            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)

            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.zadd(VALKEY_INDEX_KEY, {entry.mint: entry.t_added})
            pipe.zrem(VALKEY_COLD_INDEX_KEY, entry.mint)
            pipe.delete(self._tombstone_key(entry.mint))

            await pipe.execute()

            # Check size and park oldest entry if needed
            current_size = await self.size()
            if current_size > self.max_size:
                await self._park_oldest_to_cold()

            logger.debug("hotlist_added", mint=entry.mint, t_added=entry.t_added)
        except Exception as e:
            logger.warning("hotlist_add_failed", mint=entry.mint, error=str(e))

    async def get(self, mint: str) -> Optional[HotlistEntry]:
        """Get by mint. Returns None if not found. Never raises."""
        try:
            key = self._key(mint)
            data = await self.valkey.client.get(key)

            if data is None:
                return None

            parsed = json.loads(data)
            # Convert status string back to enum
            parsed["status"] = HotlistStatus(parsed.get("status", "active"))
            parsed["source_platform"] = SourcePlatform(parsed.get("source_platform", "unknown"))
            parsed["trade_venue"] = TradeVenue(parsed.get("trade_venue", "unknown"))
            parsed["detection_mode"] = DetectionMode(parsed.get("detection_mode", "unknown"))
            # Convert conviction_history back to list if it's stored incorrectly
            if "conviction_history" in parsed and isinstance(parsed["conviction_history"], str):
                parsed["conviction_history"] = json.loads(parsed["conviction_history"])
            if "cached_gecko_snapshot" in parsed and isinstance(parsed["cached_gecko_snapshot"], str):
                parsed["cached_gecko_snapshot"] = json.loads(parsed["cached_gecko_snapshot"])
            if isinstance(parsed.get("cached_gecko_snapshot"), dict):
                parsed["cached_gecko_snapshot"] = normalize_buyer_identity_payload(parsed["cached_gecko_snapshot"])
            filtered = {key: value for key, value in parsed.items() if key in HOTLIST_ENTRY_FIELD_NAMES}
            return HotlistEntry(**filtered)
        except Exception as e:
            logger.warning("hotlist_get_failed", mint=mint, error=str(e))
            return None

    async def update_conviction(
        self,
        mint: str,
        conviction: float,
        history: list,
        *,
        momentum_score: Optional[float] = None,
        structure_score: Optional[float] = None,
        maturity_score: Optional[float] = None,
        tradeability_score: Optional[float] = None,
        maturity_delta: Optional[float] = None,
        maturity_phase: Optional[str] = None,
        signal_stage: Optional[str] = None,
        m1_volume_buckets: Optional[list] = None,
        ascending_m1_volume_persistence: Optional[bool] = None,
        ascending_m1_volume_fast_track: Optional[bool] = None,
        new_buyers_ratio: Optional[float] = None,
        top_wallet_share_estimate: Optional[float] = None,
        liq_usd: Optional[float] = None,
        volume_m5: Optional[float] = None,
        m5_buys: Optional[int] = None,
        price_usd: Optional[float] = None,
        price_observed_at: Optional[float] = None,
    ) -> None:
        """Update latest_conviction, peak_conviction (never decrease), conviction_history, increment cycle_count. Never raises."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_update_conviction_not_found", mint=mint)
                return

            entry.latest_conviction = conviction

            # Peak never decreases
            if conviction > entry.peak_conviction:
                entry.peak_conviction = conviction

            # Store last 5 history values
            entry.conviction_history = history[-5:] if history else []
            if momentum_score is not None:
                entry.latest_momentum_score = float(momentum_score)
            if structure_score is not None:
                entry.latest_structure_score = float(structure_score)
            if maturity_score is not None:
                entry.latest_maturity_score = float(maturity_score)
            if tradeability_score is not None:
                entry.latest_tradeability_score = float(tradeability_score)
            if maturity_delta is not None:
                entry.maturity_delta = float(maturity_delta)
            if maturity_phase is not None:
                entry.maturity_phase = maturity_phase
            if signal_stage is not None:
                entry.signal_stage = signal_stage
            if m1_volume_buckets is not None:
                entry.m1_volume_buckets = list(m1_volume_buckets)
            if ascending_m1_volume_persistence is not None:
                entry.ascending_m1_volume_persistence = bool(ascending_m1_volume_persistence)
            if ascending_m1_volume_fast_track is not None:
                entry.ascending_m1_volume_fast_track = bool(ascending_m1_volume_fast_track)
            if new_buyers_ratio is not None:
                entry.new_buyers_ratio = float(new_buyers_ratio)
            if top_wallet_share_estimate is not None:
                entry.top_wallet_share_estimate = float(top_wallet_share_estimate)
            if liq_usd is not None and float(liq_usd) > 0.0:
                current_liq = float(liq_usd)
                previous_liq = (
                    float(entry.liq_usd_history[-1])
                    if entry.liq_usd_history
                    else None
                )
                entry.tracking_prev_liq_usd = previous_liq
                if previous_liq is not None:
                    trend = evaluate_ratio_trend(
                        previous=previous_liq,
                        current=current_liq,
                        build_threshold=1.05,
                        hold_threshold=0.97,
                        fade_threshold=0.93,
                        existing_build_streak=int(entry.tracking_liq_build_streak or 0),
                        existing_hold_streak=int(entry.tracking_liq_hold_streak or 0),
                        existing_fade_streak=int(entry.tracking_liq_fade_streak or 0),
                    )
                    entry.tracking_liq_build_streak = trend.build_streak
                    entry.tracking_liq_hold_streak = trend.hold_streak
                    entry.tracking_liq_fade_streak = trend.fade_streak
                entry.liq_usd_history = (list(entry.liq_usd_history or []) + [current_liq])[-5:]
                if current_liq > float(entry.tracking_peak_liq_usd or 0.0):
                    entry.tracking_peak_liq_usd = current_liq
            if volume_m5 is not None and float(volume_m5) > 0.0:
                current_volume = float(volume_m5)
                volume_history = list(entry.volume_m5_history or [])
                previous_volume = float(volume_history[-1]) if volume_history else None
                if previous_volume is not None:
                    trend = evaluate_ratio_trend(
                        previous=previous_volume,
                        current=current_volume,
                        build_threshold=1.08,
                        hold_threshold=0.90,
                        fade_threshold=0.82,
                        existing_build_streak=int(entry.tracking_volume_build_streak or 0),
                        existing_hold_streak=int(entry.tracking_volume_hold_streak or 0),
                        existing_fade_streak=0,
                    )
                    entry.tracking_volume_build_streak = trend.build_streak
                    entry.tracking_volume_hold_streak = trend.hold_streak
                volume_history.append(current_volume)
                entry.volume_m5_history = volume_history[-5:]
            if m5_buys is not None and int(m5_buys) > 0:
                current_buys = int(m5_buys)
                buys_history = list(entry.m5_buys_history or [])
                previous_buys = int(buys_history[-1]) if buys_history else None
                if previous_buys is not None:
                    trend = evaluate_buys_trend(
                        previous=previous_buys,
                        current=current_buys,
                        existing_build_streak=int(entry.tracking_buys_build_streak or 0),
                        existing_hold_streak=int(entry.tracking_buys_hold_streak or 0),
                        existing_fade_streak=0,
                    )
                    entry.tracking_buys_build_streak = trend.build_streak
                    entry.tracking_buys_hold_streak = trend.hold_streak
                buys_history.append(current_buys)
                entry.m5_buys_history = buys_history[-5:]
            if price_usd is not None and float(price_usd) > 0.0:
                current_price = float(price_usd)
                entry.tracking_prev_price_usd = (
                    float((entry.price_usd_history or [])[-1].get("price_usd", 0.0))
                    if entry.price_usd_history
                    else None
                )
                observed_at = float(price_observed_at or time.time())
                history = []
                for point in list(entry.price_usd_history or []):
                    if not isinstance(point, dict):
                        continue
                    ts = float(point.get("ts", 0.0) or 0.0)
                    prior_price = float(point.get("price_usd", 0.0) or 0.0)
                    if ts <= 0.0 or prior_price <= 0.0:
                        continue
                    history.append({"ts": ts, "price_usd": prior_price})
                if history and abs(float(history[-1].get("ts", 0.0)) - observed_at) < 1e-6:
                    history[-1]["price_usd"] = current_price
                else:
                    history.append({"ts": observed_at, "price_usd": current_price})
                entry.price_usd_history = history[-36:]
                if current_price > float(entry.tracking_peak_price_usd or 0.0):
                    entry.tracking_peak_price_usd = current_price
            entry.cycle_count += 1
            self._sync_runtime_lifecycle(
                entry,
                reason="conviction_refresh",
                extra={
                    "latest_conviction": round(float(entry.latest_conviction or 0.0), 4),
                    "latest_tradeability_score": round(float(entry.latest_tradeability_score or 0.0), 4),
                },
            )

            await self._store(entry)
            logger.debug(
                "hotlist_conviction_updated",
                mint=mint,
                conviction=conviction,
                peak=entry.peak_conviction,
                cycle_count=entry.cycle_count,
            )
        except Exception as e:
            logger.warning("hotlist_update_conviction_failed", mint=mint, error=str(e))

    async def backfill_watchlist_context(
        self,
        mint: str,
        peak_prescore: float,
        source_detail: str = "watchlist_backfilled",
    ) -> bool:
        """
        Backfill watchlist-derived context onto an existing unsignaled pump-grad hotlist entry.

        Returns True when an entry was updated, False when skipped or not found.
        Never raises.
        """
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.debug("hotlist_backfill_context_not_found", mint=mint)
                return False

            if entry.status != HotlistStatus.ACTIVE:
                logger.debug(
                    "hotlist_backfill_context_skipped_status",
                    mint=mint,
                    status=entry.status.value,
                )
                return False

            if entry.source != "pump_grad":
                logger.debug(
                    "hotlist_backfill_context_skipped_source",
                    mint=mint,
                    source=entry.source,
                )
                return False

            if entry.source_detail == "watchlist_backed":
                logger.debug("hotlist_backfill_context_already_backed", mint=mint)
                return False

            current_peak = float(entry.peak_prescore or 0.0)
            new_peak = max(current_peak, float(peak_prescore or 0.0))
            new_boost = min(new_peak * 0.25, 0.20)

            # No-op if nothing improves and source detail is already backfilled.
            if (
                new_peak <= current_peak
                and abs(float(entry.pre_boost or 0.0) - new_boost) < 1e-9
                and entry.source_detail == source_detail
            ):
                logger.debug("hotlist_backfill_context_noop", mint=mint)
                return False

            entry.peak_prescore = new_peak
            entry.pre_boost = new_boost
            entry.source_detail = source_detail
            await self._store(entry)
            logger.info(
                "hotlist_watchlist_context_backfilled",
                mint=mint,
                peak_prescore=new_peak,
                pre_boost=new_boost,
                source_detail=source_detail,
            )
            return True
        except Exception as e:
            logger.warning("hotlist_backfill_context_failed", mint=mint, error=str(e))
            return False

    async def update_pool_address(self, mint: str, pool_address: str) -> bool:
        """Persist a canonical pool address when later market data resolves it."""
        try:
            if not pool_address:
                return False

            entry = await self.get(mint)
            if entry is None:
                logger.debug("hotlist_update_pool_not_found", mint=mint)
                return False

            if entry.pool_address == pool_address:
                return False

            entry.pool_address = pool_address
            await self._store(entry)
            logger.info(
                "hotlist_pool_address_backfilled",
                mint=mint,
                pool_address=pool_address,
                status=entry.status.value,
            )
            return True
        except Exception as e:
            logger.warning("hotlist_update_pool_failed", mint=mint, error=str(e))
            return False

    async def update_source_detail(self, mint: str, source_detail: str) -> bool:
        """Persist a routing/source-detail transition without touching other state."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.debug("hotlist_update_source_detail_not_found", mint=mint)
                return False
            if entry.source_detail == source_detail:
                return False
            entry.source_detail = source_detail
            await self._store(entry)
            logger.info(
                "hotlist_source_detail_updated",
                mint=mint,
                source_detail=source_detail,
                status=entry.status.value,
            )
            return True
        except Exception as e:
            logger.warning("hotlist_update_source_detail_failed", mint=mint, error=str(e))
            return False

    async def mark_signaled(
        self,
        mint: str,
        signal_id: Optional[str] = None,
        signal_ts: Optional[str] = None,
        reentry_signal_emitted: bool = False,
        tradeable_signal_lane: Optional[str] = None,
        signal_time_horizon: Optional[str] = None,
        expected_development_window_seconds: Optional[float] = None,
    ) -> None:
        """Move an emitted signal into tracked post-signal state."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_mark_signaled_not_found", mint=mint)
                return

            entry.status = HotlistStatus.SIGNAL_TRACKING
            entry.t_signaled = time.time()
            entry.last_signal_id = signal_id or entry.last_signal_id
            entry.last_signal_ts = signal_ts or entry.last_signal_ts
            entry.last_tradeable_signal_lane = (
                tradeable_signal_lane or entry.last_tradeable_signal_lane
            )
            entry.last_signal_time_horizon = (
                signal_time_horizon or entry.last_signal_time_horizon
            )
            if expected_development_window_seconds is not None:
                entry.last_expected_development_window_seconds = float(
                    expected_development_window_seconds
                )
            entry.last_tracking_update = entry.t_signaled
            entry.tracking_inactive_cycles = 0
            entry.tracking_end_reason = None
            entry.t_dormant = None
            entry.signal_stage = "reentry_watch" if reentry_signal_emitted else "signaled"
            if reentry_signal_emitted:
                entry.reentry_signal_count = int(entry.reentry_signal_count or 0) + 1
            self._transition_lifecycle(
                entry,
                next_state=(
                    HotlistLifecycleState.REENTRY_WATCH.value
                    if reentry_signal_emitted
                    else HotlistLifecycleState.SIGNALED.value
                ),
                reason="signal_emitted",
                extra={
                    "signal_id": entry.last_signal_id,
                    "tradeable_signal_lane": entry.last_tradeable_signal_lane,
                    "signal_time_horizon": entry.last_signal_time_horizon,
                },
            )

            key = self._key(mint)
            data = json.dumps(asdict(entry), default=str)

            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.sadd(VALKEY_SIGNALED_KEY, mint)
            pipe.zrem(VALKEY_INDEX_KEY, mint)
            pipe.zrem(VALKEY_COLD_INDEX_KEY, mint)
            pipe.zadd(VALKEY_TRACKING_INDEX_KEY, {mint: entry.t_signaled})

            await pipe.execute()
            logger.debug(
                "hotlist_marked_signaled",
                mint=mint,
                t_signaled=entry.t_signaled,
                signal_id=entry.last_signal_id,
                tradeable_signal_lane=entry.last_tradeable_signal_lane,
                signal_time_horizon=entry.last_signal_time_horizon,
                reentry_signal_emitted=reentry_signal_emitted,
            )
        except Exception as e:
            logger.warning("hotlist_mark_signaled_failed", mint=mint, error=str(e))

    async def update_signal_stage(self, mint: str, signal_stage: str) -> None:
        """Persist the latest signal-stage classification for a tracked mint."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_update_signal_stage_not_found", mint=mint)
                return
            next_stage = str(signal_stage or entry.signal_stage or "screening")
            current_stage = str(entry.signal_stage or "screening")
            if (
                entry.status in {HotlistStatus.SIGNAL_TRACKING, HotlistStatus.SIGNALED}
                and current_stage == "signaled"
                and next_stage in {"screening", "arming", "confirmed"}
            ):
                next_stage = "signaled"
            entry.signal_stage = next_stage
            self._sync_runtime_lifecycle(entry, reason="signal_stage_update")
            await self._store(entry)
        except Exception as e:
            logger.warning("hotlist_update_signal_stage_failed", mint=mint, error=str(e))

    async def set_lifecycle_state(
        self,
        mint: str,
        *,
        lifecycle_state: str,
        reason: str,
        force: bool = False,
        extra: Optional[dict] = None,
    ) -> bool:
        """Persist an explicit lifecycle transition for any ingest path or worker."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_set_lifecycle_state_not_found", mint=mint, lifecycle_state=lifecycle_state)
                return False
            changed = self._transition_lifecycle(
                entry,
                next_state=str(lifecycle_state),
                reason=reason,
                force=force,
                extra=extra,
            )
            if changed:
                await self._store(entry)
            return changed
        except Exception as e:
            logger.warning(
                "hotlist_set_lifecycle_state_failed",
                mint=mint,
                lifecycle_state=lifecycle_state,
                reason=reason,
                error=str(e),
            )
            return False

    async def get_all_tracking(self) -> list[HotlistEntry]:
        """Return tracking entries and repair stale tracking-index members."""
        try:
            mints = await self.valkey.client.zrange(VALKEY_TRACKING_INDEX_KEY, 0, -1)

            entries = []
            stale: list[tuple[str, str]] = []
            for raw_mint in mints:
                mint = self._decode_mint(raw_mint)
                entry = await self.get(mint)
                if entry is None:
                    stale.append((mint, "missing_entry"))
                    continue
                if entry.status != HotlistStatus.SIGNAL_TRACKING:
                    stale.append((mint, f"status_{entry.status.value}"))
                    continue
                else:
                    entries.append(entry)

            for mint, reason in stale:
                await self._prune_tracking_index_member(
                    mint,
                    context="get_all_tracking",
                    reason=reason,
                )
            return entries
        except Exception as e:
            logger.warning("hotlist_get_all_tracking_failed", error=str(e))
            return []

    async def mark_tracking_update(self, mint: str, *, inactive: bool = False) -> None:
        """Refresh tracking heartbeat and note consecutive inactive cycles."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_mark_tracking_update_not_found", mint=mint)
                return
            if entry.status != HotlistStatus.SIGNAL_TRACKING:
                return

            entry.last_tracking_update = time.time()
            entry.tracking_inactive_cycles = (
                entry.tracking_inactive_cycles + 1 if inactive else 0
            )
            await self._store(entry)
        except Exception as e:
            logger.warning("hotlist_mark_tracking_update_failed", mint=mint, error=str(e))

    async def update_pool_reserve_snapshot(
        self,
        mint: str,
        *,
        pool_base_reserve_raw: int,
        pool_quote_reserve_raw: int,
        exit_liquidity_status: Optional[str],
        exit_liquidity_reason: Optional[str],
    ) -> None:
        """Persist latest reserve snapshot and exit-liquidity classification."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_update_pool_reserve_snapshot_not_found", mint=mint)
                return
            entry.pool_base_reserve_raw = int(pool_base_reserve_raw)
            entry.pool_quote_reserve_raw = int(pool_quote_reserve_raw)
            entry.exit_liquidity_status = exit_liquidity_status
            entry.exit_liquidity_reason = exit_liquidity_reason
            await self._store(entry)
        except Exception as e:
            logger.warning("hotlist_update_pool_reserve_snapshot_failed", mint=mint, error=str(e))

    async def update_tracking_posture(
        self,
        mint: str,
        *,
        market_posture: Optional[str],
        posture_reasons: list[str] | None = None,
    ) -> None:
        """Persist the latest market-posture classification for hysteresis-aware tracking."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_update_tracking_posture_not_found", mint=mint)
                return
            entry.market_posture = market_posture
            entry.posture_reasons = list(posture_reasons or [])
            await self._store(entry)
        except Exception as e:
            logger.warning("hotlist_update_tracking_posture_failed", mint=mint, error=str(e))

    async def update_tracking_market_peaks(
        self,
        mint: str,
        *,
        volume_m5: float,
        m5_buyers: int,
        liq_usd: float,
        price_change_m5: float,
    ) -> None:
        """Persist peak post-signal activity metrics for exit interpretation."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_update_tracking_market_peaks_not_found", mint=mint)
                return
            entry.tracking_peak_volume_m5 = max(float(entry.tracking_peak_volume_m5 or 0.0), float(volume_m5 or 0.0))
            entry.tracking_peak_m5_buyers = max(int(entry.tracking_peak_m5_buyers or 0), int(m5_buyers or 0))
            entry.tracking_peak_liq_usd = max(float(entry.tracking_peak_liq_usd or 0.0), float(liq_usd or 0.0))
            entry.tracking_peak_price_change_m5 = max(
                float(entry.tracking_peak_price_change_m5 or 0.0),
                float(price_change_m5 or 0.0),
            )
            previous_price_change = entry.tracking_prev_price_change_m5
            current_price_change = float(price_change_m5 or 0.0)
            if previous_price_change is not None and current_price_change > 0.0 and current_price_change < previous_price_change:
                entry.tracking_lower_high_streak = int(entry.tracking_lower_high_streak or 0) + 1
            elif current_price_change > 0.0:
                entry.tracking_lower_high_streak = 1
            else:
                entry.tracking_lower_high_streak = 0
            entry.tracking_prev_price_change_m5 = current_price_change
            await self._store(entry)
        except Exception as e:
            logger.warning("hotlist_update_tracking_market_peaks_failed", mint=mint, error=str(e))

    async def update_cached_gecko_snapshot(
        self,
        mint: str,
        snapshot: dict,
        *,
        updated_at: Optional[float] = None,
    ) -> bool:
        """Persist the last known GeckoTerminal snapshot for reuse by tracking."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_update_cached_gecko_snapshot_not_found", mint=mint)
                return False
            if not self._snapshot_has_usable_market_signal(snapshot):
                logger.debug(
                    "hotlist_update_cached_gecko_snapshot_skipped_blank",
                    mint=mint,
                )
                return False

            entry.cached_gecko_snapshot = dict(snapshot)
            entry.cached_gecko_snapshot_updated_at = (
                float(updated_at) if updated_at is not None else time.time()
            )
            await self._store(entry)
            return True
        except Exception as e:
            logger.warning("hotlist_update_cached_gecko_snapshot_failed", mint=mint, error=str(e))
            return False

    @staticmethod
    def _snapshot_has_usable_market_signal(snapshot: Optional[dict]) -> bool:
        if not snapshot:
            return False
        liq_usd = float(snapshot.get("liq_usd", 0.0) or 0.0)
        price_usd = float(snapshot.get("price_usd", 0.0) or 0.0)
        volume_m5 = float(snapshot.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(snapshot.get("volume_m15", 0.0) or 0.0)
        m5_buys = int(snapshot.get("m5_buys", 0) or 0)
        m5_sells = int(snapshot.get("m5_sells", 0) or 0)
        m5_buyers = int(snapshot.get("m5_buyers", 0) or 0)
        m5_sellers = int(snapshot.get("m5_sellers", 0) or 0)
        pairs = snapshot.get("pairs") or []
        return any(
            (
                liq_usd > 0.0,
                price_usd > 0.0,
                volume_m5 > 0.0,
                volume_m15 > 0.0,
                m5_buys > 0,
                m5_sells > 0,
                m5_buyers > 0,
                m5_sellers > 0,
                bool(pairs),
            )
        )

    async def update_pool_accounts(
        self,
        mint: str,
        *,
        lp_mint: Optional[
            str
        ] = None,
        pool_base_token_account: Optional[str] = None,
        pool_quote_token_account: Optional[str] = None,
    ) -> None:
        """Persist corrected pool account metadata."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_update_pool_accounts_not_found", mint=mint)
                return
            if lp_mint:
                entry.lp_mint = lp_mint
            if pool_base_token_account:
                entry.pool_base_token_account = pool_base_token_account
            if pool_quote_token_account:
                entry.pool_quote_token_account = pool_quote_token_account
            await self._store(entry)
        except Exception as e:
            logger.warning("hotlist_update_pool_accounts_failed", mint=mint, error=str(e))

    async def complete_tracking(self, mint: str, reason: str) -> None:
        """Remove entry from tracking while keeping it as historical signaled state."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_complete_tracking_not_found", mint=mint)
                return

            entry.status = HotlistStatus.SIGNALED
            entry.tracking_end_reason = reason
            entry.last_tracking_update = time.time()
            self._transition_lifecycle(
                entry,
                next_state=HotlistLifecycleState.SIGNALED.value,
                reason=f"tracking_complete:{reason}",
            )

            key = self._key(mint)
            data = json.dumps(asdict(entry), default=str)

            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.zrem(VALKEY_TRACKING_INDEX_KEY, mint)

            await pipe.execute()
            logger.debug("hotlist_tracking_completed", mint=mint, reason=reason)
        except Exception as e:
            logger.warning("hotlist_complete_tracking_failed", mint=mint, error=str(e))

    async def mark_expired(self, mint: str) -> None:
        """Set status=EXPIRED, t_expired=now. Remove from index. Never raises."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_mark_expired_not_found", mint=mint)
                return

            entry.status = HotlistStatus.EXPIRED
            entry.t_expired = time.time()
            self._transition_lifecycle(
                entry,
                next_state=HotlistLifecycleState.EXPIRED.value,
                reason="expired",
            )
            await self._write_tombstone(entry, reason="expired")
            await self._store_and_remove_from_index(entry)
            logger.debug("hotlist_marked_expired", mint=mint, t_expired=entry.t_expired)
        except Exception as e:
            logger.warning("hotlist_mark_expired_failed", mint=mint, error=str(e))

    async def mark_dormant(self, mint: str) -> None:
        """Set status=DORMANT and move entry out of active monitoring."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_mark_dormant_not_found", mint=mint)
                return

            entry.status = HotlistStatus.DORMANT
            entry.t_dormant = time.time()
            entry.t_cold = None
            entry.cold_reason = None
            self._sync_runtime_lifecycle(entry, reason="marked_dormant")

            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)
            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.zrem(VALKEY_INDEX_KEY, entry.mint)
            pipe.zrem(VALKEY_TRACKING_INDEX_KEY, entry.mint)
            pipe.zadd(VALKEY_COLD_INDEX_KEY, {entry.mint: entry.t_dormant})
            await pipe.execute()
            logger.debug("hotlist_marked_dormant", mint=mint, t_dormant=entry.t_dormant)
        except Exception as e:
            logger.warning("hotlist_mark_dormant_failed", mint=mint, error=str(e))

    async def mark_cold(self, mint: str, reason: str) -> None:
        """Set status=COLD, move out of active refresh, retain record for later recovery."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_mark_cold_not_found", mint=mint, reason=reason)
                return

            entry.status = HotlistStatus.COLD
            entry.t_cold = time.time()
            entry.cold_reason = reason
            entry.t_dormant = None
            self._transition_lifecycle(
                entry,
                next_state=HotlistLifecycleState.COLD.value,
                reason=f"marked_cold:{reason}",
            )

            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)
            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.zrem(VALKEY_INDEX_KEY, entry.mint)
            pipe.zrem(VALKEY_TRACKING_INDEX_KEY, entry.mint)
            pipe.zadd(VALKEY_COLD_INDEX_KEY, {entry.mint: entry.t_cold})
            await pipe.execute()
            logger.info("hotlist_marked_cold", mint=mint, reason=reason, t_cold=entry.t_cold)
        except Exception as e:
            logger.warning("hotlist_mark_cold_failed", mint=mint, reason=reason, error=str(e))

    async def reactivate(self, mint: str) -> None:
        """Return a dormant entry to active state."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_reactivate_not_found", mint=mint)
                return

            entry.status = HotlistStatus.ACTIVE
            if entry.t_watch_started is None:
                entry.t_watch_started = time.time()
            entry.t_dormant = None
            entry.t_cold = None
            entry.cold_reason = None
            self._sync_runtime_lifecycle(entry, reason="reactivated")

            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)
            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.zadd(VALKEY_INDEX_KEY, {entry.mint: entry.t_added})
            pipe.zrem(VALKEY_COLD_INDEX_KEY, entry.mint)
            await pipe.execute()
            logger.debug("hotlist_reactivated", mint=mint)
        except Exception as e:
            logger.warning("hotlist_reactivate_failed", mint=mint, error=str(e))

    async def mark_discarded(self, mint: str, reason: str) -> None:
        """Set status=DISCARDED, discard_reason. Remove from index. Never raises."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("hotlist_mark_discarded_not_found", mint=mint)
                return

            entry.status = HotlistStatus.DISCARDED
            entry.discard_reason = reason
            self._transition_lifecycle(
                entry,
                next_state=HotlistLifecycleState.DISCARDED.value,
                reason=f"discarded:{reason}",
            )

            await self._write_tombstone(entry, reason=reason)
            await self._store_and_remove_from_index(entry)
            logger.debug("hotlist_marked_discarded", mint=mint, reason=reason)
        except Exception as e:
            logger.warning("hotlist_mark_discarded_failed", mint=mint, error=str(e))

    async def evict_dead_token(
        self,
        mint: str,
        *,
        liquidity_usd: float,
        context: str,
    ) -> None:
        """Hard-remove a dead token from hotlist storage and all live indexes."""
        try:
            entry = await self.get(mint)
            if entry is not None:
                await self._write_tombstone(
                    entry,
                    reason="dead_liquidity",
                    extra={
                        "liquidity_usd": round(float(liquidity_usd), 4),
                        "context": context,
                    },
                )
            key = self._key(mint)
            pipe = self.valkey.client.pipeline()
            pipe.delete(key)
            pipe.zrem(VALKEY_INDEX_KEY, mint)
            pipe.zrem(VALKEY_COLD_INDEX_KEY, mint)
            pipe.zrem(VALKEY_TRACKING_INDEX_KEY, mint)
            await pipe.execute()
            logger.info(
                "hotlist_dead_token_evicted",
                mint=mint,
                liquidity_usd=round(float(liquidity_usd), 4),
                threshold_usd=HOTLIST_DEAD_TOKEN_LIQUIDITY_USD,
                context=context,
            )
        except Exception as e:
            logger.warning(
                "hotlist_evict_dead_token_failed",
                mint=mint,
                liquidity_usd=liquidity_usd,
                context=context,
                error=str(e),
            )

    async def evict_removed_pool(
        self,
        mint: str,
        *,
        pool_address: str | None = None,
        signature: str | None = None,
    ) -> None:
        """Hard-remove a pool after terminal REMOVE while keeping a tombstone."""
        try:
            entry = await self.get(mint)
            if entry is not None:
                await self._write_tombstone(
                    entry,
                    reason="pool_removed",
                    extra={
                        "pool_address": str(pool_address or ""),
                        "signature": str(signature or ""),
                    },
                )
            key = self._key(mint)
            pipe = self.valkey.client.pipeline()
            pipe.delete(key)
            pipe.zrem(VALKEY_INDEX_KEY, mint)
            pipe.zrem(VALKEY_COLD_INDEX_KEY, mint)
            pipe.zrem(VALKEY_TRACKING_INDEX_KEY, mint)
            await pipe.execute()
            logger.info(
                "hotlist_pool_removed_evicted",
                mint=mint,
                pool_address=str(pool_address or ""),
                signature=str(signature or ""),
            )
        except Exception as e:
            logger.warning(
                "hotlist_evict_removed_pool_failed",
                mint=mint,
                pool_address=str(pool_address or ""),
                signature=str(signature or ""),
                error=str(e),
            )

    async def handle_dead_token_liquidity(
        self,
        mint: str,
        *,
        liquidity_usd: float,
        context: str,
        zero_liquidity_checks: int = HOTLIST_DEAD_TOKEN_ZERO_LIQUIDITY_CHECKS,
        zero_liquidity_grace_seconds: float = HOTLIST_DEAD_TOKEN_ZERO_LIQUIDITY_GRACE_SECONDS,
    ) -> bool:
        """Evict post-warmup entries immediately once liquidity falls below the dead-pool threshold."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning(
                    "hotlist_handle_dead_token_liquidity_not_found",
                    mint=mint,
                    liquidity_usd=liquidity_usd,
                    context=context,
                )
                return False

            liquidity_usd = float(liquidity_usd)
            if liquidity_usd >= HOTLIST_DEAD_TOKEN_LIQUIDITY_USD:
                if entry.dead_liquidity_zero_streak > 0 or entry.dead_liquidity_first_zero_at is not None:
                    entry.dead_liquidity_zero_streak = 0
                    entry.dead_liquidity_first_zero_at = None
                    await self._store(entry)
                    logger.info(
                        "hotlist_dead_token_recovered",
                        mint=mint,
                        liquidity_usd=round(liquidity_usd, 4),
                        context=context,
                    )
                return False

            now = time.time()
            entry.dead_liquidity_zero_streak = int(entry.dead_liquidity_zero_streak or 0) + 1
            if entry.dead_liquidity_first_zero_at is None:
                entry.dead_liquidity_first_zero_at = now

            await self.evict_dead_token(
                mint,
                liquidity_usd=liquidity_usd,
                context=context,
            )
            return True
        except Exception as e:
            logger.warning(
                "hotlist_handle_dead_token_liquidity_failed",
                mint=mint,
                liquidity_usd=liquidity_usd,
                context=context,
                error=str(e),
            )
            return False

    async def reset_dead_token_liquidity_tracking(self, mint: str, *, context: str) -> bool:
        """Clear low-liquidity suspicion state when later evidence shows the token is still live."""
        try:
            entry = await self.get(mint)
            if entry is None:
                return False
            if (
                int(entry.dead_liquidity_zero_streak or 0) <= 0
                and entry.dead_liquidity_first_zero_at is None
            ):
                return False
            entry.dead_liquidity_zero_streak = 0
            entry.dead_liquidity_first_zero_at = None
            await self._store(entry)
            logger.info("hotlist_dead_token_tracking_reset", mint=mint, context=context)
            return True
        except Exception as e:
            logger.warning(
                "hotlist_dead_token_tracking_reset_failed",
                mint=mint,
                context=context,
                error=str(e),
            )
            return False

    async def get_all_active(self) -> list[HotlistEntry]:
        """Return only ACTIVE hotlist entries. Never raises."""
        try:
            return await self._get_active_index_entries(context="get_all_active")
        except Exception as e:
            logger.warning("hotlist_get_all_active_failed", error=str(e))
            return []

    async def get_all_monitoring(self) -> list[HotlistEntry]:
        """Return ACTIVE hotlist entries used in live monitoring. Never raises."""
        try:
            return await self._get_active_index_entries(context="get_all_monitoring")
        except Exception as e:
            logger.warning("hotlist_get_all_monitoring_failed", error=str(e))
            return []

    async def is_signaled(self, mint: str) -> bool:
        """Check hotlist:signaled set. Returns False on error."""
        try:
            return await self.valkey.client.sismember(VALKEY_SIGNALED_KEY, mint)
        except Exception as e:
            logger.warning("hotlist_is_signaled_failed", mint=mint, error=str(e))
            return False

    async def size(self) -> int:
        """Count of entries in index. Returns 0 on error."""
        try:
            entries = await self._get_active_index_entries(context="size")
            return len(entries)
        except Exception as e:
            logger.warning("hotlist_size_failed", error=str(e))
            return 0

    async def tracking_size(self) -> int:
        """Count of entries in post-signal tracking index."""
        try:
            return await self.valkey.client.zcard(VALKEY_TRACKING_INDEX_KEY)
        except Exception as e:
            logger.warning("hotlist_tracking_size_failed", error=str(e))
            return 0

    async def _park_oldest_to_cold(self) -> None:
        """Move oldest active entry into cold storage instead of deleting it."""
        try:
            indexed = await self.valkey.client.zrange(VALKEY_INDEX_KEY, 0, -1)
            if not indexed:
                return

            for raw_mint in indexed:
                mint = self._decode_mint(raw_mint)
                entry = await self.get(mint)
                if entry is None or entry.status != HotlistStatus.ACTIVE:
                    await self._prune_active_index_member(
                        mint,
                        context="park_oldest_to_cold",
                        reason="missing_or_inactive_entry",
                    )
                    continue
                await self.mark_cold(mint, reason="capacity_pressure")
                logger.info("hotlist_capacity_parked", mint=mint)
                return
        except Exception as e:
            logger.warning("hotlist_park_oldest_failed", error=str(e))

    @staticmethod
    def _decode_mint(raw_mint) -> str:
        if isinstance(raw_mint, bytes):
            return raw_mint.decode()
        return str(raw_mint)

    async def _get_active_index_entries(self, *, context: str) -> list[HotlistEntry]:
        """Return active entries and repair index members whose JSON expired or moved state."""
        mints = await self.valkey.client.zrange(VALKEY_INDEX_KEY, 0, -1)
        entries: list[HotlistEntry] = []
        stale: list[tuple[str, str]] = []
        for raw_mint in mints:
            mint = self._decode_mint(raw_mint)
            entry = await self.get(mint)
            if entry is None:
                stale.append((mint, "missing_entry"))
                continue
            if entry.status != HotlistStatus.ACTIVE:
                stale.append((mint, f"status_{entry.status.value}"))
                continue
            entries.append(entry)

        for mint, reason in stale:
            await self._prune_active_index_member(mint, context=context, reason=reason)
        return entries

    async def _prune_active_index_member(self, mint: str, *, context: str, reason: str) -> None:
        try:
            await self.valkey.client.zrem(VALKEY_INDEX_KEY, mint)
            logger.info(
                "hotlist_active_index_pruned",
                mint=mint,
                context=context,
                reason=reason,
            )
        except Exception as e:
            logger.warning(
                "hotlist_active_index_prune_failed",
                mint=mint,
                context=context,
                reason=reason,
                error=str(e),
            )

    async def _prune_tracking_index_member(self, mint: str, *, context: str, reason: str) -> None:
        try:
            await self.valkey.client.zrem(VALKEY_TRACKING_INDEX_KEY, mint)
            logger.info(
                "hotlist_tracking_index_pruned",
                mint=mint,
                context=context,
                reason=reason,
            )
        except Exception as e:
            logger.warning(
                "hotlist_tracking_index_prune_failed",
                mint=mint,
                context=context,
                reason=reason,
                error=str(e),
            )

    async def _store(self, entry: HotlistEntry) -> None:
        """Internal: store entry and refresh TTL so watched entries do not vanish silently."""
        try:
            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)
            await self.valkey.client.set(key, data)
            await self.valkey.client.expire(key, self.ttl_seconds)
        except Exception as e:
            logger.warning("hotlist_store_failed", mint=entry.mint, error=str(e))

    async def _store_and_remove_from_index(self, entry: HotlistEntry) -> None:
        """Internal: store entry and remove from active index."""
        try:
            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)

            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.zrem(VALKEY_INDEX_KEY, entry.mint)
            pipe.zrem(VALKEY_COLD_INDEX_KEY, entry.mint)
            pipe.zrem(VALKEY_TRACKING_INDEX_KEY, entry.mint)

            await pipe.execute()
        except Exception as e:
            logger.warning("hotlist_store_and_remove_failed", mint=entry.mint, error=str(e))

    async def _write_tombstone(
        self,
        entry: HotlistEntry,
        *,
        reason: str,
        extra: Optional[dict] = None,
    ) -> None:
        try:
            payload = {
                "mint": entry.mint,
                "reason": reason,
                "timestamp": time.time(),
                "status": entry.status.value if isinstance(entry.status, HotlistStatus) else str(entry.status),
                "lifecycle_state": str(entry.lifecycle_state or ""),
                "lifecycle_reason": entry.lifecycle_reason,
                "source": entry.source,
                "source_detail": entry.source_detail,
                "trade_venue": entry.trade_venue.value if hasattr(entry.trade_venue, "value") else entry.trade_venue,
                "detection_mode": entry.detection_mode.value if hasattr(entry.detection_mode, "value") else entry.detection_mode,
                "cycle_count": entry.cycle_count,
                "latest_conviction": entry.latest_conviction,
                "peak_conviction": entry.peak_conviction,
                "t_added": entry.t_added,
            }
            if extra:
                payload.update(extra)

            key = self._tombstone_key(entry.mint)
            pipe = self.valkey.client.pipeline()
            pipe.set(key, json.dumps(payload, default=str))
            pipe.expire(key, HOTLIST_TOMBSTONE_TTL_SECONDS)
            await pipe.execute()
        except Exception as e:
            logger.warning(
                "hotlist_write_tombstone_failed",
                mint=entry.mint,
                reason=reason,
                error=str(e),
            )
