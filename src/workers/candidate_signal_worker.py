"""Signal-ready stage for the unified candidate pipeline."""

import asyncio
import time

import structlog

from src.domain.events import TradeSignalEvent
from src.domain.models import DetectionMode, SourcePlatform, TradeVenue
from src.services.candidate_store import CandidateRecord, CandidateStore, CandidateStatus
from src.services.hotlist_store import (
    HOTLIST_DEAD_TOKEN_LIQUIDITY_USD,
    HotlistEntry,
    HotlistStore,
    HotlistStatus,
)
from src.services.pumpswap_direct_scalp_policy import (
    PUMPSWAP_DIRECT_SCALP_CONFIRMATION_SECONDS,
    PUMPSWAP_DIRECT_SCALP_POLICY,
    PUMPSWAP_DIRECT_SCALP_SIGNAL_THRESHOLD,
    PUMPSWAP_DIRECT_SCALP_SIGNAL_WINDOW_SECONDS,
    direct_pool_effective_activity,
    passes_direct_pool_market_gate,
    source_detail_allows_direct_pool_scalp,
)
from src.services.pubsub import EventBus
from src.services.recent_price_tape import evaluate_recent_price_pullback
from src.services.token_identity_policy import denylisted_candidate_identity_match

logger = structlog.get_logger(__name__)

PUMPSWAP_GRAD_EARLY_SIGNAL_THRESHOLD = 76.0
PUMPSWAP_GRAD_ARMING_SIGNAL_THRESHOLD = 78.0
PUMPSWAP_GRAD_REHYDRATION_MIN_LIQUIDITY_USD = 20_000.0
PUMPSWAP_GRAD_REHYDRATION_MIN_VOLUME_M5_USD = 15_000.0
PUMPSWAP_GRAD_REHYDRATION_MIN_VOLUME_CONFIRMATION_USD = 45_000.0
PUMPSWAP_GRAD_REHYDRATION_MIN_M5_BUYS = 250
PUMPSWAP_GRAD_REHYDRATION_MIN_BUY_PRESSURE_RATIO = 0.68
PUMPSWAP_GRAD_REHYDRATION_MIN_MOMENTUM_SCORE = 60.0
PUMPSWAP_GRAD_REHYDRATION_MIN_STRUCTURE_SCORE = 50.0
PUMPSWAP_GRAD_REHYDRATION_MIN_PRICE_CHANGE_M5 = 5.0
PUMPSWAP_GRAD_REHYDRATION_MAX_PRICE_CHANGE_M5 = 40.0
PUMPSWAP_GRAD_REHYDRATION_M1_FLAT_TOLERANCE_PCT = -0.25
PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_PRICE_CHANGE_M5 = 3.0
PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_M5_BUYS = 600
PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_BUY_PRESSURE_RATIO = 0.72
PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_VOLUME_LIQUIDITY_RATIO = 0.60
PUMPSWAP_GRAD_REHYDRATION_MIN_BUYER_BREADTH_RATIO = 0.30
PUMPSWAP_GRAD_SECOND_LEG_MIN_LIQUIDITY_USD = 24_000.0
PUMPSWAP_GRAD_SECOND_LEG_MIN_VOLUME_CONFIRMATION_USD = 50_000.0
PUMPSWAP_GRAD_SECOND_LEG_MIN_VOLUME_LIQUIDITY_RATIO = 1.50
PUMPSWAP_GRAD_SECOND_LEG_MIN_M5_BUYS = 450
PUMPSWAP_GRAD_SECOND_LEG_MIN_BUY_PRESSURE_RATIO = 0.58
PUMPSWAP_GRAD_SECOND_LEG_MIN_PRICE_CHANGE_M1 = 8.0
PUMPSWAP_GRAD_SECOND_LEG_MIN_PRICE_CHANGE_M5 = 5.0
PUMPSWAP_GRAD_SECOND_LEG_MAX_PRICE_CHANGE_M5 = 85.0
PUMPSWAP_GRAD_SECOND_LEG_MIN_SCORE = 78.0
PUMPSWAP_GRAD_SECOND_LEG_MIN_MOMENTUM_SCORE = 32.0
PUMPSWAP_GRAD_SECOND_LEG_MIN_STRUCTURE_SCORE = 50.0
PUMPSWAP_GRAD_SECOND_LEG_HIGH_LIQUIDITY_USD = 60_000.0
PUMPSWAP_GRAD_SECOND_LEG_HIGH_LIQUIDITY_MIN_VOLUME_CONFIRMATION_USD = 65_000.0
PUMPSWAP_GRAD_SECOND_LEG_HIGH_LIQUIDITY_MIN_M5_BUYS = 400
PUMPSWAP_GRAD_SECOND_LEG_HIGH_LIQUIDITY_MIN_SCORE = 74.0
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_LIQUIDITY_USD = 18_000.0
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_VOLUME_CONFIRMATION_USD = 20_000.0
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_VOLUME_LIQUIDITY_RATIO = 1.15
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_M5_BUYS = 1_200
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_BUY_PRESSURE_RATIO = 0.75
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_PRICE_CHANGE_M1 = 1.0
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_PRICE_CHANGE_M5 = 5.0
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MAX_PRICE_CHANGE_M5 = 45.0
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_SCORE = 78.0
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_MOMENTUM_SCORE = 55.0
PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_STRUCTURE_SCORE = 55.0


class CandidateSignalWorker:
    """Emit trade signals from momentum-tracking candidates using conservative thresholds."""

    def __init__(
        self,
        candidate_store: CandidateStore,
        event_bus: EventBus,
        hotlist_store: HotlistStore | None = None,
        interval_seconds: float = 20.0,
        signal_threshold_pumpswap: float = 82.0,
        signal_threshold_pumpswap_direct: float = 84.0,
        signal_threshold_raydium: float = 78.0,
        signal_threshold_raydium_direct: float = 82.0,
        signal_threshold_pumpswap_breakout: float = 82.0,
        enable_pumpswap_direct_signal_emission: bool = False,
        enable_raydium_direct_signal_emission: bool = False,
        min_age_seconds_pumpswap_direct: float = PUMPSWAP_DIRECT_SCALP_POLICY["min_age"],
        min_age_seconds_pumpswap_direct_pending: float = 180.0,
        min_age_seconds_raydium_direct: float = 90.0,
    ) -> None:
        self.candidate_store = candidate_store
        self.event_bus = event_bus
        self.hotlist_store = hotlist_store
        self.interval_seconds = interval_seconds
        self.signal_threshold_pumpswap = signal_threshold_pumpswap
        self.signal_threshold_pumpswap_direct = signal_threshold_pumpswap_direct
        self.signal_threshold_raydium = signal_threshold_raydium
        self.signal_threshold_raydium_direct = signal_threshold_raydium_direct
        self.signal_threshold_pumpswap_breakout = signal_threshold_pumpswap_breakout
        self.enable_pumpswap_direct_signal_emission = bool(enable_pumpswap_direct_signal_emission)
        self.enable_raydium_direct_signal_emission = bool(enable_raydium_direct_signal_emission)
        self.min_age_seconds_pumpswap_direct = PUMPSWAP_DIRECT_SCALP_CONFIRMATION_SECONDS
        self.min_age_seconds_pumpswap_direct_pending = max(
            self.min_age_seconds_pumpswap_direct,
            float(min_age_seconds_pumpswap_direct_pending),
        )
        self.min_age_seconds_raydium_direct = max(0.0, float(min_age_seconds_raydium_direct))
        self._running = False

    async def start(self) -> None:
        self._running = True
        logger.info(
            "candidate_signal_worker_started",
            interval_seconds=self.interval_seconds,
            signal_threshold_pumpswap=self.signal_threshold_pumpswap,
            signal_threshold_pumpswap_direct=self.signal_threshold_pumpswap_direct,
            signal_threshold_raydium=self.signal_threshold_raydium,
            signal_threshold_raydium_direct=self.signal_threshold_raydium_direct,
            signal_threshold_pumpswap_breakout=self.signal_threshold_pumpswap_breakout,
            enable_pumpswap_direct_signal_emission=self.enable_pumpswap_direct_signal_emission,
            enable_raydium_direct_signal_emission=self.enable_raydium_direct_signal_emission,
            min_age_seconds_pumpswap_direct=self.min_age_seconds_pumpswap_direct,
            min_age_seconds_pumpswap_direct_pending=self.min_age_seconds_pumpswap_direct_pending,
            min_age_seconds_raydium_direct=self.min_age_seconds_raydium_direct,
        )
        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("candidate_signal_cycle_failed", error=str(e))
            await asyncio.sleep(self.interval_seconds)
        logger.info("candidate_signal_worker_stopped")

    async def stop(self) -> None:
        self._running = False

    async def _run_cycle(self) -> None:
        records = await self.candidate_store.get_by_status(CandidateStatus.MOMENTUM_TRACKING)
        if not records:
            return

        signaled = 0
        retained = 0
        discarded = 0

        for record in records:
            identity_match = self._denylisted_identity_match(record)
            if identity_match is not None:
                await self._discard_candidate(
                    record,
                    discard_reason=identity_match.reason,
                    notes=identity_match.notes,
                )
                discarded += 1
                logger.info(
                    "candidate_signal_discarded_denylisted_identity",
                    mint=record.candidate.mint,
                    trade_venue=record.candidate.trade_venue.value,
                    detection_mode=record.candidate.detection_mode.value,
                    matched_field=identity_match.field,
                    matched_value=identity_match.value,
                )
                continue
            score = float(record.candidate.final_score or 0.0)
            threshold = self._threshold_for_record(record)
            if (
                record.candidate.trade_venue == TradeVenue.PUMPSWAP
                and record.candidate.detection_mode.value == "direct_pool"
            ):
                age_seconds = time.time() - float(record.t_detected or 0.0)
                if not self.enable_pumpswap_direct_signal_emission:
                    retained += 1
                    logger.info(
                        "candidate_signal_skipped_non_tradeable_direct_pool",
                        mint=record.candidate.mint,
                        source_platform=record.candidate.source_platform.value,
                    )
                    continue
                if age_seconds < self.min_age_seconds_pumpswap_direct:
                    retained += 1
                    logger.info(
                        "candidate_signal_deferred_pumpswap_direct_min_age",
                        mint=record.candidate.mint,
                        age_seconds=round(age_seconds, 2),
                        min_age_seconds=self.min_age_seconds_pumpswap_direct,
                    )
                    continue
                if age_seconds > PUMPSWAP_DIRECT_SCALP_SIGNAL_WINDOW_SECONDS:
                    retained += 1
                    logger.info(
                        "candidate_signal_skipped_pumpswap_direct_stale_window",
                        mint=record.candidate.mint,
                        age_seconds=round(age_seconds, 2),
                        max_signal_age_seconds=PUMPSWAP_DIRECT_SCALP_SIGNAL_WINDOW_SECONDS,
                    )
                    continue
                if not self._passes_pumpswap_direct_pool_signal_guard(record):
                    retained += 1
                    continue
            if (
                record.candidate.trade_venue == TradeVenue.RAYDIUM
                and record.candidate.detection_mode == DetectionMode.DIRECT_POOL
            ):
                if self.hotlist_store is not None:
                    live_entry = await self.hotlist_store.get(record.candidate.mint)
                    if live_entry is not None:
                        if getattr(live_entry, "status", None) in {
                            HotlistStatus.COLD,
                            HotlistStatus.EXPIRED,
                            HotlistStatus.DISCARDED,
                        }:
                            await self._discard_candidate(
                                record,
                                discard_reason="hotlist_closed_raydium_direct_pool",
                                notes="raydium_direct_candidate_closed_by_hotlist_owner",
                            )
                        elif (
                            getattr(live_entry, "status", None) == HotlistStatus.DORMANT
                            and self._should_rehydrate_raydium_direct_hotlist(record)
                        ):
                            await self.hotlist_store.add(
                                self._build_raydium_direct_hotlist_entry(record)
                            )
                            logger.info(
                                "candidate_signal_rehydrated_raydium_hotlist_owner",
                                mint=record.candidate.mint,
                                previous_status=str(live_entry.status.value),
                                liquidity_usd=round(
                                    float(
                                        record.candidate.current_liquidity_usd
                                        or record.candidate.initial_liquidity_usd
                                        or 0.0
                                    ),
                                    4,
                                ),
                                price_history_points=len(record.price_usd_history or []),
                            )
                            await self._discard_candidate(
                                record,
                                discard_reason="hotlist_owned_raydium_direct_pool",
                                notes="raydium_direct_handoff_to_hotlist",
                            )
                        else:
                            await self._discard_candidate(
                                record,
                                discard_reason="hotlist_owned_raydium_direct_pool",
                                notes="raydium_direct_handoff_to_hotlist",
                            )
                        discarded += 1
                        continue
                    if self._should_rehydrate_raydium_direct_hotlist(record):
                        await self.hotlist_store.add(
                            self._build_raydium_direct_hotlist_entry(record)
                        )
                        logger.info(
                            "candidate_signal_rehydrated_raydium_hotlist_owner",
                            mint=record.candidate.mint,
                            previous_status=(
                                None
                                if live_entry is None
                                else str(live_entry.status.value)
                            ),
                            liquidity_usd=round(
                                float(
                                    record.candidate.current_liquidity_usd
                                    or record.candidate.initial_liquidity_usd
                                    or 0.0
                                ),
                                4,
                            ),
                            price_history_points=len(record.price_usd_history or []),
                        )
                        await self._discard_candidate(
                            record,
                            discard_reason="hotlist_owned_raydium_direct_pool",
                            notes="raydium_direct_handoff_to_hotlist",
                        )
                        discarded += 1
                        continue
                    await self._discard_candidate(
                        record,
                        discard_reason="raydium_direct_dead_or_untradeable",
                        notes="raydium_direct_candidate_closed_without_handoff",
                    )
                    discarded += 1
                    continue
                retained += 1
                logger.info(
                    "candidate_signal_skipped_hotlist_owned_raydium_direct_pool",
                    mint=record.candidate.mint,
                    source_platform=record.candidate.source_platform.value,
                )
                continue
            if record.candidate.trade_venue == TradeVenue.PUMPSWAP:
                if record.candidate.detection_mode != DetectionMode.DIRECT_POOL:
                    if self.hotlist_store is not None:
                        live_entry = await self.hotlist_store.get(record.candidate.mint)
                        live_status = getattr(live_entry, "status", None)
                        dormant_owner = live_status == HotlistStatus.DORMANT
                        if live_status in {
                            HotlistStatus.COLD,
                            HotlistStatus.EXPIRED,
                            HotlistStatus.DISCARDED,
                        }:
                            await self._discard_candidate(
                                record,
                                discard_reason="hotlist_closed_pumpswap_grad",
                                notes="pumpswap_grad_candidate_closed_by_hotlist_owner",
                            )
                            discarded += 1
                            continue
                        if (
                            (live_entry is None or dormant_owner)
                            and self._should_rehydrate_pumpswap_grad_hotlist(
                                record,
                                dormant_owner=dormant_owner,
                            )
                        ):
                            await self.hotlist_store.add(
                                self._build_pumpswap_grad_hotlist_entry(record)
                            )
                            logger.info(
                                "candidate_signal_rehydrated_pumpswap_hotlist_owner",
                                mint=record.candidate.mint,
                                previous_status=(
                                    None
                                    if live_entry is None
                                    else str(live_entry.status.value)
                                ),
                                liquidity_usd=round(
                                    float(
                                        record.candidate.current_liquidity_usd
                                        or record.candidate.initial_liquidity_usd
                                        or 0.0
                                    ),
                                    4,
                                ),
                                price_history_points=len(record.price_usd_history or []),
                            )
                            await self._discard_candidate(
                                record,
                                discard_reason="hotlist_owned_pumpswap_grad",
                                notes="pumpswap_grad_handoff_to_hotlist",
                            )
                            discarded += 1
                            continue
                        if dormant_owner:
                            _, rehydration_context = (
                                self._pumpswap_grad_dormant_rehydration_context(record)
                            )
                            logger.info(
                                "candidate_signal_discarded_dormant_pumpswap_hotlist_owner",
                                mint=record.candidate.mint,
                                score=round(float(record.candidate.final_score or 0.0), 2),
                                signal_profile=str(record.candidate.signal_profile or ""),
                                **rehydration_context,
                            )
                            await self._discard_candidate(
                                record,
                                discard_reason="dormant_pumpswap_grad_not_rehydrated",
                                notes="pumpswap_grad_dormant_owner_failed_rehydration",
                            )
                            discarded += 1
                            continue
                        if live_entry is not None:
                            await self._discard_candidate(
                                record,
                                discard_reason="hotlist_owned_pumpswap_grad",
                                notes="pumpswap_grad_handoff_to_hotlist",
                            )
                            discarded += 1
                            continue
                    retained += 1
                    continue
                if (time.time() - float(record.t_detected or 0.0)) > 3600.0:
                    retained += 1
                    continue
                allowed_profiles = {
                    "mature_continuation",
                    "early_sniper",
                    "developing_breakout",
                }
                if record.candidate.signal_profile not in allowed_profiles:
                    retained += 1
                    continue
                if (
                    record.candidate.signal_profile == "developing_breakout"
                    and record.candidate.detection_mode == DetectionMode.DIRECT_POOL
                    and not self._passes_pumpswap_direct_pool_signal_guard(record)
                ):
                    retained += 1
                    continue
            if score < threshold:
                retained += 1
                continue

            passes_current_tape_gate, current_tape_context = (
                self._passes_candidate_current_tape_gate(record)
            )
            if not passes_current_tape_gate:
                retained += 1
                logger.info(
                    "candidate_signal_blocked_current_tape_gate",
                    mint=record.candidate.mint,
                    source_platform=record.candidate.source_platform.value,
                    trade_venue=record.candidate.trade_venue.value,
                    detection_mode=record.candidate.detection_mode.value,
                    score=round(score, 2),
                    threshold=threshold,
                    **current_tape_context,
                )
                continue

            effective_activity = self._pumpswap_direct_effective_activity(record)
            signal_m5_buys = record.candidate.m5_buys
            signal_m5_sells = record.candidate.m5_sells
            signal_buy_pressure_ratio = record.candidate.buy_pressure_ratio
            if effective_activity is not None:
                signal_m5_buys = int(effective_activity["buy_count"])
                signal_m5_sells = int(effective_activity["sell_count"])
                signal_buy_pressure_ratio = float(effective_activity["buy_pressure_ratio"])

            now = time.time()
            gate_first_true_at = self._pumpswap_direct_gate_first_true_at(record)
            event = TradeSignalEvent(
                mint=record.candidate.mint,
                conviction=score,
                source="candidate_pipeline",
                source_detail=(
                    record.candidate.source_detail
                    or (
                        f"{record.candidate.source_platform.value}:"
                        f"{record.candidate.trade_venue.value}:"
                        f"{record.candidate.detection_mode.value}"
                    )
                ),
                source_platform=record.candidate.source_platform.value,
                trade_venue=record.candidate.trade_venue.value,
                detection_mode=record.candidate.detection_mode.value,
                pool_address=record.candidate.pool_address or None,
                lp_mint=record.candidate.lp_mint or None,
                base_mint=record.candidate.base_mint or record.candidate.mint,
                quote_mint=record.candidate.quote_mint or None,
                pool_base_token_account=record.candidate.pool_base_token_account or None,
                pool_quote_token_account=record.candidate.pool_quote_token_account or None,
                token_decimals=record.candidate.token_decimals,
                quote_decimals=record.candidate.quote_decimals,
                peak_prescore=0.0,
                pre_boost=0.0,
                liq_usd=float(
                    record.candidate.current_liquidity_usd
                    or record.candidate.initial_liquidity_usd
                    or 0.0
                ),
                price_change_m5=record.candidate.price_change_m5,
                risk_flags=self._candidate_risk_flags(record),
                volume_m5=record.candidate.volume_m5,
                volume_m15=record.candidate.volume_m15,
                volume_acceleration=record.candidate.volume_acceleration,
                m5_buys=signal_m5_buys,
                m5_sells=signal_m5_sells,
                m5_buyers=record.candidate.m5_buyers,
                m5_sellers=record.candidate.m5_sellers,
                buy_pressure_ratio=signal_buy_pressure_ratio,
                buyer_breadth_ratio=record.candidate.buyer_breadth_ratio,
                momentum_score=float(record.candidate.momentum_score or 0.0),
                structure_score=float(record.candidate.structure_score or 0.0),
                maturity_score=float(record.candidate.maturity_score or 0.0),
                maturity_delta=float(record.candidate.maturity_delta or 0.0),
                maturity_phase=record.candidate.maturity_phase,
                signal_profile=record.candidate.signal_profile,
                is_mature=(float(record.candidate.maturity_score or 0.0) >= 60.0),
                new_buyers_ratio=float(record.candidate.new_buyers_ratio or 0.0),
                top_wallet_share_estimate=float(record.candidate.top_wallet_share_estimate or 0.0),
                unique_traders_m5=int(record.candidate.unique_traders_m5 or 0),
                two_sided_signer_ratio=float(record.candidate.two_sided_signer_ratio or 0.0),
                same_signer_flip_ratio=float(record.candidate.same_signer_flip_ratio or 0.0),
                conviction_model="unified_maturity",
                current_tape_gate=current_tape_context.get("current_tape_gate"),
                current_tape_failures=list(
                    current_tape_context.get("current_tape_failures") or []
                ),
                gate_first_true_at=gate_first_true_at,
                gate_to_signal_seconds=(
                    round(now - gate_first_true_at, 3)
                    if gate_first_true_at is not None
                    else None
                ),
                timestamp=now,
            )
            await self.event_bus.publish("trade_signal", event)
            await self.candidate_store.update_status(
                record.candidate.mint,
                CandidateStatus.SIGNALED,
                notes=f"candidate_signal score={score:.2f} threshold={threshold:.2f}",
            )
            signaled += 1
            logger.info(
                "candidate_signal_emitted",
                mint=record.candidate.mint,
                source_platform=record.candidate.source_platform.value,
                trade_venue=record.candidate.trade_venue.value,
                detection_mode=record.candidate.detection_mode.value,
                score=round(score, 2),
                threshold=threshold,
            )

        logger.info(
            "candidate_signal_cycle_complete",
            total=len(records),
            signaled=signaled,
            retained=retained,
            discarded=discarded,
        )

    async def _discard_candidate(
        self,
        record: CandidateRecord,
        *,
        discard_reason: str,
        notes: str,
    ) -> None:
        await self.candidate_store.update_status(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason=discard_reason,
            notes=notes,
        )
        logger.info(
            "candidate_signal_discarded",
            mint=record.candidate.mint,
            trade_venue=record.candidate.trade_venue.value,
            detection_mode=record.candidate.detection_mode.value,
            discard_reason=discard_reason,
            notes=notes,
        )

    def _candidate_price_history(
        self,
        record: CandidateRecord,
        *,
        include_current: bool = True,
    ) -> list[dict]:
        history: list[dict] = []
        for point in list(record.price_usd_history or []):
            if not isinstance(point, dict):
                continue
            ts = float(point.get("ts", 0.0) or 0.0)
            price = float(point.get("price_usd", 0.0) or 0.0)
            if ts <= 0.0 or price <= 0.0:
                continue
            history.append({"ts": ts, "price_usd": price})
        history.sort(key=lambda point: float(point["ts"]))

        current_price = float(record.candidate.current_price_usd or 0.0)
        if include_current and current_price > 0.0:
            current_ts = float(record.t_updated or time.time())
            if history and abs(float(history[-1]["ts"]) - current_ts) < 1e-6:
                history[-1]["price_usd"] = current_price
            elif not history or abs(float(history[-1]["price_usd"]) - current_price) > 1e-12:
                history.append({"ts": current_ts, "price_usd": current_price})
        return history[-36:]

    def _hotlist_price_tracking_kwargs(self, record: CandidateRecord) -> dict:
        history = self._candidate_price_history(record, include_current=True)
        prices = [float(point["price_usd"]) for point in history]
        current_price = float(record.candidate.current_price_usd or 0.0)
        if current_price > 0.0:
            prices.append(current_price)
        return {
            "price_usd_history": history,
            "tracking_prev_price_usd": (
                float(history[-2]["price_usd"]) if len(history) >= 2 else None
            ),
            "tracking_peak_price_usd": max(prices or [0.0]),
        }

    def _passes_candidate_current_tape_gate(
        self,
        record: CandidateRecord,
    ) -> tuple[bool, dict]:
        candidate = record.candidate
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        current_price = float(candidate.current_price_usd or 0.0)
        price_history = self._candidate_price_history(record, include_current=False)
        if (
            current_price > 0.0
            and price_history
            and abs(float(price_history[-1]["price_usd"]) - current_price) <= 1e-12
        ):
            price_history = price_history[:-1]
        recent_price_context = evaluate_recent_price_pullback(
            price_history=price_history,
            current_price_usd=current_price,
            price_change_m1=price_change_m1,
            now=time.time(),
        )
        failures: list[str] = []
        if price_change_m1 is not None and price_change_m1 < 0.0:
            failures.append("price_change_m1")
        if recent_price_context["recent_price_pullback_red_candle"]:
            failures.append("recent_price_red_candle")

        unique_failures: list[str] = []
        for failure in failures:
            if failure not in unique_failures:
                unique_failures.append(failure)

        return len(unique_failures) == 0, {
            "current_tape_gate": "candidate_current_tape",
            "current_tape_failures": unique_failures,
            "gate_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_recent_price_pullback_pct": (
                round(recent_price_context["recent_price_pullback_pct"], 4)
                if recent_price_context["recent_price_pullback_pct"] is not None
                else None
            ),
            "gate_recent_price_last_tick_change_pct": (
                round(recent_price_context["recent_price_last_tick_change_pct"], 4)
                if recent_price_context["recent_price_last_tick_change_pct"] is not None
                else None
            ),
            "gate_recent_price_window_seconds": (
                round(recent_price_context["recent_price_window_seconds"], 4)
                if recent_price_context["recent_price_window_seconds"] is not None
                else None
            ),
            "gate_recent_price_samples": recent_price_context["recent_price_samples"],
        }

    def _should_rehydrate_raydium_direct_hotlist(self, record: CandidateRecord) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.RAYDIUM:
            return False
        if candidate.detection_mode != DetectionMode.DIRECT_POOL:
            return False
        if candidate.source_platform != SourcePlatform.RAYDIUM_DIRECT:
            return False
        liq_usd = float(candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0)
        if liq_usd < HOTLIST_DEAD_TOKEN_LIQUIDITY_USD:
            return False
        if len(record.price_usd_history or []) <= 0:
            return False
        if float(candidate.current_price_usd or 0.0) <= 0.0:
            return False
        return bool(
            float(candidate.volume_m5 or 0.0) > 0.0
            or int(candidate.m5_buys or 0) > 0
            or float(candidate.price_change_m5 or 0.0) > 0.0
        )

    def _denylisted_identity_match(self, record: CandidateRecord):
        candidate = record.candidate
        if not self._is_denylisted_identity_scope(candidate):
            return None
        return denylisted_candidate_identity_match(candidate)

    def _is_denylisted_identity_scope(self, candidate) -> bool:
        if candidate.trade_venue == TradeVenue.RAYDIUM:
            return candidate.detection_mode == DetectionMode.DIRECT_POOL
        return (
            candidate.trade_venue == TradeVenue.PUMPSWAP
            and candidate.detection_mode == DetectionMode.GRADUATION
        )

    def _build_raydium_direct_hotlist_entry(self, record: CandidateRecord) -> HotlistEntry:
        candidate = record.candidate
        source_detail = str(candidate.source_detail or "").strip() or "organic_pool_clmm"
        added_at = float(record.t_detected or time.time())
        return HotlistEntry(
            mint=candidate.mint,
            source="organic_raydium",
            t_added=added_at,
            t_watch_started=added_at,
            pool_address=str(candidate.pool_address or ""),
            creator=str(candidate.creator or ""),
            source_platform=candidate.source_platform,
            trade_venue=candidate.trade_venue,
            detection_mode=candidate.detection_mode,
            source_detail=source_detail,
            **self._hotlist_price_tracking_kwargs(record),
        )

    def _should_rehydrate_pumpswap_grad_hotlist(
        self,
        record: CandidateRecord,
        *,
        dormant_owner: bool = False,
    ) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if candidate.detection_mode == DetectionMode.DIRECT_POOL:
            return False
        liq_usd = float(candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0)
        if liq_usd < HOTLIST_DEAD_TOKEN_LIQUIDITY_USD:
            return False
        if len(record.price_usd_history or []) <= 0:
            return False
        if float(candidate.current_price_usd or 0.0) <= 0.0:
            return False
        has_live_activity = bool(
            float(candidate.volume_m5 or 0.0) > 0.0
            or int(candidate.m5_buys or 0) > 0
            or float(candidate.price_change_m5 or 0.0) > 0.0
        )
        if not has_live_activity:
            return False
        if not dormant_owner:
            return True
        passes, _ = self._pumpswap_grad_dormant_rehydration_context(record)
        return passes

    def _pumpswap_grad_dormant_rehydration_context(
        self,
        record: CandidateRecord,
    ) -> tuple[bool, dict]:
        candidate = record.candidate
        liq_usd = float(candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0)
        volume_m5 = float(candidate.volume_m5 or 0.0)
        volume_m15 = float(candidate.volume_m15 or 0.0)
        volume_confirmation_usd = max(volume_m5, volume_m15)
        m5_buys = int(candidate.m5_buys or 0)
        m5_sells = int(candidate.m5_sells or 0)
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)
        buyer_breadth_ratio = float(candidate.buyer_breadth_ratio or 0.0)
        buyer_identity_available = bool(candidate.buyer_identity_available)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        score = float(candidate.final_score or 0.0)
        momentum_score = float(candidate.momentum_score or 0.0)
        structure_score = float(candidate.structure_score or 0.0)
        volume_liquidity_ratio = volume_m5 / max(liq_usd, 1.0)
        flat_or_positive_m1 = (
            price_change_m1 is None
            or price_change_m1 >= PUMPSWAP_GRAD_REHYDRATION_M1_FLAT_TOLERANCE_PCT
        )
        sustained_live_rebuild = (
            price_change_m5 >= PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_PRICE_CHANGE_M5
            and flat_or_positive_m1
            and m5_buys >= PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_M5_BUYS
            and buy_pressure_ratio >= PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_BUY_PRESSURE_RATIO
            and volume_liquidity_ratio
            >= PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_VOLUME_LIQUIDITY_RATIO
            and score >= PUMPSWAP_GRAD_ARMING_SIGNAL_THRESHOLD
            and momentum_score >= PUMPSWAP_GRAD_REHYDRATION_MIN_MOMENTUM_SCORE
        )
        second_leg_high_liquidity_rebuild = (
            liq_usd >= PUMPSWAP_GRAD_SECOND_LEG_HIGH_LIQUIDITY_USD
            and volume_confirmation_usd
            >= PUMPSWAP_GRAD_SECOND_LEG_HIGH_LIQUIDITY_MIN_VOLUME_CONFIRMATION_USD
            and m5_buys >= PUMPSWAP_GRAD_SECOND_LEG_HIGH_LIQUIDITY_MIN_M5_BUYS
            and buy_pressure_ratio >= PUMPSWAP_GRAD_SECOND_LEG_MIN_BUY_PRESSURE_RATIO
            and price_change_m1 is not None
            and price_change_m1 >= PUMPSWAP_GRAD_SECOND_LEG_MIN_PRICE_CHANGE_M1
            and PUMPSWAP_GRAD_SECOND_LEG_MIN_PRICE_CHANGE_M5
            <= price_change_m5
            <= PUMPSWAP_GRAD_SECOND_LEG_MAX_PRICE_CHANGE_M5
            and score >= PUMPSWAP_GRAD_SECOND_LEG_HIGH_LIQUIDITY_MIN_SCORE
            and momentum_score >= PUMPSWAP_GRAD_SECOND_LEG_MIN_MOMENTUM_SCORE
            and structure_score >= PUMPSWAP_GRAD_SECOND_LEG_MIN_STRUCTURE_SCORE
            and int(record.tracking_liq_fade_streak or 0) <= 0
            and int(getattr(record, "tracking_lower_high_streak", 0) or 0) <= 0
        )
        near_floor_participation_rebuild = (
            liq_usd >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_LIQUIDITY_USD
            and volume_confirmation_usd
            >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_VOLUME_CONFIRMATION_USD
            and volume_liquidity_ratio
            >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_VOLUME_LIQUIDITY_RATIO
            and m5_buys >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_M5_BUYS
            and buy_pressure_ratio
            >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_BUY_PRESSURE_RATIO
            and price_change_m1 is not None
            and price_change_m1
            >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_PRICE_CHANGE_M1
            and PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_PRICE_CHANGE_M5
            <= price_change_m5
            <= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MAX_PRICE_CHANGE_M5
            and score >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_SCORE
            and momentum_score
            >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_MOMENTUM_SCORE
            and structure_score
            >= PUMPSWAP_GRAD_NEAR_FLOOR_PARTICIPATION_MIN_STRUCTURE_SCORE
            and int(record.tracking_liq_fade_streak or 0) <= 0
            and int(getattr(record, "tracking_lower_high_streak", 0) or 0) <= 0
        )
        second_leg_rebuild = second_leg_high_liquidity_rebuild or (
            liq_usd >= PUMPSWAP_GRAD_SECOND_LEG_MIN_LIQUIDITY_USD
            and volume_confirmation_usd
            >= PUMPSWAP_GRAD_SECOND_LEG_MIN_VOLUME_CONFIRMATION_USD
            and volume_liquidity_ratio
            >= PUMPSWAP_GRAD_SECOND_LEG_MIN_VOLUME_LIQUIDITY_RATIO
            and m5_buys >= PUMPSWAP_GRAD_SECOND_LEG_MIN_M5_BUYS
            and buy_pressure_ratio >= PUMPSWAP_GRAD_SECOND_LEG_MIN_BUY_PRESSURE_RATIO
            and price_change_m1 is not None
            and price_change_m1 >= PUMPSWAP_GRAD_SECOND_LEG_MIN_PRICE_CHANGE_M1
            and PUMPSWAP_GRAD_SECOND_LEG_MIN_PRICE_CHANGE_M5
            <= price_change_m5
            <= PUMPSWAP_GRAD_SECOND_LEG_MAX_PRICE_CHANGE_M5
            and score >= PUMPSWAP_GRAD_SECOND_LEG_MIN_SCORE
            and momentum_score >= PUMPSWAP_GRAD_SECOND_LEG_MIN_MOMENTUM_SCORE
            and structure_score >= PUMPSWAP_GRAD_SECOND_LEG_MIN_STRUCTURE_SCORE
            and int(record.tracking_liq_fade_streak or 0) <= 0
            and int(getattr(record, "tracking_lower_high_streak", 0) or 0) <= 0
        ) or near_floor_participation_rebuild
        failures: list[str] = []

        if (
            liq_usd < PUMPSWAP_GRAD_REHYDRATION_MIN_LIQUIDITY_USD
            and not second_leg_rebuild
        ):
            failures.append("liquidity")
        if (
            volume_m5 < PUMPSWAP_GRAD_REHYDRATION_MIN_VOLUME_M5_USD
            and volume_confirmation_usd
            < PUMPSWAP_GRAD_REHYDRATION_MIN_VOLUME_CONFIRMATION_USD
            and not second_leg_rebuild
        ):
            failures.append("volume")
        if (
            m5_buys < PUMPSWAP_GRAD_REHYDRATION_MIN_M5_BUYS
            and not second_leg_rebuild
        ):
            failures.append("m5_buys")
        if m5_sells > 0 and not second_leg_rebuild:
            if m5_buys < int(m5_sells * 1.20):
                failures.append("buy_sell_ratio")
            if (m5_buys - m5_sells) < 50:
                failures.append("buy_sell_edge")
        if (
            buy_pressure_ratio < PUMPSWAP_GRAD_REHYDRATION_MIN_BUY_PRESSURE_RATIO
            and not second_leg_rebuild
        ):
            failures.append("buy_pressure")
        if (
            price_change_m5 < PUMPSWAP_GRAD_REHYDRATION_MIN_PRICE_CHANGE_M5
            and not sustained_live_rebuild
            and not second_leg_rebuild
        ) or (
            price_change_m5 > PUMPSWAP_GRAD_REHYDRATION_MAX_PRICE_CHANGE_M5
            and not second_leg_rebuild
        ):
            failures.append("price_change_m5")
        if (
            price_change_m1 is not None
            and price_change_m1 < PUMPSWAP_GRAD_REHYDRATION_M1_FLAT_TOLERANCE_PCT
        ):
            failures.append("price_change_m1")
        if score < PUMPSWAP_GRAD_ARMING_SIGNAL_THRESHOLD and not second_leg_rebuild:
            failures.append("score")
        if (
            momentum_score < PUMPSWAP_GRAD_REHYDRATION_MIN_MOMENTUM_SCORE
            and not second_leg_rebuild
        ):
            failures.append("momentum")
        if structure_score < PUMPSWAP_GRAD_REHYDRATION_MIN_STRUCTURE_SCORE:
            failures.append("structure")
        if int(record.tracking_liq_fade_streak or 0) > 0:
            failures.append("liquidity_fade")
        if (
            buyer_identity_available
            and buyer_breadth_ratio < PUMPSWAP_GRAD_REHYDRATION_MIN_BUYER_BREADTH_RATIO
        ):
            strong_vendor_participation = (
                m5_buys >= PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_M5_BUYS
                and buy_pressure_ratio
                >= PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_BUY_PRESSURE_RATIO
                and volume_liquidity_ratio
                >= PUMPSWAP_GRAD_REHYDRATION_STRONG_MIN_VOLUME_LIQUIDITY_RATIO
            )
            if not strong_vendor_participation:
                failures.append("buyer_breadth")

        passes_current_tape, current_tape_context = self._passes_candidate_current_tape_gate(record)
        current_tape_failures = list(current_tape_context.get("current_tape_failures", []))
        flat_m1_only_rebuild = (
            sustained_live_rebuild
            and current_tape_failures == ["price_change_m1"]
            and not bool(current_tape_context.get("gate_recent_price_red_candle", False))
        )
        if not passes_current_tape and not flat_m1_only_rebuild:
            failures.extend(str(f) for f in current_tape_context.get("current_tape_failures", []))

        unique_failures: list[str] = []
        for failure in failures:
            if failure not in unique_failures:
                unique_failures.append(failure)

        return len(unique_failures) == 0, {
            "rehydration_failures": unique_failures,
            "rehydration_liq_usd": round(liq_usd, 4),
            "rehydration_volume_m5": round(volume_m5, 4),
            "rehydration_volume_confirmation_usd": round(volume_confirmation_usd, 4),
            "rehydration_m5_buys": m5_buys,
            "rehydration_m5_sells": m5_sells,
            "rehydration_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "rehydration_buyer_breadth_ratio": (
                round(buyer_breadth_ratio, 4) if buyer_identity_available else None
            ),
            "rehydration_price_change_m5": round(price_change_m5, 4),
            "rehydration_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "rehydration_score": round(score, 4),
            "rehydration_momentum_score": round(momentum_score, 4),
            "rehydration_structure_score": round(structure_score, 4),
            "rehydration_volume_liquidity_ratio": round(volume_liquidity_ratio, 4),
            "rehydration_sustained_live_rebuild": sustained_live_rebuild,
            "rehydration_second_leg_rebuild": second_leg_rebuild,
            "rehydration_second_leg_high_liquidity_rebuild": second_leg_high_liquidity_rebuild,
            "rehydration_near_floor_participation_rebuild": near_floor_participation_rebuild,
            "rehydration_flat_m1_only_rebuild": flat_m1_only_rebuild,
            **current_tape_context,
        }

    def _build_pumpswap_grad_hotlist_entry(self, record: CandidateRecord) -> HotlistEntry:
        candidate = record.candidate
        source_detail = str(candidate.source_detail or "").strip() or "default_pumpswap_grad"
        added_at = float(record.t_detected or time.time())
        return HotlistEntry(
            mint=candidate.mint,
            source="pump_grad",
            t_added=added_at,
            t_watch_started=added_at,
            pool_address=str(candidate.pool_address or ""),
            creator=str(candidate.creator or ""),
            source_platform=candidate.source_platform,
            trade_venue=candidate.trade_venue,
            detection_mode=candidate.detection_mode,
            source_detail=source_detail,
            **self._hotlist_price_tracking_kwargs(record),
        )

    def _threshold_for_venue(self, venue: TradeVenue) -> float:
        if venue == TradeVenue.RAYDIUM:
            return self.signal_threshold_raydium
        return self.signal_threshold_pumpswap

    def _threshold_for_record(self, record: CandidateRecord) -> float:
        if (
            record.candidate.trade_venue == TradeVenue.PUMPSWAP
            and record.candidate.detection_mode == DetectionMode.DIRECT_POOL
        ):
            if self._is_pumpswap_direct_scalp_audit_record(record):
                return PUMPSWAP_DIRECT_SCALP_SIGNAL_THRESHOLD
        if (
            record.candidate.trade_venue == TradeVenue.PUMPSWAP
            and record.candidate.detection_mode != DetectionMode.DIRECT_POOL
            and record.candidate.signal_profile == "early_sniper"
        ):
            return PUMPSWAP_GRAD_EARLY_SIGNAL_THRESHOLD
        if (
            record.candidate.trade_venue == TradeVenue.PUMPSWAP
            and record.candidate.detection_mode != DetectionMode.DIRECT_POOL
            and record.candidate.signal_profile == "arming"
        ):
            return PUMPSWAP_GRAD_ARMING_SIGNAL_THRESHOLD
        if (
            record.candidate.trade_venue == TradeVenue.PUMPSWAP
            and record.candidate.detection_mode == DetectionMode.DIRECT_POOL
        ):
            return self.signal_threshold_pumpswap_direct
        if (
            record.candidate.trade_venue == TradeVenue.PUMPSWAP
            and record.candidate.signal_profile == "developing_breakout"
        ):
            return self.signal_threshold_pumpswap_breakout
        if (
            record.candidate.trade_venue == TradeVenue.RAYDIUM
            and record.candidate.detection_mode == DetectionMode.DIRECT_POOL
        ):
            return self.signal_threshold_raydium_direct
        return self._threshold_for_venue(record.candidate.trade_venue)

    def _passes_pumpswap_breakout_signal_guard(self, record: CandidateRecord) -> bool:
        candidate = record.candidate
        classification = str(candidate.migration_observation_classification or "")
        trade_count = int(candidate.migration_observation_trade_count or 0)
        observed_unique_buyers = int(candidate.migration_observed_unique_buyers or 0)
        buyer_identity_available = bool(candidate.buyer_identity_available)
        degraded_observation = (
            classification == "thin_initial_activity"
            and trade_count < 3
            and observed_unique_buyers <= 0
            and not buyer_identity_available
        )
        if trade_count < 3 and not degraded_observation:
            return False
        if classification == "thin_initial_activity" and not degraded_observation:
            return False
        if observed_unique_buyers < 3 and buyer_identity_available and int(candidate.m5_buyers or 0) < 30:
            return False
        if buyer_identity_available and float(candidate.buyer_breadth_ratio or 0.0) < 0.40:
            return False
        if degraded_observation:
            if int(candidate.m5_buys or 0) < 140:
                return False
            if float(candidate.buy_pressure_ratio or 0.0) < 0.68:
                return False
            if float(candidate.volume_acceleration or 0.0) < 0.90:
                return False
        if float(candidate.volume_acceleration or 0.0) < 0.75:
            return False
        if float(candidate.momentum_score or 0.0) < 50.0:
            return False
        if float(candidate.structure_score or 0.0) < 45.0:
            return False
        if float(candidate.maturity_score or 0.0) < 45.0:
            return False
        if float(candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0) < 20_000.0:
            return False
        if float(candidate.price_change_m5 or 0.0) > 30.0:
            return False
        return True

    def _passes_pumpswap_grad_mature_continuation_signal_guard(
        self, record: CandidateRecord
    ) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return True
        if candidate.detection_mode == DetectionMode.DIRECT_POOL:
            return True
        if candidate.signal_profile != "mature_continuation":
            return True

        liquidity_usd = float(
            candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0
        )
        volume_m5 = float(candidate.volume_m5 or 0.0)
        volume_m15 = float(candidate.volume_m15 or 0.0)
        volume_confirmation_usd = max(volume_m5, volume_m15)
        volume_acceleration = float(candidate.volume_acceleration or 0.0)
        m5_buys = int(candidate.m5_buys or 0)
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)
        momentum_score = float(candidate.momentum_score or 0.0)
        structure_score = float(candidate.structure_score or 0.0)
        maturity_score = float(candidate.maturity_score or 0.0)
        maturity_delta = float(candidate.maturity_delta or 0.0)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )

        if int(record.momentum_cycle_count or 0) < 2:
            return False
        if liquidity_usd < 80_000.0:
            return False
        if volume_m5 < 20_000.0:
            return False
        if volume_confirmation_usd < 80_000.0:
            return False
        if m5_buys < 120:
            return False
        if buy_pressure_ratio < 0.78:
            return False
        if momentum_score < 65.0:
            return False
        if structure_score < 65.0:
            return False
        if maturity_score < 75.0:
            return False
        if maturity_delta < 20.0:
            return False
        if price_change_m5 < 15.0 or price_change_m5 > 60.0:
            return False
        if price_change_m1 is None or price_change_m1 <= 0.0:
            return False
        if volume_acceleration < 0.35 and price_change_m1 < 3.0:
            return False
        if int(record.tracking_liq_fade_streak or 0) > 0:
            return False

        if bool(candidate.buyer_identity_available):
            if int(candidate.m5_buyers or 0) < 80:
                return False
            if float(candidate.buyer_breadth_ratio or 0.0) < 0.72:
                return False
        else:
            if m5_buys < 180:
                return False
            if buy_pressure_ratio < 0.80:
                return False

        return self._passes_liquidity_build_gate(record, stretched=(price_change_m5 >= 35.0))

    def _passes_raydium_direct_pool_signal_guard(self, record: CandidateRecord) -> bool:
        candidate = record.candidate
        liquidity_usd = float(
            candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0
        )
        volume_m5 = float(candidate.volume_m5 or 0.0)
        volume_m15 = float(candidate.volume_m15 or 0.0)
        volume_confirmation_usd = max(volume_m5, volume_m15)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )

        if liquidity_usd < 40_000.0:
            return False
        if volume_confirmation_usd < 35_000.0:
            return False
        if int(candidate.m5_buys or 0) < 90:
            return False
        if bool(candidate.buyer_identity_available) and int(candidate.m5_buyers or 0) < 45:
            return False
        if float(candidate.buy_pressure_ratio or 0.0) < 0.62:
            return False
        if bool(candidate.buyer_identity_available) and float(candidate.buyer_breadth_ratio or 0.0) < 0.30:
            return False
        if float(candidate.momentum_score or 0.0) < 55.0:
            return False
        if float(candidate.structure_score or 0.0) < 40.0:
            return False
        if float(candidate.volume_acceleration or 0.0) < 0.45:
            return False
        if price_change_m5 < 3.0 or price_change_m5 > 70.0:
            return False
        if price_change_m5 >= 35.0:
            if price_change_m1 is None or price_change_m1 <= 0.0:
                return False
        if not self._passes_liquidity_build_gate(record, stretched=(price_change_m5 >= 35.0)):
            return False
        return True

    def _passes_pumpswap_grad_early_signal_guard(self, record: CandidateRecord) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return True
        if candidate.detection_mode == DetectionMode.DIRECT_POOL:
            return True
        if candidate.signal_profile not in {"early_sniper", "arming"}:
            return True
        if candidate.signal_profile == "arming":
            return self._passes_pumpswap_grad_tradeable_window_arming_guard(record)
        if self._passes_pumpswap_grad_vendor_flow_breakout_guard(record):
            return True
        if self._passes_pumpswap_grad_strong_vendor_breakout_guard(record):
            return True

        classification = str(candidate.migration_observation_classification or "")
        trade_count = int(candidate.migration_observation_trade_count or 0)
        unique_traders_m5 = int(candidate.unique_traders_m5 or 0)
        liquidity_usd = float(
            candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0
        )
        volume_m5 = float(candidate.volume_m5 or 0.0)
        volume_m15 = float(candidate.volume_m15 or 0.0)
        volume_confirmation_usd = max(volume_m5, volume_m15)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)

        if liquidity_usd < 20_000.0:
            return False
        if volume_confirmation_usd < 25_000.0:
            return False
        if int(candidate.m5_buys or 0) < 80:
            return False
        if buy_pressure_ratio <= 0.70:
            return False
        if float(candidate.momentum_score or 0.0) < 55.0:
            return False
        if float(candidate.structure_score or 0.0) < 45.0:
            return False
        if price_change_m5 < 5.0 or price_change_m5 > 90.0:
            return False
        if not self._has_meaningful_pumpswap_grad_buy_side_edge(candidate):
            return False
        if bool(candidate.buyer_identity_available):
            if int(candidate.m5_buyers or 0) < 18:
                return False
            if float(candidate.buyer_breadth_ratio or 0.0) < 0.18:
                return False
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False
        if price_change_m5 >= 35.0 and price_change_m1 is None:
            return False
        if price_change_m5 > 45.0 and (price_change_m1 is None or price_change_m1 <= 0.0):
            return False
        degraded_observation = (
            classification == "thin_initial_activity"
            and trade_count < 3
            and unique_traders_m5 <= 0
        )
        if degraded_observation:
            if price_change_m5 > 45.0:
                return False
            if volume_confirmation_usd < 30_000.0:
                return False
            if int(candidate.m5_buys or 0) < 120:
                return False
            if buy_pressure_ratio < 0.72:
                return False
        if self._is_excessively_volatile_pumpswap_grad_early_snipe(record):
            return False
        if not self._passes_liquidity_build_gate(record, stretched=(price_change_m5 >= 35.0)):
            return False

        # Delay weaker stretched grad entries so a front-loaded spike is not
        # treated the same as a late breakout that still has positive m1.
        weak_stretched_grad = (
            price_change_m5 >= 35.0
            and (
                liquidity_usd < 25_000.0
                or volume_confirmation_usd < 35_000.0
                or buy_pressure_ratio < 0.74
            )
        )
        if weak_stretched_grad and int(record.momentum_cycle_count or 0) < 3:
            return False
        return True

    def _passes_pumpswap_grad_tradeable_window_arming_guard(
        self, record: CandidateRecord
    ) -> bool:
        candidate = record.candidate
        liquidity_usd = float(candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0)
        volume_m5 = float(candidate.volume_m5 or 0.0)
        m5_buys = int(candidate.m5_buys or 0)
        m5_sells = int(candidate.m5_sells or 0)
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )

        if liquidity_usd < 15_000.0:
            return False
        if volume_m5 < 25_000.0:
            return False
        if m5_buys < 250:
            return False
        if m5_sells > 0:
            if m5_buys < int(m5_sells * 1.20):
                return False
            if (m5_buys - m5_sells) < 50:
                return False
        if buy_pressure_ratio < 0.56:
            return False
        if price_change_m5 < 5.0 or price_change_m5 > 40.0:
            return False
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False
        if int(record.tracking_liq_fade_streak or 0) > 0:
            return False
        return True

    def _passes_pumpswap_grad_vendor_flow_breakout_guard(self, record: CandidateRecord) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if candidate.detection_mode == DetectionMode.DIRECT_POOL:
            return False
        if candidate.signal_profile != "early_sniper":
            return False

        age_seconds = max(0.0, time.time() - float(candidate.migration_timestamp or candidate.detected_at or 0.0))
        if age_seconds > 3600.0:
            return False

        liquidity_usd = float(candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0)
        volume_confirmation_usd = max(float(candidate.volume_m5 or 0.0), float(candidate.volume_m15 or 0.0))
        m5_buys = int(candidate.m5_buys or 0)
        m5_sells = int(candidate.m5_sells or 0)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)
        liq_build_streak = int(record.tracking_liq_build_streak or 0)
        volume_build_streak = int(record.tracking_volume_build_streak or 0)
        buys_build_streak = int(record.tracking_buys_build_streak or 0)

        if liquidity_usd < 17_000.0:
            return False
        if volume_confirmation_usd < 22_000.0:
            return False
        if m5_buys < 300:
            return False
        if m5_sells > 0:
            if m5_buys < int(m5_sells * 1.25):
                return False
            if (m5_buys - m5_sells) < 60:
                return False
        if buy_pressure_ratio < 0.55:
            return False
        if price_change_m5 < 5.0 or price_change_m5 > 40.0:
            return False
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False
        if liq_build_streak < 1:
            return False
        if volume_build_streak < 1 and buys_build_streak < 1:
            return False
        if not self._passes_liquidity_build_gate(record, stretched=False):
            return False
        return True

    def _passes_pumpswap_grad_strong_vendor_breakout_guard(
        self, record: CandidateRecord
    ) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if candidate.detection_mode == DetectionMode.DIRECT_POOL:
            return False
        if candidate.signal_profile != "early_sniper":
            return False

        age_seconds = max(0.0, time.time() - float(candidate.migration_timestamp or candidate.detected_at or 0.0))
        if age_seconds > 3600.0:
            return False

        liquidity_usd = float(candidate.current_liquidity_usd or candidate.initial_liquidity_usd or 0.0)
        volume_confirmation_usd = max(float(candidate.volume_m5 or 0.0), float(candidate.volume_m15 or 0.0))
        m5_buys = int(candidate.m5_buys or 0)
        m5_sells = int(candidate.m5_sells or 0)
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )

        if liquidity_usd < 40_000.0:
            return False
        if volume_confirmation_usd < 100_000.0:
            return False
        if m5_buys < 500:
            return False
        if m5_sells > 0:
            if m5_buys < int(m5_sells * 1.20):
                return False
            if (m5_buys - m5_sells) < 100:
                return False
        if buy_pressure_ratio < 0.58:
            return False
        if price_change_m5 < 20.0 or price_change_m5 > 85.0:
            return False
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False
        if int(record.tracking_liq_fade_streak or 0) > 0:
            return False
        return not self._is_excessively_volatile_pumpswap_grad_early_snipe(record)

    def _is_excessively_volatile_pumpswap_grad_early_snipe(self, record: CandidateRecord) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if candidate.detection_mode == DetectionMode.DIRECT_POOL:
            return False
        if candidate.signal_profile != "early_sniper":
            return False

        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        if price_change_m5 < 45.0:
            return False

        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)
        liq_build_streak = int(record.tracking_liq_build_streak or 0)
        volume_build_streak = int(record.tracking_volume_build_streak or 0)
        buys_build_streak = int(record.tracking_buys_build_streak or 0)
        strong_build = liq_build_streak >= 1 and (volume_build_streak >= 2 or buys_build_streak >= 2)

        if price_change_m5 >= 70.0 and (price_change_m1 is None or abs(price_change_m1) >= 10.0):
            return True
        if (
            price_change_m5 >= 60.0
            and buy_pressure_ratio < 0.74
            and (price_change_m1 is None or price_change_m1 >= 8.0 or price_change_m1 <= 0.0)
        ):
            return True
        if (
            price_change_m5 >= 45.0
            and not strong_build
            and (price_change_m1 is None or price_change_m1 >= 12.0 or price_change_m1 <= 0.0)
        ):
            return True
        return False

    def _has_meaningful_pumpswap_grad_buy_side_edge(self, candidate) -> bool:
        m5_buys = int(candidate.m5_buys or 0)
        m5_sells = int(candidate.m5_sells or 0)
        m5_buyers = int(candidate.m5_buyers or 0)
        m5_sellers = int(candidate.m5_sellers or 0)

        if m5_buys > 0 and m5_sells > 0:
            if m5_buys < int(m5_sells * 1.15):
                return False
            if (m5_buys - m5_sells) < 25:
                return False

        if bool(candidate.buyer_identity_available) and m5_buyers > 0 and m5_sellers > 0:
            if m5_buyers < int(m5_sellers * 1.15):
                return False
            if (m5_buyers - m5_sellers) < 12:
                return False

        return True

    def _liquidity_trend_context(self, record: CandidateRecord) -> dict:
        current_liq = float(
            record.candidate.current_liquidity_usd
            or record.candidate.initial_liquidity_usd
            or 0.0
        )
        history = list(record.liq_usd_history or [])
        if history and len(history) >= 2:
            previous_liq = float(history[-2] or 0.0)
        else:
            previous_liq = None
        peak_liq = max(float(record.tracking_peak_liq_usd or 0.0), current_liq)
        slope = (
            current_liq / max(previous_liq, 1.0)
            if previous_liq and previous_liq > 0.0 and current_liq > 0.0
            else None
        )
        retention = (
            current_liq / max(peak_liq, 1.0)
            if peak_liq > 0.0 and current_liq > 0.0
            else None
        )
        return {
            "current_liq": current_liq,
            "previous_liq": previous_liq,
            "peak_liq": peak_liq,
            "liq_slope": slope,
            "liq_retention": retention,
            "liq_build_streak": int(record.tracking_liq_build_streak or 0),
            "liq_fade_streak": int(record.tracking_liq_fade_streak or 0),
        }

    def _passes_liquidity_build_gate(self, record: CandidateRecord, *, stretched: bool) -> bool:
        trend = self._liquidity_trend_context(record)
        current_liq = float(trend["current_liq"] or 0.0)
        previous_liq = trend["previous_liq"]
        slope = trend["liq_slope"]
        retention = trend["liq_retention"]
        build_streak = int(trend["liq_build_streak"] or 0)
        fade_streak = int(trend["liq_fade_streak"] or 0)
        if current_liq <= 0.0:
            return False
        if fade_streak > 0:
            return False
        if previous_liq is None:
            return True
        if stretched:
            if slope is not None and float(slope) < 1.0:
                return False
            if retention is not None and float(retention) < 0.95:
                return False
            return True
        if build_streak > 0:
            return True
        return slope is not None and float(slope) >= 1.05

    def _passes_pumpswap_direct_pool_signal_guard(self, record: CandidateRecord) -> bool:
        candidate = record.candidate
        if not self._is_pumpswap_direct_scalp_audit_record(record):
            return False
        age_seconds = time.time() - float(record.t_detected or 0.0)
        if age_seconds < self.min_age_seconds_pumpswap_direct:
            return False
        if not passes_direct_pool_market_gate(
            self._pumpswap_direct_policy_input(record, age_seconds),
            PUMPSWAP_DIRECT_SCALP_POLICY,
        ):
            return False
        if float(candidate.same_signer_flip_ratio or 0.0) > 0.18:
            return False
        if float(candidate.two_sided_signer_ratio or 0.0) > 0.35:
            return False
        if float(candidate.top_wallet_share_estimate or 0.0) > 0.30:
            return False
        return True

    def _is_pumpswap_direct_scalp_audit_record(self, record: CandidateRecord) -> bool:
        return (
            record.candidate.trade_venue == TradeVenue.PUMPSWAP
            and record.candidate.detection_mode == DetectionMode.DIRECT_POOL
            and record.candidate.signal_profile == "early_sniper"
            and "classification=direct_pool_scalp_audit" in str(record.notes or "")
            and source_detail_allows_direct_pool_scalp(record.candidate)
        )

    def _pumpswap_direct_policy_input(
        self,
        record: CandidateRecord,
        age_seconds: float | None = None,
    ) -> dict:
        candidate = record.candidate
        activity = direct_pool_effective_activity(candidate)
        return {
            "launch_age_seconds": (
                max(0.0, time.time() - float(record.t_detected or 0.0))
                if age_seconds is None
                else age_seconds
            ),
            "liq_usd": float(
                candidate.current_liquidity_usd
                or candidate.initial_liquidity_usd
                or 0.0
            ),
            "m5_buys": int(candidate.m5_buys or 0),
            "m5_sells": int(candidate.m5_sells or 0),
            "m5_buyers": int(candidate.m5_buyers or 0),
            "m5_sellers": int(candidate.m5_sellers or 0),
            "unique_traders_m5": int(candidate.unique_traders_m5 or 0),
            "buy_pressure_ratio": max(
                float(candidate.buy_pressure_ratio or 0.0),
                float(activity["buy_pressure_ratio"]),
            ),
            "volume_m5": float(candidate.volume_m5 or 0.0),
            "buy_volume_m5_usd": float(candidate.buy_volume_m5_usd or 0.0),
            "sell_volume_m5_usd": float(candidate.sell_volume_m5_usd or 0.0),
            "buy_sell_volume_ratio": float(candidate.buy_sell_volume_ratio or 0.0),
            "price_change_m1": float(candidate.price_change_m1 or 0.0),
            "price_change_m5": float(candidate.price_change_m5 or 0.0),
            "log_event_count_m5": int(candidate.wss_log_events_m5 or 0),
            "log_buy_count_m5": int(candidate.wss_log_buys_m5 or 0),
            "log_sell_count_m5": int(candidate.wss_log_sells_m5 or 0),
            "decoded_trade_count_m5": int(candidate.decoded_trade_count_m5 or 0),
            "tape_decode_coverage_ratio": float(candidate.tape_decode_coverage_ratio or 0.0),
            "tape_coverage_quality": str(candidate.tape_coverage_quality or ""),
            "source_detail": str(candidate.source_detail or ""),
        }

    def _pumpswap_direct_effective_activity(
        self,
        record: CandidateRecord,
    ) -> dict[str, float | int] | None:
        if not self._is_pumpswap_direct_scalp_audit_record(record):
            return None
        return direct_pool_effective_activity(record.candidate)

    def _pumpswap_direct_gate_first_true_at(self, record: CandidateRecord) -> float | None:
        for part in str(record.notes or "").split(";"):
            if not part.startswith("gate_first_true_at="):
                continue
            try:
                return float(part.split("=", 1)[1])
            except ValueError:
                return None
        if self._is_pumpswap_direct_scalp_audit_record(record):
            return float(record.t_updated or 0.0) or None
        return None

    def _candidate_risk_flags(self, record: CandidateRecord) -> list[str]:
        flags = ["candidate_pipeline"]
        source_detail = str(record.candidate.source_detail or "")
        if "creator_controls_lp" in source_detail:
            flags.append("creator_controls_lp")
        if (
            record.candidate.trade_venue == TradeVenue.PUMPSWAP
            and record.candidate.detection_mode == DetectionMode.DIRECT_POOL
            and self._passes_pumpswap_direct_pool_signal_guard(record)
        ):
            flags.append("direct_pool_scalp_audit_entry")
        return flags
