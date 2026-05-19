"""Momentum-tracking stage for the unified candidate pipeline."""

import asyncio
import time
from typing import Protocol

import structlog

from src.domain.candidate_factory import canonical_pool_address
from src.domain.models import DetectionMode, TradeVenue
from src.services.candidate_store import CandidateStore, CandidateStatus
from src.services.market_snapshot_service import MarketSnapshotRequest, MarketSnapshotService
from src.services.market_phase import clamp, compute_market_phase, compute_unified_conviction, norm
from src.services.market_window_inference import infer_sustained_volume_windows
from src.services.pumpswap_grad_signal_model import (
    PumpSwapGradSignalModelInput,
    evaluate_pumpswap_grad_signal_model,
)
from src.services.pumpswap_direct_scalp_policy import (
    PUMPSWAP_DIRECT_SCALP_CONFIRMATION_SECONDS,
    PUMPSWAP_DIRECT_SCALP_POLICY,
    PUMPSWAP_DIRECT_SCALP_SIGNAL_WINDOW_SECONDS,
    direct_pool_effective_activity as shared_direct_pool_effective_activity,
    direct_pool_requires_identity_gate as shared_direct_pool_requires_identity_gate,
    source_detail_allows_direct_pool_scalp,
)
from src.services.tracking_trend_evaluator import (
    evaluate_buys_trend,
    evaluate_ratio_trend,
)
from src.services.pumpswap_tape_store import PumpSwapTapeStore
from src.services.token_identity_policy import (
    denylisted_candidate_identity_match,
    denylisted_market_identity_match,
)

logger = structlog.get_logger(__name__)

PUMPSWAP_DIRECT_RESOLVED_SAFETY_BONUS = 4.0
PUMPSWAP_GRAD_EARLY_SIGNAL_WINDOW_SECONDS = 3600.0
PUMPSWAP_GRAD_MAX_SIGNAL_WINDOW_SECONDS = 3600.0


class MarketSnapshotClient(Protocol):
    async def batch_get_token_data(self, mints: list[str]) -> dict[str, dict]:
        ...


class CandidateMomentumWorker:
    """Compute a lightweight momentum score for quality-checked candidates."""

    def __init__(
        self,
        candidate_store: CandidateStore,
        market_client: MarketSnapshotClient,
        fallback_client: MarketSnapshotClient | None = None,
        market_snapshot_service: MarketSnapshotService | None = None,
        tape_store: PumpSwapTapeStore | None = None,
        tape_snapshot_max_age_seconds: float = 45.0,
        direct_pool_tape_snapshot_max_age_seconds: float = 180.0,
        interval_seconds: float = 20.0,
        threshold_pumpswap: float = 70.0,
        threshold_raydium: float = 65.0,
        min_trades_pumpswap: int = 12,
        min_trades_raydium: int = 10,
        volume_norm_pumpswap: float = 12_000.0,
        volume_norm_raydium: float = 20_000.0,
        liq_norm_pumpswap: float = 20_000.0,
        liq_norm_raydium: float = 35_000.0,
        grace_min_liq_usd_raydium: float = 4_000.0,
        grace_window_seconds_raydium: float = 120.0,
        fresh_migration_window_seconds_pumpswap: float = 120.0,
        breakout_min_score_pumpswap: float = 78.0,
        breakout_min_observation_score_pumpswap: float = 0.50,
        breakout_min_m5_buys_pumpswap: int = 45,
        breakout_min_m5_buyers_pumpswap: int = 30,
        breakout_min_buy_pressure_ratio_pumpswap: float = 0.60,
        breakout_min_buyer_breadth_ratio_pumpswap: float = 0.34,
        breakout_min_volume_acceleration_pumpswap: float = 0.75,
        breakout_max_price_change_m5_pumpswap: float = 30.0,
        direct_pool_max_two_sided_signer_ratio_pumpswap: float = 0.35,
        direct_pool_max_same_signer_flip_ratio_pumpswap: float = 0.18,
        direct_pool_max_top_signer_trade_share_pumpswap: float = 0.30,
        direct_pool_active_tracking_max_age_seconds_pumpswap: float = 90.0,
        direct_pool_scalp_audit_min_age_seconds_pumpswap: float = PUMPSWAP_DIRECT_SCALP_POLICY["min_age"],
        direct_pool_scalp_audit_min_liq_usd_pumpswap: float = PUMPSWAP_DIRECT_SCALP_POLICY["min_liq_usd"],
        direct_pool_scalp_audit_min_total_trades_pumpswap: int = 18,
        direct_pool_scalp_audit_min_m5_buys_pumpswap: int = PUMPSWAP_DIRECT_SCALP_POLICY["min_m5_buys"],
        direct_pool_scalp_audit_min_m5_buyers_pumpswap: int = PUMPSWAP_DIRECT_SCALP_POLICY["min_m5_buyers"],
        direct_pool_scalp_audit_min_unique_traders_pumpswap: int = PUMPSWAP_DIRECT_SCALP_POLICY["min_unique_traders"],
        direct_pool_scalp_audit_min_buy_pressure_ratio_pumpswap: float = 0.80,
        direct_pool_scalp_audit_min_buy_volume_share_pumpswap: float = 0.72,
        direct_pool_scalp_audit_min_buy_sell_volume_ratio_pumpswap: float = 2.0,
        direct_pool_scalp_audit_min_tape_volume_m5_usd_pumpswap: float = 25.0,
        direct_pool_scalp_audit_min_price_change_m1_pumpswap: float = 5.0,
        direct_pool_scalp_audit_min_price_change_m5_pumpswap: float = 0.0,
        blowoff_watch_min_price_change_m5_pumpswap: float = 25.0,
        blowoff_recovery_min_score_pumpswap: float = 76.0,
        blowoff_recovery_min_buy_pressure_ratio_pumpswap: float = 0.62,
        blowoff_recovery_min_buyer_breadth_ratio_pumpswap: float = 0.38,
        blowoff_recovery_min_volume_acceleration_pumpswap: float = 0.75,
        low_cadence_refresh_seconds_pumpswap: float = 180.0,
        low_cadence_min_liq_usd_pumpswap: float = 15_000.0,
        low_cadence_min_initial_pool_sol_reserve_pumpswap: float = 35.0,
        low_cadence_min_score_pumpswap: float = 12.0,
        low_cadence_min_buy_pressure_ratio_pumpswap: float = 0.52,
        low_cadence_min_m5_buys_pumpswap: int = 20,
        low_cadence_min_volume_m5_usd_pumpswap: float = 5_000.0,
        low_cadence_min_price_change_m5_pumpswap: float = -12.0,
        active_tracking_max_age_seconds_pumpswap: float = 3600.0,
        active_tracking_min_score_pumpswap: float = 45.0,
        active_tracking_min_price_change_m5_pumpswap: float = 10.0,
        stale_tracking_max_age_seconds_pumpswap: float = 5400.0,
        stale_tracking_max_score_pumpswap: float = 35.0,
        stale_tracking_max_price_change_m5_pumpswap: float = 8.0,
    ) -> None:
        self.candidate_store = candidate_store
        self.market_client = market_client
        self.fallback_client = fallback_client
        self.market_snapshot_service = market_snapshot_service
        self.tape_store = tape_store
        self.tape_snapshot_max_age_seconds = max(1.0, tape_snapshot_max_age_seconds)
        self.direct_pool_tape_snapshot_max_age_seconds = max(
            self.tape_snapshot_max_age_seconds,
            direct_pool_tape_snapshot_max_age_seconds,
        )
        self.interval_seconds = interval_seconds
        self.threshold_pumpswap = threshold_pumpswap
        self.threshold_raydium = threshold_raydium
        self.min_trades_pumpswap = min_trades_pumpswap
        self.min_trades_raydium = min_trades_raydium
        self.volume_norm_pumpswap = volume_norm_pumpswap
        self.volume_norm_raydium = volume_norm_raydium
        self.liq_norm_pumpswap = liq_norm_pumpswap
        self.liq_norm_raydium = liq_norm_raydium
        self.grace_min_liq_usd_raydium = grace_min_liq_usd_raydium
        self.grace_window_seconds_raydium = max(0.0, grace_window_seconds_raydium)
        self.fresh_migration_window_seconds_pumpswap = max(0.0, fresh_migration_window_seconds_pumpswap)
        self.breakout_min_score_pumpswap = breakout_min_score_pumpswap
        self.breakout_min_observation_score_pumpswap = breakout_min_observation_score_pumpswap
        self.breakout_min_m5_buys_pumpswap = max(1, breakout_min_m5_buys_pumpswap)
        self.breakout_min_m5_buyers_pumpswap = max(1, breakout_min_m5_buyers_pumpswap)
        self.breakout_min_buy_pressure_ratio_pumpswap = breakout_min_buy_pressure_ratio_pumpswap
        self.breakout_min_buyer_breadth_ratio_pumpswap = breakout_min_buyer_breadth_ratio_pumpswap
        self.breakout_min_volume_acceleration_pumpswap = breakout_min_volume_acceleration_pumpswap
        self.breakout_max_price_change_m5_pumpswap = breakout_max_price_change_m5_pumpswap
        self.direct_pool_max_two_sided_signer_ratio_pumpswap = (
            direct_pool_max_two_sided_signer_ratio_pumpswap
        )
        self.direct_pool_max_same_signer_flip_ratio_pumpswap = (
            direct_pool_max_same_signer_flip_ratio_pumpswap
        )
        self.direct_pool_max_top_signer_trade_share_pumpswap = (
            direct_pool_max_top_signer_trade_share_pumpswap
        )
        self.direct_pool_active_tracking_max_age_seconds_pumpswap = max(
            30.0, direct_pool_active_tracking_max_age_seconds_pumpswap
        )
        self.direct_pool_scalp_audit_min_age_seconds_pumpswap = (
            PUMPSWAP_DIRECT_SCALP_CONFIRMATION_SECONDS
        )
        self.direct_pool_scalp_audit_min_liq_usd_pumpswap = max(
            0.0, direct_pool_scalp_audit_min_liq_usd_pumpswap
        )
        self.direct_pool_scalp_audit_min_total_trades_pumpswap = max(
            1, direct_pool_scalp_audit_min_total_trades_pumpswap
        )
        self.direct_pool_scalp_audit_min_m5_buys_pumpswap = max(
            1, direct_pool_scalp_audit_min_m5_buys_pumpswap
        )
        self.direct_pool_scalp_audit_min_m5_buyers_pumpswap = max(
            1, direct_pool_scalp_audit_min_m5_buyers_pumpswap
        )
        self.direct_pool_scalp_audit_min_unique_traders_pumpswap = max(
            1, direct_pool_scalp_audit_min_unique_traders_pumpswap
        )
        self.direct_pool_scalp_audit_min_buy_pressure_ratio_pumpswap = (
            direct_pool_scalp_audit_min_buy_pressure_ratio_pumpswap
        )
        self.direct_pool_scalp_audit_min_buy_volume_share_pumpswap = (
            direct_pool_scalp_audit_min_buy_volume_share_pumpswap
        )
        self.direct_pool_scalp_audit_min_buy_sell_volume_ratio_pumpswap = (
            direct_pool_scalp_audit_min_buy_sell_volume_ratio_pumpswap
        )
        self.direct_pool_scalp_audit_min_tape_volume_m5_usd_pumpswap = max(
            0.0, direct_pool_scalp_audit_min_tape_volume_m5_usd_pumpswap
        )
        self.direct_pool_scalp_audit_min_price_change_m1_pumpswap = (
            direct_pool_scalp_audit_min_price_change_m1_pumpswap
        )
        self.direct_pool_scalp_audit_min_price_change_m5_pumpswap = (
            direct_pool_scalp_audit_min_price_change_m5_pumpswap
        )
        self.blowoff_watch_min_price_change_m5_pumpswap = blowoff_watch_min_price_change_m5_pumpswap
        self.blowoff_recovery_min_score_pumpswap = blowoff_recovery_min_score_pumpswap
        self.blowoff_recovery_min_buy_pressure_ratio_pumpswap = (
            blowoff_recovery_min_buy_pressure_ratio_pumpswap
        )
        self.blowoff_recovery_min_buyer_breadth_ratio_pumpswap = (
            blowoff_recovery_min_buyer_breadth_ratio_pumpswap
        )
        self.blowoff_recovery_min_volume_acceleration_pumpswap = (
            blowoff_recovery_min_volume_acceleration_pumpswap
        )
        self.low_cadence_refresh_seconds_pumpswap = max(30.0, low_cadence_refresh_seconds_pumpswap)
        self.low_cadence_min_liq_usd_pumpswap = low_cadence_min_liq_usd_pumpswap
        self.low_cadence_min_initial_pool_sol_reserve_pumpswap = (
            low_cadence_min_initial_pool_sol_reserve_pumpswap
        )
        self.low_cadence_min_score_pumpswap = low_cadence_min_score_pumpswap
        self.low_cadence_min_buy_pressure_ratio_pumpswap = (
            low_cadence_min_buy_pressure_ratio_pumpswap
        )
        self.low_cadence_min_m5_buys_pumpswap = max(1, low_cadence_min_m5_buys_pumpswap)
        self.low_cadence_min_volume_m5_usd_pumpswap = low_cadence_min_volume_m5_usd_pumpswap
        self.low_cadence_min_price_change_m5_pumpswap = (
            low_cadence_min_price_change_m5_pumpswap
        )
        self.active_tracking_max_age_seconds_pumpswap = max(
            30.0, active_tracking_max_age_seconds_pumpswap
        )
        self.active_tracking_min_score_pumpswap = active_tracking_min_score_pumpswap
        self.active_tracking_min_price_change_m5_pumpswap = (
            active_tracking_min_price_change_m5_pumpswap
        )
        self.stale_tracking_max_age_seconds_pumpswap = max(
            60.0, stale_tracking_max_age_seconds_pumpswap
        )
        self.stale_tracking_max_score_pumpswap = stale_tracking_max_score_pumpswap
        self.stale_tracking_max_price_change_m5_pumpswap = (
            stale_tracking_max_price_change_m5_pumpswap
        )
        self._running = False

    async def start(self) -> None:
        self._running = True
        logger.info(
            "candidate_momentum_worker_started",
            interval_seconds=self.interval_seconds,
            threshold_pumpswap=self.threshold_pumpswap,
            threshold_raydium=self.threshold_raydium,
            grace_min_liq_usd_raydium=self.grace_min_liq_usd_raydium,
            grace_window_seconds_raydium=self.grace_window_seconds_raydium,
            fresh_migration_window_seconds_pumpswap=self.fresh_migration_window_seconds_pumpswap,
            breakout_min_score_pumpswap=self.breakout_min_score_pumpswap,
        )
        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("candidate_momentum_cycle_failed", error=str(e))
            await asyncio.sleep(self.interval_seconds)
        logger.info("candidate_momentum_worker_stopped")

    async def stop(self) -> None:
        self._running = False

    async def _run_cycle(self) -> None:
        records = await self._records_to_score()
        if not records:
            return

        market_data = await self._fetch_market_data(records)
        advanced = 0
        discarded = 0
        expired = 0
        retained = 0

        for record in records:
            snapshot = market_data.get(record.candidate.mint, {})
            identity_match = self._denylisted_identity_match(record, snapshot)
            if identity_match is not None:
                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason=identity_match.reason,
                    notes=identity_match.notes,
                )
                discarded += 1
                logger.info(
                    "candidate_momentum_discarded_denylisted_identity",
                    mint=record.candidate.mint,
                    trade_venue=record.candidate.trade_venue.value,
                    detection_mode=record.candidate.detection_mode.value,
                    matched_field=identity_match.field,
                    matched_value=identity_match.value,
                    market_data_source=snapshot.get("_market_data_source"),
                )
                continue
            unavailable_fields = set(snapshot.get("_market_unavailable_fields", []) or [])
            resolved_pool_address = self._resolve_pool_address(snapshot)
            if not record.candidate.pool_address and resolved_pool_address:
                record.candidate.pool_address = resolved_pool_address
            current_liquidity_usd = (
                float(snapshot.get("liq_usd", 0.0) or 0.0)
                if "liq_usd" not in unavailable_fields
                else float(record.candidate.current_liquidity_usd or 0.0)
            )
            current_price_usd = float(snapshot.get("price_usd", 0.0) or 0.0)
            volume_m15 = (
                float(snapshot.get("volume_m15", 0.0) or 0.0)
                if "volume_m15" not in unavailable_fields
                else float(record.candidate.volume_m15 or 0.0)
            )
            volume_m30 = (
                float(snapshot.get("volume_m30", 0.0) or 0.0)
                if "volume_m30" not in unavailable_fields
                else 0.0
            )
            buyer_identity_available = (
                "m5_buyers" not in unavailable_fields
                and "m5_sellers" not in unavailable_fields
                and snapshot.get("m5_buyers") is not None
                and snapshot.get("m5_sellers") is not None
            )
            if buyer_identity_available:
                has_activity_without_identity = (
                    int(snapshot.get("m5_buyers", 0) or 0) == 0
                    and int(snapshot.get("m5_sellers", 0) or 0) == 0
                    and (
                        int(snapshot.get("m5_buys", 0) or 0) > 0
                        or int(snapshot.get("m5_sells", 0) or 0) > 0
                        or int(snapshot.get("log_event_count_m5", 0) or 0) > 0
                        or float(snapshot.get("volume_m5", 0.0) or 0.0) > 0.0
                    )
                )
                if has_activity_without_identity and self._is_pumpswap_direct_pool_candidate(record.candidate):
                    buyer_identity_available = False
            if buyer_identity_available:
                m5_buyers = int(snapshot.get("m5_buyers", 0) or 0)
                m5_sellers = int(snapshot.get("m5_sellers", 0) or 0)
            elif bool(record.candidate.buyer_identity_available):
                m5_buyers = (
                    int(record.candidate.m5_buyers or 0)
                    if record.candidate.m5_buyers is not None
                    else None
                )
                m5_sellers = (
                    int(record.candidate.m5_sellers or 0)
                    if record.candidate.m5_sellers is not None
                    else None
                )
            else:
                m5_buyers = None
                m5_sellers = None
            record.candidate.initial_liquidity_usd = max(
                record.candidate.initial_liquidity_usd,
                current_liquidity_usd,
            )
            record.candidate.current_liquidity_usd = current_liquidity_usd
            if "liq_usd" not in unavailable_fields:
                record.candidate.liq_known = bool(snapshot.get("liq_known", False))
            if current_price_usd > 0.0:
                record.candidate.current_price_usd = current_price_usd
            raw_price_change_m1 = (
                snapshot.get("price_change_m1")
                if "price_change_m1" in snapshot and "price_change_m1" not in unavailable_fields
                else None
            )
            if raw_price_change_m1 is not None:
                record.candidate.price_change_m1 = float(raw_price_change_m1 or 0.0)
            else:
                record.candidate.price_change_m1 = None
            if "price_change_m5" not in unavailable_fields:
                record.candidate.price_change_m5 = float(snapshot.get("price_change_m5", 0.0) or 0.0)
            if "volume_m5" not in unavailable_fields:
                record.candidate.volume_m5 = float(snapshot.get("volume_m5", 0.0) or 0.0)
            if "volume_m1" not in unavailable_fields:
                record.candidate.volume_m1 = float(snapshot.get("volume_m1", 0.0) or 0.0)
            record.candidate.buy_volume_m5_usd = float(
                snapshot.get("buy_volume_m5_usd", record.candidate.buy_volume_m5_usd) or 0.0
            )
            record.candidate.sell_volume_m5_usd = float(
                snapshot.get("sell_volume_m5_usd", record.candidate.sell_volume_m5_usd) or 0.0
            )
            record.candidate.buy_sell_volume_ratio = float(
                snapshot.get("buy_sell_volume_ratio", record.candidate.buy_sell_volume_ratio) or 0.0
            )
            record.candidate.volume_m15 = volume_m15
            if "m5_buys" not in unavailable_fields:
                record.candidate.m5_buys = int(snapshot.get("m5_buys", 0) or 0)
            if "m5_sells" not in unavailable_fields:
                record.candidate.m5_sells = int(snapshot.get("m5_sells", 0) or 0)
            record.candidate.m5_buyers = m5_buyers
            record.candidate.m5_sellers = m5_sellers
            if buyer_identity_available:
                record.candidate.buyer_identity_available = True
            elif not bool(record.candidate.buyer_identity_available):
                record.candidate.buyer_identity_available = False
            total_trades = record.candidate.m5_buys + record.candidate.m5_sells
            total_participants = int(m5_buyers or 0) + int(m5_sellers or 0)
            computed_buy_pressure_ratio = (
                record.candidate.m5_buys / total_trades if total_trades > 0 else 0.0
            )
            computed_buyer_breadth_ratio = (
                (float(m5_buyers) / total_participants)
                if buyer_identity_available and total_participants > 0 and m5_buyers is not None
                else (
                    record.candidate.buyer_breadth_ratio
                    if bool(record.candidate.buyer_identity_available)
                    else None
                )
            )
            snapshot_buy_pressure_ratio = (
                float(snapshot.get("buy_pressure_ratio", 0.0) or 0.0)
                if "buy_pressure_ratio" not in unavailable_fields
                else 0.0
            )
            snapshot_buyer_breadth_ratio = (
                float(snapshot.get("buyer_breadth_ratio", 0.0) or 0.0)
                if "buyer_breadth_ratio" not in unavailable_fields and snapshot.get("buyer_breadth_ratio") is not None
                else None
            )
            snapshot_unique_traders_m5 = int(snapshot.get("unique_traders_m5", 0) or 0)
            snapshot_two_sided_signer_ratio = float(
                snapshot.get("two_sided_signer_ratio", 0.0) or 0.0
            )
            snapshot_same_signer_flip_ratio = float(
                snapshot.get("same_signer_flip_ratio", 0.0) or 0.0
            )
            snapshot_top_signer_trade_share = float(
                snapshot.get("top_signer_trade_share", 0.0) or 0.0
            )
            record.candidate.wss_log_events_m5 = int(
                snapshot.get("log_event_count_m5", record.candidate.wss_log_events_m5) or 0
            )
            record.candidate.wss_log_buys_m5 = int(
                snapshot.get("log_buy_count_m5", record.candidate.wss_log_buys_m5) or 0
            )
            record.candidate.wss_log_sells_m5 = int(
                snapshot.get("log_sell_count_m5", record.candidate.wss_log_sells_m5) or 0
            )
            record.candidate.decoded_trade_count_m5 = int(
                snapshot.get("decoded_trade_count_m5", record.candidate.decoded_trade_count_m5) or 0
            )
            record.candidate.tape_decode_coverage_ratio = float(
                snapshot.get(
                    "tape_decode_coverage_ratio",
                    record.candidate.tape_decode_coverage_ratio,
                )
                or 0.0
            )
            record.candidate.tape_coverage_quality = str(
                snapshot.get(
                    "tape_coverage_quality",
                    record.candidate.tape_coverage_quality,
                )
                or ""
            )
            inferred_windows = infer_sustained_volume_windows(
                trade_venue=record.candidate.trade_venue,
                detection_mode=record.candidate.detection_mode,
                volume_m5=float(record.candidate.volume_m5 or 0.0),
                volume_m15=volume_m15,
                volume_m30=volume_m30,
                liq_hold_streak=int(record.tracking_liq_hold_streak or 0),
                volume_hold_streak=int(record.tracking_volume_hold_streak or 0),
                buys_hold_streak=int(record.tracking_buys_hold_streak or 0),
                liq_fade_streak=int(record.tracking_liq_fade_streak or 0),
                lower_high_streak=int(getattr(record, "tracking_lower_high_streak", 0) or 0),
            )
            volume_m15 = inferred_windows.volume_m15
            volume_m30 = inferred_windows.volume_m30
            record.candidate.volume_m15 = volume_m15
            record.candidate.buy_pressure_ratio = (
                snapshot_buy_pressure_ratio if snapshot_buy_pressure_ratio > 0.0 else computed_buy_pressure_ratio
            )
            record.candidate.buyer_breadth_ratio = (
                snapshot_buyer_breadth_ratio
                if snapshot_buyer_breadth_ratio is not None
                else computed_buyer_breadth_ratio
            )
            record.candidate.unique_traders_m5 = snapshot_unique_traders_m5
            record.candidate.two_sided_signer_ratio = snapshot_two_sided_signer_ratio
            record.candidate.same_signer_flip_ratio = snapshot_same_signer_flip_ratio
            volume_baseline = 0.0
            if volume_m15 > 0:
                volume_baseline = volume_m15 / 3.0
            elif volume_m30 > 0:
                volume_baseline = volume_m30 / 6.0
            record.candidate.volume_acceleration = (
                max(record.candidate.volume_m5 / max(volume_baseline, 1.0), 0.0)
                if volume_baseline > 0
                else 0.0
            )
            previous_maturity = float(record.candidate.maturity_score or 0.0)
            liq_usd_for_phase = (
                current_liquidity_usd
                if current_liquidity_usd > 0.0
                else self._candidate_liquidity_usd(record.candidate)
            )
            phase = compute_market_phase(
                trade_venue=record.candidate.trade_venue,
                liq_usd=liq_usd_for_phase,
                volume_m5=record.candidate.volume_m5,
                volume_m15=volume_m15,
                volume_m30=volume_m30,
                m5_buys=record.candidate.m5_buys,
                m5_sells=record.candidate.m5_sells,
                m5_buyers=int(record.candidate.m5_buyers or 0),
                buy_pressure_ratio=record.candidate.buy_pressure_ratio,
                buyer_breadth_ratio=float(record.candidate.buyer_breadth_ratio or 0.0),
                buyer_identity_available=record.candidate.buyer_identity_available,
                volume_acceleration=record.candidate.volume_acceleration,
                price_change_m5=record.candidate.price_change_m5,
                age_seconds=self._migration_age_seconds(record.candidate),
                maturity_delta=0.0,
            )
            record.candidate.momentum_score = phase.momentum_score
            record.candidate.structure_score = phase.structure_score
            record.candidate.maturity_score = phase.maturity_score
            record.candidate.maturity_delta = round(phase.maturity_score - previous_maturity, 4)
            record.candidate.maturity_phase = phase.maturity_phase
            record.candidate.signal_profile = phase.signal_profile
            record.candidate.new_buyers_ratio = phase.new_buyers_ratio
            record.candidate.top_wallet_share_estimate = (
                snapshot_top_signer_trade_share
                if snapshot_top_signer_trade_share > 0.0
                else phase.top_wallet_share_estimate
            )
            unified = compute_unified_conviction(
                phase=phase,
                buyer_breadth_ratio=float(record.candidate.buyer_breadth_ratio or 0.0),
                buyer_identity_available=bool(record.candidate.buyer_identity_available),
                maturity_delta=record.candidate.maturity_delta,
            )
            score = unified.conviction
            signal_profile = phase.signal_profile
            maturity_phase = phase.maturity_phase

            if self._is_pumpswap_migration_candidate(record.candidate):
                lane = self._evaluate_pumpswap_migration_lane(record, phase, unified)
                score = lane["score"]
                signal_profile = lane["signal_profile"]
                maturity_phase = lane["maturity_phase"]
                record.notes = lane["notes"]
            elif self._is_pumpswap_direct_pool_candidate(record.candidate):
                lane = self._evaluate_pumpswap_direct_pool_lane(record.candidate, phase, unified)
                score = lane["score"]
                signal_profile = lane["signal_profile"]
                maturity_phase = lane["maturity_phase"]
                record.notes = lane["notes"]

            record.candidate.signal_profile = signal_profile
            record.candidate.maturity_phase = maturity_phase
            record.candidate.final_score = score
            if inferred_windows.inferred:
                record.notes = (
                    (record.notes + ";") if record.notes else ""
                ) + f"market_window_inference={inferred_windows.reason}"
            self._update_liquidity_tracking(record)
            self._update_price_tracking(record)
            self._update_flow_tracking(record)
            record.momentum_cycle_count = int(record.momentum_cycle_count or 0) + 1
            await self.candidate_store.update(record)

            if self._should_discard_dead_pumpswap_migration(record):
                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason="dead_liquidity_inactive_market",
                )
                logger.info(
                    "candidate_dead_market_discarded",
                    mint=record.candidate.mint,
                    liquidity_usd=round(self._candidate_liquidity_usd(record.candidate), 4),
                    volume_m5=round(float(record.candidate.volume_m5 or 0.0), 4),
                    volume_m15=round(float(record.candidate.volume_m15 or 0.0), 4),
                    m5_buys=int(record.candidate.m5_buys or 0),
                    m5_buyers=int(record.candidate.m5_buyers or 0),
                    price_change_m5=round(float(record.candidate.price_change_m5 or 0.0), 4),
                )
                discarded += 1
                continue

            threshold = self._threshold_for_venue(record.candidate.trade_venue)
            if record.candidate.final_score < threshold:
                if self._is_raydium_direct_market_warmup_candidate(record):
                    await self.candidate_store.update_status(
                        record.candidate.mint,
                        CandidateStatus.HARD_FILTER_GRACE,
                        notes=self._raydium_direct_warmup_note(record),
                    )
                    advanced += 1
                    continue
                if self._should_keep_active_tracking(record):
                    if record.status in {
                        CandidateStatus.QUALITY_CHECKED,
                        CandidateStatus.HARD_FILTER_GRACE,
                        CandidateStatus.WATCH_LOW_CADENCE,
                    }:
                        await self.candidate_store.update_status(
                            record.candidate.mint,
                            CandidateStatus.MOMENTUM_TRACKING,
                            notes=self._tracking_note(record, threshold),
                        )
                        advanced += 1
                    else:
                        retained += 1
                    continue
                if self._should_watch_low_cadence(record):
                    await self.candidate_store.update_status(
                        record.candidate.mint,
                        CandidateStatus.WATCH_LOW_CADENCE,
                        notes=self._low_cadence_note(record),
                    )
                    advanced += 1
                    continue
                if self._should_expire_stale_pumpswap_migration(record):
                    await self.candidate_store.update_status(
                        record.candidate.mint,
                        CandidateStatus.EXPIRED,
                        notes=self._stale_tracking_note(record),
                    )
                    expired += 1
                    continue
                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason="momentum_below_threshold",
                )
                discarded += 1
                continue

            if record.status in {
                CandidateStatus.QUALITY_CHECKED,
                CandidateStatus.HARD_FILTER_GRACE,
                CandidateStatus.WATCH_LOW_CADENCE,
            }:
                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.MOMENTUM_TRACKING,
                    notes=self._tracking_note(record, threshold),
                )
                advanced += 1
            else:
                retained += 1

        logger.info(
            "candidate_momentum_cycle_complete",
            total=len(records),
            advanced=advanced,
            discarded=discarded,
            expired=expired,
            retained=retained,
        )

    async def _records_to_score(self) -> list:
        quality_checked = await self.candidate_store.get_by_status(CandidateStatus.QUALITY_CHECKED)
        momentum_tracking = await self.candidate_store.get_by_status(CandidateStatus.MOMENTUM_TRACKING)
        watch_low_cadence = await self.candidate_store.get_by_status(CandidateStatus.WATCH_LOW_CADENCE)
        hard_filter_grace = await self.candidate_store.get_by_status(CandidateStatus.HARD_FILTER_GRACE)
        by_mint = {record.candidate.mint: record for record in quality_checked}
        for record in momentum_tracking:
            by_mint.setdefault(record.candidate.mint, record)
        for record in watch_low_cadence:
            if self._should_refresh_low_cadence(record):
                by_mint.setdefault(record.candidate.mint, record)
        for record in hard_filter_grace:
            if self._is_raydium_growth_grace_candidate(record):
                by_mint.setdefault(record.candidate.mint, record)
        return list(by_mint.values())

    def _market_snapshot_tier_for_record(self, record) -> str:
        candidate = record.candidate
        if record.status == CandidateStatus.WATCH_LOW_CADENCE:
            return "low"
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return "medium"
        if self._is_pumpswap_direct_pool_candidate(candidate):
            return "medium"
        if (candidate.signal_profile or "monitor") != "monitor":
            return "medium"
        if float(candidate.final_score or 0.0) >= max(
            self.threshold_pumpswap - 8.0,
            self.active_tracking_min_score_pumpswap,
        ):
            return "medium"
        if self._has_live_pumpswap_grad_flow(candidate, strong=False):
            return "medium"
        if record.momentum_cycle_count <= 1:
            return "medium"
        return "low"

    def _cached_market_snapshot_for_record(self, record) -> dict | None:
        age_seconds = max(0.0, time.time() - float(record.t_updated or 0.0))
        max_age_seconds = max(15.0, float(self.interval_seconds) * 2.5)
        if age_seconds > max_age_seconds:
            return None

        candidate = record.candidate
        snapshot: dict = {
            "_market_data_source": "candidate_cache",
            "liq_usd": float(candidate.current_liquidity_usd or 0.0),
            "liq_known": bool(candidate.liq_known),
            "price_usd": float(candidate.current_price_usd or 0.0),
            "price_change_m5": float(candidate.price_change_m5 or 0.0),
            "volume_m1": float(candidate.volume_m1 or 0.0),
            "volume_m5": float(candidate.volume_m5 or 0.0),
            "volume_m15": float(candidate.volume_m15 or 0.0),
            "buy_volume_m5_usd": float(candidate.buy_volume_m5_usd or 0.0),
            "sell_volume_m5_usd": float(candidate.sell_volume_m5_usd or 0.0),
            "buy_sell_volume_ratio": float(candidate.buy_sell_volume_ratio or 0.0),
            "m5_buys": int(candidate.m5_buys or 0),
            "m5_sells": int(candidate.m5_sells or 0),
            "buy_pressure_ratio": float(candidate.buy_pressure_ratio or 0.0),
            "unique_traders_m5": int(candidate.unique_traders_m5 or 0),
            "two_sided_signer_ratio": float(candidate.two_sided_signer_ratio or 0.0),
            "same_signer_flip_ratio": float(candidate.same_signer_flip_ratio or 0.0),
            "log_event_count_m5": int(getattr(candidate, "wss_log_events_m5", 0) or 0),
            "log_buy_count_m5": int(getattr(candidate, "wss_log_buys_m5", 0) or 0),
            "log_sell_count_m5": int(getattr(candidate, "wss_log_sells_m5", 0) or 0),
            "decoded_trade_count_m5": int(getattr(candidate, "decoded_trade_count_m5", 0) or 0),
            "tape_decode_coverage_ratio": float(
                getattr(candidate, "tape_decode_coverage_ratio", 0.0) or 0.0
            ),
            "tape_coverage_quality": str(
                getattr(candidate, "tape_coverage_quality", "") or ""
            ),
        }
        if candidate.price_change_m1 is not None:
            snapshot["price_change_m1"] = float(candidate.price_change_m1 or 0.0)
        if bool(candidate.buyer_identity_available):
            snapshot["m5_buyers"] = int(candidate.m5_buyers or 0)
            snapshot["m5_sellers"] = int(candidate.m5_sellers or 0)
            snapshot["buyer_breadth_ratio"] = float(candidate.buyer_breadth_ratio or 0.0)
        return snapshot

    async def _fetch_market_data(self, records: list) -> dict[str, dict]:
        if self.market_snapshot_service is not None:
            if not records:
                await self.market_snapshot_service.clear_interest("candidate_momentum")
                return {}
            requests = [
                MarketSnapshotRequest(
                    mint=record.candidate.mint,
                    trade_venue=record.candidate.trade_venue,
                    market_tier=self._market_snapshot_tier_for_record(record),
                    gecko_materiality_required=(record.candidate.trade_venue != TradeVenue.RAYDIUM),
                    use_tape=(
                        record.candidate.trade_venue
                        in {TradeVenue.PUMPSWAP, TradeVenue.RAYDIUM}
                    ),
                    tape_as_primary=False,
                    tape_max_age_seconds=(
                        self.direct_pool_tape_snapshot_max_age_seconds
                        if self._is_pumpswap_direct_pool_candidate(record.candidate)
                        else self.tape_snapshot_max_age_seconds
                    )
                    if record.candidate.trade_venue
                    in {TradeVenue.PUMPSWAP, TradeVenue.RAYDIUM}
                    else None,
                    cached_snapshot=self._cached_market_snapshot_for_record(record),
                    skip_vendor_if_local_complete=False,
                )
                for record in records
            ]
            await self.market_snapshot_service.replace_interest("candidate_momentum", requests)
            return await self.market_snapshot_service.batch_get(requests)

        snapshots: dict[str, dict] = {}
        missing: list[str] = []
        pumpswap_tape_snapshots: dict[str, dict] = {}
        direct_pool_tape_snapshots: dict[str, dict] = {}
        direct_pool_mints: list[str] = []

        if self.tape_store is not None:
            pumpswap_migration_mints = [
                record.candidate.mint
                for record in records
                if record.candidate.trade_venue == TradeVenue.PUMPSWAP
                and not self._is_pumpswap_direct_pool_candidate(record.candidate)
            ]
            direct_pool_mints = [
                record.candidate.mint
                for record in records
                if self._is_pumpswap_direct_pool_candidate(record.candidate)
            ]
            if pumpswap_migration_mints:
                tape_snapshots = await self.tape_store.get_snapshots(
                    pumpswap_migration_mints,
                    max_age_seconds=self.tape_snapshot_max_age_seconds,
                )
                for mint, snapshot in tape_snapshots.items():
                    pumpswap_tape_snapshots[mint] = dict(snapshot)
                    snapshots[mint] = dict(snapshot)
            if direct_pool_mints:
                tape_snapshots = await self.tape_store.get_snapshots(
                    direct_pool_mints,
                    max_age_seconds=self.direct_pool_tape_snapshot_max_age_seconds,
                )
                for mint, snapshot in tape_snapshots.items():
                    direct_pool_tape_snapshots[mint] = dict(snapshot)

        for record in records:
            mint = record.candidate.mint
            if mint in direct_pool_mints:
                missing.append(mint)
                continue
            if mint not in snapshots:
                missing.append(record.candidate.mint)
                continue
            if (
                record.candidate.trade_venue == TradeVenue.PUMPSWAP
                and not self._is_pumpswap_direct_pool_candidate(record.candidate)
            ):
                missing.append(record.candidate.mint)

        if missing:
            snapshots.update(await self.market_client.batch_get_token_data(missing))
        for record in records:
            mint = record.candidate.mint
            if (
                record.candidate.trade_venue == TradeVenue.PUMPSWAP
                and not self._is_pumpswap_direct_pool_candidate(record.candidate)
                and mint in snapshots
                and mint not in direct_pool_mints
            ):
                snapshots[mint] = self._merge_direct_pool_market_snapshot(
                    base_snapshot=dict(snapshots.get(mint, {}) or {}),
                    fallback_snapshot={},
                    tape_snapshot=pumpswap_tape_snapshots.get(mint),
                )
        if direct_pool_mints and self.market_snapshot_service is None and self.fallback_client is not None:
            fallback_snapshots = await self.fallback_client.batch_get_token_data(direct_pool_mints)
        else:
            fallback_snapshots = {}
        for mint in direct_pool_mints:
            base_snapshot = dict(snapshots.get(mint, {}) or {})
            fallback_snapshot = dict(fallback_snapshots.get(mint, {}) or {})
            tape_snapshot = direct_pool_tape_snapshots.get(mint)
            snapshots[mint] = self._merge_direct_pool_market_snapshot(
                base_snapshot=base_snapshot,
                fallback_snapshot=fallback_snapshot,
                tape_snapshot=tape_snapshot,
            )
        return snapshots

    def _merge_direct_pool_market_snapshot(
        self,
        *,
        base_snapshot: dict,
        fallback_snapshot: dict,
        tape_snapshot: dict | None,
    ) -> dict:
        vendor_snapshot = self._merge_direct_pool_vendor_snapshot(
            base_snapshot=base_snapshot,
            fallback_snapshot=fallback_snapshot,
        )
        if not tape_snapshot:
            return vendor_snapshot

        merged = dict(vendor_snapshot)
        if merged:
            merged["_market_data_source"] = str(
                merged.get("_market_data_source") or "market"
            )
        else:
            merged["_market_data_source"] = "pumpswap_tape"

        for key in (
            "volume_m1",
            "price_change_m1",
            "buy_volume_m5_usd",
            "sell_volume_m5_usd",
            "buy_sell_volume_ratio",
            "unique_traders_m5",
            "two_sided_signer_ratio",
            "same_signer_flip_ratio",
            "top_signer_trade_share",
            "log_event_count_m5",
            "log_buy_count_m5",
            "log_sell_count_m5",
            "decoded_trade_count_m5",
            "tape_decode_coverage_ratio",
            "tape_coverage_quality",
        ):
            if key in tape_snapshot and tape_snapshot.get(key) is not None:
                merged[key] = tape_snapshot.get(key)

        for key in (
            "liq_usd",
            "liq_known",
            "price_change_m5",
            "price_change_m15",
            "volume_m5",
            "volume_m1",
            "volume_m15",
            "volume_m30",
            "buy_volume_m5_usd",
            "sell_volume_m5_usd",
            "buy_sell_volume_ratio",
            "m5_buys",
            "m5_sells",
            "m5_buyers",
            "m5_sellers",
            "buy_pressure_ratio",
            "buyer_breadth_ratio",
            "log_event_count_m5",
            "log_buy_count_m5",
            "log_sell_count_m5",
            "decoded_trade_count_m5",
            "tape_decode_coverage_ratio",
            "tape_coverage_quality",
            "pairs",
        ):
            base_value = merged.get(key)
            tape_value = tape_snapshot.get(key)
            if key == "pairs":
                if not base_value and tape_value:
                    merged[key] = tape_value
                continue
            if self._market_value_missing(base_value) and not self._market_value_missing(tape_value):
                merged[key] = tape_value

        if vendor_snapshot and tape_snapshot:
            merged["_market_data_source"] = f'{merged["_market_data_source"]}+pumpswap_tape'
        return merged

    def _merge_direct_pool_vendor_snapshot(
        self,
        *,
        base_snapshot: dict,
        fallback_snapshot: dict,
    ) -> dict:
        if not fallback_snapshot:
            return dict(base_snapshot)
        if not base_snapshot:
            merged = dict(fallback_snapshot)
            merged["_market_data_source"] = str(
                merged.get("_market_data_source") or "market_fallback"
            )
            return merged

        merged = dict(base_snapshot)
        fallback_market_fields = (
            "liq_usd",
            "liq_known",
            "price_change_m5",
            "price_change_m15",
            "volume_m5",
            "volume_m1",
            "volume_m15",
            "volume_m30",
            "buy_volume_m5_usd",
            "sell_volume_m5_usd",
            "buy_sell_volume_ratio",
            "m5_buys",
            "m5_sells",
            "m5_buyers",
            "m5_sellers",
            "buy_pressure_ratio",
            "buyer_breadth_ratio",
            "log_event_count_m5",
            "log_buy_count_m5",
            "log_sell_count_m5",
            "decoded_trade_count_m5",
            "tape_decode_coverage_ratio",
            "tape_coverage_quality",
            "pairs",
        )
        for key in fallback_market_fields:
            base_value = merged.get(key)
            fallback_value = fallback_snapshot.get(key)
            if key == "pairs":
                if not base_value and fallback_value:
                    merged[key] = fallback_value
                continue
            if self._market_value_missing(base_value) and not self._market_value_missing(fallback_value):
                merged[key] = fallback_value

        base_price_change_m5 = float(base_snapshot.get("price_change_m5", 0.0) or 0.0)
        fallback_price_change_m5 = float(fallback_snapshot.get("price_change_m5", 0.0) or 0.0)
        if (
            abs(base_price_change_m5) >= 200.0
            and 0.0 < abs(fallback_price_change_m5) < abs(base_price_change_m5)
        ):
            for key in (
                "price_change_m5",
                "price_change_m15",
                "volume_m1",
                "volume_m5",
                "volume_m15",
                "volume_m30",
                "buy_volume_m5_usd",
                "sell_volume_m5_usd",
                "buy_sell_volume_ratio",
                "m5_buys",
                "m5_sells",
                "m5_buyers",
                "m5_sellers",
                "buy_pressure_ratio",
                "buyer_breadth_ratio",
                "log_event_count_m5",
                "log_buy_count_m5",
                "log_sell_count_m5",
                "decoded_trade_count_m5",
                "tape_decode_coverage_ratio",
                "tape_coverage_quality",
                "liq_usd",
                "liq_known",
                "pairs",
            ):
                fallback_value = fallback_snapshot.get(key)
                if not self._market_value_missing(fallback_value):
                    merged[key] = fallback_value

        merged["_market_data_source"] = "market+fallback"
        return merged

    def _market_value_missing(self, value) -> bool:
        if value is None:
            return True
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return float(value) <= 0.0
        if isinstance(value, (list, tuple, dict, str)):
            return len(value) == 0
        return False

    def _resolve_pool_address(self, snapshot: dict) -> str:
        best_pair = self._best_pair(snapshot.get("pairs", []))
        return canonical_pool_address(best_pair.get("pairAddress", ""))

    def _best_pair(self, pairs: list[dict]) -> dict:
        if not pairs:
            return {}
        return max(
            pairs,
            key=lambda pair: float((pair.get("liquidity") or {}).get("usd", 0.0) or 0.0),
        )

    def _threshold_for_venue(self, venue: TradeVenue) -> float:
        if venue == TradeVenue.RAYDIUM:
            return self.threshold_raydium
        return self.threshold_pumpswap

    def _min_trades_for_venue(self, venue: TradeVenue) -> int:
        if venue == TradeVenue.RAYDIUM:
            return self.min_trades_raydium
        return self.min_trades_pumpswap

    def _volume_norm_for_venue(self, venue: TradeVenue) -> float:
        if venue == TradeVenue.RAYDIUM:
            return self.volume_norm_raydium
        return self.volume_norm_pumpswap

    def _liq_norm_for_venue(self, venue: TradeVenue) -> float:
        if venue == TradeVenue.RAYDIUM:
            return self.liq_norm_raydium
        return self.liq_norm_pumpswap

    def _should_keep_active_tracking(self, record) -> bool:
        if self._is_raydium_growth_grace_candidate(record):
            return True
        if self._is_pumpswap_direct_pool_candidate(record.candidate):
            return self._should_keep_direct_pool_active_tracking(record)
        if not self._is_pumpswap_migration_candidate(record.candidate):
            return record.status == CandidateStatus.MOMENTUM_TRACKING
        if record.status in {
            CandidateStatus.QUALITY_CHECKED,
            CandidateStatus.HARD_FILTER_GRACE,
        }:
            return True
        candidate = record.candidate
        age_seconds = self._migration_age_seconds(candidate)
        if (candidate.signal_profile or "monitor") != "monitor":
            return True
        if age_seconds <= self.active_tracking_max_age_seconds_pumpswap:
            return True
        if (
            age_seconds <= PUMPSWAP_GRAD_MAX_SIGNAL_WINDOW_SECONDS
            and self._has_live_pumpswap_grad_flow(candidate, strong=False)
        ):
            return True
        if float(candidate.final_score or 0.0) >= self.active_tracking_min_score_pumpswap:
            return True
        if (
            float(candidate.price_change_m5 or 0.0) >= self.active_tracking_min_price_change_m5_pumpswap
            and float(candidate.buy_pressure_ratio or 0.0) >= self.low_cadence_min_buy_pressure_ratio_pumpswap
            and float(candidate.initial_liquidity_usd or 0.0) >= self.low_cadence_min_liq_usd_pumpswap
        ):
            return True
        return False

    def _should_refresh_low_cadence(self, record) -> bool:
        if record.status != CandidateStatus.WATCH_LOW_CADENCE:
            return False
        return max(0.0, time.time() - float(record.t_updated or 0.0)) >= self.low_cadence_refresh_seconds_pumpswap

    def _is_raydium_growth_grace_candidate(self, record) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.RAYDIUM:
            return False
        age_seconds = max(0.0, time.time() - float(record.t_detected or 0.0))
        if age_seconds >= self.grace_window_seconds_raydium:
            return False
        if self._is_raydium_direct_market_warmup_candidate(record):
            return True
        liq_usd = self._candidate_liquidity_usd(candidate)
        if liq_usd < self.grace_min_liq_usd_raydium:
            return False
        return True

    def _is_raydium_direct_market_warmup_candidate(self, record) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.RAYDIUM:
            return False
        if candidate.detection_mode != DetectionMode.DIRECT_POOL:
            return False
        age_seconds = max(0.0, time.time() - float(record.t_detected or 0.0))
        if age_seconds >= self.grace_window_seconds_raydium:
            return False
        liq_usd = self._candidate_liquidity_usd(candidate)
        total_trades = int(candidate.m5_buys or 0) + int(candidate.m5_sells or 0)
        return (
            liq_usd <= 0.0
            and float(candidate.volume_m5 or 0.0) <= 0.0
            and float(candidate.volume_m15 or 0.0) <= 0.0
            and total_trades <= 0
            and not bool(candidate.liq_known)
        )

    def _tracking_note(self, record, threshold: float) -> str:
        lane = record.candidate.signal_profile or "monitor"
        return (
            f"deferred_candidate_threshold;"
            f"lane={lane};"
            f"conviction={float(record.candidate.final_score or 0.0):.2f};"
            f"momentum={float(record.candidate.momentum_score or 0.0):.2f};"
            f"maturity={float(record.candidate.maturity_score or 0.0):.2f};"
            f"threshold={threshold:.2f}"
        )

    def _low_cadence_note(self, record) -> str:
        return (
            "watch_low_cadence;"
            f"lane={record.candidate.signal_profile or 'monitor'};"
            f"conviction={float(record.candidate.final_score or 0.0):.2f};"
            f"liq_usd={float(record.candidate.initial_liquidity_usd or 0.0):.2f};"
            f"price_change_m5={float(record.candidate.price_change_m5 or 0.0):.2f}"
        )

    def _raydium_direct_warmup_note(self, record) -> str:
        age_seconds = max(0.0, time.time() - float(record.t_detected or 0.0))
        return (
            "raydium_direct_market_warmup;"
            f"lane={record.candidate.signal_profile or 'monitor'};"
            f"age_seconds={age_seconds:.1f};"
            f"conviction={float(record.candidate.final_score or 0.0):.2f}"
        )

    def _stale_tracking_note(self, record) -> str:
        age_seconds = self._migration_age_seconds(record.candidate)
        return (
            "expired_stale_pumpswap_monitor;"
            f"age_seconds={age_seconds:.1f};"
            f"conviction={float(record.candidate.final_score or 0.0):.2f};"
            f"price_change_m5={float(record.candidate.price_change_m5 or 0.0):.2f};"
            f"momentum={float(record.candidate.momentum_score or 0.0):.2f}"
        )

    def _is_pumpswap_migration_candidate(self, candidate) -> bool:
        return (
            candidate.trade_venue == TradeVenue.PUMPSWAP
            and candidate.detection_mode == DetectionMode.GRADUATION
        )

    def _is_pumpswap_direct_pool_candidate(self, candidate) -> bool:
        return (
            candidate.trade_venue == TradeVenue.PUMPSWAP
            and candidate.detection_mode == DetectionMode.DIRECT_POOL
        )

    def _should_keep_direct_pool_active_tracking(self, record) -> bool:
        candidate = record.candidate
        age_seconds = self._migration_age_seconds(candidate)
        if record.status in {
            CandidateStatus.QUALITY_CHECKED,
            CandidateStatus.HARD_FILTER_GRACE,
        }:
            return age_seconds <= self.direct_pool_active_tracking_max_age_seconds_pumpswap
        if age_seconds <= self.direct_pool_active_tracking_max_age_seconds_pumpswap:
            return True
        return False

    def _should_expire_stale_pumpswap_migration(self, record) -> bool:
        candidate = record.candidate
        if record.status not in {
            CandidateStatus.MOMENTUM_TRACKING,
            CandidateStatus.WATCH_LOW_CADENCE,
        }:
            return False
        if not self._is_pumpswap_migration_candidate(candidate):
            return False
        if (candidate.signal_profile or "monitor") != "monitor":
            return False
        if float(candidate.final_score or 0.0) > self.stale_tracking_max_score_pumpswap:
            return False
        if float(candidate.price_change_m5 or 0.0) > self.stale_tracking_max_price_change_m5_pumpswap:
            return False
        if self._has_live_pumpswap_grad_flow(candidate, strong=False):
            return False
        return self._migration_age_seconds(candidate) >= self.stale_tracking_max_age_seconds_pumpswap

    def _should_watch_low_cadence(self, record) -> bool:
        candidate = record.candidate
        if not self._is_pumpswap_migration_candidate(candidate):
            return False
        if candidate.migration_immediate_dump:
            return False
        if self._has_live_pumpswap_grad_flow(candidate, strong=False):
            return True
        liq_usd = self._candidate_liquidity_usd(candidate)
        if liq_usd < self.low_cadence_min_liq_usd_pumpswap:
            return False
        reserve = candidate.exact_initial_pool_sol_reserve_value()
        if reserve is not None and reserve < self.low_cadence_min_initial_pool_sol_reserve_pumpswap:
            return False
        if float(candidate.price_change_m5 or 0.0) < self.low_cadence_min_price_change_m5_pumpswap:
            return False
        if float(candidate.final_score or 0.0) < self.low_cadence_min_score_pumpswap:
            return False
        if float(candidate.buy_pressure_ratio or 0.0) < self.low_cadence_min_buy_pressure_ratio_pumpswap:
            return False
        has_flow = (
            int(candidate.m5_buys or 0) >= self.low_cadence_min_m5_buys_pumpswap
            or float(candidate.volume_m5 or 0.0) >= self.low_cadence_min_volume_m5_usd_pumpswap
        )
        if not has_flow:
            return False
        return True

    def _should_discard_dead_pumpswap_migration(self, record) -> bool:
        candidate = record.candidate
        if not self._is_pumpswap_migration_candidate(candidate):
            return False
        if record.status == CandidateStatus.SIGNALED:
            return False

        liquidity_usd = self._candidate_liquidity_usd(candidate)
        volume_m5 = float(candidate.volume_m5 or 0.0)
        volume_m15 = float(candidate.volume_m15 or 0.0)
        volume_confirmation_usd = max(volume_m5, volume_m15)
        m5_buys = int(candidate.m5_buys or 0)
        m5_buyers = int(candidate.m5_buyers or 0)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)

        # Immediate kill for obviously dead names.
        if liquidity_usd <= 2_500.0:
            return True

        # Ignore stale price/volume artifacts once the pool is below tradeable liquidity
        # and the current m5 dollar tape has effectively stopped.
        if (
            liquidity_usd < 5_000.0
            and volume_m5 < 500.0
            and m5_buys < 40
            and m5_buyers < 20
        ):
            return True

        # Broader dead-market bucket: sub-tradable liquidity and no real live flow.
        if (
            liquidity_usd < 5_000.0
            and volume_confirmation_usd < 10_000.0
            and m5_buys < 40
            and m5_buyers < 20
            and price_change_m5 <= 5.0
        ):
            return True

        return False

    def _evaluate_pumpswap_migration_lane(self, record, phase, unified) -> dict[str, float | str]:
        candidate = record.candidate
        metrics = self._compute_pumpswap_lane_metrics(candidate)
        notes = str(metrics["notes"])

        if candidate.migration_immediate_dump:
            return {
                "score": min(float(unified.conviction), 30.0),
                "signal_profile": "monitor",
                "maturity_phase": phase.maturity_phase,
                "notes": notes + ";classification=immediate_dump",
            }
        if self._is_blowoff_watch(candidate, float(metrics["observation_score"])):
            return {
                "score": min(max(float(unified.conviction), 76.0), 81.0),
                "signal_profile": "blowoff_watch",
                "maturity_phase": "settling",
                "notes": notes + ";classification=blowoff_watch",
            }
        model = evaluate_pumpswap_grad_signal_model(
            PumpSwapGradSignalModelInput(
                age_seconds=float(metrics["age_seconds"]),
                has_pregrad_watch_context=bool(
                    candidate.source_detail == "watchlist_backed"
                ),
                liq_usd=self._candidate_liquidity_usd(candidate),
                volume_m5=float(candidate.volume_m5 or 0.0),
                volume_m15=float(candidate.volume_m15 or 0.0),
                m5_buys=int(candidate.m5_buys or 0),
                m5_sells=int(candidate.m5_sells or 0),
                m5_buyers=int(candidate.m5_buyers or 0),
                m5_sellers=int(candidate.m5_sellers or 0),
                buyer_identity_available=bool(candidate.buyer_identity_available),
                buy_pressure_ratio=float(candidate.buy_pressure_ratio or 0.0),
                buyer_breadth_ratio=float(candidate.buyer_breadth_ratio or 0.0),
                price_change_m5=float(candidate.price_change_m5 or 0.0),
                price_change_m1=(
                    None
                    if candidate.price_change_m1 is None
                    else float(candidate.price_change_m1 or 0.0)
                ),
                volume_acceleration=float(candidate.volume_acceleration or 0.0),
                momentum_score=float(candidate.momentum_score or 0.0),
                structure_score=float(candidate.structure_score or 0.0),
                maturity_score=float(candidate.maturity_score or 0.0),
                maturity_delta=float(candidate.maturity_delta or 0.0),
                unique_traders_m5=int(candidate.unique_traders_m5 or 0),
                observation_trade_count=int(candidate.migration_observation_trade_count or 0),
                observation_classification=str(candidate.migration_observation_classification or ""),
                observed_unique_buyers=int(candidate.migration_observed_unique_buyers or 0),
                cycle_count=int(record.momentum_cycle_count or 0) + 1,
                liq_build_streak=int(record.tracking_liq_build_streak or 0),
                liq_fade_streak=int(record.tracking_liq_fade_streak or 0),
                volume_build_streak=int(record.tracking_volume_build_streak or 0),
                buys_build_streak=int(record.tracking_buys_build_streak or 0),
                lower_high_streak=0,
                conviction=float(unified.conviction),
            )
        )
        classification = model.recommended_lane
        if model.recommended_stage == "screening" and classification == "monitor":
            classification = "baseline"
        liquidity_usd = self._candidate_liquidity_usd(candidate)
        volume_confirmation = max(float(candidate.volume_m5 or 0.0), float(candidate.volume_m15 or 0.0))
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        if model.recommended_profile == "early_sniper":
            if (
                not bool(candidate.buyer_identity_available)
                and price_change_m1 is not None
                and price_change_m1 > 0.0
            ):
                classification = (
                    "strong_vendor_breakout"
                    if liquidity_usd >= 40_000.0 and volume_confirmation >= 100_000.0
                    else "early_vendor_breakout"
                )
            elif candidate.source_detail != "watchlist_backed":
                classification = "early_grad_sniper"
        elif (
            model.recommended_profile == "arming"
            and not bool(candidate.buyer_identity_available)
            and int(candidate.m5_buys or 0) >= 250
            and float(candidate.price_change_m5 or 0.0) <= 30.0
        ):
            classification = "grad_tradeable_window_arming"
        return {
            "score": max(float(unified.conviction), float(model.candidate_score)),
            "signal_profile": model.recommended_profile,
            "maturity_phase": (
                "breakout"
                if model.recommended_lane in {"early_tradeable_spike", "developing_continuation"}
                else "developing"
                if model.recommended_lane == "runner_continuation"
                else phase.maturity_phase
            ),
            "notes": (
                notes
                + f";classification={classification}"
                + f";recommended_lane={model.recommended_lane}"
                + f";recommended_stage={model.recommended_stage}"
                + f";data_quality_score={model.data_quality_score:.2f}"
                + f";tape_strength_score={model.tape_strength_score:.2f}"
                + f";participation_score={model.participation_score:.2f}"
                + f";persistence_score={model.persistence_score:.2f}"
            ),
        }

    def _evaluate_pumpswap_direct_pool_lane(self, candidate, phase, unified) -> dict[str, float | str]:
        metrics = self._compute_pumpswap_direct_pool_scalp_metrics(candidate)
        early_snipe_score = float(metrics["early_snipe_score"])
        notes = str(metrics["notes"]).replace("lane=monitor", "lane=direct_pool_monitor", 1)

        if candidate.migration_immediate_dump:
            return self._apply_pumpswap_direct_pool_resolved_bonus(candidate, {
                "score": min(float(unified.conviction), 25.0),
                "signal_profile": "monitor",
                "maturity_phase": phase.maturity_phase,
                "notes": notes + ";classification=direct_pool_immediate_dump",
            })

        if self._is_direct_pool_scalp_audit_candidate(candidate, metrics):
            gate_first_true_at = time.time()
            return self._apply_pumpswap_direct_pool_resolved_bonus(candidate, {
                "score": max(float(unified.conviction), early_snipe_score, 74.0),
                "signal_profile": "early_sniper",
                "maturity_phase": "breakout",
                "notes": notes.replace("lane=direct_pool_monitor", "lane=direct_pool_scalp_audit", 1)
                + ";classification=direct_pool_scalp_audit"
                + f";gate_first_true_at={gate_first_true_at:.3f}",
            })

        return self._apply_pumpswap_direct_pool_resolved_bonus(candidate, {
            "score": float(unified.conviction),
            "signal_profile": "monitor",
            "maturity_phase": phase.maturity_phase,
            "notes": notes + ";classification=direct_pool_not_scalp_audit",
        })

    def _apply_pumpswap_direct_pool_resolved_bonus(
        self,
        candidate,
        lane: dict[str, float | str],
    ) -> dict[str, float | str]:
        if str(candidate.source_detail or "") != "direct_pool":
            lane["resolved_safety_bonus"] = 0.0
            return lane
        base_score = float(lane.get("score", 0.0) or 0.0)
        lane["score"] = clamp(
            base_score + PUMPSWAP_DIRECT_RESOLVED_SAFETY_BONUS,
            0.0,
            100.0,
        )
        lane["resolved_safety_bonus"] = PUMPSWAP_DIRECT_RESOLVED_SAFETY_BONUS
        lane["notes"] = (
            f"{str(lane.get('notes', ''))};"
            f"resolved_safety_bonus={PUMPSWAP_DIRECT_RESOLVED_SAFETY_BONUS:.2f}"
        )
        return lane

    def _compute_pumpswap_lane_metrics(self, candidate) -> dict[str, float | str]:
        age_seconds = self._migration_age_seconds(candidate)
        observation_score = float(candidate.migration_observation_score or 0.0)
        observation_trade_count = int(candidate.migration_observation_trade_count or 0)
        observation_classification = str(candidate.migration_observation_classification or "")
        observed_unique_buyers = int(candidate.migration_observed_unique_buyers or 0)
        liq_usd = self._candidate_liquidity_usd(candidate)
        volume_ratio = float(candidate.volume_m15 or 0.0) / max(float(candidate.volume_m5 or 0.0), 1.0)
        volume_over_liq_ratio = float(candidate.volume_m5 or 0.0) / max(liq_usd, 1.0)
        buy_volume_m5 = float(candidate.buy_volume_m5_usd or 0.0)
        sell_volume_m5 = float(candidate.sell_volume_m5_usd or 0.0)
        buy_volume_share = (
            buy_volume_m5 / max(buy_volume_m5 + sell_volume_m5, 1.0)
            if (buy_volume_m5 + sell_volume_m5) > 0.0
            else float(candidate.buy_pressure_ratio or 0.0)
        )
        buy_sell_volume_ratio = float(candidate.buy_sell_volume_ratio or 0.0)
        if buy_sell_volume_ratio <= 0.0 and buy_volume_m5 > 0.0:
            buy_sell_volume_ratio = buy_volume_m5 / max(sell_volume_m5, 1.0)
        total_trades = int(candidate.m5_buys or 0) + int(candidate.m5_sells or 0)
        observed_activity_bonus = 0.0
        if observation_trade_count > 0:
            observed_activity_bonus += 6.0 * norm(
                float(observation_trade_count),
                3.0,
                8.0,
            )
            observed_activity_bonus += 4.0 * norm(
                float(observed_unique_buyers),
                2.0,
                6.0,
            )
            if observation_classification not in {"thin_initial_activity", "launch_warmup", "immediate_dump"}:
                observed_activity_bonus += 2.0
        churn_penalty = self._direct_pool_churn_penalty(candidate)
        buyer_identity_available = bool(candidate.buyer_identity_available)
        buyer_component = (
            norm(float(candidate.m5_buyers or 0), 20.0, 120.0)
            if buyer_identity_available
            else 0.55
        )
        breadth_component = (
            norm(float(candidate.buyer_breadth_ratio or 0.0), 0.18, 0.60)
            if buyer_identity_available and float(candidate.buyer_breadth_ratio or 0.0) > 0.0
            else 0.50
        )

        fresh_flow_score = (
            40.0
            + 10.0 * norm(liq_usd, 10_000.0, 35_000.0)
            + 15.0 * norm(float(candidate.m5_buys or 0), 25.0, 140.0)
            + 15.0 * buyer_component
            + 12.0 * norm(float(candidate.buy_pressure_ratio or 0.0), 0.55, 0.85)
            + 8.0 * breadth_component
            + 10.0 * norm(float(candidate.volume_acceleration or 0.0), 0.8, 3.0)
            + 10.0 * norm(float(candidate.volume_m5 or 0.0), 5_000.0, 30_000.0)
            + 10.0 * clamp(observation_score, 0.0, 1.0)
            + observed_activity_bonus
            - churn_penalty
        )
        fresh_flow_score = clamp(fresh_flow_score, 0.0, 100.0)
        flow_component = max(
            norm(float(candidate.volume_acceleration or 0.0), 0.8, 2.5),
            norm(volume_over_liq_ratio, 0.6, 3.0),
        )
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        early_extension_penalty = 0.0
        if price_change_m5 > 85.0:
            early_extension_penalty = min((price_change_m5 - 85.0) * 0.8, 20.0)
        early_snipe_score = (
            34.0
            + 14.0 * norm(liq_usd, 12_000.0, 60_000.0)
            + 18.0 * norm(float(candidate.volume_m5 or 0.0), 25_000.0, 180_000.0)
            + 16.0 * norm(float(candidate.m5_buys or 0), 80.0, 260.0)
            + 10.0 * norm(float(candidate.buy_pressure_ratio or 0.0), 0.55, 0.85)
            + 8.0 * norm(price_change_m5, 5.0, 75.0)
            + 8.0 * flow_component
            + 6.0 * norm(buy_volume_share, 0.58, 0.78)
            + 6.0 * buyer_component
            + 4.0 * breadth_component
            + min(observed_activity_bonus, 6.0)
            - churn_penalty
            - early_extension_penalty
        )
        early_snipe_score = clamp(early_snipe_score, 0.0, 100.0)
        recovery_score = 100.0 * (
            0.24 * norm(float(candidate.momentum_score or 0.0), 45.0, 90.0)
            + 0.14 * norm(float(candidate.structure_score or 0.0), 40.0, 80.0)
            + 0.10 * norm(float(candidate.maturity_score or 0.0), 35.0, 75.0)
            + 0.12 * norm(float(candidate.buy_pressure_ratio or 0.0), 0.58, 0.85)
            + 0.10 * breadth_component
            + 0.10 * norm(float(candidate.volume_acceleration or 0.0), 0.7, 2.0)
            + 0.10 * norm(volume_ratio, 1.1, 3.0)
            + 0.10 * norm(float(candidate.maturity_delta or 0.0), 0.0, 12.0)
            - (churn_penalty / 100.0)
        )
        recovery_score = clamp(recovery_score, 0.0, 100.0)

        notes = (
            f"lane=monitor;"
            f"fresh_flow_score={fresh_flow_score:.2f};"
            f"early_snipe_score={early_snipe_score:.2f};"
            f"recovery_score={recovery_score:.2f};"
            f"observation_score={observation_score:.2f};"
            f"observation_trade_count={observation_trade_count};"
            f"observation_classification={observation_classification or 'unknown'};"
            f"observed_activity_bonus={observed_activity_bonus:.2f};"
            f"churn_penalty={churn_penalty:.2f};"
            f"buyer_identity_available={'true' if buyer_identity_available else 'false'};"
            f"unique_traders_m5={int(candidate.unique_traders_m5 or 0)};"
            f"two_sided_signer_ratio={float(candidate.two_sided_signer_ratio or 0.0):.3f};"
            f"same_signer_flip_ratio={float(candidate.same_signer_flip_ratio or 0.0):.3f};"
            f"top_signer_trade_share={float(candidate.top_wallet_share_estimate or 0.0):.3f};"
            f"total_trades={total_trades};"
            f"volume_over_liq_ratio={volume_over_liq_ratio:.3f};"
            f"buy_volume_share={buy_volume_share:.3f};"
            f"buy_sell_volume_ratio={buy_sell_volume_ratio:.3f}"
        )
        return {
            "age_seconds": age_seconds,
            "observation_score": observation_score,
            "fresh_flow_score": fresh_flow_score,
            "early_snipe_score": early_snipe_score,
            "recovery_score": recovery_score,
            "volume_over_liq_ratio": volume_over_liq_ratio,
            "buy_volume_share": buy_volume_share,
            "buy_sell_volume_ratio": buy_sell_volume_ratio,
            "notes": notes,
        }

    def _compute_pumpswap_direct_pool_scalp_metrics(self, candidate) -> dict[str, float | str]:
        age_seconds = self._migration_age_seconds(candidate)
        liq_usd = self._candidate_liquidity_usd(candidate)
        buy_volume_m5 = float(candidate.buy_volume_m5_usd or 0.0)
        sell_volume_m5 = float(candidate.sell_volume_m5_usd or 0.0)
        buy_volume_share = (
            buy_volume_m5 / max(buy_volume_m5 + sell_volume_m5, 1.0)
            if (buy_volume_m5 + sell_volume_m5) > 0.0
            else float(candidate.buy_pressure_ratio or 0.0)
        )
        buy_sell_volume_ratio = float(candidate.buy_sell_volume_ratio or 0.0)
        if buy_sell_volume_ratio <= 0.0 and buy_volume_m5 > 0.0:
            buy_sell_volume_ratio = buy_volume_m5 / max(sell_volume_m5, 1.0)
        activity = self._direct_pool_effective_activity(candidate)
        activity_buys = int(activity["buy_count"])
        activity_total = int(activity["total_count"])
        volume_over_liq_ratio = float(candidate.volume_m5 or 0.0) / max(liq_usd, 1.0)
        churn_penalty = self._direct_pool_churn_penalty(candidate)
        buyer_identity_available = bool(candidate.buyer_identity_available)
        buyer_component = (
            norm(float(candidate.m5_buyers or 0), 14.0, 80.0)
            if buyer_identity_available
            else norm(float(activity_total), 18.0, 90.0) * 0.5
        )
        breadth_component = (
            norm(float(candidate.buyer_breadth_ratio or 0.0), 0.18, 0.60)
            if buyer_identity_available and float(candidate.buyer_breadth_ratio or 0.0) > 0.0
            else norm(float(activity_buys), 18.0, 90.0) * 0.45
        )
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        early_extension_penalty = 0.0
        if price_change_m5 > 85.0:
            early_extension_penalty = min((price_change_m5 - 85.0) * 0.8, 20.0)
        early_snipe_score = (
            36.0
            + 16.0 * norm(liq_usd, 80_000.0, 160_000.0)
            + 14.0 * norm(float(candidate.volume_m5 or 0.0), 25.0, 30_000.0)
            + 14.0 * norm(float(activity_buys), 18.0, 90.0)
            + 10.0 * norm(float(max(candidate.unique_traders_m5 or 0, activity_total)), 16.0, 80.0)
            + 8.0 * buyer_component
            + 8.0 * norm(float(activity["buy_pressure_ratio"]), 0.80, 0.95)
            + 6.0 * norm(float(candidate.price_change_m1 or 0.0), 5.0, 40.0)
            + 6.0 * norm(price_change_m5, 0.0, 75.0)
            + 6.0 * norm(buy_volume_share, 0.72, 0.90)
            + 4.0 * breadth_component
            - churn_penalty
            - early_extension_penalty
        )
        early_snipe_score = clamp(early_snipe_score, 0.0, 100.0)
        notes = (
            f"lane=monitor;"
            f"early_snipe_score={early_snipe_score:.2f};"
            f"churn_penalty={churn_penalty:.2f};"
            f"buyer_identity_available={'true' if buyer_identity_available else 'false'};"
            f"unique_traders_m5={int(candidate.unique_traders_m5 or 0)};"
            f"two_sided_signer_ratio={float(candidate.two_sided_signer_ratio or 0.0):.3f};"
            f"same_signer_flip_ratio={float(candidate.same_signer_flip_ratio or 0.0):.3f};"
            f"top_signer_trade_share={float(candidate.top_wallet_share_estimate or 0.0):.3f};"
            f"decoded_total_trades={int(candidate.m5_buys or 0) + int(candidate.m5_sells or 0)};"
            f"wss_log_events_m5={int(getattr(candidate, 'wss_log_events_m5', 0) or 0)};"
            f"effective_total_trades={activity_total};"
            f"tape_decode_coverage_ratio={float(getattr(candidate, 'tape_decode_coverage_ratio', 0.0) or 0.0):.3f};"
            f"tape_coverage_quality={str(getattr(candidate, 'tape_coverage_quality', '') or 'unknown')};"
            f"volume_over_liq_ratio={volume_over_liq_ratio:.3f};"
            f"buy_volume_share={buy_volume_share:.3f};"
            f"buy_sell_volume_ratio={buy_sell_volume_ratio:.3f}"
        )
        return {
            "age_seconds": age_seconds,
            "early_snipe_score": early_snipe_score,
            "volume_over_liq_ratio": volume_over_liq_ratio,
            "buy_volume_share": buy_volume_share,
            "buy_sell_volume_ratio": buy_sell_volume_ratio,
            "notes": notes,
        }

    def _migration_age_seconds(self, candidate) -> float:
        start = float(candidate.migration_timestamp or candidate.detected_at or 0.0)
        if start <= 0.0:
            return 0.0
        return max(0.0, time.time() - start)

    def _is_developing_breakout_candidate(self, candidate, fresh_flow_score: float, observation_score: float) -> bool:
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        observation_trade_count = int(candidate.migration_observation_trade_count or 0)
        observation_classification = str(
            candidate.migration_observation_classification or ""
        )
        observed_unique_buyers = int(candidate.migration_observed_unique_buyers or 0)
        if fresh_flow_score < self.breakout_min_score_pumpswap:
            return False
        if observation_score < self.breakout_min_observation_score_pumpswap:
            return False
        if observation_trade_count < 3:
            return False
        if observation_classification == "immediate_dump":
            return False
        if int(candidate.m5_buys or 0) < self.breakout_min_m5_buys_pumpswap:
            return False
        if float(candidate.buy_pressure_ratio or 0.0) < self.breakout_min_buy_pressure_ratio_pumpswap:
            return False
        if float(candidate.volume_acceleration or 0.0) < self.breakout_min_volume_acceleration_pumpswap:
            return False
        if price_change_m5 < 4.0 or price_change_m5 > self.breakout_max_price_change_m5_pumpswap:
            return False

        buyers_available = bool(candidate.buyer_identity_available)
        if buyers_available:
            return (
                int(candidate.m5_buyers or 0) >= self.breakout_min_m5_buyers_pumpswap
                and float(candidate.buyer_breadth_ratio or 0.0)
                >= self.breakout_min_buyer_breadth_ratio_pumpswap
            )

        return observed_unique_buyers >= 3

    def _is_early_pumpswap_grad_candidate(self, candidate, fresh_flow_score: float) -> bool:
        age_seconds = self._migration_age_seconds(candidate)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        observation_trade_count = int(candidate.migration_observation_trade_count or 0)
        observation_classification = str(candidate.migration_observation_classification or "")
        unique_traders_m5 = int(candidate.unique_traders_m5 or 0)
        degraded_launch = self._has_degraded_pumpswap_grad_launch_data(candidate)
        volume_confirmation = max(float(candidate.volume_m5 or 0.0), float(candidate.volume_m15 or 0.0))
        if age_seconds > PUMPSWAP_GRAD_EARLY_SIGNAL_WINDOW_SECONDS:
            return False
        if fresh_flow_score < 72.0:
            return False
        if self._candidate_liquidity_usd(candidate) < 15_000.0:
            return False
        if float(candidate.volume_m5 or 0.0) < 20_000.0:
            return False
        if int(candidate.m5_buys or 0) < 80:
            return False
        if float(candidate.buy_pressure_ratio or 0.0) <= 0.70:
            return False
        if float(candidate.volume_acceleration or 0.0) < 0.45:
            return False
        if price_change_m5 < 5.0 or price_change_m5 > 120.0:
            return False
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False
        if price_change_m5 >= 35.0 and price_change_m1 is None:
            if not degraded_launch:
                return False
            if volume_confirmation < 35_000.0:
                return False
            if int(candidate.m5_buys or 0) < 140:
                return False
            if float(candidate.buy_pressure_ratio or 0.0) < 0.72:
                return False
        if not self._has_meaningful_pumpswap_grad_buy_side_edge(candidate):
            return False
        if (
            observation_classification == "thin_initial_activity"
            and observation_trade_count < 3
            and unique_traders_m5 <= 0
        ):
            if degraded_launch:
                if price_change_m5 > 60.0 and (price_change_m1 is None or price_change_m1 <= 0.0):
                    return False
                if float(candidate.buy_pressure_ratio or 0.0) < 0.68:
                    return False
                if float(candidate.volume_acceleration or 0.0) < 0.45:
                    return False
                if volume_confirmation < 25_000.0:
                    return False
            else:
                if price_change_m5 > 35.0:
                    return False
                if float(candidate.buy_pressure_ratio or 0.0) <= 0.70:
                    return False
                if float(candidate.volume_acceleration or 0.0) < 0.60:
                    return False
        if bool(candidate.buyer_identity_available):
            if int(candidate.m5_buyers or 0) < 18:
                return False
            if float(candidate.buyer_breadth_ratio or 0.0) < 0.18:
                return False
        return True

    def _is_early_pumpswap_grad_recovery_candidate(
        self,
        candidate,
        fresh_flow_score: float,
    ) -> bool:
        age_seconds = self._migration_age_seconds(candidate)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        if age_seconds > PUMPSWAP_GRAD_EARLY_SIGNAL_WINDOW_SECONDS:
            return False
        if not self._has_live_pumpswap_grad_flow(candidate, strong=True):
            return False
        observation_trade_count = int(candidate.migration_observation_trade_count or 0)
        observation_classification = str(candidate.migration_observation_classification or "")
        unique_traders_m5 = int(candidate.unique_traders_m5 or 0)
        degraded_launch = self._has_degraded_pumpswap_grad_launch_data(candidate)
        volume_confirmation = max(float(candidate.volume_m5 or 0.0), float(candidate.volume_m15 or 0.0))
        if fresh_flow_score < 60.0 and float(candidate.momentum_score or 0.0) < 42.0:
            return False
        if float(candidate.volume_acceleration or 0.0) < 0.25:
            return False
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        if price_change_m5 < 2.0 or price_change_m5 > 140.0:
            return False
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False
        if price_change_m5 >= 35.0 and price_change_m1 is None:
            if not degraded_launch:
                return False
            if volume_confirmation < 35_000.0:
                return False
            if int(candidate.m5_buys or 0) < 140:
                return False
            if float(candidate.buy_pressure_ratio or 0.0) < 0.72:
                return False
        if not self._has_meaningful_pumpswap_grad_buy_side_edge(candidate):
            return False
        if (
            observation_classification == "thin_initial_activity"
            and observation_trade_count < 3
            and unique_traders_m5 <= 0
        ):
            if degraded_launch:
                if price_change_m5 > 65.0 and (price_change_m1 is None or price_change_m1 <= 0.0):
                    return False
                if float(candidate.buy_pressure_ratio or 0.0) < 0.68:
                    return False
                if float(candidate.volume_acceleration or 0.0) < 0.35:
                    return False
                if volume_confirmation < 25_000.0:
                    return False
            else:
                if price_change_m5 > 35.0:
                    return False
                if float(candidate.buy_pressure_ratio or 0.0) <= 0.70:
                    return False
                if float(candidate.volume_acceleration or 0.0) < 0.60:
                    return False
        return True

    def _has_degraded_pumpswap_grad_launch_data(self, candidate) -> bool:
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if candidate.detection_mode != DetectionMode.GRADUATION:
            return False
        return (
            str(candidate.migration_observation_classification or "") in {"thin_initial_activity", "launch_warmup"}
            and int(candidate.migration_observation_trade_count or 0) < 3
            and int(candidate.unique_traders_m5 or 0) <= 0
            and not bool(candidate.buyer_identity_available)
        )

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

    def _has_pumpswap_grad_tradeable_buy_side_edge(self, candidate) -> bool:
        m5_buys = int(candidate.m5_buys or 0)
        m5_sells = int(candidate.m5_sells or 0)

        if m5_buys <= 0:
            return False
        if m5_sells <= 0:
            return m5_buys >= 250
        if m5_buys < int(m5_sells * 1.20):
            return False
        if (m5_buys - m5_sells) < 50:
            return False
        return True

    def _has_live_pumpswap_grad_flow(self, candidate, *, strong: bool) -> bool:
        liq_usd = self._candidate_liquidity_usd(candidate)
        volume_m5 = float(candidate.volume_m5 or 0.0)
        volume_m15 = float(candidate.volume_m15 or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        m5_buys = int(candidate.m5_buys or 0)
        m5_buyers = int(candidate.m5_buyers or 0)
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)
        buyer_breadth_ratio = float(candidate.buyer_breadth_ratio or 0.0)
        price_change_m5 = float(candidate.price_change_m5 or 0.0)

        min_liq_usd = 15_000.0 if strong else 12_000.0
        min_volume_confirmation = 25_000.0 if strong else 15_000.0
        min_m5_buys = 90 if strong else 40
        min_buy_pressure_ratio = 0.60 if strong else 0.55
        min_m5_buyers = 18 if strong else 10
        min_buyer_breadth_ratio = 0.18 if strong else 0.10
        min_price_change_m5 = 2.0 if strong else -5.0
        max_price_change_m5 = 140.0 if strong else 180.0

        if liq_usd < min_liq_usd:
            return False
        if volume_confirmation < min_volume_confirmation:
            return False
        if m5_buys < min_m5_buys:
            return False
        if buy_pressure_ratio < min_buy_pressure_ratio:
            return False
        if price_change_m5 < min_price_change_m5 or price_change_m5 > max_price_change_m5:
            return False
        if bool(candidate.buyer_identity_available):
            if m5_buyers < min_m5_buyers:
                return False
            if buyer_breadth_ratio < min_buyer_breadth_ratio:
                return False
        return True

    def _is_thin_observation_persistent_breakout(
        self,
        candidate,
        fresh_flow_score: float,
    ) -> bool:
        if str(candidate.migration_observation_classification or "") != "thin_initial_activity":
            return False
        if int(candidate.migration_observation_trade_count or 0) >= 3:
            return False
        if self._migration_age_seconds(candidate) <= self.fresh_migration_window_seconds_pumpswap:
            return False
        if fresh_flow_score < 72.0:
            return False
        if self._candidate_liquidity_usd(candidate) < 25_000.0:
            return False
        if float(candidate.volume_m5 or 0.0) < 40_000.0:
            return False
        if int(candidate.m5_buys or 0) < 250:
            return False
        if float(candidate.buy_pressure_ratio or 0.0) < 0.62:
            return False
        if float(candidate.maturity_delta or 0.0) < 0.0:
            return False
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        if price_change_m5 < 4.0 or price_change_m5 > 25.0:
            return False
        return True

    def _is_early_vendor_flow_breakout_candidate(
        self,
        record,
        fresh_flow_score: float,
    ) -> bool:
        candidate = record.candidate
        if self._migration_age_seconds(candidate) > PUMPSWAP_GRAD_EARLY_SIGNAL_WINDOW_SECONDS:
            return False
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if candidate.detection_mode != DetectionMode.GRADUATION:
            return False

        liq_usd = self._candidate_liquidity_usd(candidate)
        volume_confirmation = max(float(candidate.volume_m5 or 0.0), float(candidate.volume_m15 or 0.0))
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        m5_buys = int(candidate.m5_buys or 0)
        m5_sells = int(candidate.m5_sells or 0)
        buy_pressure_ratio = float(candidate.buy_pressure_ratio or 0.0)
        liq_build_streak = int(record.tracking_liq_build_streak or 0)
        volume_build_streak = int(record.tracking_volume_build_streak or 0)
        buys_build_streak = int(record.tracking_buys_build_streak or 0)
        degraded_launch = self._has_degraded_pumpswap_grad_launch_data(candidate)

        if not degraded_launch and bool(candidate.buyer_identity_available):
            return False
        if fresh_flow_score < 64.0:
            return False
        if liq_usd < 17_000.0:
            return False
        if volume_confirmation < 22_000.0:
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
        liq_hold_streak = int(getattr(record, "tracking_liq_hold_streak", 0) or 0)
        volume_hold_streak = int(getattr(record, "tracking_volume_hold_streak", 0) or 0)
        buys_hold_streak = int(getattr(record, "tracking_buys_hold_streak", 0) or 0)
        if max(liq_build_streak, liq_hold_streak) < 1:
            return False
        if (
            max(volume_build_streak, volume_hold_streak) < 1
            and max(buys_build_streak, buys_hold_streak) < 1
        ):
            return False
        return True

    def _is_pumpswap_grad_tradeable_window_arming_candidate(
        self,
        record,
        fresh_flow_score: float,
    ) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if candidate.detection_mode != DetectionMode.GRADUATION:
            return False
        if self._migration_age_seconds(candidate) > PUMPSWAP_GRAD_EARLY_SIGNAL_WINDOW_SECONDS:
            return False
        if self._candidate_liquidity_usd(candidate) < 15_000.0:
            return False
        if float(candidate.volume_m5 or 0.0) < 25_000.0:
            return False
        if int(candidate.m5_buys or 0) < 250:
            return False
        if not self._has_pumpswap_grad_tradeable_buy_side_edge(candidate):
            return False
        if float(candidate.buy_pressure_ratio or 0.0) < 0.56:
            return False
        if float(candidate.buy_pressure_ratio or 0.0) >= 0.62:
            return False
        price_change_m1 = (
            None
            if candidate.price_change_m1 is None
            else float(candidate.price_change_m1 or 0.0)
        )
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        if price_change_m5 < 5.0 or price_change_m5 > 40.0:
            return False
        if float(candidate.volume_m5 or 0.0) >= 50_000.0:
            return False
        if fresh_flow_score < 76.0:
            return False
        if int(record.tracking_liq_fade_streak or 0) > 0:
            return False
        return True

    def _is_pumpswap_grad_strong_vendor_breakout_candidate(
        self,
        record,
        fresh_flow_score: float,
    ) -> bool:
        candidate = record.candidate
        if candidate.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if candidate.detection_mode != DetectionMode.GRADUATION:
            return False
        if self._migration_age_seconds(candidate) > PUMPSWAP_GRAD_EARLY_SIGNAL_WINDOW_SECONDS:
            return False
        if not self._has_degraded_pumpswap_grad_launch_data(candidate):
            return False

        liquidity_usd = self._candidate_liquidity_usd(candidate)
        volume_confirmation = max(float(candidate.volume_m5 or 0.0), float(candidate.volume_m15 or 0.0))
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
        if volume_confirmation < 100_000.0:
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
        if fresh_flow_score < 82.0:
            return False
        if int(record.tracking_liq_fade_streak or 0) > 0:
            return False
        return True

    def _pumpswap_grad_tradeable_window_arming_score(
        self,
        *,
        candidate,
        fresh_flow_score: float,
        recovery_score: float,
    ) -> float:
        price_change_m5 = float(candidate.price_change_m5 or 0.0)
        extension_penalty = 0.0
        if price_change_m5 > 20.0:
            extension_penalty = min((price_change_m5 - 20.0) * 0.5, 6.0)
        return clamp(
            max(fresh_flow_score * 0.9, recovery_score * 0.95, 75.0) - extension_penalty,
            0.0,
            81.0,
        )

    def _is_blowoff_watch(self, candidate, observation_score: float) -> bool:
        return bool(candidate.migration_large_sniper) and (
            observation_score < self.breakout_min_observation_score_pumpswap
            or float(candidate.price_change_m5 or 0.0) >= self.blowoff_watch_min_price_change_m5_pumpswap
        )

    def _is_direct_pool_scalp_audit_candidate(self, candidate, metrics: dict) -> bool:
        if not self._is_accepted_pumpswap_direct_pool_scalp_source(candidate):
            return False
        age_seconds = self._migration_age_seconds(candidate)
        if (
            age_seconds < self.direct_pool_scalp_audit_min_age_seconds_pumpswap
            or age_seconds > PUMPSWAP_DIRECT_SCALP_SIGNAL_WINDOW_SECONDS
        ):
            return False
        if not self._passes_direct_pool_churn_quality_gate(candidate):
            return False

        liq_usd = self._candidate_liquidity_usd(candidate)
        if liq_usd < self.direct_pool_scalp_audit_min_liq_usd_pumpswap:
            return False
        peak_liq = float(candidate.initial_liquidity_usd or 0.0)
        if peak_liq >= 20_000.0 and liq_usd < (peak_liq * 0.85):
            return False

        price_change_m1 = float(candidate.price_change_m1 or 0.0)
        if price_change_m1 < self.direct_pool_scalp_audit_min_price_change_m1_pumpswap:
            return False
        if (
            float(candidate.price_change_m5 or 0.0)
            < self.direct_pool_scalp_audit_min_price_change_m5_pumpswap
        ):
            return False

        activity = self._direct_pool_effective_activity(candidate)
        m5_buys = int(activity["buy_count"])
        m5_sells = int(activity["sell_count"])
        if int(activity["total_count"]) < self.direct_pool_scalp_audit_min_total_trades_pumpswap:
            return False
        if m5_buys < self.direct_pool_scalp_audit_min_m5_buys_pumpswap:
            return False
        if (
            float(activity["buy_pressure_ratio"])
            < self.direct_pool_scalp_audit_min_buy_pressure_ratio_pumpswap
        ):
            return False

        if float(candidate.volume_m5 or 0.0) < self.direct_pool_scalp_audit_min_tape_volume_m5_usd_pumpswap:
            return False
        if (
            float(metrics.get("buy_volume_share") or 0.0)
            < self.direct_pool_scalp_audit_min_buy_volume_share_pumpswap
            and float(metrics.get("buy_sell_volume_ratio") or 0.0)
            < self.direct_pool_scalp_audit_min_buy_sell_volume_ratio_pumpswap
        ):
            return False

        if self._direct_pool_requires_identity_gate(candidate):
            if int(candidate.m5_buyers or 0) < self.direct_pool_scalp_audit_min_m5_buyers_pumpswap:
                return False
            if (
                int(candidate.unique_traders_m5 or 0)
                < self.direct_pool_scalp_audit_min_unique_traders_pumpswap
            ):
                return False

        return True

    def _direct_pool_effective_activity(self, candidate) -> dict[str, float | int]:
        return shared_direct_pool_effective_activity(candidate)

    def _direct_pool_requires_identity_gate(self, candidate) -> bool:
        return shared_direct_pool_requires_identity_gate(candidate)

    def _is_accepted_pumpswap_direct_pool_scalp_source(self, candidate) -> bool:
        if not self._is_pumpswap_direct_pool_candidate(candidate):
            return False
        return source_detail_allows_direct_pool_scalp(candidate)

    def _passes_direct_pool_churn_quality_gate(self, candidate) -> bool:
        unique_traders_m5 = int(candidate.unique_traders_m5 or 0)
        if unique_traders_m5 <= 0:
            return True
        if (
            float(candidate.same_signer_flip_ratio or 0.0)
            > self.direct_pool_max_same_signer_flip_ratio_pumpswap
        ):
            return False
        if (
            float(candidate.two_sided_signer_ratio or 0.0)
            > self.direct_pool_max_two_sided_signer_ratio_pumpswap
        ):
            return False
        if (
            float(candidate.top_wallet_share_estimate or 0.0)
            > self.direct_pool_max_top_signer_trade_share_pumpswap
        ):
            return False
        return True

    def _denylisted_identity_match(self, record, snapshot: dict):
        candidate = record.candidate
        if not self._is_denylisted_identity_scope(candidate):
            return None
        candidate_match = denylisted_candidate_identity_match(candidate)
        if candidate_match is not None:
            return candidate_match
        return denylisted_market_identity_match(snapshot, mint=candidate.mint)

    def _is_denylisted_identity_scope(self, candidate) -> bool:
        if candidate.trade_venue == TradeVenue.RAYDIUM:
            return candidate.detection_mode == DetectionMode.DIRECT_POOL
        return (
            candidate.trade_venue == TradeVenue.PUMPSWAP
            and candidate.detection_mode == DetectionMode.GRADUATION
        )

    def _direct_pool_churn_penalty(self, candidate) -> float:
        unique_traders_m5 = int(candidate.unique_traders_m5 or 0)
        if unique_traders_m5 <= 0:
            return 0.0
        penalty = (
            8.0 * norm(float(candidate.two_sided_signer_ratio or 0.0), 0.10, 0.40)
            + 10.0 * norm(float(candidate.same_signer_flip_ratio or 0.0), 0.05, 0.25)
            + 8.0 * norm(float(candidate.top_wallet_share_estimate or 0.0), 0.15, 0.45)
        )
        return clamp(penalty, 0.0, 20.0)

    def _candidate_liquidity_usd(self, candidate) -> float:
        current = float(candidate.current_liquidity_usd or 0.0)
        if current > 0.0:
            return current
        return float(candidate.initial_liquidity_usd or 0.0)

    def _update_liquidity_tracking(self, record) -> None:
        current_liq = self._candidate_liquidity_usd(record.candidate)
        if current_liq <= 0.0:
            return
        history = list(record.liq_usd_history or [])
        previous_liq = float(history[-1]) if history else None
        record.tracking_prev_liq_usd = previous_liq
        if previous_liq is not None:
            trend = evaluate_ratio_trend(
                previous=previous_liq,
                current=current_liq,
                build_threshold=1.05,
                hold_threshold=0.97,
                fade_threshold=0.93,
                existing_build_streak=int(record.tracking_liq_build_streak or 0),
                existing_hold_streak=int(getattr(record, "tracking_liq_hold_streak", 0) or 0),
                existing_fade_streak=int(record.tracking_liq_fade_streak or 0),
            )
            record.tracking_liq_build_streak = trend.build_streak
            record.tracking_liq_hold_streak = trend.hold_streak
            record.tracking_liq_fade_streak = trend.fade_streak
        history.append(current_liq)
        record.liq_usd_history = history[-5:]
        if current_liq > float(record.tracking_peak_liq_usd or 0.0):
            record.tracking_peak_liq_usd = current_liq

    def _update_price_tracking(self, record) -> None:
        current_price = float(record.candidate.current_price_usd or 0.0)
        if current_price <= 0.0:
            return

        history = []
        for point in list(record.price_usd_history or []):
            if not isinstance(point, dict):
                continue
            ts = float(point.get("ts", 0.0) or 0.0)
            prior_price = float(point.get("price_usd", 0.0) or 0.0)
            if ts <= 0.0 or prior_price <= 0.0:
                continue
            history.append({"ts": ts, "price_usd": prior_price})

        record.tracking_prev_price_usd = (
            float(history[-1].get("price_usd", 0.0)) if history else None
        )
        observed_at = time.time()
        if history and abs(float(history[-1].get("ts", 0.0)) - observed_at) < 1e-6:
            history[-1]["price_usd"] = current_price
        else:
            history.append({"ts": observed_at, "price_usd": current_price})
        record.price_usd_history = history[-36:]

    def _has_building_vendor_flow(self, record) -> bool:
        return (
            max(
                int(record.tracking_liq_build_streak or 0),
                int(getattr(record, "tracking_liq_hold_streak", 0) or 0),
            )
            >= 1
            and (
                max(
                    int(getattr(record, "tracking_volume_build_streak", 0) or 0),
                    int(getattr(record, "tracking_volume_hold_streak", 0) or 0),
                )
                >= 1
                or max(
                    int(getattr(record, "tracking_buys_build_streak", 0) or 0),
                    int(getattr(record, "tracking_buys_hold_streak", 0) or 0),
                )
                >= 1
            )
        )

    def _update_flow_tracking(self, record) -> None:
        current_volume = float(record.candidate.volume_m5 or 0.0)
        if current_volume > 0.0:
            volume_history = list(getattr(record, "volume_m5_history", []) or [])
            previous_volume = float(volume_history[-1]) if volume_history else None
            if previous_volume is not None:
                trend = evaluate_ratio_trend(
                    previous=previous_volume,
                    current=current_volume,
                    build_threshold=1.08,
                    hold_threshold=0.90,
                    fade_threshold=0.82,
                    existing_build_streak=int(getattr(record, "tracking_volume_build_streak", 0) or 0),
                    existing_hold_streak=int(getattr(record, "tracking_volume_hold_streak", 0) or 0),
                    existing_fade_streak=0,
                )
                record.tracking_volume_build_streak = trend.build_streak
                record.tracking_volume_hold_streak = trend.hold_streak
            volume_history.append(current_volume)
            record.volume_m5_history = volume_history[-5:]
        current_buys = int(record.candidate.m5_buys or 0)
        if current_buys > 0:
            buys_history = list(getattr(record, "m5_buys_history", []) or [])
            previous_buys = int(buys_history[-1]) if buys_history else None
            if previous_buys is not None:
                trend = evaluate_buys_trend(
                    previous=previous_buys,
                    current=current_buys,
                    existing_build_streak=int(getattr(record, "tracking_buys_build_streak", 0) or 0),
                    existing_hold_streak=int(getattr(record, "tracking_buys_hold_streak", 0) or 0),
                    existing_fade_streak=0,
                )
                record.tracking_buys_build_streak = trend.build_streak
                record.tracking_buys_hold_streak = trend.hold_streak
            buys_history.append(current_buys)
            record.m5_buys_history = buys_history[-5:]

    def _is_blowoff_recovery(self, candidate, recovery_score: float) -> bool:
        return (
            recovery_score >= self.blowoff_recovery_min_score_pumpswap
            and float(candidate.buy_pressure_ratio or 0.0) >= self.blowoff_recovery_min_buy_pressure_ratio_pumpswap
            and float(candidate.buyer_breadth_ratio or 0.0)
            >= self.blowoff_recovery_min_buyer_breadth_ratio_pumpswap
            and float(candidate.volume_acceleration or 0.0)
            >= self.blowoff_recovery_min_volume_acceleration_pumpswap
        )
