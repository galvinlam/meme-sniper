"""Hotlist momentum worker — periodic batch scoring of active hotlist tokens."""

import asyncio
import time
from typing import Optional

import structlog
from solders.pubkey import Pubkey
from solana.rpc.async_api import AsyncClient

from src.domain.candidate_factory import canonical_pool_address
from src.services.hotlist_store import (
    HOTLIST_DEAD_TOKEN_LIQUIDITY_USD,
    HotlistStore,
    HotlistEntry,
    HotlistStatus,
)
from src.domain.models import DetectionMode, TradeVenue
from src.infrastructure.dexscreener_client import DexScreenerClient
from src.infrastructure.geckoterminal_client import GeckoTerminalClient
from src.services.market_snapshot_service import MarketSnapshotRequest, MarketSnapshotService
from src.services.pumpswap_grad_signal_model import (
    PumpSwapGradSignalModelInput,
    evaluate_pumpswap_grad_signal_model,
)
from src.services.signal_archetypes import evaluate_shadow_archetypes
from src.services.pubsub import EventBus
from src.domain.events import TradeSignalEvent
from src.services.market_phase import compute_market_phase, compute_unified_conviction
from src.services.market_window_inference import infer_sustained_volume_windows
from src.services.hotlist_state_machine import (
    HotlistStateTransitionInput as HotlistLifecycleTransitionInput,
    evaluate_hotlist_retreat_transition,
)
from src.services.screening_decision_engine import (
    ScreeningDecisionEngine,
    ScreeningGateSnapshot,
)
from src.services.screening_lane_policies import (
    RaydiumDirectPolicyEvaluator,
    RaydiumDirectPolicyInput,
)
from src.services.hotlist_signal_gate_evaluator import (
    HotlistCurrentTapeGateInput,
    HotlistSignalCycleGateInput,
    HotlistSignalLiquidityGateInput,
    evaluate_current_tape_gate,
    evaluate_signal_cycle_gate,
    evaluate_signal_liquidity_gate,
)
from src.services.pumpswap_state_machine import (
    PumpSwapStateTransitionInput,
    evaluate_pumpswap_active_transition,
    evaluate_pumpswap_retreat_transition,
)
from src.services.pumpswap_tape_store import PumpSwapTapeStore
from src.services.recent_price_tape import evaluate_recent_price_pullback
from src.services.token_identity_policy import denylisted_market_identity_match

logger = structlog.get_logger(__name__)

PUMPSWAP_DIRECT_RESOLVED_SAFETY_BONUS = 3.0
PUMPSWAP_DIRECT_MAX_SIGNAL_AGE_SECONDS = 300.0
PUMPSWAP_GRAD_EARLY_FLOW_WINDOW_SECONDS = 3600.0
PUMPSWAP_GRAD_MAX_SIGNAL_AGE_SECONDS = 3600.0
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_LIQUIDITY_USD = 17_000.0
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_VOLUME_CONFIRMATION_USD = 20_000.0
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_VOLUME_M5_USD = 15_000.0
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_VOLUME_LIQUIDITY_RATIO = 0.75
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_M5_BUYS = 1_000
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_BUY_PRESSURE_RATIO = 0.74
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_PRICE_CHANGE_M5 = 1.0
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MAX_PRICE_CHANGE_M5 = 85.0
PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_PRICE_CHANGE_M1 = -15.0
PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_LIQUIDITY_USD = 35_000.0
PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_VOLUME_CONFIRMATION_USD = 20_000.0
PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_VOLUME_M5_USD = 12_000.0
PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_M5_BUYS = 450
PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_BUY_PRESSURE_RATIO = 0.58
PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MAX_M5_PULLBACK = -10.0
PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MAX_M1_PULLBACK = -5.0
PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_LIQUIDITY_USD = 25_000.0
PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_VOLUME_M5_USD = 45_000.0
PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_M5_BUYS = 250
PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_BUY_PRESSURE_RATIO = 0.48
PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_PRICE_CHANGE_M5 = 25.0


def _clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value between min and max."""
    return max(min_val, min(value, max_val))


def _floatish(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _intish(value) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


class HotlistMomentumWorker:
    """
    Periodic batch scoring of all active hotlist tokens.

    Every `interval_seconds`:
    1. Load all active HotlistEntry from HotlistStore
    2. Batch primary hotlist market-data fetch for the selected mints
    3. Compute conviction for each token on a 0-100 scale
    4. Fire TradeSignalEvent at conviction >= threshold
    5. Expire on trend reversal or max cycles
    """

    def __init__(
        self,
        hotlist_store: HotlistStore,
        market_client: GeckoTerminalClient,
        event_bus: EventBus,
        fallback_client: Optional[DexScreenerClient] = None,
        market_snapshot_service: MarketSnapshotService | None = None,
        tape_store: Optional[PumpSwapTapeStore] = None,
        rpc: Optional[AsyncClient] = None,
        interval_seconds: float = 30.0,
        pumpswap_cached_snapshot_max_age_seconds: float = 600.0,
        stale_market_data_expiry_seconds: float = 1800.0,
        direct_pool_stale_market_data_expiry_seconds: float = 600.0,
        signal_threshold: float = 75.0,
        max_cycles: int = 120,
        w_liq: float = 10.0,
        w_buy: float = 30.0,
        w_buyer_breadth: float = 25.0,
        w_vol: float = 30.0,
        w_boost: float = 5.0,
        liq_threshold: float = 100_000.0,
        buyer_breadth_target: float = 0.30,
        churn_penalty_max: float = 20.0,
        no_context_w_liq: float = 20.0,
        no_context_w_buy: float = 20.0,
        no_context_w_buyer_breadth: float = 30.0,
        no_context_w_vol: float = 30.0,
        no_context_quality_bonus: float = 5.0,
        no_context_quality_min_liq_usd: float = 40_000.0,
        no_context_quality_min_volume_m5_usd: float = 20_000.0,
        no_context_quality_min_m5_buyers: int = 75,
        no_context_quality_min_buyer_breadth: float = 0.35,
        no_context_blowoff_penalty_max: float = 15.0,
        no_context_blowoff_price_change_m5: float = 500.0,
        no_context_blowoff_buy_pressure_max: float = 0.70,
        no_context_blowoff_buyer_breadth_max: float = 0.65,
        no_context_blowoff_block_price_change_m5: float = 500.0,
        no_context_blowoff_block_m5_buys: int = 120,
        no_context_blowoff_block_m5_buyers: int = 90,
        no_context_blowoff_block_buy_pressure_ratio: float = 0.80,
        no_context_blowoff_block_buyer_breadth_ratio: float = 0.55,
        no_context_blowoff_block_volume_over_liq_ratio: float = 0.60,
        no_context_persistence_threshold: float = 70.0,
        no_context_persistence_cycles: int = 2,
        no_context_persistence_min_signal_cycles: int = 6,
        no_context_persistence_min_maturity_score: float = 60.0,
        signal_min_liq_usd: float = 20_000.0,
        signal_min_m5_buys: int = 10,
        signal_min_m5_buyers: int = 8,
        signal_min_volume_m5_usd: float = 1_000.0,
        signal_min_m5_buys_no_context: int = 12,
        signal_min_m5_buyers_no_context: int = 8,
        signal_min_volume_m5_usd_no_context: float = 1_500.0,
        signal_min_cycles_no_context_pumpswap: int = 4,
        dead_flow_min_cycles: int = 6,
        dead_flow_max_price_change_m5: float = 1.5,
        dead_flow_max_price_change_m15: float = 5.0,
        dead_flow_max_volume_m5_over_liq_ratio: float = 0.10,
        dead_flow_max_volume_m15_over_liq_ratio: float = 0.40,
        dead_flow_max_volume_acceleration: float = 0.85,
        dead_flow_max_maturity_delta: float = 0.0,
        dead_token_low_liq_checks_no_context_pumpswap: int = 6,
        dead_token_low_liq_grace_seconds_no_context_pumpswap: float = 600.0,
        late_continuation_min_liq_usd: float = 25_000.0,
        late_continuation_min_volume_m15_usd: float = 15_000.0,
        late_continuation_min_maturity_score: float = 50.0,
        late_continuation_min_buy_pressure_ratio: float = 0.60,
        late_continuation_min_buyer_breadth_ratio: float = 0.46,
        late_continuation_min_maturity_delta: float = 0.0,
        late_continuation_min_cycles: int = 2,
        late_continuation_base_conviction_floor: float = 76.0,
        late_continuation_strong_conviction_floor: float = 80.0,
        late_continuation_strong_liq_usd: float = 40_000.0,
        late_continuation_strong_volume_m15_usd: float = 30_000.0,
        pumpswap_grad_floor_min_buy_pressure_ratio: float = 0.58,
        pumpswap_grad_floor_min_momentum_score: float = 40.0,
        pumpswap_grad_floor_min_price_change_m5: float = 5.0,
        pumpswap_grad_standard_floor_min_liq_usd: float = 35_000.0,
        pumpswap_grad_standard_floor_min_buyer_breadth_ratio: float = 0.50,
        pumpswap_grad_standard_floor_min_maturity_score: float = 60.0,
        pumpswap_grad_strong_floor_min_buy_pressure_ratio: float = 0.60,
        pumpswap_grad_strong_floor_min_buyer_breadth_ratio: float = 0.50,
        pumpswap_grad_burst_price_change_m5: float = 80.0,
        pumpswap_grad_burst_max_volume_m15_over_m5_ratio: float = 1.2,
        pumpswap_grad_burst_max_cycle_count: int = 10,
        direct_pool_min_liq_usd: float = 20_000.0,
        direct_pool_min_persistence_cycles: int = 2,
        direct_pool_min_buyer_breadth_ratio: float = 0.30,
        direct_pool_min_volume_m15_over_m5_ratio: float = 1.0,
        direct_pool_min_volume_m5_usd: float = 10_000.0,
        direct_pool_min_volume_m15_usd: float = 30_000.0,
        direct_pool_min_m5_buys: int = 70,
        direct_pool_min_m5_buyers: int = 35,
        direct_pool_min_buy_pressure_ratio: float = 0.64,
        direct_pool_min_momentum_score: float = 60.0,
        direct_pool_min_volume_acceleration: float = 0.85,
        direct_pool_grind_min_volume_m5_usd: float = 6_000.0,
        direct_pool_grind_min_volume_m15_usd: float = 30_000.0,
        direct_pool_grind_min_m5_buys: int = 50,
        direct_pool_grind_min_m5_buyers: int = 30,
        direct_pool_grind_min_buy_pressure_ratio: float = 0.68,
        direct_pool_grind_min_buyer_breadth_ratio: float = 0.34,
        direct_pool_grind_min_momentum_score: float = 55.0,
        direct_pool_grind_min_volume_acceleration: float = 0.55,
        direct_pool_grind_max_negative_price_change_m5: float = -2.0,
        direct_pool_max_two_sided_signer_ratio: float = 0.35,
        direct_pool_max_same_signer_flip_ratio: float = 0.18,
        direct_pool_max_top_signer_trade_share: float = 0.30,
        raydium_direct_min_age_seconds: float = 300.0,
        raydium_direct_max_age_seconds: float = 0.0,
        raydium_direct_min_liq_usd: float = 40_000.0,
        raydium_direct_min_maturity_score: float = 55.0,
        raydium_direct_min_persistence_cycles: int = 4,
        raydium_direct_min_buyer_breadth_ratio: float = 0.28,
        raydium_direct_min_volume_m15_over_m5_ratio: float = 2.2,
        raydium_direct_max_volume_m15_over_m5_ratio: float = 8.0,
        raydium_direct_min_volume_confirmation_usd: float = 60_000.0,
        raydium_direct_min_m5_buys: int = 45,
        raydium_direct_min_m5_buyers: int = 35,
        raydium_direct_min_m5_total_trades: int = 90,
        raydium_direct_min_buy_pressure_ratio: float = 0.50,
        raydium_direct_min_momentum_score: float = 42.0,
        raydium_direct_min_volume_acceleration: float = 0.0,
        raydium_direct_min_price_change_m5: float = 0.5,
        raydium_direct_min_price_change_m15: float = 0.0,
        raydium_direct_max_price_change_m15: float = 25.0,
        raydium_direct_max_price_change_m5_share_of_m15: float = 0.35,
        raydium_direct_max_price_change_m5: float = 12.0,
        raydium_direct_steady_climb_window_seconds: float = 600.0,
        raydium_direct_steady_climb_max_negative_price_change_m1: float = -1.0,
        direct_pool_sellability_max_failures: int = 3,
        direct_pool_sellability_min_base_raw: int = 1,
        graduated_before_screening_bonus: float = 7.0,
        graduated_before_screening_bonus_cycles: int = 3,
        priority_refresh_count: int = 30,
        background_refresh_count: int = 20,
        background_refresh_period: int = 3,
        pumpswap_grad_min_watch_seconds: float = 900.0,
        pumpswap_grad_early_spike_max_age_seconds: float = 1800.0,
        pumpswap_grad_max_cycles: int = 360,
        pumpswap_grad_reactivation_min_conviction: float = 40.0,
        pumpswap_grad_reactivation_min_maturity_score: float = 45.0,
        pumpswap_grad_reactivation_min_volume_m15_usd: float = 15_000.0,
        pumpswap_grad_reactivation_min_buyer_breadth_ratio: float = 0.35,
        pumpswap_grad_reactivation_min_maturity_delta: float = 4.0,
        pumpswap_grad_broad_continuation_bonus: float = 4.0,
        pumpswap_grad_flow_continuation_bonus_max: float = 12.0,
        pumpswap_gap_hold_min_gap_ratio: float = 4.0,
        pumpswap_gap_hold_min_samples: int = 5,
        pumpswap_gap_hold_min_hold_streak: int = 3,
        pumpswap_gap_hold_min_liq_usd: float = 30_000.0,
        pumpswap_gap_hold_min_volume_confirmation_usd: float = 80_000.0,
        pumpswap_gap_hold_min_buy_pressure_ratio: float = 0.70,
        pumpswap_gap_hold_min_buyer_breadth_ratio: float = 0.70,
        pumpswap_gap_hold_min_momentum_score: float = 56.0,
        pumpswap_gap_hold_min_structure_score: float = 78.0,
        pumpswap_gap_hold_min_maturity_score: float = 55.0,
        pumpswap_gap_hold_min_extension_from_gap: float = 1.08,
        pumpswap_gap_hold_max_extension_from_gap: float = 1.35,
        pumpswap_gap_hold_spent_extension_from_gap: float = 1.45,
        pumpswap_gap_hold_min_post_gap_retention: float = 0.94,
        pumpswap_grad_zero_liq_warmup_seconds: float = 300.0,
        dormant_cold_after_seconds: float = 900.0,
        raydium_direct_screening_max_cycles: int = 90,
        raydium_direct_max_cycles: int = 360,
        tradeability_min_liq_usd: float = 10_000.0,
        tradeability_min_volume_m5_usd: float = 10_000.0,
        tradeability_min_m5_buyers: int = 35,
        tradeability_min_buy_pressure_ratio: float = 0.58,
        tradeability_min_buyer_breadth_ratio: float = 0.28,
        tradeability_floor_min_score: float = 68.0,
        tradeability_floor_max_score: float = 80.0,
        tradeability_floor_min_price_change_m5: float = 4.0,
        tradeability_floor_max_price_change_m5: float = 35.0,
        tradeability_floor_maturity_ceiling: float = 60.0,
        tradeability_floor_min_maturity_score: float = 55.0,
        tradeability_floor_eligibility_min_buy_pressure_ratio: float = 0.70,
        tradeability_floor_eligibility_min_volume_acceleration: float = 0.9,
        tradeability_floor_eligibility_min_maturity_delta: float = 3.0,
        tradeability_floor_min_momentum_score: float = 60.0,
        tradeability_floor_min_structure_score: float = 60.0,
        tradeability_floor_max_uplift: float = 0.0,
        mature_tradeability_floor: float = 0.0,
        signal_current_tape_min_momentum_score: float = 45.0,
        signal_current_tape_min_structure_score: float = 55.0,
        premium_current_tape_min_momentum_score: float = 52.0,
        premium_current_tape_min_structure_score: float = 60.0,
        broad_continuation_signal_threshold: float = 74.0,
        broad_continuation_min_momentum_score: float = 60.0,
        broad_continuation_min_volume_acceleration: float = 0.90,
        broad_continuation_min_buy_pressure_ratio: float = 0.68,
        broad_continuation_min_buyer_breadth_ratio: float = 0.60,
        broad_sponsorship_signal_threshold: float = 68.0,
        broad_sponsorship_min_momentum_score: float = 60.0,
        broad_sponsorship_min_volume_acceleration: float = 0.50,
        broad_sponsorship_min_buy_pressure_ratio: float = 0.76,
        broad_sponsorship_min_buyer_breadth_ratio: float = 0.66,
        broad_sponsorship_min_maturity_score: float = 52.0,
        broad_sponsorship_min_volume_m15_usd: float = 60_000.0,
        broad_sponsorship_max_negative_price_change_m5: float = -2.5,
        broad_sponsorship_bonus_max: float = 8.0,
        broad_continuation_min_liq_usd_no_context: float = 27_000.0,
        broad_continuation_min_volume_confirmation_usd_no_context: float = 80_000.0,
        broad_continuation_min_hold_streak_no_context: int = 2,
        broad_sponsorship_min_liq_usd_no_context: float = 25_000.0,
        broad_sponsorship_min_volume_confirmation_usd_no_context: float = 80_000.0,
        broad_sponsorship_min_hold_streak_no_context: int = 2,
        early_breakout_min_conviction: float = 72.0,
        early_breakout_min_shadow_breakout_score: float = 78.0,
        early_breakout_min_momentum_score: float = 68.0,
        early_breakout_min_buy_pressure_ratio: float = 0.82,
        early_breakout_min_buyer_breadth_ratio: float = 0.70,
        early_breakout_min_maturity_score: float = 65.0,
        early_breakout_max_price_change_m5: float = 20.0,
        pre_spike_fast_min_liq_usd: float = 24_000.0,
        pre_spike_fast_min_volume_confirmation_usd: float = 45_000.0,
        pre_spike_fast_min_m5_buys: int = 220,
        pre_spike_fast_min_m5_buyers: int = 140,
        pre_spike_fast_min_buy_pressure_ratio: float = 0.74,
        pre_spike_fast_min_buyer_breadth_ratio: float = 0.66,
        pre_spike_fast_min_momentum_score: float = 60.0,
        pre_spike_fast_min_structure_score: float = 62.0,
        pre_spike_fast_min_volume_acceleration: float = 0.85,
        pre_spike_fast_min_price_change_m5: float = 4.0,
        pre_spike_fast_max_price_change_m5: float = 18.0,
        pre_spike_fast_max_price_change_m15: float = 20.0,
        pumpswap_second_leg_min_liq_usd: float = 24_000.0,
        pumpswap_second_leg_min_volume_confirmation_usd: float = 50_000.0,
        pumpswap_second_leg_min_volume_liquidity_ratio: float = 1.50,
        pumpswap_second_leg_min_m5_buys: int = 450,
        pumpswap_second_leg_min_buy_pressure_ratio: float = 0.58,
        pumpswap_second_leg_min_price_change_m1: float = 8.0,
        pumpswap_second_leg_min_price_change_m5: float = 5.0,
        pumpswap_second_leg_max_price_change_m5: float = 85.0,
        pumpswap_second_leg_min_conviction: float = 64.0,
        pumpswap_second_leg_min_momentum_score: float = 32.0,
        pumpswap_second_leg_min_structure_score: float = 50.0,
        pumpswap_second_leg_high_liquidity_usd: float = 60_000.0,
        pumpswap_second_leg_high_liquidity_min_volume_confirmation_usd: float = 65_000.0,
        pumpswap_second_leg_high_liquidity_min_m5_buys: int = 400,
        momentum_signal_min_momentum_score: float = 55.0,
        momentum_signal_min_volume_acceleration: float = 0.90,
        momentum_signal_min_buy_pressure_ratio: float = 0.62,
        momentum_signal_min_buyer_breadth_ratio: float = 0.45,
        momentum_signal_min_maturity_score: float = 45.0,
        momentum_signal_min_maturity_delta: float = 0.0,
        standard_continuation_max_price_change_m5_for_late_entry: float = 25.0,
        ascending_m1_volume_min_step_ratio: float = 0.10,
        ascending_m1_volume_min_volume_m5_usd: float = 8_000.0,
        ascending_m1_volume_min_m5_buys: int = 90,
        ascending_m1_volume_min_m5_buyers: int = 75,
        ascending_m1_volume_min_buy_pressure_ratio: float = 0.60,
        ascending_m1_volume_min_buyer_breadth_ratio: float = 0.45,
        ascending_m1_volume_max_price_change_m5: float = 30.0,
        ascending_m1_volume_fast_track_conviction_gap: float = 2.0,
        m1_volume_cliff_collapse_ratio: float = 0.10,
        m1_volume_cliff_persistence_buckets: int = 2,
        m1_volume_cliff_lookback_buckets: int = 3,
        m1_volume_cliff_min_peak_volume_usd: float = 8_000.0,
        arming_tradeability_min_score: float = 70.0,
        arming_conviction_min: float = 62.0,
        arming_refresh_slots: int = 12,
        market_cache_max_age_seconds: float = 45.0,
        enable_pumpswap_direct_signal_emission: bool = False,
        enable_raydium_direct_signal_emission: bool = False,
    ):
        self.hotlist_store = hotlist_store
        self.market_client = market_client
        self.fallback_client = fallback_client
        self.market_snapshot_service = market_snapshot_service
        self.tape_store = tape_store
        self.rpc = rpc
        self.event_bus = event_bus
        self.screening_decision_engine = ScreeningDecisionEngine()
        self.raydium_direct_policy_evaluator = RaydiumDirectPolicyEvaluator()
        self.interval_seconds = interval_seconds
        self.signal_threshold = signal_threshold
        self.max_cycles = max_cycles
        self.w_liq = w_liq
        self.w_buy = w_buy
        self.w_buyer_breadth = w_buyer_breadth
        self.w_vol = w_vol
        self.w_boost = w_boost
        self.liq_threshold = liq_threshold
        self.buyer_breadth_target = buyer_breadth_target
        self.churn_penalty_max = churn_penalty_max
        self.no_context_w_liq = no_context_w_liq
        self.no_context_w_buy = no_context_w_buy
        self.no_context_w_buyer_breadth = no_context_w_buyer_breadth
        self.no_context_w_vol = no_context_w_vol
        self.no_context_quality_bonus = no_context_quality_bonus
        self.no_context_quality_min_liq_usd = no_context_quality_min_liq_usd
        self.no_context_quality_min_volume_m5_usd = no_context_quality_min_volume_m5_usd
        self.no_context_quality_min_m5_buyers = no_context_quality_min_m5_buyers
        self.no_context_quality_min_buyer_breadth = no_context_quality_min_buyer_breadth
        self.no_context_blowoff_penalty_max = no_context_blowoff_penalty_max
        self.no_context_blowoff_price_change_m5 = no_context_blowoff_price_change_m5
        self.no_context_blowoff_buy_pressure_max = no_context_blowoff_buy_pressure_max
        self.no_context_blowoff_buyer_breadth_max = no_context_blowoff_buyer_breadth_max
        self.no_context_blowoff_block_price_change_m5 = no_context_blowoff_block_price_change_m5
        self.no_context_blowoff_block_m5_buys = max(1, int(no_context_blowoff_block_m5_buys))
        self.no_context_blowoff_block_m5_buyers = max(1, int(no_context_blowoff_block_m5_buyers))
        self.no_context_blowoff_block_buy_pressure_ratio = no_context_blowoff_block_buy_pressure_ratio
        self.no_context_blowoff_block_buyer_breadth_ratio = (
            no_context_blowoff_block_buyer_breadth_ratio
        )
        self.no_context_blowoff_block_volume_over_liq_ratio = (
            no_context_blowoff_block_volume_over_liq_ratio
        )
        self.no_context_persistence_threshold = no_context_persistence_threshold
        self.no_context_persistence_cycles = max(1, no_context_persistence_cycles)
        self.no_context_persistence_min_signal_cycles = max(
            1, int(no_context_persistence_min_signal_cycles)
        )
        self.no_context_persistence_min_maturity_score = (
            no_context_persistence_min_maturity_score
        )
        self.signal_min_liq_usd = signal_min_liq_usd
        self.signal_min_m5_buys = signal_min_m5_buys
        self.signal_min_m5_buyers = signal_min_m5_buyers
        self.signal_min_volume_m5_usd = signal_min_volume_m5_usd
        self.signal_min_m5_buys_no_context = signal_min_m5_buys_no_context
        self.signal_min_m5_buyers_no_context = signal_min_m5_buyers_no_context
        self.signal_min_volume_m5_usd_no_context = signal_min_volume_m5_usd_no_context
        self.signal_min_cycles_no_context_pumpswap = max(1, signal_min_cycles_no_context_pumpswap)
        self.dead_flow_min_cycles = max(1, int(dead_flow_min_cycles))
        self.dead_flow_max_price_change_m5 = float(dead_flow_max_price_change_m5)
        self.dead_flow_max_price_change_m15 = float(dead_flow_max_price_change_m15)
        self.dead_flow_max_volume_m5_over_liq_ratio = max(
            0.0, float(dead_flow_max_volume_m5_over_liq_ratio)
        )
        self.dead_flow_max_volume_m15_over_liq_ratio = max(
            0.0, float(dead_flow_max_volume_m15_over_liq_ratio)
        )
        self.dead_flow_max_volume_acceleration = float(dead_flow_max_volume_acceleration)
        self.dead_flow_max_maturity_delta = float(dead_flow_max_maturity_delta)
        self.dead_token_low_liq_checks_no_context_pumpswap = max(
            1, dead_token_low_liq_checks_no_context_pumpswap
        )
        self.dead_token_low_liq_grace_seconds_no_context_pumpswap = max(
            0.0, dead_token_low_liq_grace_seconds_no_context_pumpswap
        )
        self.late_continuation_min_liq_usd = late_continuation_min_liq_usd
        self.late_continuation_min_volume_m15_usd = late_continuation_min_volume_m15_usd
        self.late_continuation_min_maturity_score = late_continuation_min_maturity_score
        self.late_continuation_min_buy_pressure_ratio = late_continuation_min_buy_pressure_ratio
        self.late_continuation_min_buyer_breadth_ratio = late_continuation_min_buyer_breadth_ratio
        self.late_continuation_min_maturity_delta = late_continuation_min_maturity_delta
        self.late_continuation_min_cycles = max(1, late_continuation_min_cycles)
        self.late_continuation_base_conviction_floor = late_continuation_base_conviction_floor
        self.late_continuation_strong_conviction_floor = late_continuation_strong_conviction_floor
        self.late_continuation_strong_liq_usd = late_continuation_strong_liq_usd
        self.late_continuation_strong_volume_m15_usd = late_continuation_strong_volume_m15_usd
        self.pumpswap_grad_floor_min_buy_pressure_ratio = (
            pumpswap_grad_floor_min_buy_pressure_ratio
        )
        self.pumpswap_grad_floor_min_momentum_score = pumpswap_grad_floor_min_momentum_score
        self.pumpswap_grad_floor_min_price_change_m5 = pumpswap_grad_floor_min_price_change_m5
        self.pumpswap_grad_standard_floor_min_liq_usd = (
            pumpswap_grad_standard_floor_min_liq_usd
        )
        self.pumpswap_grad_standard_floor_min_buyer_breadth_ratio = (
            pumpswap_grad_standard_floor_min_buyer_breadth_ratio
        )
        self.pumpswap_grad_standard_floor_min_maturity_score = (
            pumpswap_grad_standard_floor_min_maturity_score
        )
        self.pumpswap_grad_strong_floor_min_buy_pressure_ratio = (
            pumpswap_grad_strong_floor_min_buy_pressure_ratio
        )
        self.pumpswap_grad_strong_floor_min_buyer_breadth_ratio = (
            pumpswap_grad_strong_floor_min_buyer_breadth_ratio
        )
        self.pumpswap_grad_burst_price_change_m5 = pumpswap_grad_burst_price_change_m5
        self.pumpswap_grad_burst_max_volume_m15_over_m5_ratio = (
            pumpswap_grad_burst_max_volume_m15_over_m5_ratio
        )
        self.pumpswap_grad_burst_max_cycle_count = max(1, pumpswap_grad_burst_max_cycle_count)
        self.direct_pool_min_liq_usd = direct_pool_min_liq_usd
        self.direct_pool_min_persistence_cycles = max(1, direct_pool_min_persistence_cycles)
        self.direct_pool_min_buyer_breadth_ratio = direct_pool_min_buyer_breadth_ratio
        self.direct_pool_min_volume_m15_over_m5_ratio = direct_pool_min_volume_m15_over_m5_ratio
        self.direct_pool_min_volume_m5_usd = direct_pool_min_volume_m5_usd
        self.direct_pool_min_volume_m15_usd = direct_pool_min_volume_m15_usd
        self.direct_pool_min_m5_buys = max(1, direct_pool_min_m5_buys)
        self.direct_pool_min_m5_buyers = max(1, direct_pool_min_m5_buyers)
        self.direct_pool_min_buy_pressure_ratio = direct_pool_min_buy_pressure_ratio
        self.direct_pool_min_momentum_score = direct_pool_min_momentum_score
        self.direct_pool_min_volume_acceleration = direct_pool_min_volume_acceleration
        self.direct_pool_grind_min_volume_m5_usd = direct_pool_grind_min_volume_m5_usd
        self.direct_pool_grind_min_volume_m15_usd = direct_pool_grind_min_volume_m15_usd
        self.direct_pool_grind_min_m5_buys = max(1, direct_pool_grind_min_m5_buys)
        self.direct_pool_grind_min_m5_buyers = max(1, direct_pool_grind_min_m5_buyers)
        self.direct_pool_grind_min_buy_pressure_ratio = direct_pool_grind_min_buy_pressure_ratio
        self.direct_pool_grind_min_buyer_breadth_ratio = direct_pool_grind_min_buyer_breadth_ratio
        self.direct_pool_grind_min_momentum_score = direct_pool_grind_min_momentum_score
        self.direct_pool_grind_min_volume_acceleration = direct_pool_grind_min_volume_acceleration
        self.direct_pool_grind_max_negative_price_change_m5 = (
            direct_pool_grind_max_negative_price_change_m5
        )
        self.direct_pool_max_two_sided_signer_ratio = direct_pool_max_two_sided_signer_ratio
        self.direct_pool_max_same_signer_flip_ratio = direct_pool_max_same_signer_flip_ratio
        self.direct_pool_max_top_signer_trade_share = direct_pool_max_top_signer_trade_share
        self.raydium_direct_min_age_seconds = max(0.0, float(raydium_direct_min_age_seconds))
        self.raydium_direct_max_age_seconds = max(0.0, float(raydium_direct_max_age_seconds))
        self.raydium_direct_min_liq_usd = raydium_direct_min_liq_usd
        self.raydium_direct_min_maturity_score = raydium_direct_min_maturity_score
        self.raydium_direct_min_persistence_cycles = max(1, int(raydium_direct_min_persistence_cycles))
        self.raydium_direct_min_buyer_breadth_ratio = raydium_direct_min_buyer_breadth_ratio
        self.raydium_direct_min_volume_m15_over_m5_ratio = raydium_direct_min_volume_m15_over_m5_ratio
        self.raydium_direct_max_volume_m15_over_m5_ratio = raydium_direct_max_volume_m15_over_m5_ratio
        self.raydium_direct_min_volume_confirmation_usd = raydium_direct_min_volume_confirmation_usd
        self.raydium_direct_min_m5_buys = max(1, int(raydium_direct_min_m5_buys))
        self.raydium_direct_min_m5_buyers = max(1, int(raydium_direct_min_m5_buyers))
        self.raydium_direct_min_m5_total_trades = max(1, int(raydium_direct_min_m5_total_trades))
        self.raydium_direct_min_buy_pressure_ratio = raydium_direct_min_buy_pressure_ratio
        self.raydium_direct_min_momentum_score = raydium_direct_min_momentum_score
        self.raydium_direct_min_volume_acceleration = raydium_direct_min_volume_acceleration
        self.raydium_direct_min_price_change_m5 = raydium_direct_min_price_change_m5
        self.raydium_direct_min_price_change_m15 = raydium_direct_min_price_change_m15
        self.raydium_direct_max_price_change_m15 = raydium_direct_max_price_change_m15
        self.raydium_direct_max_price_change_m5_share_of_m15 = raydium_direct_max_price_change_m5_share_of_m15
        self.raydium_direct_max_price_change_m5 = raydium_direct_max_price_change_m5
        self.raydium_direct_steady_climb_window_seconds = max(
            0.0, float(raydium_direct_steady_climb_window_seconds)
        )
        self.raydium_direct_steady_climb_max_negative_price_change_m1 = float(
            raydium_direct_steady_climb_max_negative_price_change_m1
        )
        self.direct_pool_sellability_max_failures = max(1, direct_pool_sellability_max_failures)
        self.direct_pool_sellability_min_base_raw = max(1, int(direct_pool_sellability_min_base_raw))
        self.graduated_before_screening_bonus = graduated_before_screening_bonus
        self.graduated_before_screening_bonus_cycles = max(1, graduated_before_screening_bonus_cycles)
        self.priority_refresh_count = priority_refresh_count
        self.background_refresh_count = background_refresh_count
        self.background_refresh_period = max(1, background_refresh_period)
        self.pumpswap_grad_min_watch_seconds = max(0.0, pumpswap_grad_min_watch_seconds)
        self.pumpswap_grad_early_spike_max_age_seconds = max(
            0.0, pumpswap_grad_early_spike_max_age_seconds
        )
        self.pumpswap_grad_max_cycles = max(1, pumpswap_grad_max_cycles)
        self.pumpswap_grad_reactivation_min_conviction = (
            pumpswap_grad_reactivation_min_conviction
        )
        self.pumpswap_grad_reactivation_min_maturity_score = (
            pumpswap_grad_reactivation_min_maturity_score
        )
        self.pumpswap_grad_reactivation_min_volume_m15_usd = (
            pumpswap_grad_reactivation_min_volume_m15_usd
        )
        self.pumpswap_grad_reactivation_min_buyer_breadth_ratio = (
            pumpswap_grad_reactivation_min_buyer_breadth_ratio
        )
        self.pumpswap_grad_reactivation_min_maturity_delta = (
            pumpswap_grad_reactivation_min_maturity_delta
        )
        self.pumpswap_grad_broad_continuation_bonus = max(
            0.0, pumpswap_grad_broad_continuation_bonus
        )
        self.pumpswap_grad_flow_continuation_bonus_max = max(
            0.0, pumpswap_grad_flow_continuation_bonus_max
        )
        self.pumpswap_gap_hold_min_gap_ratio = max(
            1.0, float(pumpswap_gap_hold_min_gap_ratio)
        )
        self.pumpswap_gap_hold_min_samples = max(
            3, int(pumpswap_gap_hold_min_samples)
        )
        self.pumpswap_gap_hold_min_hold_streak = max(
            1, int(pumpswap_gap_hold_min_hold_streak)
        )
        self.pumpswap_gap_hold_min_liq_usd = max(
            0.0, float(pumpswap_gap_hold_min_liq_usd)
        )
        self.pumpswap_gap_hold_min_volume_confirmation_usd = max(
            0.0, float(pumpswap_gap_hold_min_volume_confirmation_usd)
        )
        self.pumpswap_gap_hold_min_buy_pressure_ratio = max(
            0.0, float(pumpswap_gap_hold_min_buy_pressure_ratio)
        )
        self.pumpswap_gap_hold_min_buyer_breadth_ratio = max(
            0.0, float(pumpswap_gap_hold_min_buyer_breadth_ratio)
        )
        self.pumpswap_gap_hold_min_momentum_score = max(
            0.0, float(pumpswap_gap_hold_min_momentum_score)
        )
        self.pumpswap_gap_hold_min_structure_score = max(
            0.0, float(pumpswap_gap_hold_min_structure_score)
        )
        self.pumpswap_gap_hold_min_maturity_score = max(
            0.0, float(pumpswap_gap_hold_min_maturity_score)
        )
        self.pumpswap_gap_hold_min_extension_from_gap = max(
            1.0, float(pumpswap_gap_hold_min_extension_from_gap)
        )
        self.pumpswap_gap_hold_max_extension_from_gap = max(
            self.pumpswap_gap_hold_min_extension_from_gap,
            float(pumpswap_gap_hold_max_extension_from_gap),
        )
        self.pumpswap_gap_hold_spent_extension_from_gap = max(
            self.pumpswap_gap_hold_max_extension_from_gap,
            float(pumpswap_gap_hold_spent_extension_from_gap),
        )
        self.pumpswap_gap_hold_min_post_gap_retention = _clamp(
            float(pumpswap_gap_hold_min_post_gap_retention),
            0.0,
            1.0,
        )
        self.pumpswap_grad_zero_liq_warmup_seconds = max(
            0.0,
            float(pumpswap_grad_zero_liq_warmup_seconds),
        )
        self.dormant_cold_after_seconds = max(60.0, float(dormant_cold_after_seconds))
        self.raydium_direct_screening_max_cycles = max(
            1, int(raydium_direct_screening_max_cycles)
        )
        self.raydium_direct_max_cycles = max(
            self.raydium_direct_screening_max_cycles + 1,
            int(raydium_direct_max_cycles),
        )
        self.tradeability_min_liq_usd = tradeability_min_liq_usd
        self.tradeability_min_volume_m5_usd = tradeability_min_volume_m5_usd
        self.tradeability_min_m5_buyers = max(1, int(tradeability_min_m5_buyers))
        self.tradeability_min_buy_pressure_ratio = tradeability_min_buy_pressure_ratio
        self.tradeability_min_buyer_breadth_ratio = tradeability_min_buyer_breadth_ratio
        self.tradeability_floor_min_score = tradeability_floor_min_score
        self.tradeability_floor_max_score = tradeability_floor_max_score
        self.tradeability_floor_min_price_change_m5 = tradeability_floor_min_price_change_m5
        self.tradeability_floor_max_price_change_m5 = tradeability_floor_max_price_change_m5
        self.tradeability_floor_maturity_ceiling = tradeability_floor_maturity_ceiling
        self.tradeability_floor_min_maturity_score = tradeability_floor_min_maturity_score
        self.tradeability_floor_eligibility_min_buy_pressure_ratio = (
            tradeability_floor_eligibility_min_buy_pressure_ratio
        )
        self.tradeability_floor_eligibility_min_volume_acceleration = (
            tradeability_floor_eligibility_min_volume_acceleration
        )
        self.tradeability_floor_eligibility_min_maturity_delta = (
            tradeability_floor_eligibility_min_maturity_delta
        )
        self.tradeability_floor_min_momentum_score = tradeability_floor_min_momentum_score
        self.tradeability_floor_min_structure_score = tradeability_floor_min_structure_score
        self.tradeability_floor_max_uplift = max(0.0, tradeability_floor_max_uplift)
        self.mature_tradeability_floor = max(0.0, mature_tradeability_floor)
        self.signal_current_tape_min_momentum_score = signal_current_tape_min_momentum_score
        self.signal_current_tape_min_structure_score = signal_current_tape_min_structure_score
        self.premium_current_tape_min_momentum_score = premium_current_tape_min_momentum_score
        self.premium_current_tape_min_structure_score = premium_current_tape_min_structure_score
        self.broad_continuation_signal_threshold = broad_continuation_signal_threshold
        self.broad_continuation_min_momentum_score = broad_continuation_min_momentum_score
        self.broad_continuation_min_volume_acceleration = (
            broad_continuation_min_volume_acceleration
        )
        self.broad_continuation_min_buy_pressure_ratio = (
            broad_continuation_min_buy_pressure_ratio
        )
        self.broad_continuation_min_buyer_breadth_ratio = (
            broad_continuation_min_buyer_breadth_ratio
        )
        self.broad_sponsorship_signal_threshold = broad_sponsorship_signal_threshold
        self.broad_sponsorship_min_momentum_score = broad_sponsorship_min_momentum_score
        self.broad_sponsorship_min_volume_acceleration = (
            broad_sponsorship_min_volume_acceleration
        )
        self.broad_sponsorship_min_buy_pressure_ratio = (
            broad_sponsorship_min_buy_pressure_ratio
        )
        self.broad_sponsorship_min_buyer_breadth_ratio = (
            broad_sponsorship_min_buyer_breadth_ratio
        )
        self.broad_sponsorship_min_maturity_score = (
            broad_sponsorship_min_maturity_score
        )
        self.broad_sponsorship_min_volume_m15_usd = (
            broad_sponsorship_min_volume_m15_usd
        )
        self.broad_sponsorship_max_negative_price_change_m5 = (
            broad_sponsorship_max_negative_price_change_m5
        )
        self.broad_sponsorship_bonus_max = max(0.0, broad_sponsorship_bonus_max)
        self.broad_continuation_min_liq_usd_no_context = max(
            0.0, broad_continuation_min_liq_usd_no_context
        )
        self.broad_continuation_min_volume_confirmation_usd_no_context = max(
            0.0, broad_continuation_min_volume_confirmation_usd_no_context
        )
        self.broad_continuation_min_hold_streak_no_context = max(
            1, int(broad_continuation_min_hold_streak_no_context)
        )
        self.broad_sponsorship_min_liq_usd_no_context = max(
            0.0, broad_sponsorship_min_liq_usd_no_context
        )
        self.broad_sponsorship_min_volume_confirmation_usd_no_context = max(
            0.0, broad_sponsorship_min_volume_confirmation_usd_no_context
        )
        self.broad_sponsorship_min_hold_streak_no_context = max(
            1, int(broad_sponsorship_min_hold_streak_no_context)
        )
        self.early_breakout_min_conviction = early_breakout_min_conviction
        self.early_breakout_min_shadow_breakout_score = (
            early_breakout_min_shadow_breakout_score
        )
        self.early_breakout_min_momentum_score = early_breakout_min_momentum_score
        self.early_breakout_min_buy_pressure_ratio = (
            early_breakout_min_buy_pressure_ratio
        )
        self.early_breakout_min_buyer_breadth_ratio = (
            early_breakout_min_buyer_breadth_ratio
        )
        self.early_breakout_min_maturity_score = early_breakout_min_maturity_score
        self.early_breakout_max_price_change_m5 = early_breakout_max_price_change_m5
        self.pre_spike_fast_min_liq_usd = pre_spike_fast_min_liq_usd
        self.pre_spike_fast_min_volume_confirmation_usd = (
            pre_spike_fast_min_volume_confirmation_usd
        )
        self.pre_spike_fast_min_m5_buys = pre_spike_fast_min_m5_buys
        self.pre_spike_fast_min_m5_buyers = pre_spike_fast_min_m5_buyers
        self.pre_spike_fast_min_buy_pressure_ratio = (
            pre_spike_fast_min_buy_pressure_ratio
        )
        self.pre_spike_fast_min_buyer_breadth_ratio = (
            pre_spike_fast_min_buyer_breadth_ratio
        )
        self.pre_spike_fast_min_momentum_score = pre_spike_fast_min_momentum_score
        self.pre_spike_fast_min_structure_score = pre_spike_fast_min_structure_score
        self.pre_spike_fast_min_volume_acceleration = (
            pre_spike_fast_min_volume_acceleration
        )
        self.pre_spike_fast_min_price_change_m5 = pre_spike_fast_min_price_change_m5
        self.pre_spike_fast_max_price_change_m5 = pre_spike_fast_max_price_change_m5
        self.pre_spike_fast_max_price_change_m15 = pre_spike_fast_max_price_change_m15
        self.pumpswap_second_leg_min_liq_usd = pumpswap_second_leg_min_liq_usd
        self.pumpswap_second_leg_min_volume_confirmation_usd = (
            pumpswap_second_leg_min_volume_confirmation_usd
        )
        self.pumpswap_second_leg_min_volume_liquidity_ratio = (
            pumpswap_second_leg_min_volume_liquidity_ratio
        )
        self.pumpswap_second_leg_min_m5_buys = pumpswap_second_leg_min_m5_buys
        self.pumpswap_second_leg_min_buy_pressure_ratio = (
            pumpswap_second_leg_min_buy_pressure_ratio
        )
        self.pumpswap_second_leg_min_price_change_m1 = (
            pumpswap_second_leg_min_price_change_m1
        )
        self.pumpswap_second_leg_min_price_change_m5 = (
            pumpswap_second_leg_min_price_change_m5
        )
        self.pumpswap_second_leg_max_price_change_m5 = (
            pumpswap_second_leg_max_price_change_m5
        )
        self.pumpswap_second_leg_min_conviction = pumpswap_second_leg_min_conviction
        self.pumpswap_second_leg_min_momentum_score = (
            pumpswap_second_leg_min_momentum_score
        )
        self.pumpswap_second_leg_min_structure_score = (
            pumpswap_second_leg_min_structure_score
        )
        self.pumpswap_second_leg_high_liquidity_usd = (
            pumpswap_second_leg_high_liquidity_usd
        )
        self.pumpswap_second_leg_high_liquidity_min_volume_confirmation_usd = (
            pumpswap_second_leg_high_liquidity_min_volume_confirmation_usd
        )
        self.pumpswap_second_leg_high_liquidity_min_m5_buys = max(
            1, int(pumpswap_second_leg_high_liquidity_min_m5_buys)
        )
        self.momentum_signal_min_momentum_score = momentum_signal_min_momentum_score
        self.momentum_signal_min_volume_acceleration = (
            momentum_signal_min_volume_acceleration
        )
        self.momentum_signal_min_buy_pressure_ratio = (
            momentum_signal_min_buy_pressure_ratio
        )
        self.momentum_signal_min_buyer_breadth_ratio = (
            momentum_signal_min_buyer_breadth_ratio
        )
        self.momentum_signal_min_maturity_score = momentum_signal_min_maturity_score
        self.momentum_signal_min_maturity_delta = momentum_signal_min_maturity_delta
        self.standard_continuation_max_price_change_m5_for_late_entry = (
            standard_continuation_max_price_change_m5_for_late_entry
        )
        self.ascending_m1_volume_min_step_ratio = max(0.0, ascending_m1_volume_min_step_ratio)
        self.ascending_m1_volume_min_volume_m5_usd = ascending_m1_volume_min_volume_m5_usd
        self.ascending_m1_volume_min_m5_buys = max(1, int(ascending_m1_volume_min_m5_buys))
        self.ascending_m1_volume_min_m5_buyers = max(1, int(ascending_m1_volume_min_m5_buyers))
        self.ascending_m1_volume_min_buy_pressure_ratio = (
            ascending_m1_volume_min_buy_pressure_ratio
        )
        self.ascending_m1_volume_min_buyer_breadth_ratio = (
            ascending_m1_volume_min_buyer_breadth_ratio
        )
        self.ascending_m1_volume_max_price_change_m5 = ascending_m1_volume_max_price_change_m5
        self.ascending_m1_volume_fast_track_conviction_gap = max(
            0.0, ascending_m1_volume_fast_track_conviction_gap
        )
        self.m1_volume_cliff_collapse_ratio = _clamp(
            float(m1_volume_cliff_collapse_ratio), 0.0, 1.0
        )
        self.m1_volume_cliff_persistence_buckets = max(
            1, int(m1_volume_cliff_persistence_buckets)
        )
        self.m1_volume_cliff_lookback_buckets = max(1, int(m1_volume_cliff_lookback_buckets))
        self.m1_volume_cliff_min_peak_volume_usd = max(
            0.0, float(m1_volume_cliff_min_peak_volume_usd)
        )
        self.arming_tradeability_min_score = arming_tradeability_min_score
        self.arming_conviction_min = arming_conviction_min
        self.arming_refresh_slots = max(0, int(arming_refresh_slots))
        self.market_cache_max_age_seconds = max(0.0, market_cache_max_age_seconds)
        self.enable_pumpswap_direct_signal_emission = bool(
            enable_pumpswap_direct_signal_emission
        )
        self.enable_raydium_direct_signal_emission = bool(
            enable_raydium_direct_signal_emission
        )
        self.pumpswap_cached_snapshot_max_age_seconds = max(
            self.market_cache_max_age_seconds,
            pumpswap_cached_snapshot_max_age_seconds,
        )
        self.stale_market_data_expiry_seconds = max(
            self.market_cache_max_age_seconds,
            float(stale_market_data_expiry_seconds),
        )
        self.direct_pool_stale_market_data_expiry_seconds = max(
            self.market_cache_max_age_seconds,
            float(direct_pool_stale_market_data_expiry_seconds),
        )
        self._running = False
        self._cycle_number = 0

    async def start(self) -> None:
        """Run scoring loop until stop() called. Never raises."""
        self._running = True
        logger.info("hotlist_momentum_worker_started", interval=self.interval_seconds)
        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("hotlist_momentum_cycle_error", error=str(e))
            await asyncio.sleep(self.interval_seconds)

    async def stop(self) -> None:
        """Stop the worker."""
        self._running = False
        logger.info("hotlist_momentum_worker_stopped")

    async def _run_cycle(self) -> None:
        """
        One full scoring cycle. Steps:
        1. Get all active entries from hotlist_store
        2. If empty, return early
        3. Batch market-data fetch for the selected mints
        4. For each entry: compute conviction, update store, signal if threshold met
        Log: logger.info("conviction_cycle_complete", total=N, signaled=N, expired=N, errors=N, elapsed_ms=...)
        """
        start_time = time.monotonic()

        # Step 1: Get all active entries
        entries = await self.hotlist_store.get_all_monitoring()

        # Step 2: Early return if empty
        if not entries:
            logger.debug("conviction_cycle_empty_hotlist")
            return

        total = len(entries)
        signaled = 0
        expired = 0
        evicted = 0
        errors = 0
        skipped = 0

        try:
            refresh_entries = self._select_entries_for_refresh(entries)
            skipped = total - len(refresh_entries)
            market_data_map = await self._fetch_market_data(refresh_entries)

            # Process each entry
            for entry in refresh_entries:
                try:
                    dex_data = market_data_map.get(entry.mint, {})
                    identity_match = self._denylisted_identity_match(entry, dex_data)
                    if identity_match is not None:
                        await self.hotlist_store.mark_discarded(
                            entry.mint,
                            identity_match.reason,
                        )
                        logger.info(
                            "hotlist_discarded_denylisted_identity",
                            mint=entry.mint,
                            source=entry.source,
                            source_detail=entry.source_detail,
                            trade_venue=entry.trade_venue.value,
                            detection_mode=entry.detection_mode.value,
                            matched_field=identity_match.field,
                            matched_value=identity_match.value,
                            market_data_source=dex_data.get("_market_data_source"),
                        )
                        continue
                    stale_market_data_expired, stale_market_data_context = (
                        self._should_expire_stale_market_data(
                            entry=entry,
                            market_data=dex_data,
                            now=time.time(),
                        )
                    )
                    if stale_market_data_expired:
                        await self.hotlist_store.mark_expired(entry.mint)
                        evicted += 1
                        logger.info(
                            "hotlist_expired_stale_market_data",
                            mint=entry.mint,
                            source=entry.source,
                            source_detail=entry.source_detail,
                            trade_venue=entry.trade_venue.value,
                            detection_mode=entry.detection_mode.value,
                            **stale_market_data_context,
                        )
                        continue
                    await self._maybe_backfill_pool_address(entry, dex_data)
                    await self._cache_gecko_snapshot(entry, dex_data)
                    conviction, components = self._compute_conviction_detailed(entry, dex_data)
                    if (
                        bool(components.get("_market_data_unusable", False))
                        and not self._should_check_direct_pool_sellability(entry)
                    ):
                        logger.debug(
                            "hotlist_market_data_unusable_skipped",
                            mint=entry.mint,
                            source=entry.source,
                            source_detail=entry.source_detail,
                            trade_venue=entry.trade_venue.value,
                            detection_mode=entry.detection_mode.value,
                        )
                        continue
                    new_history = entry.conviction_history + [conviction]
                    next_cycle_count = entry.cycle_count + 1
                    conviction, components, maturity_score, maturity_delta = (
                        self._finalize_conviction_and_components(
                            entry=entry,
                            conviction=conviction,
                            components=components,
                            next_cycle_count=next_cycle_count,
                        )
                    )
                    components = self._merge_pumpswap_market_structure_components(
                        entry=entry,
                        market_data=dex_data,
                        components=components,
                    )
                    observed_at = float(
                        dex_data.get("updated_at")
                        or entry.cached_gecko_snapshot_updated_at
                        or time.time()
                    )
                    m1_volume_buckets = self._build_m1_volume_buckets(
                        entry=entry,
                        observed_at=observed_at,
                        components=components,
                    )
                    (
                        ascending_m1_volume_persistence,
                        ascending_m1_volume_context,
                    ) = self._evaluate_ascending_m1_volume_persistence(
                        components=components,
                        m1_volume_buckets=m1_volume_buckets,
                        observed_at=observed_at,
                    )
                    ascending_m1_volume_fast_track = self._passes_ascending_m1_volume_fast_track(
                        entry=entry,
                        conviction=conviction,
                        components=components,
                        ascending_m1_volume_persistence=ascending_m1_volume_persistence,
                    )
                    components["ascending_m1_volume_persistence"] = (
                        ascending_m1_volume_persistence
                    )
                    components["ascending_m1_volume_fast_track"] = ascending_m1_volume_fast_track
                    if ascending_m1_volume_context:
                        components.update(ascending_m1_volume_context)
                    m1_volume_cliff, m1_volume_cliff_context = self._detect_m1_volume_cliff(
                        m1_volume_buckets=m1_volume_buckets,
                        observed_at=observed_at,
                    )
                    components["m1_volume_cliff"] = m1_volume_cliff
                    if m1_volume_cliff_context:
                        components.update(m1_volume_cliff_context)
                    liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
                    liq_known = components.get("liq_known")
                    if liq_known is None:
                        liq_known = liq_usd > 0.0
                    live_activity_despite_zero_liq = self._has_live_activity_despite_zero_liquidity(
                        entry=entry,
                        components=components,
                    )
                    if live_activity_despite_zero_liq:
                        await self.hotlist_store.reset_dead_token_liquidity_tracking(
                            entry.mint,
                            context="hotlist_momentum_refresh_live_activity_override",
                        )
                    if (
                        liq_known
                        and liq_usd < HOTLIST_DEAD_TOKEN_LIQUIDITY_USD
                        and not bool(components.get("liquidity_warmup_active", False))
                        and not live_activity_despite_zero_liq
                    ):
                        if await self.hotlist_store.handle_dead_token_liquidity(
                            entry.mint,
                            liquidity_usd=liq_usd,
                            context="hotlist_momentum_refresh",
                        ):
                            evicted += 1
                        continue
                    logger.debug(
                        "hotlist_conviction_scored",
                        mint=entry.mint,
                        conviction=round(conviction, 4),
                        cycles=next_cycle_count,
                        **components,
                    )

                    early_dump_no_recovery, early_dump_context = self._passes_early_dump_no_recovery_gate(
                        entry=entry,
                        components=components,
                        next_cycle_count=next_cycle_count,
                    )
                    if early_dump_no_recovery:
                        await self.hotlist_store.mark_discarded(entry.mint, "early_dump_no_recovery")
                        logger.info(
                            "hotlist_discarded_early_dump_no_recovery",
                            mint=entry.mint,
                            conviction=round(conviction, 4),
                            source=entry.source,
                            cycle_count=next_cycle_count,
                            **early_dump_context,
                        )
                        continue

                    if (
                        entry.status == HotlistStatus.DORMANT
                        and self._should_reactivate_entry(
                            entry=entry,
                            conviction=conviction,
                            components=components,
                            next_cycle_count=next_cycle_count,
                        )
                    ):
                        await self.hotlist_store.reactivate(entry.mint)
                        entry.status = HotlistStatus.ACTIVE
                        logger.info(
                            "hotlist_reactivated_entry",
                            mint=entry.mint,
                            trade_venue=entry.trade_venue.value,
                            detection_mode=entry.detection_mode.value,
                            cycle_count=next_cycle_count,
                            conviction=round(conviction, 4),
                            maturity_score=round(maturity_score, 4),
                            volume_m15=round(float(components.get("volume_m15", 0.0)), 2),
                        )

                    # Update conviction in store
                    await self.hotlist_store.update_conviction(
                        entry.mint,
                        conviction,
                        new_history,
                        momentum_score=float(components.get("momentum_score", 0.0)),
                        structure_score=float(components.get("structure_score", 0.0)),
                        maturity_score=maturity_score,
                        tradeability_score=float(components.get("tradeability_score", 0.0)),
                        maturity_delta=maturity_delta,
                        maturity_phase=str(components.get("maturity_phase", "noise")),
                        signal_stage=str(components.get("signal_stage", "screening")),
                        m1_volume_buckets=m1_volume_buckets,
                        ascending_m1_volume_persistence=ascending_m1_volume_persistence,
                        ascending_m1_volume_fast_track=ascending_m1_volume_fast_track,
                        new_buyers_ratio=float(components.get("new_buyers_ratio", 0.0)),
                        top_wallet_share_estimate=float(
                            components.get("top_wallet_share_estimate", 0.0)
                        ),
                        liq_usd=(
                            float(components.get("liq_usd", 0.0) or 0.0)
                            if (
                                bool(components.get("liq_known", False))
                                or float(components.get("liq_usd", 0.0) or 0.0) > 0.0
                            )
                            else None
                        ),
                        volume_m5=(
                            float(components.get("volume_m5", 0.0) or 0.0)
                            if float(components.get("volume_m5", 0.0) or 0.0) > 0.0
                            else None
                        ),
                        m5_buys=(
                            int(components.get("m5_buys", 0) or 0)
                            if int(components.get("m5_buys", 0) or 0) > 0
                            else None
                        ),
                        price_usd=(
                            float(components.get("price_usd", 0.0) or 0.0)
                            if float(components.get("price_usd", 0.0) or 0.0) > 0.0
                            else None
                        ),
                        price_observed_at=observed_at,
                    )
                    if self._is_pumpswap_grad(entry) and entry.status != HotlistStatus.DORMANT:
                        await self._sync_pumpswap_active_lifecycle(
                            entry=entry,
                            components=components,
                        )

                    retention_cold_reason = self._retention_cold_reason(
                        entry=entry,
                        components=components,
                        next_cycle_count=next_cycle_count,
                        now=time.time(),
                    )
                    if retention_cold_reason:
                        await self.hotlist_store.mark_cold(entry.mint, retention_cold_reason)
                        logger.info(
                            "hotlist_cold_retention_timeout",
                            mint=entry.mint,
                            status=(
                                entry.status.value
                                if hasattr(entry.status, "value")
                                else str(entry.status)
                            ),
                            trade_venue=entry.trade_venue.value,
                            detection_mode=entry.detection_mode.value,
                            signal_stage=str(
                                components.get("signal_stage")
                                or getattr(entry, "signal_stage", None)
                                or "screening"
                            ),
                            cycle_count=next_cycle_count,
                            reason=retention_cold_reason,
                        )
                        continue

                    flow_dead, flow_dead_context = self._passes_dead_flow_dormancy_gate(
                        entry=entry,
                        conviction=conviction,
                        components=components,
                        next_cycle_count=next_cycle_count,
                    )
                    if flow_dead:
                        if entry.status != HotlistStatus.DORMANT:
                            await self.hotlist_store.mark_dormant(entry.mint)
                            entry.status = HotlistStatus.DORMANT
                            if self._is_pumpswap_grad(entry):
                                await self.hotlist_store.set_lifecycle_state(
                                    entry.mint,
                                    lifecycle_state="screening",
                                    reason="screening:dead_flow",
                                    extra={
                                        "recommended_lane": components.get("pumpswap_grad_recommended_lane"),
                                        "signal_stage": components.get("signal_stage"),
                                    },
                                )
                            else:
                                await self._sync_entry_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    reason_override="screening:dead_flow",
                                )
                            logger.info(
                                "hotlist_dormant_dead_flow",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycle_count=next_cycle_count,
                                **flow_dead_context,
                            )
                        else:
                            logger.debug(
                                "hotlist_dormant_dead_flow_retained",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycle_count=next_cycle_count,
                                **flow_dead_context,
                            )
                        continue

                    sellability_context = {}
                    if self._should_check_direct_pool_sellability(entry):
                        sellability_result = await self._check_direct_pool_sellability(entry)
                        sellability_context = await self._apply_sellability_result(
                            entry, sellability_result
                        )

                    # Check if already signaled
                    is_sig = await self.hotlist_store.is_signaled(entry.mint)
                    (
                        passes_signal_liquidity_gate,
                        signal_liquidity_context,
                    ) = self._passes_signal_liquidity_gate(
                        entry=entry,
                        conviction=conviction,
                        components=components,
                    )
                    passes_signal_sample_gates, signal_gate_context = self._passes_signal_sample_gates(
                        entry=entry,
                        components=components,
                    )
                    passes_signal_cycle_gate, cycle_gate_context = self._passes_signal_cycle_gate(
                        entry=entry,
                        next_cycle_count=next_cycle_count,
                    )
                    passes_signal_maturity_gate, maturity_gate_context = self._passes_signal_maturity_gate(
                        entry=entry,
                        components=components,
                    )
                    passes_blowoff_chase_gate, blowoff_chase_context = (
                        self._passes_no_context_blowoff_chase_gate(
                            entry=entry,
                            components=components,
                        )
                    )
                    passes_signal_current_tape_gate, current_tape_gate_context = (
                        self._passes_signal_current_tape_gate(
                            entry=entry,
                            components=components,
                        )
                    )
                    passes_broad_continuation_gate, broad_continuation_context = (
                        self._passes_broad_continuation_signal_gate(
                            entry=entry,
                            components=components,
                        )
                    )
                    (
                        passes_broad_sponsorship_gate,
                        broad_sponsorship_context,
                    ) = self._passes_broad_sponsorship_signal_gate(
                        entry=entry,
                        components=components,
                    )
                    (
                        passes_slow_continuation_timing_gate,
                        slow_continuation_timing_context,
                    ) = self._passes_slow_continuation_timing_gate(
                        entry=entry,
                        components=components,
                        effective_cycle_count=next_cycle_count,
                    )
                    passes_early_breakout_gate, _early_breakout_context = (
                        self._passes_early_breakout_signal_gate(
                            entry=entry,
                            conviction=conviction,
                            next_cycle_count=next_cycle_count,
                            components=components,
                        )
                    )
                    passes_momentum_signal_gate, momentum_signal_context = (
                        self._passes_momentum_signal_gate(
                            entry=entry,
                            components=components,
                        )
                    )
                    passes_live_recovery_gate, live_recovery_context = (
                        self._passes_pumpswap_grad_live_recovery_gate(
                            entry=entry,
                            conviction=conviction,
                            components=components,
                        )
                    )
                    (
                        passes_no_context_persistence_signal_gate,
                        no_context_persistence_signal_context,
                    ) = self._passes_no_context_persistence_signal_gate(
                        entry=entry,
                        next_cycle_count=next_cycle_count,
                        components=components,
                    )
                    blocks_extended_standard_continuation_entry, extension_policy_context = (
                        self._blocks_extended_standard_continuation_entry(
                            entry=entry,
                            components=components,
                        )
                    )
                    (
                        passes_tradeable_direct_signal_gate,
                        tradeable_direct_signal_context,
                    ) = self._passes_tradeable_direct_signal_gate(
                        entry=entry,
                        conviction=conviction,
                        components=components,
                    )
                    (
                        passes_tradeable_arming_promotion_gate,
                        tradeable_arming_promotion_context,
                    ) = self._passes_tradeable_arming_promotion_gate(
                        entry=entry,
                        conviction=conviction,
                        next_cycle_count=next_cycle_count,
                        components=components,
                        tradeable_direct_signal_context=tradeable_direct_signal_context,
                    )
                    passes_sellability_gate = True
                    if self._should_check_direct_pool_sellability(entry):
                        passes_sellability_gate = (
                            sellability_context.get("sellability_status") == "sellable"
                        )

                    early_pumpswap_grad_window = self._is_early_pumpswap_grad_window(entry)
                    direct_pool_signal_allowed = (
                        (
                            entry.trade_venue == TradeVenue.PUMPSWAP
                            and entry.detection_mode.value == "direct_pool"
                            and self.enable_pumpswap_direct_signal_emission
                        )
                        or (
                            entry.trade_venue == TradeVenue.RAYDIUM
                            and entry.detection_mode.value == "direct_pool"
                            and self.enable_raydium_direct_signal_emission
                        )
                        or entry.detection_mode.value != "direct_pool"
                    )
                    ready_to_fire_decision = self.screening_decision_engine.evaluate(
                        ScreeningGateSnapshot(
                            is_signaled=is_sig,
                            is_arming_stage=str(
                                components.get("signal_stage")
                                or getattr(entry, "signal_stage", None)
                                or "screening"
                            ) == "arming",
                            direct_pool_signal_allowed=direct_pool_signal_allowed,
                            passes_signal_liquidity_gate=passes_signal_liquidity_gate,
                            passes_signal_sample_gates=passes_signal_sample_gates,
                            passes_signal_current_tape_gate=passes_signal_current_tape_gate,
                            passes_slow_continuation_timing_gate=passes_slow_continuation_timing_gate,
                            passes_signal_maturity_gate=passes_signal_maturity_gate,
                            passes_broad_continuation_gate=passes_broad_continuation_gate,
                            passes_broad_sponsorship_gate=passes_broad_sponsorship_gate,
                            passes_early_breakout_gate=passes_early_breakout_gate,
                            passes_tradeable_arming_promotion_gate=passes_tradeable_arming_promotion_gate,
                            passes_blowoff_chase_gate=passes_blowoff_chase_gate,
                            passes_sellability_gate=passes_sellability_gate,
                            passes_signal_cycle_gate=passes_signal_cycle_gate,
                            early_pumpswap_grad_window=early_pumpswap_grad_window,
                            conviction=conviction,
                            signal_threshold=self.signal_threshold,
                            broad_continuation_signal_threshold=self.broad_continuation_signal_threshold,
                            broad_sponsorship_signal_threshold=self.broad_sponsorship_signal_threshold,
                            no_context_persistence_threshold=self.no_context_persistence_threshold,
                            passes_momentum_signal_gate=passes_momentum_signal_gate,
                            ascending_m1_volume_fast_track=ascending_m1_volume_fast_track,
                            blocks_extended_standard_continuation_entry=blocks_extended_standard_continuation_entry,
                            passes_live_recovery_gate=passes_live_recovery_gate,
                            is_pumpswap_grad=self._is_pumpswap_grad(entry),
                            pumpswap_model_should_fire=bool(
                                components.get("pumpswap_grad_should_fire", False)
                            ),
                            pumpswap_model_allows_arming_promotion=str(
                                components.get("pumpswap_grad_recommended_stage") or "screening"
                            ) in {"arming", "confirmed"},
                            pumpswap_model_hard_veto=bool(
                                components.get("pumpswap_grad_hard_fire_veto", False)
                            ),
                            is_no_context_pump_grad=self._is_no_context_pump_grad(entry),
                            passes_no_context_persistence_signal_gate=passes_no_context_persistence_signal_gate,
                            passes_no_context_persistence_trigger=self._passes_no_context_persistence_trigger(
                                new_history
                            ),
                            passes_tradeable_direct_signal_gate=passes_tradeable_direct_signal_gate,
                            direct_trigger_path=(
                                str(tradeable_direct_signal_context.get("direct_trigger_path") or "")
                                or None
                            ),
                            promotion_trigger_path=str(
                                tradeable_arming_promotion_context.get("promotion_trigger_path")
                                or "arming_promotion"
                            ),
                            lane=str(
                                tradeable_direct_signal_context.get("tradeable_signal_lane")
                                or tradeable_arming_promotion_context.get("tradeable_signal_lane")
                                or momentum_signal_context.get("signal_strategy_gate")
                                or ""
                            )
                            or None,
                            evidence={
                                "momentum_signal": momentum_signal_context,
                                "tradeable_direct": tradeable_direct_signal_context,
                                "tradeable_arming_promotion": tradeable_arming_promotion_context,
                                "current_tape": current_tape_gate_context,
                            },
                        )
                    )
                    trigger_path = ready_to_fire_decision.trigger_path
                    if trigger_path is not None:
                        ready_to_fire_reason = None
                        ready_to_fire_extra = None
                        if self._is_pumpswap_grad(entry):
                            lifecycle_transition = await self._sync_pumpswap_active_lifecycle(
                                entry=entry,
                                components=components,
                                trigger_path=trigger_path,
                            )
                            ready_to_fire_reason = lifecycle_transition.get("reason")
                            ready_to_fire_extra = lifecycle_transition.get("evidence")
                        if trigger_path.startswith("arming_"):
                            components["signal_stage_at_fire"] = str(
                                components.get("signal_stage")
                                or getattr(entry, "signal_stage", None)
                                or "screening"
                            )
                        direct_trigger_path = str(
                            tradeable_direct_signal_context.get("direct_trigger_path") or ""
                        )
                        if trigger_path in {
                            "live_recovery",
                            "threshold",
                            "arming_pre_spike_fast_momentum",
                            "arming_tradeable_spike_promotion",
                            "arming_runner_promotion",
                            "arming_decisive_participation_reclaim",
                            "arming_gap_and_hold_promotion",
                            "arming_reacceleration_promotion",
                        } or (direct_trigger_path and trigger_path == direct_trigger_path):
                            components["tradeable_signal_lane"] = (
                                tradeable_arming_promotion_context.get(
                                    "tradeable_signal_lane"
                                )
                                if trigger_path.startswith("arming_")
                                else tradeable_direct_signal_context.get(
                                    "tradeable_signal_lane"
                                )
                            )
                        await self._emit_trade_signal(
                            entry,
                            conviction,
                            components,
                            next_cycle_count,
                            trigger_path=trigger_path,
                            current_tape_gate_context=current_tape_gate_context,
                            ready_to_fire_reason=ready_to_fire_reason,
                            ready_to_fire_extra=ready_to_fire_extra,
                        )
                        signaled += 1
                    elif (
                        ready_to_fire_decision.blocked_reason
                        == "trade_signal_demoted_to_arming_tradeability_gate"
                    ):
                        promotion_log_context = {
                            "promotion_failures": list(
                                tradeable_arming_promotion_context.get("promotion_failures")
                                or []
                            ),
                            "promotion_trigger_path": tradeable_arming_promotion_context.get(
                                "promotion_trigger_path"
                            ),
                            "promotion_tradeable_signal_lane": tradeable_arming_promotion_context.get(
                                "tradeable_signal_lane"
                            ),
                            "promotion_gate_direct_signal_action": tradeable_arming_promotion_context.get(
                                "gate_direct_signal_action"
                            ),
                        }
                        logger.info(
                            "trade_signal_demoted_to_arming_tradeability_gate",
                            mint=entry.mint,
                            conviction=round(conviction, 4),
                            source=entry.source,
                            source_detail=entry.source_detail,
                            trade_venue=entry.trade_venue.value,
                            detection_mode=entry.detection_mode.value,
                            cycles=next_cycle_count,
                            **tradeable_direct_signal_context,
                            **promotion_log_context,
                        )
                    elif (
                        ready_to_fire_decision.blocked_reason
                        == "trade_signal_blocked_direct_pool_evaluation_only"
                    ):
                        evaluation_only_log_components = dict(components)
                        evaluation_only_log_components.pop("source_detail", None)
                        logger.info(
                            "trade_signal_blocked_direct_pool_evaluation_only",
                            mint=entry.mint,
                            conviction=round(conviction, 4),
                            source=entry.source,
                            source_detail=entry.source_detail,
                            trade_venue=entry.trade_venue.value,
                            detection_mode=entry.detection_mode.value,
                            cycles=next_cycle_count,
                            enable_pumpswap_direct_signal_emission=self.enable_pumpswap_direct_signal_emission,
                            enable_raydium_direct_signal_emission=self.enable_raydium_direct_signal_emission,
                            **evaluation_only_log_components,
                        )
                    # Decision: Log why a high-conviction name was still blocked
                    elif ready_to_fire_decision.blocked_reason and not is_sig:
                        if (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_liquidity_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_liquidity_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **signal_liquidity_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_sample_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_sample_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **signal_gate_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_cycle_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_cycle_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **cycle_gate_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_maturity_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_maturity_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **maturity_gate_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_current_tape_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_current_tape_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **current_tape_gate_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_continuation_timing_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_continuation_timing_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **slow_continuation_timing_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_momentum_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_momentum_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **momentum_signal_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_live_recovery_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_live_recovery_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **live_recovery_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_no_context_persistence_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_no_context_persistence_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **no_context_persistence_signal_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_extension_policy"
                        ):
                            logger.info(
                                "trade_signal_blocked_extension_policy",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **extension_policy_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "blowoff_chase_blocked"
                        ):
                            logger.info(
                                "blowoff_chase_blocked",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **blowoff_chase_context,
                                **components,
                            )
                        elif (
                            ready_to_fire_decision.blocked_reason
                            == "trade_signal_blocked_sellability_gate"
                        ):
                            logger.info(
                                "trade_signal_blocked_sellability_gate",
                                mint=entry.mint,
                                conviction=round(conviction, 4),
                                source=entry.source,
                                cycles=next_cycle_count,
                                **sellability_context,
                                **components,
                            )
                    # Decision: Expire on trend reversal
                    elif (
                        len(new_history) >= 3
                        and (new_history[-1] - new_history[0])
                        < -15.0
                        and next_cycle_count >= 6
                    ):
                        if self._is_pumpswap_grad(entry):
                            if self._passes_early_pumpswap_grad_flow_gate(
                                entry=entry,
                                conviction=conviction,
                                components=components,
                            ):
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_early_window",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m5=round(float(components.get("volume_m5", 0.0)), 2),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if self._passes_momentum_arming_gate(
                                entry=entry,
                                conviction=conviction,
                                components=components,
                            )[0]:
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_arming",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m15=round(float(components.get("volume_m15", 0.0)), 2),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if self._passes_pumpswap_grad_live_market_keepalive(
                                entry=entry,
                                components=components,
                            ):
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_live_market_keepalive",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m5=round(float(components.get("volume_m5", 0.0)), 2),
                                    liq_usd=round(float(components.get("liq_usd", 0.0)), 2),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if self._passes_pumpswap_grad_participation_watch_keepalive(
                                entry=entry,
                                components=components,
                            ):
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_participation_watch",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m5=round(float(components.get("volume_m5", 0.0)), 2),
                                    liq_usd=round(float(components.get("liq_usd", 0.0)), 2),
                                    m5_buys=int(components.get("m5_buys", 0) or 0),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if self._passes_pumpswap_grad_high_liq_participation_keepalive(
                                entry=entry,
                                components=components,
                            ):
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_high_liq_participation",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m5=round(float(components.get("volume_m5", 0.0)), 2),
                                    liq_usd=round(float(components.get("liq_usd", 0.0)), 2),
                                    m5_buys=int(components.get("m5_buys", 0) or 0),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if self._passes_pumpswap_grad_high_churn_breakout_keepalive(
                                entry=entry,
                                components=components,
                            ):
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_high_churn_breakout",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m5=round(float(components.get("volume_m5", 0.0)), 2),
                                    liq_usd=round(float(components.get("liq_usd", 0.0)), 2),
                                    m5_buys=int(components.get("m5_buys", 0) or 0),
                                    m5_sells=int(components.get("m5_sells", 0) or 0),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if self._passes_pumpswap_grad_arming_survivor_keepalive(
                                entry=entry,
                                components=components,
                            ):
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_arming_survivor",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m15=round(float(components.get("volume_m15", 0.0)), 2),
                                    liq_usd=round(float(components.get("liq_usd", 0.0)), 2),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if self._passes_pumpswap_grad_tradeable_window_keepalive(
                                entry=entry,
                                components=components,
                            ):
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_tradeable_window",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m5=round(float(components.get("volume_m5", 0.0)), 2),
                                    liq_usd=round(float(components.get("liq_usd", 0.0)), 2),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if self._passes_pumpswap_grad_strong_vendor_breakout_keepalive(
                                entry=entry,
                                components=components,
                            ):
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=True,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_pumpswap_grad_retained_strong_vendor_breakout",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                    conviction=round(conviction, 4),
                                    volume_m5=round(float(components.get("volume_m5", 0.0)), 2),
                                    liq_usd=round(float(components.get("liq_usd", 0.0)), 2),
                                    signal_stage=str(components.get("signal_stage", "screening")),
                                )
                                continue
                            if entry.status != HotlistStatus.DORMANT:
                                await self.hotlist_store.mark_dormant(entry.mint)
                                entry.status = HotlistStatus.DORMANT
                                await self._sync_pumpswap_retreat_lifecycle(
                                    entry=entry,
                                    components=components,
                                    keepalive_passed=False,
                                    trend_reversal=True,
                                )
                                logger.info(
                                    "hotlist_dormant_pumpswap_grad",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                )
                            else:
                                logger.debug(
                                    "hotlist_dormant_pumpswap_grad_retained",
                                    mint=entry.mint,
                                    cycle_count=next_cycle_count,
                                )
                        else:
                            await self.hotlist_store.mark_dormant(entry.mint)
                            entry.status = HotlistStatus.DORMANT
                            await self._sync_entry_retreat_lifecycle(
                                entry=entry,
                                components=components,
                                trend_reversal=True,
                            )
                            logger.info(
                                "hotlist_dormant_trend_reversal",
                                mint=entry.mint,
                                cycle_count=next_cycle_count,
                            )
                    # Decision: Expire at max cycles
                    elif next_cycle_count >= self._max_cycles_for_entry(entry):
                        if self._is_pumpswap_grad(entry):
                            await self._sync_pumpswap_retreat_lifecycle(
                                entry=entry,
                                components=components,
                                keepalive_passed=False,
                                max_cycles_reached=True,
                            )
                        else:
                            await self._sync_entry_retreat_lifecycle(
                                entry=entry,
                                components=components,
                                max_cycles_reached=True,
                            )
                        await self.hotlist_store.mark_cold(entry.mint, "max_cycles_reached")
                        logger.info(
                            "hotlist_cold_max_cycles",
                            mint=entry.mint,
                            cycle_count=next_cycle_count,
                        )

                except Exception as e:
                    logger.error(
                        "hotlist_process_one_error", mint=entry.mint, error=str(e)
                    )
                    errors += 1

        except Exception as e:
            logger.error("hotlist_cycle_market_error", error=str(e))
            errors = len(refresh_entries) if "refresh_entries" in locals() else total

        elapsed_ms = (time.monotonic() - start_time) * 1000
        logger.info(
            "conviction_cycle_complete",
            total=total,
            refreshed=total - skipped,
            skipped=skipped,
            signaled=signaled,
            expired=expired,
            evicted=evicted,
            errors=errors,
            elapsed_ms=round(elapsed_ms, 2),
        )
        self._cycle_number += 1

    def _compute_conviction_detailed(self, entry: HotlistEntry, dex_data: dict) -> tuple[float, dict]:
        """Score hotlist on a 0-100 scale using BP, VA, buyer breadth, liquidity, and pre-boost."""
        try:
            if not dex_data or not self._snapshot_has_usable_market_signal(dex_data):
                return 0.0, {"_market_data_unusable": True}
            metrics = self._market_metrics(dex_data, entry=entry)
            if bool(metrics.get("_market_data_unusable", False)):
                return 0.0, metrics
            inference_m5_buys = int(metrics.get("m5_buys", 0) or 0)
            inference_m5_sells = int(metrics.get("m5_sells", 0) or 0)
            inference_total_trades = inference_m5_buys + inference_m5_sells
            inference_buy_pressure_ratio = (
                inference_m5_buys / inference_total_trades
                if inference_total_trades > 0
                else float(metrics.get("buy_pressure_ratio", 0.0) or 0.0)
            )
            inferred_windows = infer_sustained_volume_windows(
                trade_venue=entry.trade_venue,
                detection_mode=entry.detection_mode,
                volume_m5=float(metrics.get("volume_m5", 0.0) or 0.0),
                volume_m15=float(metrics.get("volume_m15", 0.0) or 0.0),
                volume_m30=float(metrics.get("volume_m30", 0.0) or 0.0),
                m5_buys=inference_m5_buys,
                m5_sells=inference_m5_sells,
                buy_pressure_ratio=inference_buy_pressure_ratio,
                liq_hold_streak=int(getattr(entry, "tracking_liq_hold_streak", 0) or 0),
                volume_hold_streak=int(getattr(entry, "tracking_volume_hold_streak", 0) or 0),
                buys_hold_streak=int(getattr(entry, "tracking_buys_hold_streak", 0) or 0),
                liq_fade_streak=int(getattr(entry, "tracking_liq_fade_streak", 0) or 0),
                lower_high_streak=int(getattr(entry, "tracking_lower_high_streak", 0) or 0),
            )
            if inferred_windows.inferred:
                metrics["volume_m15"] = inferred_windows.volume_m15
                metrics["volume_m30"] = inferred_windows.volume_m30
                metrics["market_window_inference"] = inferred_windows.reason

            liq_usd = metrics["liq_usd"]
            liq_known = metrics["liq_known"]
            price_change_m5 = metrics["price_change_m5"]
            price_change_m15 = metrics["price_change_m15"]
            m5_buys = metrics["m5_buys"]
            m5_sells = metrics["m5_sells"]
            m5_buyers = metrics["m5_buyers"]
            m5_sellers = metrics["m5_sellers"]
            volume_m5 = metrics["volume_m5"]
            volume_m15 = metrics["volume_m15"]
            volume_m30 = metrics["volume_m30"]
            buy_volume_m5_usd = float(metrics.get("buy_volume_m5_usd", 0.0) or 0.0)
            sell_volume_m5_usd = float(metrics.get("sell_volume_m5_usd", 0.0) or 0.0)
            buy_sell_volume_ratio = float(metrics.get("buy_sell_volume_ratio", 0.0) or 0.0)
            if buy_sell_volume_ratio <= 0.0 and buy_volume_m5_usd > 0.0:
                buy_sell_volume_ratio = buy_volume_m5_usd / max(sell_volume_m5_usd, 1.0)
            liquidity_warmup_active = self._zero_liquidity_warmup_active(
                entry=entry,
                liq_usd=liq_usd,
                liq_known=liq_known,
            )
            effective_liq_usd = liq_usd
            if liquidity_warmup_active and liq_usd <= 0.0:
                liq_known = False
                effective_liq_usd = self.signal_min_liq_usd

            buyer_identity_available = bool(metrics.get("buyer_identity_available", False))
            total_trades = m5_buys + m5_sells
            total_participants = (m5_buyers + m5_sellers) if buyer_identity_available else 0
            trade_buy_pressure_ratio = (m5_buys / total_trades) if total_trades > 0 else 0.0
            participant_buy_pressure_ratio = (
                (m5_buyers / total_participants)
                if buyer_identity_available and total_participants > 0
                else trade_buy_pressure_ratio
            )
            buy_pressure_ratio = (trade_buy_pressure_ratio * 0.6) + (participant_buy_pressure_ratio * 0.4)

            volume_baseline = 0.0
            if volume_m15 > 0:
                volume_baseline = volume_m15 / 3.0
            elif volume_m30 > 0:
                volume_baseline = volume_m30 / 6.0

            if volume_baseline > 0:
                volume_acceleration = max(volume_m5 / max(volume_baseline, 1.0), 0.0)
                volume_accel_norm = _clamp((volume_acceleration - 1.0) / 2.0, 0.0, 1.0)
            else:
                volume_acceleration = 1.0 if volume_m5 > 0 else 0.0
                volume_accel_norm = 1.0 if volume_m5 > 0 else 0.0

            buyer_breadth_ratio = (
                (m5_buyers / total_participants)
                if buyer_identity_available and total_participants > 0
                else trade_buy_pressure_ratio
            )

            churn_penalty = 0.0
            if volume_acceleration > 1.5 and buyer_breadth_ratio < 0.20:
                churn_penalty = min((0.20 - buyer_breadth_ratio) / 0.20, 1.0) * self.churn_penalty_max

            pre_boost_score = min(max(entry.pre_boost, 0.0) / 0.20, 1.0) * self.w_boost
            scoring_mode = "default"
            quality_bonus = 0.0
            blowoff_penalty = 0.0
            if liquidity_warmup_active and liq_usd <= 0.0:
                liq_score = self.w_liq * 0.5
            else:
                liq_score = min(effective_liq_usd / self.liq_threshold, 1.0) * self.w_liq
            bp_score = _clamp((buy_pressure_ratio - 0.50) / 0.30, 0.0, 1.0) * self.w_buy
            buyer_breadth_score = _clamp(
                (buyer_breadth_ratio - 0.15) / max(self.buyer_breadth_target - 0.15, 0.01),
                0.0,
                1.0,
            ) * self.w_buyer_breadth
            va_score = volume_accel_norm * self.w_vol
            if (
                self._is_no_context_pump_grad(entry)
                and liq_usd >= self.no_context_quality_min_liq_usd
                and volume_m5 >= self.no_context_quality_min_volume_m5_usd
                and buyer_identity_available
                and m5_buyers >= self.no_context_quality_min_m5_buyers
                and buyer_breadth_ratio >= self.no_context_quality_min_buyer_breadth
            ):
                scoring_mode = "pump_grad_default"
                quality_bonus = self.no_context_quality_bonus
            bootstrap_bonus = 0.0
            if (
                entry.source == "pump_grad"
                and entry.source_detail == "graduated_before_screening"
                and entry.cycle_count < self.graduated_before_screening_bonus_cycles
            ):
                bootstrap_bonus = self.graduated_before_screening_bonus
            history = entry.conviction_history
            trend_boost = (
                _clamp((history[-1] - history[0]) / max(len(history), 1), -5.0, 5.0)
                if len(history) >= 2
                else 0.0
            )
            negative_price_penalty = 0.0
            if price_change_m5 < 0:
                negative_price_penalty = min(abs(price_change_m5) / 20.0, 1.0) * 10.0
            price_change_m1_value = metrics.get("price_change_m1")
            price_change_m1 = (
                None
                if price_change_m1_value is None
                else float(price_change_m1_value or 0.0)
            )

            phase = compute_market_phase(
                trade_venue=entry.trade_venue,
                liq_usd=effective_liq_usd,
                volume_m5=volume_m5,
                volume_m15=volume_m15,
                volume_m30=volume_m30,
                m5_buys=m5_buys,
                m5_sells=m5_sells,
                m5_buyers=(m5_buyers if buyer_identity_available else 0),
                buy_pressure_ratio=buy_pressure_ratio,
                buyer_identity_available=buyer_identity_available,
                buyer_breadth_ratio=buyer_breadth_ratio,
                volume_acceleration=volume_acceleration,
                price_change_m5=price_change_m5,
                age_seconds=self._watch_age_seconds(entry),
            )
            raydium_steady_runner_bonus = self._compute_raydium_steady_runner_conviction_uplift(
                entry=entry,
                liq_usd=effective_liq_usd,
                volume_m5=volume_m5,
                volume_m15=volume_m15,
                volume_m30=volume_m30,
                m5_buys=m5_buys,
                m5_sells=m5_sells,
                buy_pressure_ratio=buy_pressure_ratio,
                momentum_score=phase.momentum_score,
                structure_score=phase.structure_score,
                maturity_score=phase.maturity_score,
                price_change_m5=price_change_m5,
                price_change_m15=price_change_m15,
            )
            if raydium_steady_runner_bonus > 0.0:
                scoring_mode = "raydium_steady_runner"
                quality_bonus += raydium_steady_runner_bonus
            buy_volume_dominance_uplift, buy_volume_dominance_context = (
                self._compute_buy_volume_dominance_uplift(
                    entry=entry,
                    liq_usd=effective_liq_usd,
                    volume_m5=volume_m5,
                    buy_volume_m5_usd=buy_volume_m5_usd,
                    sell_volume_m5_usd=sell_volume_m5_usd,
                    buy_sell_volume_ratio=buy_sell_volume_ratio,
                    price_change_m5=price_change_m5,
                    price_change_m1=price_change_m1,
                )
            )
            if buy_volume_dominance_uplift > 0.0:
                quality_bonus += buy_volume_dominance_uplift
                if scoring_mode == "default":
                    scoring_mode = "buy_volume_dominance"
            conviction_mode = (
                "momentum_priority"
                if self._uses_momentum_priority_conviction(
                    entry=entry,
                    phase_signal_profile=phase.signal_profile,
                    liq_usd=effective_liq_usd,
                    volume_m5=volume_m5,
                    volume_m15=volume_m15,
                    m5_buys=m5_buys,
                    buy_pressure_ratio=buy_pressure_ratio,
                    buyer_identity_available=buyer_identity_available,
                    buyer_breadth_ratio=buyer_breadth_ratio,
                    momentum_score=phase.momentum_score,
                    structure_score=phase.structure_score,
                    volume_acceleration=volume_acceleration,
                    price_change_m5=price_change_m5,
                    price_change_m1=price_change_m1,
                )
                else "default"
            )
            maturity_delta = round(
                phase.maturity_score - float(entry.latest_maturity_score or 0.0),
                4,
            )
            unified = compute_unified_conviction(
                phase=phase,
                buyer_breadth_ratio=buyer_breadth_ratio,
                buyer_identity_available=buyer_identity_available,
                maturity_delta=maturity_delta,
                conviction_mode=conviction_mode,
                pre_boost_score=pre_boost_score,
                bootstrap_bonus=bootstrap_bonus,
                trend_boost=trend_boost,
                quality_bonus=quality_bonus,
                churn_penalty=churn_penalty,
                negative_price_penalty=negative_price_penalty,
                blowoff_penalty=blowoff_penalty,
            )

            components = dict(
                liq_score=round(liq_score, 4),
                bp_score=round(bp_score, 4),
                buy_pressure_ratio=round(buy_pressure_ratio, 4),
                trade_buy_pressure_ratio=round(trade_buy_pressure_ratio, 4),
                participant_buy_pressure_ratio=round(participant_buy_pressure_ratio, 4),
                buyer_breadth_score=round(buyer_breadth_score, 4),
                buyer_breadth_ratio=round(buyer_breadth_ratio, 4),
                va_score=round(va_score, 4),
                volume_acceleration=round(volume_acceleration, 4),
                pre_boost_score=round(pre_boost_score, 4),
                quality_bonus=round(quality_bonus, 4),
                blowoff_penalty=round(blowoff_penalty, 4),
                bootstrap_bonus=round(bootstrap_bonus, 4),
                trend_boost=round(trend_boost, 4),
                churn_penalty=round(churn_penalty, 4),
                negative_price_penalty=round(negative_price_penalty, 4),
                liq_usd=round(liq_usd, 2),
                liq_known=liq_known,
                liquidity_warmup_active=liquidity_warmup_active,
                price_usd=float(metrics.get("price_usd", 0.0) or 0.0),
                price_change_m5=round(price_change_m5, 4),
                price_change_m1=(
                    None if price_change_m1 is None else round(price_change_m1, 4)
                ),
                price_change_m15=round(price_change_m15, 4),
                m5_buys=m5_buys,
                m5_sells=m5_sells,
                m5_buyers=(m5_buyers if buyer_identity_available else None),
                m5_sellers=(m5_sellers if buyer_identity_available else None),
                buyer_identity_available=buyer_identity_available,
                volume_m5=round(volume_m5, 2),
                volume_m15=round(volume_m15, 2),
                volume_m30=round(volume_m30, 2),
                buy_volume_m5_usd=round(buy_volume_m5_usd, 2),
                sell_volume_m5_usd=round(sell_volume_m5_usd, 2),
                buy_sell_volume_ratio=round(buy_sell_volume_ratio, 4),
                buy_volume_dominance_uplift=round(buy_volume_dominance_uplift, 4),
                buy_volume_dominance_blockers=list(
                    buy_volume_dominance_context.get("blockers", [])
                ),
                buy_volume_dominance_strength=round(
                    float(buy_volume_dominance_context.get("strength", 0.0) or 0.0),
                    4,
                ),
                buy_volume_share=round(
                    float(buy_volume_dominance_context.get("buy_volume_share", 0.0) or 0.0),
                    4,
                ),
                source_detail=entry.source_detail,
                scoring_mode=scoring_mode,
                conviction_model=(
                    "unified_maturity_raydium_steady_runner"
                    if raydium_steady_runner_bonus > 0.0
                    else unified.conviction_model
                ),
                buyer_quality_score=unified.buyer_quality_score,
                delta_score=unified.delta_score,
                base_conviction=unified.base_conviction,
                maturity_delta=maturity_delta,
                raydium_steady_runner_bonus=round(raydium_steady_runner_bonus, 4),
                market_window_inference=metrics.get("market_window_inference"),
                structure_score=phase.structure_score,
            )
            components.update(
                momentum_score=phase.momentum_score,
                structure_score=phase.structure_score,
                maturity_score=phase.maturity_score,
                maturity_phase=phase.maturity_phase,
                signal_profile=phase.signal_profile,
                is_mature=phase.is_mature,
                new_buyers_ratio=phase.new_buyers_ratio,
                top_wallet_share_estimate=phase.top_wallet_share_estimate,
            )
            components["raydium_steady_runner_tradeability_uplift"] = (
                self._compute_raydium_steady_runner_tradeability_uplift(
                    entry=entry,
                    components=components,
                )
            )
            components["tradeability_score"] = self._compute_tradeability_score(
                entry=entry,
                components=components,
            )
            return unified.conviction, components
        except Exception as e:
            logger.warning("conviction_compute_error", mint=entry.mint, error=str(e))
            return 0.0, {}

    def _compute_buy_volume_dominance_uplift(
        self,
        *,
        entry: HotlistEntry,
        liq_usd: float,
        volume_m5: float,
        buy_volume_m5_usd: float,
        sell_volume_m5_usd: float,
        buy_sell_volume_ratio: float,
        price_change_m5: float,
        price_change_m1: float | None,
    ) -> tuple[float, dict]:
        """Reward real quote-volume dominance without bypassing tape quality gates."""
        blockers: list[str] = []
        side_volume_total = max(0.0, buy_volume_m5_usd) + max(0.0, sell_volume_m5_usd)
        ratio = (
            buy_sell_volume_ratio
            if buy_sell_volume_ratio > 0.0
            else buy_volume_m5_usd / max(sell_volume_m5_usd, 1.0)
        )
        buy_volume_share = buy_volume_m5_usd / max(side_volume_total, 1.0)

        if entry.trade_venue not in {TradeVenue.PUMPSWAP, TradeVenue.RAYDIUM}:
            blockers.append("unsupported_venue")
        if side_volume_total < 8_000.0:
            blockers.append("side_volume")
        if volume_m5 >= 12_000.0 and side_volume_total < volume_m5 * 0.35:
            blockers.append("partial_tape_volume")
        if buy_volume_m5_usd < 5_000.0:
            blockers.append("buy_volume")
        if ratio < 1.8:
            blockers.append("buy_sell_volume_ratio")
        if buy_volume_share < 0.64:
            blockers.append("buy_volume_share")
        if liq_usd < 18_000.0:
            blockers.append("liq_usd")
        if price_change_m5 < -2.0 or (price_change_m1 is not None and price_change_m1 < -2.0):
            blockers.append("negative_price")
        if int(getattr(entry, "tracking_liq_fade_streak", 0) or 0) > 1:
            blockers.append("liq_fade")
        if int(getattr(entry, "tracking_lower_high_streak", 0) or 0) > 1:
            blockers.append("lower_high")

        if blockers:
            return 0.0, {
                "blockers": blockers,
                "strength": 0.0,
                "buy_volume_share": buy_volume_share,
            }

        strength = (
            0.45 * _clamp((ratio - 1.8) / 2.2, 0.0, 1.0)
            + 0.35 * _clamp((buy_volume_share - 0.64) / 0.21, 0.0, 1.0)
            + 0.20 * _clamp((side_volume_total - 8_000.0) / 42_000.0, 0.0, 1.0)
        )
        max_uplift = 7.0 if entry.trade_venue == TradeVenue.RAYDIUM else 6.0
        uplift = max_uplift * strength
        return round(_clamp(uplift, 0.0, max_uplift), 4), {
            "blockers": [],
            "strength": strength,
            "buy_volume_share": buy_volume_share,
        }

    def _finalize_conviction_and_components(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
    ) -> tuple[float, dict, float, float]:
        phase = compute_market_phase(
            trade_venue=entry.trade_venue,
            liq_usd=float(components.get("liq_usd", 0.0)),
            volume_m5=float(components.get("volume_m5", 0.0)),
            volume_m15=float(components.get("volume_m15", 0.0)),
            volume_m30=float(components.get("volume_m30", 0.0)),
            m5_buys=int(components.get("m5_buys", 0)),
            m5_sells=int(components.get("m5_sells", 0)),
            m5_buyers=int(components.get("m5_buyers", 0) or 0),
            buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0)),
            buyer_identity_available=bool(components.get("buyer_identity_available", False)),
            buyer_breadth_ratio=float(components.get("buyer_breadth_ratio", 0.0)),
            volume_acceleration=float(components.get("volume_acceleration", 0.0)),
            price_change_m5=float(components.get("price_change_m5", 0.0)),
            age_seconds=self._watch_age_seconds(entry),
            maturity_delta=0.0,
        )
        momentum_score = float(components.get("momentum_score", phase.momentum_score))
        maturity_score = float(components.get("maturity_score", phase.maturity_score))
        maturity_delta = round(
            maturity_score - float(entry.latest_maturity_score or 0.0),
            4,
        )
        phase_with_delta = compute_market_phase(
            trade_venue=entry.trade_venue,
            liq_usd=float(components.get("liq_usd", 0.0)),
            volume_m5=float(components.get("volume_m5", 0.0)),
            volume_m15=float(components.get("volume_m15", 0.0)),
            volume_m30=float(components.get("volume_m30", 0.0)),
            m5_buys=int(components.get("m5_buys", 0)),
            m5_sells=int(components.get("m5_sells", 0)),
            m5_buyers=int(components.get("m5_buyers", 0) or 0),
            buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0)),
            buyer_breadth_ratio=float(components.get("buyer_breadth_ratio", 0.0)),
            volume_acceleration=float(components.get("volume_acceleration", 0.0)),
            price_change_m5=float(components.get("price_change_m5", 0.0)),
            age_seconds=self._watch_age_seconds(entry),
            maturity_delta=maturity_delta,
        )
        components["momentum_score"] = momentum_score
        components["maturity_score"] = maturity_score
        components["maturity_delta"] = maturity_delta
        components["maturity_phase"] = components.get(
            "maturity_phase", phase_with_delta.maturity_phase
        )
        components["signal_profile"] = components.get(
            "signal_profile", phase_with_delta.signal_profile
        )
        components["is_mature"] = components.get("is_mature", maturity_score >= 60.0)
        components["new_buyers_ratio"] = float(
            components.get("new_buyers_ratio", phase.new_buyers_ratio)
        )
        components["top_wallet_share_estimate"] = float(
            components.get(
                "top_wallet_share_estimate",
                phase.top_wallet_share_estimate,
            )
        )
        components["continuation_style"] = self._classify_continuation_style(
            entry=entry,
            components=components,
            next_cycle_count=next_cycle_count,
        )
        components["pre_floor_conviction"] = round(conviction, 4)
        if (
            self._is_pumpswap_grad(entry)
            and not self._is_early_pumpswap_grad_window(entry)
            and components["continuation_style"] == "broad_continuation"
        ):
            conviction = min(100.0, conviction + self.pumpswap_grad_broad_continuation_bonus)
            components["broad_continuation_bonus"] = round(
                self.pumpswap_grad_broad_continuation_bonus, 4
            )
        else:
            components["broad_continuation_bonus"] = 0.0
        flow_continuation_bonus = self._pumpswap_flow_continuation_bonus(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=next_cycle_count,
        )
        if flow_continuation_bonus > 0.0:
            conviction = min(100.0, conviction + flow_continuation_bonus)
        components["pumpswap_flow_continuation_bonus"] = round(
            flow_continuation_bonus, 4
        )
        broad_sponsorship_bonus = self._pumpswap_broad_sponsorship_bonus(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=next_cycle_count,
        )
        if broad_sponsorship_bonus > 0.0:
            conviction = min(100.0, conviction + broad_sponsorship_bonus)
        components["pumpswap_broad_sponsorship_bonus"] = round(
            broad_sponsorship_bonus, 4
        )
        early_grad_live_flow_uplift = self._early_pumpswap_grad_live_flow_uplift(
            entry=entry,
            conviction=conviction,
            components=components,
        )
        if early_grad_live_flow_uplift > 0.0:
            conviction = min(100.0, conviction + early_grad_live_flow_uplift)
        components["pumpswap_grad_early_flow_uplift"] = round(
            early_grad_live_flow_uplift, 4
        )
        direct_pool_resolved_bonus = self._pumpswap_direct_pool_resolved_safety_bonus(
            entry=entry
        )
        if direct_pool_resolved_bonus > 0.0:
            conviction = min(100.0, conviction + direct_pool_resolved_bonus)
        components["pumpswap_direct_pool_resolved_safety_bonus"] = round(
            direct_pool_resolved_bonus, 4
        )
        if components["continuation_style"] == "broad_continuation" and maturity_score >= 65.0:
            components["signal_profile"] = "mature_continuation"
            components["is_mature"] = True
            if str(components.get("maturity_phase", "noise")) in {"noise", "ignition"}:
                components["maturity_phase"] = "developing"
        components["late_continuation_floor"] = 0.0
        components["late_continuation_uplift"] = 0.0
        tradeability_score = float(
            components.get("tradeability_score")
            or self._compute_tradeability_score(entry=entry, components=components)
        )
        components["tradeability_score"] = round(tradeability_score, 4)
        components["tradeability_floor"] = 0.0
        components["tradeability_uplift"] = 0.0
        components["mature_tradeability_floor"] = 0.0
        components["mature_tradeability_uplift"] = 0.0

        components["signal_stage"] = self._classify_signal_stage(
            entry=entry,
            conviction=conviction,
            tradeability_score=tradeability_score,
            maturity_score=maturity_score,
            components=components,
        )
        if (
            components["signal_stage"] == "screening"
            and self._passes_raydium_live_participation_stage_promotion(
                entry=entry,
                conviction=conviction,
                tradeability_score=tradeability_score,
                maturity_score=maturity_score,
                components=components,
            )
        ):
            components["signal_stage"] = "arming"
            components["raydium_live_participation_stage_promotion"] = True
        else:
            components["raydium_live_participation_stage_promotion"] = False
        if self._is_pumpswap_grad(entry):
            self._apply_pumpswap_grad_signal_model(
                entry=entry,
                conviction=conviction,
                components=components,
                next_cycle_count=next_cycle_count,
            )
        shadow = evaluate_shadow_archetypes(components=components)
        components["shadow_archetype"] = shadow.best_archetype
        components["shadow_archetype_score"] = shadow.best_score
        components["shadow_archetype_scores"] = shadow.scores
        components["shadow_archetype_would_fire"] = shadow.would_fire
        components["shadow_archetype_trigger"] = shadow.trigger
        return conviction, components, maturity_score, maturity_delta

    def _early_pumpswap_grad_live_flow_uplift(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> float:
        if not self._is_pumpswap_grad(entry):
            return 0.0
        if not self._is_early_pumpswap_grad_window(entry):
            return 0.0

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        tradeability_score = float(components.get("tradeability_score", 0.0) or 0.0)

        if liq_usd < 15_000.0:
            return 0.0
        if volume_confirmation < 20_000.0:
            return 0.0
        if m5_buys < 80:
            return 0.0
        if buy_pressure_ratio <= 0.70:
            return 0.0
        if momentum_score < 40.0:
            return 0.0
        if price_change_m5 <= 0.0 or price_change_m5 > 140.0:
            return 0.0

        target_floor = 48.0
        if liq_usd >= 20_000.0 and volume_confirmation >= 30_000.0:
            target_floor = 54.0
        if (
            m5_buyers >= 40
            and buyer_breadth_ratio >= 0.28
            and tradeability_score >= 65.0
        ):
            target_floor += 4.0
        if buy_pressure_ratio >= 0.70 and momentum_score >= 55.0:
            target_floor += 4.0
        if structure_score >= 45.0:
            target_floor += 2.0

        return _clamp(target_floor - conviction, 0.0, 18.0)

    def _has_pregrad_watch_context(self, entry: HotlistEntry) -> bool:
        return entry.source == "pump_grad" and entry.source_detail == "watchlist_backed"

    def _uses_default_pumpswap_grad_policy(self, entry: HotlistEntry) -> bool:
        return (
            entry.source == "pump_grad"
            and not self._has_pregrad_watch_context(entry)
        )

    def _is_no_context_pump_grad(self, entry: HotlistEntry) -> bool:
        # Backward-compatible alias while older config names/tests still exist.
        return self._uses_default_pumpswap_grad_policy(entry)

    def _is_early_pumpswap_grad_window(self, entry: HotlistEntry) -> bool:
        return (
            self._is_pumpswap_grad(entry)
            and self._watch_age_seconds(entry) <= PUMPSWAP_GRAD_EARLY_FLOW_WINDOW_SECONDS
        )

    def _passes_early_pumpswap_grad_flow_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> bool:
        if not self._is_early_pumpswap_grad_window(entry):
            return False
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        strong_live_flow = (
            liq_usd >= max(15_000.0, self.signal_min_liq_usd * 0.75)
            and volume_confirmation >= 40_000.0
            and m5_buys >= 120
            and buy_pressure_ratio > 0.70
            and momentum_score >= 40.0
            and -5.0 <= price_change_m5 <= 180.0
        )
        if conviction < 34.0 and not strong_live_flow:
            return False
        if liq_usd < max(15_000.0, self.signal_min_liq_usd * 0.75):
            return False
        if volume_confirmation < 20_000.0:
            return False
        if m5_buys < 60:
            return False
        if buy_pressure_ratio <= 0.70:
            return False
        if momentum_score < 38.0:
            return False
        if price_change_m5 < -5.0 or price_change_m5 > 180.0:
            return False
        if buyer_identity_available:
            if m5_buyers < 18:
                return False
            if buyer_breadth_ratio < 0.18:
                return False
        return True

    def _passes_pre_spike_fast_pumpswap_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> tuple[bool, dict]:
        context = {
            "tradeable_signal_lane": "pre_spike_fast_momentum",
            "direct_signal_action": "demote_to_arming",
            "direct_trigger_path": "direct_pre_spike_fast_momentum",
        }
        failures: list[str] = []
        if not self._uses_default_pumpswap_grad_policy(entry):
            failures.append("default_pumpswap_grad_policy")
        if not self._is_early_pumpswap_grad_window(entry):
            failures.append("early_pumpswap_grad_window")

        continuation_style = str(
            components.get("continuation_style") or "standard_continuation"
        )
        signal_profile = str(components.get("signal_profile") or "monitor")
        recommended_profile = str(
            components.get("pumpswap_grad_recommended_profile") or signal_profile
        )
        recommended_stage = str(
            components.get("pumpswap_grad_recommended_stage") or ""
        )
        recommended_lane = str(
            components.get("pumpswap_grad_recommended_lane") or ""
        )
        should_fire = bool(components.get("pumpswap_grad_should_fire", False))
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = self._buyer_identity_available(components)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(
            components.get("buyer_breadth_ratio", 0.0) or 0.0
        )
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        maturity_delta = float(components.get("maturity_delta", 0.0) or 0.0)
        new_buyers_ratio = float(components.get("new_buyers_ratio", 0.0) or 0.0)
        top_wallet_share_estimate = float(
            components.get("top_wallet_share_estimate", 0.0) or 0.0
        )
        shadow_archetype = str(components.get("shadow_archetype") or "")
        shadow_scores = dict(components.get("shadow_archetype_scores") or {})
        breakout_score = float(
            shadow_scores.get(
                "breakout",
                components.get("shadow_archetype_score", 0.0),
            )
        )
        shadow_would_fire = bool(components.get("shadow_archetype_would_fire", False))
        shadow_trigger = str(components.get("shadow_archetype_trigger") or "")
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        cycle_count = max(
            int(getattr(entry, "cycle_count", 0) or 0),
            int(components.get("cycle_count", 0) or 0),
        )

        if continuation_style != "standard_continuation":
            failures.append("continuation_style")
        if recommended_profile not in {"developing_breakout", "early_sniper"}:
            failures.append("recommended_profile")
        if recommended_stage != "confirmed" and not should_fire:
            failures.append("recommended_stage")
        if recommended_lane not in {"", "early_tradeable_spike", "developing_continuation"}:
            failures.append("recommended_lane")
        if liq_usd < self.pre_spike_fast_min_liq_usd:
            failures.append("liq_usd")
        if volume_confirmation < self.pre_spike_fast_min_volume_confirmation_usd:
            failures.append("volume_confirmation")
        if volume_acceleration < self.pre_spike_fast_min_volume_acceleration:
            failures.append("volume_acceleration")
        if m5_buys < self.pre_spike_fast_min_m5_buys:
            failures.append("m5_buys")
        if buy_pressure_ratio < self.pre_spike_fast_min_buy_pressure_ratio:
            failures.append("buy_pressure_ratio")
        if momentum_score < self.pre_spike_fast_min_momentum_score:
            failures.append("momentum_score")
        if structure_score < self.pre_spike_fast_min_structure_score:
            failures.append("structure_score")
        if (
            price_change_m5 < self.pre_spike_fast_min_price_change_m5
            or price_change_m5 > self.pre_spike_fast_max_price_change_m5
        ):
            failures.append("price_change_m5")
        if price_change_m15 > self.pre_spike_fast_max_price_change_m15:
            failures.append("price_change_m15")
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            failures.append("price_change_m1")
        if buyer_identity_available and m5_buyers < self.pre_spike_fast_min_m5_buyers:
            failures.append("m5_buyers")
        if (
            buyer_identity_available
            and buyer_breadth_ratio < self.pre_spike_fast_min_buyer_breadth_ratio
        ):
            failures.append("buyer_breadth_ratio")
        if cycle_count > self.pumpswap_grad_burst_max_cycle_count:
            failures.append("cycle_count")
        if maturity_delta < 0.0:
            failures.append("maturity_delta")
        if shadow_archetype != "breakout":
            failures.append("shadow_archetype")
        if breakout_score < self.early_breakout_min_shadow_breakout_score:
            failures.append("breakout_score")
        if not shadow_would_fire:
            failures.append("shadow_would_fire")
        if shadow_trigger != "direct":
            failures.append("shadow_trigger")
        if liq_hold_streak <= 0:
            failures.append("tracking_liq_hold_streak")
        if liq_fade_streak > 0:
            failures.append("tracking_liq_fade_streak")
        if lower_high_streak > 0:
            failures.append("tracking_lower_high_streak")
        if (
            buyer_identity_available
            and new_buyers_ratio < 0.25
            and top_wallet_share_estimate > 0.75
        ):
            failures.append("buyer_concentration")

        return len(failures) == 0, {
            **context,
            "direct_signal_action": "emit" if not failures else "demote_to_arming",
            "pre_spike_fast_failures": failures,
            "gate_conviction": round(conviction, 4),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_volume_confirmation": round(volume_confirmation, 2),
            "gate_volume_acceleration": round(volume_acceleration, 4),
            "gate_m5_buys": m5_buys,
            "gate_m5_buyers": (m5_buyers if buyer_identity_available else None),
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_momentum_score": round(momentum_score, 4),
            "gate_structure_score": round(structure_score, 4),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_price_change_m15": round(price_change_m15, 4),
            "gate_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_signal_profile": signal_profile,
            "gate_recommended_profile": recommended_profile,
            "gate_recommended_stage": recommended_stage,
            "gate_recommended_lane": recommended_lane or None,
            "gate_should_fire": should_fire,
            "gate_cycle_count": cycle_count,
            "gate_maturity_delta": round(maturity_delta, 4),
            "gate_new_buyers_ratio": round(new_buyers_ratio, 4),
            "gate_top_wallet_share_estimate": round(top_wallet_share_estimate, 4),
            "gate_shadow_archetype": shadow_archetype or None,
            "gate_breakout_score": round(breakout_score, 4),
            "gate_shadow_would_fire": shadow_would_fire,
            "gate_shadow_trigger": shadow_trigger or None,
            "gate_tracking_liq_hold_streak": liq_hold_streak,
            "gate_tracking_liq_fade_streak": liq_fade_streak,
            "gate_tracking_lower_high_streak": lower_high_streak,
        }

    def _pumpswap_flow_continuation_bonus(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
    ) -> float:
        if self.pumpswap_grad_flow_continuation_bonus_max <= 0.0:
            return 0.0
        if not self._is_no_context_pump_grad(entry):
            return 0.0
        if str(components.get("continuation_style", "")) != "standard_continuation":
            return 0.0
        if next_cycle_count < self.no_context_persistence_min_signal_cycles:
            return 0.0
        if str(components.get("signal_profile", "monitor")) == "monitor":
            return 0.0
        if str(components.get("maturity_phase", "noise")) == "ignition":
            return 0.0

        passes_momentum_gate, _ = self._passes_momentum_signal_gate(
            entry=entry,
            components=components,
        )
        if not passes_momentum_gate:
            return 0.0

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        maturity_score = float(components.get("maturity_score", 0.0) or 0.0)
        maturity_delta = float(components.get("maturity_delta", 0.0) or 0.0)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)

        if liq_usd < max(self.signal_min_liq_usd, 20_000.0):
            return 0.0
        if volume_m15 < max(self.late_continuation_min_volume_m15_usd, 60_000.0):
            return 0.0
        if momentum_score < 68.0:
            return 0.0
        if buy_pressure_ratio < 0.78:
            return 0.0
        if buyer_breadth_ratio < 0.68:
            return 0.0
        if maturity_score < 55.0:
            return 0.0
        if maturity_delta < 0.0:
            return 0.0
        if volume_acceleration < 1.05:
            return 0.0
        if price_change_m5 <= 0.0 or price_change_m5 > 45.0:
            return 0.0
        if conviction >= self.broad_continuation_signal_threshold:
            return 0.0

        strength = (
            _clamp((liq_usd - 20_000.0) / 20_000.0, 0.0, 1.0)
            + _clamp((volume_m15 - 60_000.0) / 60_000.0, 0.0, 1.0)
            + _clamp((momentum_score - 68.0) / 12.0, 0.0, 1.0)
            + _clamp((buy_pressure_ratio - 0.78) / 0.12, 0.0, 1.0)
            + _clamp((buyer_breadth_ratio - 0.68) / 0.12, 0.0, 1.0)
            + _clamp((maturity_score - 55.0) / 10.0, 0.0, 1.0)
            + _clamp((volume_acceleration - 1.05) / 0.55, 0.0, 1.0)
        ) / 7.0
        bonus = self.pumpswap_grad_flow_continuation_bonus_max * strength
        return round(
            _clamp(bonus, 0.0, self.pumpswap_grad_flow_continuation_bonus_max),
            4,
        )

    def _pumpswap_broad_sponsorship_bonus(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
    ) -> float:
        if self.broad_sponsorship_bonus_max <= 0.0:
            return 0.0
        if not self._is_no_context_pump_grad(entry):
            return 0.0
        if str(components.get("continuation_style", "")) != "broad_sponsorship_continuation":
            return 0.0
        if next_cycle_count < self.no_context_persistence_min_signal_cycles:
            return 0.0
        if str(components.get("maturity_phase", "noise")) == "ignition":
            return 0.0
        if str(components.get("signal_profile", "monitor")) == "monitor":
            return 0.0

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        maturity_score = float(components.get("maturity_score", 0.0) or 0.0)
        maturity_delta = float(components.get("maturity_delta", 0.0) or 0.0)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)

        if liq_usd < max(self.signal_min_liq_usd, 20_000.0):
            return 0.0
        if volume_m15 < self.broad_sponsorship_min_volume_m15_usd:
            return 0.0
        if momentum_score < self.broad_sponsorship_min_momentum_score:
            return 0.0
        if buy_pressure_ratio < self.broad_sponsorship_min_buy_pressure_ratio:
            return 0.0
        if buyer_breadth_ratio < self.broad_sponsorship_min_buyer_breadth_ratio:
            return 0.0
        if maturity_score < self.broad_sponsorship_min_maturity_score:
            return 0.0
        if maturity_delta < -2.0:
            return 0.0
        if volume_acceleration < self.broad_sponsorship_min_volume_acceleration:
            return 0.0
        if price_change_m5 < self.broad_sponsorship_max_negative_price_change_m5:
            return 0.0
        if getattr(entry, "tracking_lower_high_streak", 0) > 0:
            return 0.0
        if conviction >= self.broad_sponsorship_signal_threshold:
            return 0.0

        strength = (
            _clamp((liq_usd - 20_000.0) / 20_000.0, 0.0, 1.0)
            + _clamp(
                (volume_m15 - self.broad_sponsorship_min_volume_m15_usd)
                / max(self.broad_sponsorship_min_volume_m15_usd, 1.0),
                0.0,
                1.0,
            )
            + _clamp(
                (momentum_score - self.broad_sponsorship_min_momentum_score) / 12.0,
                0.0,
                1.0,
            )
            + _clamp(
                (buy_pressure_ratio - self.broad_sponsorship_min_buy_pressure_ratio) / 0.12,
                0.0,
                1.0,
            )
            + _clamp(
                (buyer_breadth_ratio - self.broad_sponsorship_min_buyer_breadth_ratio) / 0.12,
                0.0,
                1.0,
            )
            + _clamp(
                (maturity_score - self.broad_sponsorship_min_maturity_score) / 16.0,
                0.0,
                1.0,
            )
            + _clamp(
                (volume_acceleration - self.broad_sponsorship_min_volume_acceleration) / 0.7,
                0.0,
                1.0,
            )
        ) / 7.0
        bonus = self.broad_sponsorship_bonus_max * strength
        return round(_clamp(bonus, 0.0, self.broad_sponsorship_bonus_max), 4)

    def _pumpswap_direct_pool_resolved_safety_bonus(
        self,
        *,
        entry: HotlistEntry,
    ) -> float:
        if entry.trade_venue != TradeVenue.PUMPSWAP:
            return 0.0
        if entry.detection_mode.value != "direct_pool":
            return 0.0
        if str(entry.source_detail or "") != "direct_pool":
            return 0.0
        return PUMPSWAP_DIRECT_RESOLVED_SAFETY_BONUS

    def _zero_liquidity_warmup_active(
        self,
        *,
        entry: HotlistEntry,
        liq_usd: float,
        liq_known: bool,
    ) -> bool:
        if liq_usd > 0.0:
            return False
        age_seconds = self._watch_age_seconds(entry)
        if self._is_pumpswap_grad(entry):
            if self.pumpswap_grad_zero_liq_warmup_seconds <= 0.0:
                return False
            if liq_known is False:
                return True
            return age_seconds <= self.pumpswap_grad_zero_liq_warmup_seconds
        if (
            entry.trade_venue == TradeVenue.RAYDIUM
            and entry.detection_mode.value == "direct_pool"
        ):
            raydium_warmup_seconds = max(120.0, float(self.raydium_direct_min_age_seconds))
            return age_seconds <= raydium_warmup_seconds
        return False

    def _has_live_activity_despite_zero_liquidity(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        if liq_usd > 0.0:
            return False

        if self._is_no_context_pump_grad(entry):
            min_buys = self.signal_min_m5_buys_no_context
            min_buyers = self.signal_min_m5_buyers_no_context
            min_volume = self.signal_min_volume_m5_usd_no_context
        else:
            min_buys = self.signal_min_m5_buys
            min_buyers = self.signal_min_m5_buyers
            min_volume = self.signal_min_volume_m5_usd

        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        if (
            m5_buys >= max(8, min_buys)
            or (buyer_identity_available and m5_buyers >= max(8, min_buyers))
            or volume_m5 >= max(1_500.0, min_volume)
        ):
            return True

        snapshot = entry.cached_gecko_snapshot or {}
        snapshot_age = max(
            0.0,
            time.time() - float(entry.cached_gecko_snapshot_updated_at or 0.0),
        )
        if snapshot_age > self.market_cache_max_age_seconds:
            return False
        cached_liq = float(snapshot.get("liq_usd", 0.0) or 0.0)
        cached_buys = int(snapshot.get("m5_buys", 0) or 0)
        cached_buyers = int(snapshot.get("m5_buyers", 0) or 0)
        cached_volume = float(snapshot.get("volume_m5", 0.0) or 0.0)
        return (
            cached_liq >= HOTLIST_DEAD_TOKEN_LIQUIDITY_USD
            and (
                cached_buys >= max(8, min_buys)
                or cached_buyers >= max(8, min_buyers)
                or cached_volume >= max(1_500.0, min_volume)
            )
        )

    def _compute_tradeability_score(self, *, entry: HotlistEntry, components: dict) -> float:
        liq_usd = float(components.get("liq_usd", 0.0))
        liquidity_warmup_active = bool(components.get("liquidity_warmup_active", False))
        volume_m5 = float(components.get("volume_m5", 0.0))
        m5_buys = int(components.get("m5_buys", 0))
        m5_sells = int(components.get("m5_sells", 0))
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        volume_acceleration = float(components.get("volume_acceleration", 0.0))
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        momentum_score = float(components.get("momentum_score", 0.0))
        structure_score = float(components.get("structure_score", 0.0))
        new_buyers_ratio = float(components.get("new_buyers_ratio", 0.0))
        top_wallet_share_estimate = float(components.get("top_wallet_share_estimate", 0.0))
        total_trades = max(m5_buys + m5_sells, 0)

        if liquidity_warmup_active and liq_usd <= 0.0:
            liq_component = 0.4
        else:
            liq_component = _clamp(
                (liq_usd - self.tradeability_min_liq_usd)
                / max(self.tradeability_min_liq_usd * 3.0, 1.0),
                0.0,
                1.0,
            )
        volume_component = _clamp(
            (volume_m5 - self.tradeability_min_volume_m5_usd)
            / max(self.tradeability_min_volume_m5_usd * 2.5, 1.0),
            0.0,
            1.0,
        )
        trade_component = _clamp((float(total_trades) - 100.0) / 600.0, 0.0, 1.0)
        buyer_component = (
            _clamp(
                (float(m5_buyers) - float(self.tradeability_min_m5_buyers)) / 180.0,
                0.0,
                1.0,
            )
            if buyer_identity_available
            else 0.5
        )
        bp_component = _clamp(
            (buy_pressure_ratio - self.tradeability_min_buy_pressure_ratio) / 0.22,
            0.0,
            1.0,
        )
        breadth_component = _clamp(
            (buyer_breadth_ratio - self.tradeability_min_buyer_breadth_ratio) / 0.22,
            0.0,
            1.0,
        )
        accel_component = _clamp((volume_acceleration - 1.0) / 1.5, 0.0, 1.0)
        price_component = _clamp(
            (price_change_m5 - self.tradeability_floor_min_price_change_m5)
            / max(
                self.tradeability_floor_max_price_change_m5
                - self.tradeability_floor_min_price_change_m5,
                0.01,
            ),
            0.0,
            1.0,
        )
        momentum_component = _clamp(momentum_score / 100.0, 0.0, 1.0)
        structure_component = _clamp(structure_score / 100.0, 0.0, 1.0)
        new_buyer_component = _clamp((new_buyers_ratio - 0.25) / 0.45, 0.0, 1.0)
        anti_concentration_component = 1.0 - _clamp(
            (top_wallet_share_estimate - 0.20) / 0.45,
            0.0,
            1.0,
        )

        base_score = 100.0 * (
            0.14 * liq_component
            + 0.12 * volume_component
            + 0.10 * trade_component
            + 0.10 * buyer_component
            + 0.14 * bp_component
            + 0.08 * breadth_component
            + 0.06 * accel_component
            + 0.05 * price_component
            + 0.09 * momentum_component
            + 0.05 * structure_component
            + 0.04 * new_buyer_component
            + 0.03 * anti_concentration_component
        )

        bonus = 0.0
        if liq_usd >= self.tradeability_min_liq_usd:
            bonus += 5.0
        if volume_m5 >= self.tradeability_min_volume_m5_usd:
            bonus += 5.0
        if total_trades >= 300:
            bonus += 8.0
        elif total_trades >= 180:
            bonus += 5.0
        if buyer_identity_available:
            if m5_buyers >= 100:
                bonus += 7.0
            elif m5_buyers >= self.tradeability_min_m5_buyers:
                bonus += 4.0
        if buy_pressure_ratio >= 0.70:
            bonus += 10.0
        elif buy_pressure_ratio >= 0.64:
            bonus += 7.0
        if buyer_breadth_ratio >= 0.32:
            bonus += 6.0
        elif buyer_breadth_ratio >= self.tradeability_min_buyer_breadth_ratio:
            bonus += 3.0
        if momentum_score >= 70.0:
            bonus += 8.0
        elif momentum_score >= self.tradeability_floor_min_momentum_score:
            bonus += 4.0
        if structure_score >= 70.0:
            bonus += 5.0
        elif structure_score >= self.tradeability_floor_min_structure_score:
            bonus += 2.0
        if 0.0 <= price_change_m5 <= self.tradeability_floor_max_price_change_m5:
            bonus += 3.0
        if volume_acceleration >= 0.85:
            bonus += 3.0
        if new_buyers_ratio >= 0.35:
            bonus += 3.0
        if top_wallet_share_estimate <= 0.45:
            bonus += 2.0

        score = base_score + bonus

        if (
            price_change_m5 >= self.tradeability_floor_max_price_change_m5
            and buy_pressure_ratio < 0.68
            and buyer_breadth_ratio < 0.45
        ):
            score -= 8.0
        if top_wallet_share_estimate >= 0.70:
            score -= 6.0
        if buyer_identity_available and self._is_no_context_pump_grad(entry) and new_buyers_ratio < 0.35:
            score -= 4.0
        if momentum_score < 50.0:
            score -= 10.0
        elif momentum_score < self.tradeability_floor_min_momentum_score:
            score -= 4.0
        if structure_score < 50.0:
            score -= 6.0
        score += float(components.get("raydium_steady_runner_tradeability_uplift", 0.0) or 0.0)

        return round(_clamp(score, 0.0, 100.0), 4)

    def _tradeable_not_mature_floor(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        tradeability_score: float,
        components: dict,
    ) -> float:
        maturity_score = float(components.get("maturity_score", 0.0))
        momentum_score = float(components.get("momentum_score", 0.0))
        structure_score = float(components.get("structure_score", 0.0))
        liq_usd = float(components.get("liq_usd", 0.0))
        volume_m5 = float(components.get("volume_m5", 0.0))
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        volume_acceleration = float(components.get("volume_acceleration", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))
        price_change_m5 = float(components.get("price_change_m5", 0.0))

        passes_signal_maturity_gate, _ = self._passes_signal_maturity_gate(entry, components)
        if not passes_signal_maturity_gate:
            return conviction
        if maturity_score < self.tradeability_floor_min_maturity_score:
            return conviction
        if maturity_score >= self.tradeability_floor_maturity_ceiling:
            return conviction
        if liq_usd < self.tradeability_min_liq_usd:
            return conviction
        if volume_m5 < self.tradeability_min_volume_m5_usd:
            return conviction
        if buyer_identity_available and m5_buyers < self.tradeability_min_m5_buyers:
            return conviction
        if buy_pressure_ratio < self.tradeability_min_buy_pressure_ratio:
            return conviction
        if buy_pressure_ratio < self.tradeability_floor_eligibility_min_buy_pressure_ratio:
            return conviction
        if buyer_breadth_ratio < self.tradeability_min_buyer_breadth_ratio:
            return conviction
        if volume_acceleration < self.tradeability_floor_eligibility_min_volume_acceleration:
            return conviction
        if maturity_delta < self.tradeability_floor_eligibility_min_maturity_delta:
            return conviction
        if momentum_score < self.tradeability_floor_min_momentum_score:
            return conviction
        if structure_score < self.tradeability_floor_min_structure_score:
            return conviction
        if price_change_m5 < self.tradeability_floor_min_price_change_m5:
            return conviction
        if price_change_m5 > self.tradeability_floor_max_price_change_m5:
            return conviction
        if tradeability_score < self.tradeability_floor_min_score:
            return conviction

        score_ratio = _clamp(
            (tradeability_score - self.tradeability_floor_min_score)
            / max(self.tradeability_floor_max_score - self.tradeability_floor_min_score, 0.01),
            0.0,
            1.0,
        )
        maturity_penalty = _clamp(
            (self.tradeability_floor_maturity_ceiling - maturity_score)
            / max(self.tradeability_floor_maturity_ceiling, 1.0),
            0.0,
            1.0,
        )
        floor = self.tradeability_floor_min_score + (
            score_ratio * (self.tradeability_floor_max_score - self.tradeability_floor_min_score)
        )
        floor -= maturity_penalty * 2.0
        if self._is_pumpswap_grad(entry):
            floor += 1.5
        floor = min(floor, conviction + self.tradeability_floor_max_uplift)
        return round(_clamp(floor, conviction, self.tradeability_floor_max_score), 4)

    def _classify_signal_stage(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        tradeability_score: float,
        maturity_score: float,
        components: dict,
    ) -> str:
        if (
            conviction >= self.signal_threshold
            and maturity_score < self.tradeability_floor_maturity_ceiling
            and float(components.get("price_change_m5", 0.0))
            <= self.tradeability_floor_max_price_change_m5
        ):
            return "arming"
        tradeable_direct_signal_passes, tradeable_direct_signal_context = (
            self._passes_tradeable_direct_signal_gate(
                entry=entry,
                conviction=conviction,
                components=components,
            )
        )
        if (
            tradeable_direct_signal_context.get("direct_signal_action") == "demote_to_arming"
            and not tradeable_direct_signal_passes
        ):
            return "arming"
        if conviction >= self.signal_threshold:
            return "confirmed"
        if self._passes_raydium_direct_arming_gate(
            entry=entry,
            conviction=conviction,
            tradeability_score=tradeability_score,
            maturity_score=maturity_score,
            components=components,
        )[0]:
            return "arming"
        if (
            tradeability_score >= self.arming_tradeability_min_score
            and conviction >= self.arming_conviction_min
            and float(components.get("buy_pressure_ratio", 0.0)) >= 0.56
            and float(components.get("price_change_m5", 0.0)) <= self.tradeability_floor_max_price_change_m5
        ):
            return "arming"
        if (
            self._is_no_context_pump_grad(entry)
            and str(components.get("continuation_style", "")) == "broad_sponsorship_continuation"
            and conviction >= max(58.0, self.arming_conviction_min - 4.0)
        ):
            return "arming"
        if self._passes_early_pumpswap_grad_flow_gate(
            entry=entry,
            conviction=conviction,
            components=components,
        ):
            return "arming"
        if self._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=conviction,
            components=components,
        )[0]:
            return "arming"
        if self._passes_momentum_arming_gate(
            entry=entry,
            conviction=conviction,
            components=components,
        )[0]:
            return "arming"
        if maturity_score >= 60.0 and conviction >= max(55.0, self.arming_conviction_min - 5.0):
            return "arming"
        if self._should_preserve_raydium_direct_armed_stage(
            entry=entry,
            conviction=conviction,
            tradeability_score=tradeability_score,
            components=components,
        ):
            return "arming"
        return "screening"

    def _should_preserve_raydium_direct_armed_stage(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        tradeability_score: float,
        components: dict,
    ) -> bool:
        if entry.trade_venue != TradeVenue.RAYDIUM or entry.detection_mode != DetectionMode.DIRECT_POOL:
            return False
        if str(getattr(entry, "signal_stage", "") or "") not in {"arming", "confirmed"}:
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        if liq_usd < 50_000.0:
            return False
        if int(getattr(entry, "tracking_liq_fade_streak", 0) or 0) > 1:
            return False
        if int(getattr(entry, "tracking_lower_high_streak", 0) or 0) > 1:
            return False

        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
        if price_change_m5 < -4.0 or price_change_m15 < -5.0:
            return False

        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        total_trades = m5_buys + m5_sells
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_m30 = float(components.get("volume_m30", 0.0) or 0.0)
        sustained_volume_ladder = volume_m15 >= 20_000.0 and volume_m30 >= 40_000.0
        active_participation = total_trades >= 100 and (m5_buys >= 50 or volume_m5 >= 5_000.0)
        strong_prior_interest = (
            tradeability_score >= 70.0
            or float(getattr(entry, "latest_tradeability_score", 0.0) or 0.0) >= 70.0
        )
        return (
            strong_prior_interest
            and active_participation
            and (
                conviction >= 45.0
                or sustained_volume_ladder
                or bool(components.get("_market_data_unusable", False))
            )
        )

    def _passes_momentum_arming_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> tuple[bool, dict]:
        if not self._is_no_context_pump_grad(entry):
            return False, {}

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)

        min_conviction = max(55.0, self.arming_conviction_min - 7.0)
        min_volume_m15 = max(self.late_continuation_min_volume_m15_usd, 40_000.0)
        volume_confirmation = max(volume_m15, volume_m5)
        failures = []
        if conviction < min_conviction:
            failures.append("conviction")
        if liq_usd < self.signal_min_liq_usd:
            failures.append("liq_usd")
        if volume_confirmation < min_volume_m15:
            failures.append("volume_m15")
        if momentum_score < self.signal_current_tape_min_momentum_score:
            failures.append("momentum_score")
        if buy_pressure_ratio < self.momentum_signal_min_buy_pressure_ratio:
            failures.append("buy_pressure_ratio")
        if buyer_breadth_ratio < self.momentum_signal_min_buyer_breadth_ratio:
            failures.append("buyer_breadth_ratio")
        if price_change_m5 > self.no_context_blowoff_block_price_change_m5:
            failures.append("price_change_m5")

        return len(failures) == 0, {
            "arming_gate": "momentum_arming",
            "arming_gate_failures": failures,
            "gate_conviction": round(conviction, 4),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_volume_m15": round(volume_confirmation, 2),
            "gate_momentum_score": round(momentum_score, 4),
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_min_conviction": round(min_conviction, 4),
            "gate_min_volume_m15": round(min_volume_m15, 2),
        }

    def _passes_raydium_direct_arming_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        tradeability_score: float,
        maturity_score: float,
        components: dict,
    ) -> tuple[bool, dict]:
        if entry.trade_venue != TradeVenue.RAYDIUM or entry.detection_mode.value != "direct_pool":
            return False, {}

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation_usd = max(volume_m5, volume_m15)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = self._buyer_identity_available(components)
        total_trades = max(0, m5_buys + m5_sells)
        age_seconds = max(0.0, time.time() - float(entry.t_added or 0.0))
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        volume_hold_streak = int(getattr(entry, "tracking_volume_hold_streak", 0) or 0)
        buys_hold_streak = int(getattr(entry, "tracking_buys_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        price_change_m5_share_of_m15 = (
            price_change_m5 / max(price_change_m15, 0.0001)
            if price_change_m15 > 0.0
            else None
        )
        early_steady_climb = (
            price_change_m5_share_of_m15 is not None
            and price_change_m5_share_of_m15
            > self.raydium_direct_max_price_change_m5_share_of_m15
            and age_seconds <= self.raydium_direct_steady_climb_window_seconds
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and price_change_m1 is not None
            and price_change_m1
            >= self.raydium_direct_steady_climb_max_negative_price_change_m1
        )
        early_tradeable_runner = (
            60.0 <= age_seconds <= 180.0
            and liq_usd >= 75_000.0
            and volume_confirmation_usd >= 40_000.0
            and m5_buys >= 50
            and total_trades >= 90
            and buy_pressure_ratio >= 0.70
            and momentum_score >= 50.0
            and maturity_score >= 35.0
            and 1.0 <= price_change_m5 <= 18.0
            and (price_change_m1 is None or price_change_m1 >= 0.0)
            and liq_hold_streak >= 1
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
        )

        min_conviction = max(35.0, self.arming_conviction_min - 24.0)
        min_tradeability = max(70.0, self.arming_tradeability_min_score)
        min_maturity = max(24.0, self.raydium_direct_min_maturity_score * 0.5)
        min_volume_confirmation_usd = max(12_000.0, self.raydium_direct_min_volume_confirmation_usd * 0.2)
        min_m5_buys = max(35, self.raydium_direct_min_m5_buys - 10)
        min_total_trades = max(60, self.raydium_direct_min_m5_total_trades - 20)
        min_momentum_score = max(45.0, self.raydium_direct_min_momentum_score)
        min_age_seconds = self.raydium_direct_min_age_seconds
        hold_override = (
            liq_usd >= max(50_000.0, self.raydium_direct_min_liq_usd * 1.25)
            and liq_hold_streak >= max(6, self.raydium_direct_min_persistence_cycles)
            and max(volume_hold_streak, buys_hold_streak)
            >= max(4, self.raydium_direct_min_persistence_cycles)
            and total_trades >= max(180, self.raydium_direct_min_m5_total_trades * 2)
            and m5_buys >= max(140, self.raydium_direct_min_m5_buys * 3)
            and buy_pressure_ratio >= max(0.62, self.raydium_direct_min_buy_pressure_ratio + 0.12)
            and momentum_score >= min_momentum_score
            and price_change_m5 >= self.raydium_direct_min_price_change_m5
            and (price_change_m1 is None or price_change_m1 >= -1.0)
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
        )
        live_participation_override = (
            liq_usd >= 50_000.0
            and liq_hold_streak >= max(30, self.raydium_direct_min_persistence_cycles * 6)
            and volume_m5 >= 5_000.0
            and (volume_m5 / max(liq_usd, 1.0)) >= 0.10
            and total_trades >= 150
            and m5_buys >= 100
            and buy_pressure_ratio >= 0.58
            and momentum_score >= 38.0
            and float(components.get("structure_score", 0.0) or 0.0) >= 35.0
            and maturity_score >= 24.0
            and price_change_m5 >= self.raydium_direct_min_price_change_m5
            and (price_change_m1 is None or price_change_m1 >= -0.5)
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
        )
        effective_min_conviction = (
            max(33.0, min_conviction - 5.0)
            if (hold_override or live_participation_override)
            else min_conviction
        )
        effective_min_tradeability = (
            (
                max(60.0, min_tradeability - 10.0)
                if live_participation_override
                else max(66.0, min_tradeability - 4.0)
            )
            if (hold_override or live_participation_override)
            else min_tradeability
        )
        effective_min_maturity = (
            max(24.0, min_maturity - 1.5)
            if (hold_override or live_participation_override)
            else min_maturity
        )
        effective_min_volume_confirmation_usd = (
            max(4_000.0, min_volume_confirmation_usd * 0.35)
            if (hold_override or live_participation_override)
            else min_volume_confirmation_usd
        )
        effective_min_momentum_score = (
            38.0
            if live_participation_override
            else min_momentum_score
        )

        failures = []
        if age_seconds < min_age_seconds and not early_tradeable_runner:
            failures.append("age_seconds")
        if conviction < effective_min_conviction:
            failures.append("conviction")
        if tradeability_score < effective_min_tradeability:
            failures.append("tradeability_score")
        if liq_usd < self.raydium_direct_min_liq_usd:
            failures.append("liq_usd")
        if maturity_score < effective_min_maturity:
            failures.append("maturity_score")
        if volume_confirmation_usd < effective_min_volume_confirmation_usd:
            failures.append("volume_confirmation_usd")
        if m5_buys < min_m5_buys:
            failures.append("m5_buys")
        if total_trades < min_total_trades:
            failures.append("total_trades")
        if buy_pressure_ratio < self.raydium_direct_min_buy_pressure_ratio:
            failures.append("buy_pressure_ratio")
        if buyer_identity_available and m5_buyers < self.raydium_direct_min_m5_buyers:
            failures.append("m5_buyers")
        if buyer_identity_available and buyer_breadth_ratio < self.raydium_direct_min_buyer_breadth_ratio:
            failures.append("buyer_breadth_ratio")
        if momentum_score < effective_min_momentum_score:
            failures.append("momentum_score")
        if price_change_m5 < self.raydium_direct_min_price_change_m5:
            failures.append("price_change_m5")
        if (
            price_change_m5 > self.raydium_direct_max_price_change_m5
            and not early_steady_climb
            and not early_tradeable_runner
        ):
            failures.append("price_change_m5")
        if price_change_m15 < self.raydium_direct_min_price_change_m15:
            failures.append("price_change_m15")
        if liq_fade_streak > 0:
            failures.append("liquidity_fade")
        if lower_high_streak > 0:
            failures.append("lower_high")
        if (
            liq_hold_streak <= 0
            and volume_confirmation_usd < max(20_000.0, effective_min_volume_confirmation_usd * 1.5)
        ):
            failures.append("steady_liquidity")

        return len(failures) == 0, {
            "arming_gate": "raydium_direct_runner_arming",
            "arming_gate_failures": failures,
            "gate_raydium_direct_arming_age_seconds": round(age_seconds, 2),
            "gate_raydium_direct_arming_conviction": round(conviction, 4),
            "gate_raydium_direct_arming_tradeability_score": round(tradeability_score, 4),
            "gate_raydium_direct_arming_liq_usd": round(liq_usd, 2),
            "gate_raydium_direct_arming_maturity_score": round(maturity_score, 4),
            "gate_raydium_direct_arming_volume_confirmation_usd": round(volume_confirmation_usd, 2),
            "gate_raydium_direct_arming_momentum_score": round(momentum_score, 4),
            "gate_raydium_direct_arming_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_raydium_direct_arming_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_raydium_direct_arming_buyer_identity_available": buyer_identity_available,
            "gate_raydium_direct_arming_m5_buys": m5_buys,
            "gate_raydium_direct_arming_total_trades": total_trades,
            "gate_raydium_direct_arming_price_change_m5": round(price_change_m5, 4),
            "gate_raydium_direct_arming_price_change_m15": round(price_change_m15, 4),
            "gate_raydium_direct_arming_price_change_m5_share_of_m15": (
                round(price_change_m5_share_of_m15, 4)
                if price_change_m5_share_of_m15 is not None
                else None
            ),
            "gate_raydium_direct_arming_hold_override": hold_override,
            "gate_raydium_direct_arming_live_participation_override": live_participation_override,
            "gate_raydium_direct_arming_effective_min_conviction": round(
                effective_min_conviction, 4
            ),
            "gate_raydium_direct_arming_effective_min_tradeability_score": round(
                effective_min_tradeability, 4
            ),
            "gate_raydium_direct_arming_effective_min_maturity_score": round(
                effective_min_maturity, 4
            ),
            "gate_raydium_direct_arming_effective_min_volume_confirmation_usd": round(
                effective_min_volume_confirmation_usd, 2
            ),
            "gate_raydium_direct_arming_early_steady_climb": early_steady_climb,
            "gate_raydium_direct_arming_early_tradeable_runner": early_tradeable_runner,
            "gate_raydium_direct_arming_liq_hold_streak": liq_hold_streak,
            "gate_raydium_direct_arming_volume_hold_streak": volume_hold_streak,
            "gate_raydium_direct_arming_buys_hold_streak": buys_hold_streak,
            "gate_raydium_direct_arming_liq_fade_streak": liq_fade_streak,
            "gate_raydium_direct_arming_lower_high_streak": lower_high_streak,
            "gate_raydium_direct_arming_min_conviction": round(min_conviction, 4),
            "gate_raydium_direct_arming_min_tradeability_score": round(min_tradeability, 4),
            "gate_raydium_direct_arming_min_maturity_score": round(min_maturity, 4),
            "gate_raydium_direct_arming_min_volume_confirmation_usd": round(
                min_volume_confirmation_usd, 2
            ),
            "gate_raydium_direct_arming_min_m5_buys": min_m5_buys,
            "gate_raydium_direct_arming_min_total_trades": min_total_trades,
            "gate_raydium_direct_arming_min_momentum_score": round(
                effective_min_momentum_score, 4
            ),
        }

    def _passes_raydium_live_participation_stage_promotion(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        tradeability_score: float,
        maturity_score: float,
        components: dict,
    ) -> bool:
        if entry.trade_venue != TradeVenue.RAYDIUM or entry.detection_mode != DetectionMode.DIRECT_POOL:
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        total_trades = m5_buys + m5_sells
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)

        return (
            conviction >= 45.0
            and tradeability_score >= 68.0
            and maturity_score >= 24.0
            and liq_usd >= 50_000.0
            and volume_m5 >= 5_000.0
            and (volume_m5 / max(liq_usd, 1.0)) >= 0.10
            and total_trades >= 150
            and m5_buys >= 100
            and buy_pressure_ratio >= 0.58
            and momentum_score >= 38.0
            and structure_score >= 50.0
            and price_change_m5 >= self.raydium_direct_min_price_change_m5
            and liq_hold_streak >= max(30, self.raydium_direct_min_persistence_cycles * 6)
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
        )

    def _passes_dead_flow_dormancy_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
    ) -> tuple[bool, dict]:
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        liq_known = bool(components.get("liq_known"))
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        maturity_delta = float(components.get("maturity_delta", 0.0) or 0.0)
        ascending_m1_volume_persistence = bool(
            components.get("ascending_m1_volume_persistence", False)
        )
        ascending_m1_volume_fast_track = bool(
            components.get("ascending_m1_volume_fast_track", False)
        )
        m1_volume_cliff = bool(components.get("m1_volume_cliff", False))

        volume_m5_over_liq_ratio = volume_m5 / max(liq_usd, 1.0)
        volume_m15_over_liq_ratio = volume_m15 / max(liq_usd, 1.0)
        context = {
            "dead_flow_gate": False,
            "dead_flow_liq_usd": round(liq_usd, 4),
            "dead_flow_price_change_m5": round(price_change_m5, 4),
            "dead_flow_price_change_m15": round(price_change_m15, 4),
            "dead_flow_volume_m5": round(volume_m5, 4),
            "dead_flow_volume_m15": round(volume_m15, 4),
            "dead_flow_volume_m5_over_liq_ratio": round(volume_m5_over_liq_ratio, 4),
            "dead_flow_volume_m15_over_liq_ratio": round(volume_m15_over_liq_ratio, 4),
            "dead_flow_volume_acceleration": round(volume_acceleration, 4),
            "dead_flow_maturity_delta": round(maturity_delta, 4),
            "dead_flow_ascending_m1_volume_persistence": ascending_m1_volume_persistence,
            "dead_flow_ascending_m1_volume_fast_track": ascending_m1_volume_fast_track,
            "dead_flow_m1_volume_cliff": m1_volume_cliff,
            "dead_flow_min_cycles": self.dead_flow_min_cycles,
        }
        failures: list[str] = []

        if self._passes_early_pumpswap_grad_flow_gate(
            entry=entry,
            conviction=float(entry.latest_conviction or 0.0),
            components=components,
        ):
            context["dead_flow_failures"] = ["early_grad_window"]
            return False, context
        if self._passes_pumpswap_grad_live_market_keepalive(
            entry=entry,
            components=components,
        ):
            context["dead_flow_failures"] = ["live_market_keepalive"]
            return False, context
        if self._passes_pumpswap_grad_participation_watch_keepalive(
            entry=entry,
            components=components,
        ):
            context["dead_flow_failures"] = ["participation_watch_keepalive"]
            return False, context
        if self._passes_pumpswap_grad_high_liq_participation_keepalive(
            entry=entry,
            components=components,
        ):
            context["dead_flow_failures"] = ["high_liq_participation_keepalive"]
            return False, context
        if self._passes_pumpswap_grad_high_churn_breakout_keepalive(
            entry=entry,
            components=components,
        ):
            context["dead_flow_failures"] = ["high_churn_breakout_keepalive"]
            return False, context
        live_recovery_passes, _ = self._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=conviction,
            components=components,
        )
        if live_recovery_passes:
            context["dead_flow_failures"] = ["live_recovery"]
            return False, context

        unavailable_fields = set(components.get("_market_unavailable_fields") or [])
        market_source = str(components.get("_market_data_source") or "")
        market_primary = str(components.get("_market_data_primary") or "")
        flow_unavailable = (
            "volume_m5" in unavailable_fields
            or "m5_buys" in unavailable_fields
            or (
                volume_m5 <= 0.0
                and volume_m15 <= 0.0
                and int(components.get("m5_buys", 0) or 0) <= 0
                and int(components.get("m5_sells", 0) or 0) <= 0
            )
        )
        vendor_market_present = (
            "dexscreener" in market_source
            or "gecko" in market_source
            or "vendor" in market_source
            or "dexscreener" in market_primary
            or "gecko" in market_primary
        )
        if (
            self._is_early_pumpswap_grad_window(entry)
            and flow_unavailable
            and not vendor_market_present
            and liq_known
            and liq_usd >= max(15_000.0, self.signal_min_liq_usd * 0.75)
        ):
            context["dead_flow_failures"] = ["pumpswap_grad_vendor_flow_warmup"]
            context["dead_flow_market_source"] = market_source
            context["dead_flow_market_primary"] = market_primary
            context["dead_flow_unavailable_fields"] = sorted(unavailable_fields)
            return False, context

        if (
            self._is_raydium_direct_entry(entry)
            and not self._raydium_direct_has_activity_components(components)
        ):
            raydium_liq_reference = max(
                liq_usd,
                self._raydium_direct_liquidity_reference(entry, components=components),
            )
            if (
                raydium_liq_reference
                >= max(50_000.0, self.raydium_direct_min_liq_usd)
                and next_cycle_count < self.raydium_direct_screening_max_cycles
                and int(getattr(entry, "tracking_liq_fade_streak", 0) or 0) <= 1
                and int(getattr(entry, "tracking_lower_high_streak", 0) or 0) <= 1
            ):
                context["dead_flow_failures"] = ["raydium_direct_indexing_warmup"]
                context["dead_flow_raydium_liq_reference"] = round(
                    raydium_liq_reference, 4
                )
                context["dead_flow_raydium_screening_max_cycles"] = (
                    self.raydium_direct_screening_max_cycles
                )
                return False, context

        if next_cycle_count < self.dead_flow_min_cycles:
            failures.append("cycle_count")
        if not liq_known or liq_usd < HOTLIST_DEAD_TOKEN_LIQUIDITY_USD:
            failures.append("liquidity_known")
        if m1_volume_cliff and not failures:
            context["dead_flow_gate"] = True
            context["dead_flow_failures"] = []
            return True, context
        if price_change_m5 > self.dead_flow_max_price_change_m5:
            failures.append("price_change_m5")
        if price_change_m15 > self.dead_flow_max_price_change_m15:
            failures.append("price_change_m15")
        if volume_m5_over_liq_ratio > self.dead_flow_max_volume_m5_over_liq_ratio:
            failures.append("volume_m5_over_liq_ratio")
        if volume_m15_over_liq_ratio > self.dead_flow_max_volume_m15_over_liq_ratio:
            failures.append("volume_m15_over_liq_ratio")
        if volume_acceleration > self.dead_flow_max_volume_acceleration:
            failures.append("volume_acceleration")
        if maturity_delta > self.dead_flow_max_maturity_delta:
            failures.append("maturity_delta")
        if ascending_m1_volume_persistence:
            failures.append("ascending_m1_volume_persistence")
        if ascending_m1_volume_fast_track:
            failures.append("ascending_m1_volume_fast_track")

        context["dead_flow_failures"] = failures
        if failures:
            return False, context
        context["dead_flow_gate"] = True
        return True, context

    def _passes_no_context_persistence_trigger(self, history: list[float]) -> bool:
        if self.no_context_persistence_cycles <= 1:
            return bool(history) and history[-1] >= self.no_context_persistence_threshold
        if len(history) < self.no_context_persistence_cycles:
            return False
        recent = history[-self.no_context_persistence_cycles :]
        return all(score >= self.no_context_persistence_threshold for score in recent)

    def _passes_no_context_persistence_signal_gate(
        self,
        *,
        entry: HotlistEntry,
        next_cycle_count: int,
        components: dict,
    ) -> tuple[bool, dict]:
        if not self._is_no_context_pump_grad(entry):
            return True, {}
        if self._is_early_pumpswap_grad_window(entry):
            return True, {
                "gate_signal_profile": str(components.get("signal_profile", "monitor")),
                "gate_maturity_phase": str(components.get("maturity_phase", "noise")),
                "gate_maturity_score": round(
                    float(components.get("maturity_score", 0.0) or 0.0),
                    4,
                ),
                "persistence_requirement": "early_grad_window_bypass",
            }

        signal_profile = str(components.get("signal_profile", "monitor"))
        maturity_phase = str(components.get("maturity_phase", "noise"))
        maturity_score = float(components.get("maturity_score", 0.0) or 0.0)
        context = {
            "gate_signal_profile": signal_profile,
            "gate_maturity_phase": maturity_phase,
            "gate_maturity_score": round(maturity_score, 4),
            "gate_no_context_persistence_min_signal_cycles": (
                self.no_context_persistence_min_signal_cycles
            ),
            "gate_no_context_persistence_min_maturity_score": round(
                self.no_context_persistence_min_maturity_score, 4
            ),
        }
        if signal_profile == "monitor" or maturity_phase in {"noise", "ignition"}:
            return False, {
                **context,
                "persistence_requirement": "post_ignition_signal_profile",
            }
        if (
            next_cycle_count < self.no_context_persistence_min_signal_cycles
            and maturity_score < self.no_context_persistence_min_maturity_score
        ):
            return False, {
                **context,
                "persistence_requirement": (
                    f"cycles>={self.no_context_persistence_min_signal_cycles}"
                    f" or maturity_score>={self.no_context_persistence_min_maturity_score}"
                ),
            }
        return True, context

    def _build_m1_volume_buckets(
        self,
        *,
        entry: HotlistEntry,
        observed_at: float,
        components: dict,
    ) -> list[dict]:
        true_m1_available = bool(components.get("_has_true_m1_volume")) and (
            components.get("volume_m1") is not None
        )
        minute_start = int(observed_at // 60) * 60
        volume_m1 = round(float(components.get("volume_m1", 0.0) or 0.0), 2)
        buckets: list[dict] = []
        for bucket in list(entry.m1_volume_buckets or []):
            if not isinstance(bucket, dict):
                continue
            bucket_minute = _intish(bucket.get("minute_start"))
            if bucket_minute <= 0:
                continue
            bucket_volume = _floatish(
                bucket.get(
                    "volume_usd",
                    bucket.get("volume_m1", bucket.get("volume_m5", 0.0)),
                )
            )
            buckets.append(
                {
                    "minute_start": bucket_minute,
                    "volume_usd": round(bucket_volume, 2),
                    "true_m1": bool(bucket.get("true_m1", False)),
                }
            )

        true_buckets = [bucket for bucket in buckets if bucket.get("true_m1")]
        if not true_m1_available:
            return true_buckets[-6:]

        if true_buckets and true_buckets[-1]["minute_start"] == minute_start:
            true_buckets[-1]["volume_usd"] = volume_m1
        else:
            true_buckets.append(
                {
                    "minute_start": minute_start,
                    "volume_usd": volume_m1,
                    "true_m1": True,
                }
            )
        return true_buckets[-6:]

    def _evaluate_ascending_m1_volume_persistence(
        self,
        *,
        components: dict,
        m1_volume_buckets: list[dict],
        observed_at: float,
    ) -> tuple[bool, dict]:
        current_minute_start = int(observed_at // 60) * 60
        closed = [
            bucket
            for bucket in m1_volume_buckets
            if _intish(bucket.get("minute_start")) < current_minute_start
        ]
        if len(closed) < 3:
            return False, {
                "ascending_m1_volume_sequence": [],
                "ascending_m1_volume_step_ratios": [],
            }

        window = closed[-3:]
        minutes = [_intish(bucket.get("minute_start")) for bucket in window]
        volumes = [
            _floatish(bucket.get("volume_usd", bucket.get("volume_m5", 0.0)))
            for bucket in window
        ]
        consecutive = all(
            later - earlier == 60 for earlier, later in zip(minutes, minutes[1:])
        )
        step_ratios = [
            round(
                ((later / max(earlier, 1.0)) - 1.0) if earlier > 0.0 else 0.0,
                4,
            )
            for earlier, later in zip(volumes, volumes[1:])
        ]
        rising = all(later > earlier for earlier, later in zip(volumes, volumes[1:]))
        min_step = all(ratio >= self.ascending_m1_volume_min_step_ratio for ratio in step_ratios)
        min_volume = all(
            volume >= self.ascending_m1_volume_min_volume_m5_usd for volume in volumes
        )
        passes = consecutive and rising and min_step and min_volume
        return passes, {
            "ascending_m1_volume_sequence": [round(volume, 2) for volume in volumes],
            "ascending_m1_volume_step_ratios": step_ratios,
        }

    def _detect_m1_volume_cliff(
        self,
        *,
        m1_volume_buckets: list[dict],
        observed_at: float,
    ) -> tuple[bool, dict]:
        current_minute_start = int(observed_at // 60) * 60
        closed = [
            {
                "minute_start": _intish(bucket.get("minute_start")),
                "volume_usd": _floatish(
                    bucket.get("volume_usd", bucket.get("volume_m5", 0.0))
                ),
            }
            for bucket in m1_volume_buckets
            if _intish(bucket.get("minute_start")) < current_minute_start
        ]
        persistence = self.m1_volume_cliff_persistence_buckets
        lookback = self.m1_volume_cliff_lookback_buckets
        context = {
            "m1_volume_cliff": False,
            "m1_volume_cliff_sequence": [],
            "m1_volume_cliff_peak_volume": 0.0,
            "m1_volume_cliff_peak_minute_start": 0,
            "m1_volume_cliff_threshold_volume": 0.0,
            "m1_volume_cliff_persistence_buckets": persistence,
        }

        if len(closed) < persistence + 1:
            return False, context

        collapse_window = closed[-persistence:]
        baseline_window = closed[-(persistence + lookback) : -persistence]
        if not baseline_window:
            return False, context

        collapse_minutes = [bucket["minute_start"] for bucket in collapse_window]
        baseline_minutes = [bucket["minute_start"] for bucket in baseline_window]
        if not all(
            later - earlier == 60 for earlier, later in zip(collapse_minutes, collapse_minutes[1:])
        ):
            return False, context
        if baseline_minutes and collapse_minutes:
            expected_gap = collapse_minutes[0] - baseline_minutes[-1]
            if expected_gap != 60:
                return False, context

        peak_bucket = max(baseline_window, key=lambda bucket: bucket["volume_usd"])
        peak_volume = float(peak_bucket["volume_usd"])
        if peak_volume < self.m1_volume_cliff_min_peak_volume_usd:
            return False, context

        threshold_volume = peak_volume * self.m1_volume_cliff_collapse_ratio
        collapse_volumes = [float(bucket["volume_usd"]) for bucket in collapse_window]
        context.update(
            {
                "m1_volume_cliff_sequence": [round(volume, 2) for volume in collapse_volumes],
                "m1_volume_cliff_peak_volume": round(peak_volume, 2),
                "m1_volume_cliff_peak_minute_start": int(peak_bucket["minute_start"]),
                "m1_volume_cliff_threshold_volume": round(threshold_volume, 2),
            }
        )
        if all(volume <= threshold_volume for volume in collapse_volumes):
            context["m1_volume_cliff"] = True
            return True, context
        return False, context

    def _passes_ascending_m1_volume_fast_track(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        ascending_m1_volume_persistence: bool,
    ) -> bool:
        if not ascending_m1_volume_persistence:
            return False
        if not self._is_no_context_pump_grad(entry):
            return False

        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        conviction_floor = max(
            self.arming_conviction_min,
            self.no_context_persistence_threshold
            - self.ascending_m1_volume_fast_track_conviction_gap,
        )

        return (
            conviction >= conviction_floor
            and volume_m5 >= self.ascending_m1_volume_min_volume_m5_usd
            and m5_buys >= self.ascending_m1_volume_min_m5_buys
            and (
                not buyer_identity_available
                or m5_buyers >= self.ascending_m1_volume_min_m5_buyers
            )
            and buy_pressure_ratio >= self.ascending_m1_volume_min_buy_pressure_ratio
            and (
                not buyer_identity_available
                or buyer_breadth_ratio >= self.ascending_m1_volume_min_buyer_breadth_ratio
            )
            and price_change_m5 <= self.ascending_m1_volume_max_price_change_m5
        )

    def _compute_no_context_blowoff_penalty(
        self,
        *,
        price_change_m5: float,
        buy_pressure_ratio: float,
        buyer_breadth_ratio: float,
    ) -> float:
        if price_change_m5 <= self.no_context_blowoff_price_change_m5:
            return 0.0
        if buy_pressure_ratio >= self.no_context_blowoff_buy_pressure_max:
            return 0.0
        if buyer_breadth_ratio >= self.no_context_blowoff_buyer_breadth_max:
            return 0.0

        price_excess = min(
            (price_change_m5 - self.no_context_blowoff_price_change_m5)
            / max(self.no_context_blowoff_price_change_m5, 1.0),
            1.0,
        )
        bp_gap = min(
            (self.no_context_blowoff_buy_pressure_max - buy_pressure_ratio)
            / max(self.no_context_blowoff_buy_pressure_max - 0.50, 0.01),
            1.0,
        )
        breadth_gap = min(
            (self.no_context_blowoff_buyer_breadth_max - buyer_breadth_ratio)
            / max(self.no_context_blowoff_buyer_breadth_max - 0.15, 0.01),
            1.0,
        )
        return ((price_excess + bp_gap + breadth_gap) / 3.0) * self.no_context_blowoff_penalty_max

    def _uses_momentum_priority_conviction(
        self,
        *,
        entry: HotlistEntry,
        phase_signal_profile: str,
        liq_usd: float,
        volume_m5: float,
        volume_m15: float,
        m5_buys: int,
        buy_pressure_ratio: float,
        buyer_identity_available: bool,
        buyer_breadth_ratio: float,
        momentum_score: float,
        structure_score: float,
        volume_acceleration: float,
        price_change_m5: float,
        price_change_m1: float | None,
    ) -> bool:
        if phase_signal_profile == "early_sniper":
            return True
        if not self._is_pumpswap_grad(entry) or not self._is_early_pumpswap_grad_window(entry):
            return False

        volume_confirmation = max(volume_m5, volume_m15)
        if liq_usd < self.pre_spike_fast_min_liq_usd:
            return False
        if volume_confirmation < self.pre_spike_fast_min_volume_confirmation_usd:
            return False
        if m5_buys < self.pre_spike_fast_min_m5_buys:
            return False
        if buy_pressure_ratio < self.pre_spike_fast_min_buy_pressure_ratio:
            return False
        if momentum_score < self.pre_spike_fast_min_momentum_score:
            return False
        if structure_score < self.pre_spike_fast_min_structure_score:
            return False
        if volume_acceleration < self.pre_spike_fast_min_volume_acceleration:
            return False
        if (
            price_change_m5 < self.pre_spike_fast_min_price_change_m5
            or price_change_m5 > self.pre_spike_fast_max_price_change_m5
        ):
            return False
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False
        if (
            buyer_identity_available
            and buyer_breadth_ratio < self.pre_spike_fast_min_buyer_breadth_ratio
        ):
            return False
        return True

    def _compute_raydium_steady_runner_conviction_uplift(
        self,
        *,
        entry: HotlistEntry,
        liq_usd: float,
        volume_m5: float,
        volume_m15: float,
        volume_m30: float,
        m5_buys: int,
        m5_sells: int,
        buy_pressure_ratio: float,
        momentum_score: float,
        structure_score: float,
        maturity_score: float,
        price_change_m5: float,
        price_change_m15: float,
    ) -> float:
        if (
            entry.trade_venue != TradeVenue.RAYDIUM
            or entry.detection_mode != DetectionMode.DIRECT_POOL
        ):
            return 0.0

        total_trades = max(m5_buys + m5_sells, 0)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        volume_hold_streak = int(getattr(entry, "tracking_volume_hold_streak", 0) or 0)
        buys_hold_streak = int(getattr(entry, "tracking_buys_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        sustained_volume = max(volume_m15, volume_m30 / 2.0, volume_m5)
        current_participation_passes = (
            sustained_volume >= 45_000.0
            and m5_buys >= 100
            and total_trades >= 160
            and buy_pressure_ratio >= 0.68
        )
        mid_liq_participation_passes = (
            liq_usd >= 50_000.0
            and liq_usd < 75_000.0
            and volume_m5 >= 5_000.0
            and (volume_m5 / max(liq_usd, 1.0)) >= 0.10
            and m5_buys >= 100
            and total_trades >= 150
            and buy_pressure_ratio >= 0.58
            and momentum_score >= 35.0
            and structure_score >= 35.0
            and maturity_score >= 24.0
            and 0.5 <= price_change_m5 <= 18.0
            and price_change_m15 <= self.raydium_direct_max_price_change_m15
        )
        steady_flow_passes = (
            liq_hold_streak >= 8
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and (
                max(volume_hold_streak, buys_hold_streak) >= 2
                or current_participation_passes
                or mid_liq_participation_passes
            )
        )
        if not steady_flow_passes:
            return 0.0
        inferred_sustained_volume = (
            volume_m15
            if volume_m15 > 0.0
            else (volume_m5 * 3.0 if steady_flow_passes and liq_hold_streak >= 8 else volume_m5)
        )
        sustained_volume = max(inferred_sustained_volume, volume_m30 / 2.0, volume_m5)
        if mid_liq_participation_passes:
            volume_ratio_bonus = _clamp(
                ((volume_m5 / max(liq_usd, 1.0)) - 0.10) / 0.12,
                0.0,
                1.0,
            ) * 3.0
            pressure_bonus = (
                _clamp((buy_pressure_ratio - 0.58) / 0.18, 0.0, 1.0) * 2.0
            )
            participation_bonus = _clamp((total_trades - 150.0) / 180.0, 0.0, 1.0) * 2.0
            hold_bonus = _clamp((liq_hold_streak - 8.0) / 80.0, 0.0, 1.0) * 2.0
            return round(
                10.0
                + volume_ratio_bonus
                + pressure_bonus
                + participation_bonus
                + hold_bonus,
                4,
            )
        if liq_usd < 75_000.0:
            return 0.0
        if sustained_volume < 45_000.0:
            return 0.0
        if m5_buys < 75 or total_trades < 120:
            return 0.0
        if buy_pressure_ratio < 0.62:
            return 0.0
        if momentum_score < 38.0 or structure_score < 28.0 or maturity_score < 28.0:
            return 0.0
        if price_change_m5 < 1.0 or price_change_m5 > 14.0:
            return 0.0
        if price_change_m15 > self.raydium_direct_max_price_change_m15:
            return 0.0

        liq_bonus = _clamp((liq_usd - 75_000.0) / 75_000.0, 0.0, 1.0) * 4.0
        volume_bonus = _clamp((sustained_volume - 45_000.0) / 100_000.0, 0.0, 1.0) * 3.0
        pressure_bonus = (
            _clamp((buy_pressure_ratio - 0.62) / 0.20, 0.0, 1.0) * 2.5
        )
        momentum_bonus = _clamp((momentum_score - 38.0) / 22.0, 0.0, 1.0) * 3.0
        structure_bonus = _clamp((structure_score - 28.0) / 24.0, 0.0, 1.0) * 2.5
        hold_bonus = _clamp((liq_hold_streak - 8.0) / 80.0, 0.0, 1.0) * 2.0
        return round(
            18.0
            + liq_bonus
            + volume_bonus
            + pressure_bonus
            + momentum_bonus
            + structure_bonus
            + hold_bonus,
            4,
        )

    def _compute_raydium_steady_runner_tradeability_uplift(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> float:
        if (
            entry.trade_venue != TradeVenue.RAYDIUM
            or entry.detection_mode != DetectionMode.DIRECT_POOL
        ):
            return 0.0

        steady_runner_bonus = float(components.get("raydium_steady_runner_bonus", 0.0) or 0.0)
        if steady_runner_bonus <= 0.0:
            return 0.0

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        total_trades = m5_buys + m5_sells
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        volume_hold_streak = int(getattr(entry, "tracking_volume_hold_streak", 0) or 0)
        buys_hold_streak = int(getattr(entry, "tracking_buys_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)

        sustained_volume = max(volume_m15, volume_m5)
        mid_liq_participation_passes = (
            liq_usd >= 50_000.0
            and liq_usd < 75_000.0
            and volume_m5 >= 5_000.0
            and (volume_m5 / max(liq_usd, 1.0)) >= 0.10
            and m5_buys >= 100
            and total_trades >= 150
            and buy_pressure_ratio >= 0.58
            and momentum_score >= 35.0
            and structure_score >= 35.0
            and 0.5 <= price_change_m5 <= 18.0
            and liq_hold_streak >= 8
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
        )
        if mid_liq_participation_passes:
            volume_ratio_component = _clamp(
                ((volume_m5 / max(liq_usd, 1.0)) - 0.10) / 0.12,
                0.0,
                1.0,
            )
            hold_component = _clamp((liq_hold_streak - 8.0) / 80.0, 0.0, 1.0)
            uplift = 8.0 + (steady_runner_bonus * 0.30) + (
                (volume_ratio_component + hold_component) / 2.0
            ) * 4.0
            return round(_clamp(uplift, 0.0, 16.0), 4)
        if liq_usd < 75_000.0:
            return 0.0
        if sustained_volume < 45_000.0:
            return 0.0
        if buy_pressure_ratio < 0.62:
            return 0.0
        if momentum_score < 38.0:
            return 0.0
        if structure_score < 24.0:
            return 0.0
        if price_change_m5 < 1.0 or price_change_m5 > 14.0:
            return 0.0
        if liq_hold_streak < 8:
            return 0.0
        if max(volume_hold_streak, buys_hold_streak) < 2:
            return 0.0
        if liq_fade_streak > 0 or lower_high_streak > 0:
            return 0.0

        liq_component = _clamp((liq_usd - 75_000.0) / 75_000.0, 0.0, 1.0)
        volume_component = _clamp((sustained_volume - 45_000.0) / 90_000.0, 0.0, 1.0)
        hold_component = _clamp((liq_hold_streak - 8.0) / 80.0, 0.0, 1.0)
        uplift = 10.0 + (steady_runner_bonus * 0.35) + (
            (liq_component + volume_component + hold_component) / 3.0
        ) * 6.0
        return round(_clamp(uplift, 0.0, 20.0), 4)

    def _classify_continuation_style(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        next_cycle_count: int,
    ) -> str:
        if not self._is_pumpswap_grad(entry):
            return "standard_continuation"

        liq_usd = float(components.get("liq_usd", 0.0))
        volume_m5 = float(components.get("volume_m5", 0.0))
        volume_m15 = float(components.get("volume_m15", 0.0))
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        new_buyers_ratio = float(components.get("new_buyers_ratio", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))
        volume_ratio = (
            (volume_m15 / max(volume_m5, 1.0)) if volume_m5 > 0.0 else 0.0
        )

        if (
            self._is_pumpswap_grad(entry)
            and self._is_early_pumpswap_grad_window(entry)
            and liq_usd >= max(self.signal_min_liq_usd, 20_000.0)
            and volume_m5 >= 20_000.0
            and buy_pressure_ratio >= 0.60
            and buyer_breadth_ratio >= 0.45
            and new_buyers_ratio >= 0.70
            and 0.0 <= price_change_m5 <= 120.0
        ):
            return "broad_continuation"

        if (
            liq_usd >= 50_000.0
            and buy_pressure_ratio >= 0.65
            and buyer_breadth_ratio >= 0.55
            and new_buyers_ratio >= 0.85
            and maturity_score >= 65.0
            and maturity_delta > 0.0
            and volume_m15 >= 20_000.0
            and volume_ratio >= 2.0
            and 0.0 <= price_change_m5 <= self.pumpswap_grad_burst_price_change_m5
        ):
            return "broad_continuation"

        if (
            self._is_no_context_pump_grad(entry)
            and liq_usd >= max(self.signal_min_liq_usd, 20_000.0)
            and buy_pressure_ratio >= self.broad_sponsorship_min_buy_pressure_ratio
            and buyer_breadth_ratio >= self.broad_sponsorship_min_buyer_breadth_ratio
            and new_buyers_ratio >= 0.80
            and maturity_score >= self.broad_sponsorship_min_maturity_score
            and maturity_delta >= 0.0
            and volume_m15 >= self.broad_sponsorship_min_volume_m15_usd
            and volume_ratio >= 2.5
            and price_change_m5 >= self.broad_sponsorship_max_negative_price_change_m5
            and price_change_m5 <= self.standard_continuation_max_price_change_m5_for_late_entry
        ):
            return "broad_sponsorship_continuation"

        if self._is_bursty_early_pumpswap_grad(
            next_cycle_count=next_cycle_count,
            price_change_m5=price_change_m5,
            volume_m5=volume_m5,
            volume_m15=volume_m15,
        ):
            return "burst_continuation"

        return "standard_continuation"

    async def _emit_trade_signal(
        self,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
        *,
        trigger_path: str,
        current_tape_gate_context: dict | None = None,
        ready_to_fire_reason: str | None = None,
        ready_to_fire_extra: dict | None = None,
    ) -> None:
        await self.hotlist_store.set_lifecycle_state(
            entry.mint,
            lifecycle_state="ready_to_fire",
            reason=ready_to_fire_reason or f"trigger:{trigger_path}",
            extra={
                "tradeable_signal_lane": components.get("tradeable_signal_lane"),
                "signal_stage": (
                    components.get("signal_stage_at_fire")
                    or components.get("signal_stage")
                    or getattr(entry, "signal_stage", None)
                ),
                **(ready_to_fire_extra or {}),
            },
        )
        event = TradeSignalEvent(
            mint=entry.mint,
            conviction=conviction,
            source=entry.source,
            source_detail=entry.source_detail,
            source_platform=entry.source_platform.value,
            trade_venue=entry.trade_venue.value,
            detection_mode=entry.detection_mode.value,
            pool_address=entry.pool_address or None,
            lp_mint=entry.lp_mint or None,
            peak_prescore=entry.peak_prescore,
            pre_boost=entry.pre_boost,
            liq_usd=components.get("liq_usd", 0.0),
            price_change_m5=components.get("price_change_m5", 0.0),
            price_usd_at_signal=components.get("price_usd"),
            volume_m5=components.get("volume_m5", 0.0),
            volume_m15=components.get("volume_m15", 0.0),
            volume_acceleration=components.get("volume_acceleration", 0.0),
            m5_buys=components.get("m5_buys", 0),
            m5_sells=components.get("m5_sells", 0),
            m5_buyers=components.get("m5_buyers", 0),
            m5_sellers=components.get("m5_sellers", 0),
            buy_pressure_ratio=components.get("buy_pressure_ratio", 0.0),
            buyer_breadth_ratio=components.get("buyer_breadth_ratio", 0.0),
            momentum_score=components.get("momentum_score", 0.0),
            structure_score=components.get("structure_score", 0.0),
            maturity_score=components.get("maturity_score", 0.0),
            maturity_delta=components.get("maturity_delta", 0.0),
            maturity_phase=components.get("maturity_phase"),
            signal_profile=components.get("signal_profile"),
            continuation_style=components.get("continuation_style"),
            is_mature=components.get("is_mature"),
            tradeable_signal_lane=components.get("tradeable_signal_lane"),
            signal_stage_at_fire=(
                components.get("signal_stage_at_fire")
                or components.get("signal_stage")
                or getattr(entry, "signal_stage", None)
            ),
            buyer_identity_available=components.get("buyer_identity_available"),
            market_data_source=components.get("_market_data_source"),
            new_buyers_ratio=components.get("new_buyers_ratio", 0.0),
            top_wallet_share_estimate=components.get("top_wallet_share_estimate", 0.0),
            unique_traders_m5=components.get("unique_traders_m5", 0),
            two_sided_signer_ratio=components.get("two_sided_signer_ratio", 0.0),
            same_signer_flip_ratio=components.get("same_signer_flip_ratio", 0.0),
            conviction_model=components.get("conviction_model"),
            pre_floor_conviction=components.get("pre_floor_conviction", conviction),
            trigger_path=trigger_path,
            current_tape_gate=(current_tape_gate_context or {}).get("current_tape_gate"),
            current_tape_failures=list((current_tape_gate_context or {}).get("current_tape_failures") or []),
            late_continuation_uplift=components.get("late_continuation_uplift", 0.0),
            tradeability_uplift=components.get("tradeability_uplift", 0.0),
            mature_tradeability_uplift=components.get("mature_tradeability_uplift", 0.0),
            ascending_m1_volume_persistence=bool(
                components.get("ascending_m1_volume_persistence", False)
            ),
            ascending_m1_volume_fast_track=bool(
                components.get("ascending_m1_volume_fast_track", False)
            ),
            shadow_archetype=components.get("shadow_archetype"),
            shadow_archetype_score=components.get("shadow_archetype_score", 0.0),
            shadow_archetype_scores=dict(components.get("shadow_archetype_scores") or {}),
            shadow_archetype_would_fire=bool(components.get("shadow_archetype_would_fire", False)),
            shadow_archetype_trigger=components.get("shadow_archetype_trigger"),
            cycle_count=next_cycle_count,
            risk_flags=self._risk_flags_for_entry(entry),
            buy_volume_m5_usd=components.get("buy_volume_m5_usd", 0.0),
            sell_volume_m5_usd=components.get("sell_volume_m5_usd", 0.0),
            buy_sell_volume_ratio=components.get("buy_sell_volume_ratio", 0.0),
            buy_volume_dominance_uplift=components.get("buy_volume_dominance_uplift", 0.0),
        )
        await self.event_bus.publish("trade_signal", event)
        logger.info(
            "trade_signal_fired",
            mint=entry.mint,
            conviction=round(conviction, 4),
            conviction_level="high" if conviction >= 85.0 else "medium" if conviction >= 75.0 else "low",
            source=entry.source,
            peak_prescore=entry.peak_prescore,
            cycles=next_cycle_count,
            **components,
        )

    def _is_raydium_direct_entry(self, entry: HotlistEntry) -> bool:
        return (
            entry.trade_venue == TradeVenue.RAYDIUM
            and entry.detection_mode == DetectionMode.DIRECT_POOL
        )

    def _raydium_direct_liquidity_reference(
        self,
        entry: HotlistEntry,
        *,
        components: dict | None = None,
    ) -> float:
        values: list[float] = [
            float(getattr(entry, "tracking_peak_liq_usd", 0.0) or 0.0)
        ]
        values.extend(
            float(value or 0.0)
            for value in list(getattr(entry, "liq_usd_history", []) or [])[-5:]
        )
        cached_snapshot = getattr(entry, "cached_gecko_snapshot", None) or {}
        values.append(float(cached_snapshot.get("liq_usd", 0.0) or 0.0))
        if components:
            values.append(float(components.get("liq_usd", 0.0) or 0.0))
        return max(values) if values else 0.0

    def _raydium_direct_has_activity_components(self, components: dict) -> bool:
        activity_fields = (
            "volume_m5",
            "volume_m15",
            "volume_m30",
            "m5_buys",
            "m5_sells",
            "m5_buyers",
            "m5_sellers",
        )
        return any(
            float(components.get(field, 0.0) or 0.0) > 0.0
            for field in activity_fields
        )

    def _raydium_direct_needs_gecko_fallback(
        self,
        entry: HotlistEntry,
        *,
        tier: str,
    ) -> bool:
        if not self._is_raydium_direct_entry(entry):
            return False
        if entry.status != HotlistStatus.ACTIVE:
            return False
        if tier == "high":
            return True
        signal_stage = str(getattr(entry, "signal_stage", "") or "screening")
        if signal_stage in {"arming", "confirmed"}:
            return True
        if int(getattr(entry, "cycle_count", 0) or 0) >= self.raydium_direct_screening_max_cycles:
            return False
        return (
            self._raydium_direct_liquidity_reference(entry)
            >= max(50_000.0, self.raydium_direct_min_liq_usd)
        )

    def _market_snapshot_tier_for_entry(self, entry: HotlistEntry) -> str:
        if entry.status in {HotlistStatus.SIGNAL_TRACKING, HotlistStatus.SIGNALED}:
            return "high"
        if entry.signal_stage in {"arming", "confirmed"}:
            return "high"
        if entry.trade_venue == TradeVenue.PUMPSWAP:
            if (
                entry.detection_mode.value != "direct_pool"
                and (
                    entry.latest_tradeability_score >= max(self.tradeability_floor_min_score - 6.0, 58.0)
                    or entry.latest_conviction >= max(self.signal_threshold - 10.0, 64.0)
                    or (
                        self._is_early_pumpswap_grad_window(entry)
                        and entry.latest_momentum_score >= 55.0
                        and entry.latest_structure_score >= 58.0
                    )
                )
            ):
                return "medium"
            if (
                entry.detection_mode.value == "direct_pool"
                and (
                    entry.latest_conviction >= max(self.signal_threshold - 12.0, 60.0)
                    or entry.cycle_count <= 2
                )
            ):
                return "medium"
            return "low"
        if (
            entry.trade_venue == TradeVenue.RAYDIUM
            and entry.status == HotlistStatus.ACTIVE
        ):
            if entry.latest_conviction >= max(self.signal_threshold - 12.0, 60.0):
                return "medium"
            if (
                self._is_raydium_direct_entry(entry)
                and int(getattr(entry, "cycle_count", 0) or 0)
                < self.raydium_direct_screening_max_cycles
                and self._raydium_direct_liquidity_reference(entry)
                >= max(50_000.0, self.raydium_direct_min_liq_usd)
            ):
                return "medium"
        return "low"

    async def _fetch_market_data(self, entries: list[HotlistEntry]) -> dict[str, dict]:
        now = time.time()
        if self.market_snapshot_service is not None:
            if not entries:
                await self.market_snapshot_service.clear_interest("hotlist_momentum")
                return {}
            requests = [
                MarketSnapshotRequest(
                    mint=entry.mint,
                    trade_venue=entry.trade_venue,
                    market_tier=(tier := self._market_snapshot_tier_for_entry(entry)),
                    allow_single_mint_gecko=self._raydium_direct_needs_gecko_fallback(
                        entry,
                        tier=tier,
                    ),
                    gecko_materiality_required=(
                        entry.trade_venue != TradeVenue.RAYDIUM
                        or self._raydium_direct_needs_gecko_fallback(entry, tier=tier)
                    ),
                    use_tape=(entry.trade_venue in {TradeVenue.PUMPSWAP, TradeVenue.RAYDIUM}),
                    tape_as_primary=False,
                    tape_max_age_seconds=(
                        self.market_cache_max_age_seconds
                        if entry.trade_venue in {TradeVenue.PUMPSWAP, TradeVenue.RAYDIUM}
                        else None
                    ),
                    cached_snapshot=(
                        dict(snapshot)
                        | {
                            "_market_data_source": (
                                "hotlist_cache_bootstrap"
                                if entry.trade_venue == TradeVenue.PUMPSWAP
                                else "hotlist_cache"
                            )
                        }
                        if (
                            (snapshot := self._fresh_cached_market_snapshot(
                                entry,
                                now,
                                max_age_seconds=(
                                    self.pumpswap_cached_snapshot_max_age_seconds
                                    if entry.trade_venue == TradeVenue.PUMPSWAP
                                    else self.market_cache_max_age_seconds
                                ),
                            ))
                            is not None
                        )
                        else None
                    ),
                    skip_vendor_if_local_complete=False,
                )
                for entry in entries
            ]
            await self.market_snapshot_service.replace_interest("hotlist_momentum", requests)
            return await self.market_snapshot_service.batch_get(requests)

        cached_data: dict[str, dict] = {}
        missing_mints: list[str] = []
        tape_snapshots: dict[str, dict] = {}
        direct_pool_mints: set[str] = set()
        entry_map = {entry.mint: entry for entry in entries}

        if self.tape_store is not None:
            pumpswap_mints = [
                entry.mint for entry in entries if entry.trade_venue == TradeVenue.PUMPSWAP
            ]
            tape_snapshots = await self.tape_store.get_snapshots(
                pumpswap_mints,
                max_age_seconds=self.market_cache_max_age_seconds,
            )

        for entry in entries:
            if (
                entry.trade_venue == TradeVenue.PUMPSWAP
                and entry.detection_mode.value == "direct_pool"
            ):
                direct_pool_mints.add(entry.mint)
            tape_snapshot = tape_snapshots.get(entry.mint)
            if tape_snapshot is not None and entry.mint not in direct_pool_mints:
                missing_mints.append(entry.mint)
                continue
            if entry.trade_venue == TradeVenue.PUMPSWAP:
                snapshot = self._fresh_cached_market_snapshot(
                    entry,
                    now,
                    max_age_seconds=self.pumpswap_cached_snapshot_max_age_seconds,
                )
                if snapshot is not None:
                    cached_data[entry.mint] = dict(snapshot)
                    cached_data[entry.mint]["_market_data_source"] = "hotlist_cache_bootstrap"
                    if entry.detection_mode.value != "direct_pool":
                        missing_mints.append(entry.mint)
                        continue
                    continue
            snapshot = self._fresh_cached_market_snapshot(entry, now)
            if snapshot is not None:
                cached_data[entry.mint] = dict(snapshot)
                cached_data[entry.mint]["_market_data_source"] = "hotlist_cache"
            else:
                missing_mints.append(entry.mint)

        missing_mints = list(dict.fromkeys(missing_mints + list(direct_pool_mints)))

        if not missing_mints:
            for mint in direct_pool_mints:
                if mint in cached_data:
                    cached_data[mint] = self._merge_direct_pool_market_snapshot(
                        base_snapshot=dict(cached_data[mint]),
                        tape_snapshot=tape_snapshots.get(mint),
                    )
            return cached_data

        if self.market_snapshot_service is not None:
            data = await self.market_snapshot_service.batch_get(
                [
                    MarketSnapshotRequest(
                        mint=mint,
                        trade_venue=entry_map[mint].trade_venue,
                        market_tier=self._market_snapshot_tier_for_entry(entry_map[mint]),
                        gecko_materiality_required=(entry_map[mint].trade_venue != TradeVenue.RAYDIUM),
                        use_tape=(entry_map[mint].trade_venue == TradeVenue.RAYDIUM),
                        tape_as_primary=False,
                        tape_max_age_seconds=(
                            self.market_cache_max_age_seconds
                            if entry_map[mint].trade_venue == TradeVenue.RAYDIUM
                            else None
                        ),
                        cached_snapshot=self._fresh_cached_market_snapshot(
                            entry_map[mint],
                            max_age_seconds=self.market_cache_max_age_seconds,
                        ),
                        skip_vendor_if_local_complete=False,
                    )
                    for mint in missing_mints
                ]
            )
            cached_data.update(data)
            for mint, entry in entry_map.items():
                if (
                    entry.trade_venue == TradeVenue.PUMPSWAP
                    and entry.detection_mode.value != "direct_pool"
                    and mint in tape_snapshots
                ):
                    cached_data[mint] = self._merge_direct_pool_market_snapshot(
                        base_snapshot=dict(cached_data.get(mint, {}) or {}),
                        tape_snapshot=tape_snapshots.get(mint),
                    )
            for mint in direct_pool_mints:
                if mint in cached_data:
                    cached_data[mint] = self._merge_direct_pool_market_snapshot(
                        base_snapshot=dict(cached_data[mint]),
                        tape_snapshot=tape_snapshots.get(mint),
                    )
            return cached_data

        try:
            data = await self.market_client.batch_get_token_data(missing_mints)
            for mint, snapshot in data.items():
                snapshot["_market_data_source"] = "gecko"
            cached_data.update(data)
            for mint, entry in entry_map.items():
                if (
                    entry.trade_venue == TradeVenue.PUMPSWAP
                    and entry.detection_mode.value != "direct_pool"
                    and mint in tape_snapshots
                ):
                    cached_data[mint] = self._merge_direct_pool_market_snapshot(
                        base_snapshot=dict(cached_data.get(mint, {}) or {}),
                        tape_snapshot=tape_snapshots.get(mint),
                    )
            for mint in direct_pool_mints:
                if mint in cached_data:
                    cached_data[mint] = self._merge_direct_pool_market_snapshot(
                        base_snapshot=dict(cached_data[mint]),
                        tape_snapshot=tape_snapshots.get(mint),
                    )
            return cached_data
        except Exception as e:
            logger.warning(
                "hotlist_primary_market_fetch_failed",
                mint_count=len(missing_mints),
                error=str(e),
            )
            if self.fallback_client is None:
                raise
            data = await self.fallback_client.batch_get_token_data(missing_mints)
            for mint, snapshot in data.items():
                snapshot["_market_data_source"] = "dexscreener"
            cached_data.update(data)
            for mint, entry in entry_map.items():
                if (
                    entry.trade_venue == TradeVenue.PUMPSWAP
                    and entry.detection_mode.value != "direct_pool"
                    and mint in tape_snapshots
                ):
                    cached_data[mint] = self._merge_direct_pool_market_snapshot(
                        base_snapshot=dict(cached_data.get(mint, {}) or {}),
                        tape_snapshot=tape_snapshots.get(mint),
                    )
            for mint in direct_pool_mints:
                if mint in cached_data:
                    cached_data[mint] = self._merge_direct_pool_market_snapshot(
                        base_snapshot=dict(cached_data[mint]),
                        tape_snapshot=tape_snapshots.get(mint),
                    )
            return cached_data

    def _risk_flags_for_entry(self, entry: HotlistEntry) -> list[str]:
        flags: list[str] = []
        source_detail = str(entry.source_detail or "")
        if source_detail:
            flags.append(source_detail)
        if "creator_controls_lp" in source_detail and "creator_controls_lp" not in flags:
            flags.append("creator_controls_lp")
        return flags

    async def _cache_gecko_snapshot(self, entry: HotlistEntry, dex_data: dict) -> None:
        if not dex_data:
            return
        if dex_data.get("_market_data_source") != "gecko":
            return
        liq_known = bool(dex_data.get("liq_known"))
        if not liq_known and float(dex_data.get("liq_usd", 0.0) or 0.0) <= 0.0:
            return
        snapshot = {
            "liq_usd": float(dex_data.get("liq_usd", 0.0) or 0.0),
            "liq_known": liq_known,
            "pairs": dex_data.get("pairs") or [],
            "price_change_m5": float(dex_data.get("price_change_m5", 0.0) or 0.0),
            "price_change_m15": float(dex_data.get("price_change_m15", 0.0) or 0.0),
            "m5_buys": int(dex_data.get("m5_buys", 0) or 0),
            "m5_sells": int(dex_data.get("m5_sells", 0) or 0),
            "m5_buyers": int(dex_data.get("m5_buyers", 0) or 0),
            "m5_sellers": int(dex_data.get("m5_sellers", 0) or 0),
            "volume_m5": float(dex_data.get("volume_m5", 0.0) or 0.0),
            "volume_m15": float(dex_data.get("volume_m15", 0.0) or 0.0),
            "volume_m30": float(dex_data.get("volume_m30", 0.0) or 0.0),
            "pool_address": self._extract_pool_address(dex_data),
        }
        await self.hotlist_store.update_cached_gecko_snapshot(entry.mint, snapshot)

    def _extract_pool_address(self, dex_data: dict) -> str:
        pairs = dex_data.get("pairs") or []
        if not pairs:
            return ""
        first = pairs[0] or {}
        return str(first.get("pairAddress") or first.get("pair_address") or "")

    def _fresh_cached_market_snapshot(
        self,
        entry: HotlistEntry,
        now: Optional[float] = None,
        *,
        max_age_seconds: Optional[float] = None,
    ) -> Optional[dict]:
        snapshot = entry.cached_gecko_snapshot
        updated_at = entry.cached_gecko_snapshot_updated_at
        if not isinstance(snapshot, dict) or updated_at is None:
            return None
        current_time = now if now is not None else time.time()
        age_limit = (
            self.market_cache_max_age_seconds
            if max_age_seconds is None
            else max(0.0, float(max_age_seconds))
        )
        if max(0.0, current_time - float(updated_at)) > age_limit:
            return None
        if not self._snapshot_has_usable_market_signal(snapshot):
            return None
        return snapshot

    def _snapshot_has_usable_market_signal(self, snapshot: Optional[dict]) -> bool:
        if not snapshot:
            return False
        liq_usd = float(snapshot.get("liq_usd", 0.0) or 0.0)
        price_usd = float(snapshot.get("price_usd", 0.0) or 0.0)
        raw_liq_known = snapshot.get("liq_known")
        liq_known = liq_usd > 0.0 if raw_liq_known is None else bool(raw_liq_known)
        volume_m5 = float(snapshot.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(snapshot.get("volume_m15", 0.0) or 0.0)
        m5_buys = int(snapshot.get("m5_buys", 0) or 0)
        m5_sells = int(snapshot.get("m5_sells", 0) or 0)
        m5_buyers = int(snapshot.get("m5_buyers", 0) or 0)
        m5_sellers = int(snapshot.get("m5_sellers", 0) or 0)
        has_trade_activity = (
            volume_m5 > 0.0
            or volume_m15 > 0.0
            or m5_buys > 0
            or m5_sells > 0
            or m5_buyers > 0
            or m5_sellers > 0
        )

        if not liq_known and liq_usd <= 0.0 and not has_trade_activity:
            return False

        if (
            liq_usd > 0.0
            or price_usd > 0.0
            or has_trade_activity
        ):
            return True
        return False


    def _should_expire_stale_market_data(
        self,
        *,
        entry: HotlistEntry,
        market_data: dict,
        now: float,
    ) -> tuple[bool, dict]:
        if entry.status == HotlistStatus.SIGNAL_TRACKING:
            return False, {}
        if bool(market_data):
            return False, {}

        entry_age_seconds = max(0.0, now - float(entry.t_added or now))
        snapshot_updated_at = (
            float(entry.cached_gecko_snapshot_updated_at)
            if entry.cached_gecko_snapshot_updated_at is not None
            else None
        )
        snapshot_age_seconds = (
            None if snapshot_updated_at is None else max(0.0, now - snapshot_updated_at)
        )
        expiry_seconds = (
            self.direct_pool_stale_market_data_expiry_seconds
            if entry.trade_venue == TradeVenue.PUMPSWAP
            and entry.detection_mode.value == "direct_pool"
            else self.stale_market_data_expiry_seconds
        )
        direct_pool_no_snapshot_expiry_seconds = (
            min(expiry_seconds, 180.0)
            if entry.trade_venue == TradeVenue.PUMPSWAP
            and entry.detection_mode.value == "direct_pool"
            else None
        )

        if snapshot_age_seconds is None:
            if direct_pool_no_snapshot_expiry_seconds is not None:
                should_expire = entry_age_seconds >= direct_pool_no_snapshot_expiry_seconds
            else:
                should_expire = entry_age_seconds >= expiry_seconds
        else:
            should_expire = snapshot_age_seconds >= expiry_seconds

        return should_expire, {
            "stale_market_data_expiry_seconds": round(expiry_seconds, 2),
            "direct_pool_no_snapshot_expiry_seconds": (
                None
                if direct_pool_no_snapshot_expiry_seconds is None
                else round(direct_pool_no_snapshot_expiry_seconds, 2)
            ),
            "stale_market_entry_age_seconds": round(entry_age_seconds, 2),
            "stale_market_snapshot_age_seconds": (
                None if snapshot_age_seconds is None else round(snapshot_age_seconds, 2)
            ),
            "stale_market_has_cached_snapshot": bool(entry.cached_gecko_snapshot),
        }

    def _should_check_direct_pool_sellability(self, entry: HotlistEntry) -> bool:
        return (
            entry.trade_venue == TradeVenue.PUMPSWAP
            and entry.detection_mode.value == "direct_pool"
        )

    async def _check_direct_pool_sellability(self, entry: HotlistEntry) -> dict:
        if self.rpc is None:
            return {"status": "temporarily_unconfirmed", "reason": "rpc_unavailable"}
        if not entry.pool_base_token_account or not entry.pool_quote_token_account:
            return {
                "status": "temporarily_unconfirmed",
                "reason": "pool_reserve_accounts_missing",
            }
        try:
            resp = await self.rpc.get_multiple_accounts_json_parsed(
                [
                    Pubkey.from_string(entry.pool_base_token_account),
                    Pubkey.from_string(entry.pool_quote_token_account),
                ]
            )
            values = getattr(resp, "value", None) or []
            if len(values) != 2 or any(v is None for v in values):
                return {
                    "status": "temporarily_unconfirmed",
                    "reason": "pool_reserve_accounts_unavailable",
                }

            base_raw = self._parsed_token_amount_raw(values[0])
            quote_raw = self._parsed_token_amount_raw(values[1])
            if base_raw is None or quote_raw is None:
                return {
                    "status": "temporarily_unconfirmed",
                    "reason": "pool_reserve_parse_failed",
                }
            if base_raw <= self.direct_pool_sellability_min_base_raw:
                return {
                    "status": "unsellable",
                    "reason": "unsellable_zero_base",
                    "base_reserve_raw": base_raw,
                    "quote_reserve_raw": quote_raw,
                }
            if quote_raw <= 0:
                return {
                    "status": "unsellable",
                    "reason": "unsellable_zero_quote",
                    "base_reserve_raw": base_raw,
                    "quote_reserve_raw": quote_raw,
                }
            return {
                "status": "sellable",
                "reason": "reserve_sane",
                "base_reserve_raw": base_raw,
                "quote_reserve_raw": quote_raw,
            }
        except Exception as e:
            return {
                "status": "temporarily_unconfirmed",
                "reason": f"sellability_check_failed:{e}",
            }

    def _parsed_token_amount_raw(self, account) -> Optional[int]:
        parsed = getattr(getattr(account, "data", None), "parsed", None)
        if not isinstance(parsed, dict):
            return None
        amount = parsed.get("info", {}).get("tokenAmount", {}).get("amount")
        return _intish(amount) if amount is not None else None

    async def _apply_sellability_result(self, entry: HotlistEntry, result: dict) -> dict:
        stored = await self.hotlist_store.get(entry.mint)
        attempts = int((stored.sellability_attempts if stored else entry.sellability_attempts) or 0) + 1
        failures = int((stored.sellability_failures if stored else entry.sellability_failures) or 0)
        status = result.get("status", "temporarily_unconfirmed")
        reason = result.get("reason")
        if status == "sellable":
            failures = 0
        elif status == "unsellable":
            failures += 1
        context = {
            "sellability_status": status,
            "sellability_attempts": attempts,
            "sellability_failures": failures,
            "sellability_last_reason": reason,
            "sellability_base_reserve_raw": result.get("base_reserve_raw"),
            "sellability_quote_reserve_raw": result.get("quote_reserve_raw"),
        }
        if stored is not None:
            stored.sellability_status = status
            stored.sellability_attempts = attempts
            stored.sellability_failures = failures
            stored.sellability_last_reason = reason
            stored.sellability_last_checked_at = time.time()
            await self.hotlist_store._store(stored)
        if status == "unsellable" and failures >= self.direct_pool_sellability_max_failures:
            await self.hotlist_store.mark_expired(entry.mint)
            context["sellability_expired"] = True
        else:
            context["sellability_expired"] = False
        return context

    def _select_entries_for_refresh(self, entries: list[HotlistEntry]) -> list[HotlistEntry]:
        total_slots = self.priority_refresh_count + max(self.background_refresh_count, 0)
        if len(entries) <= max(self.priority_refresh_count, total_slots):
            return entries

        ranked = sorted(entries, key=self._priority_score, reverse=True)
        confirmed = [entry for entry in ranked if entry.signal_stage == "confirmed"]
        arming = [entry for entry in ranked if entry.signal_stage == "arming"]
        priority = confirmed[: self.priority_refresh_count]
        remaining_slots = max(0, total_slots - len(priority))
        if remaining_slots > 0:
            priority.extend(arming[: min(self.arming_refresh_slots, remaining_slots)])
        if len(priority) >= total_slots:
            return priority[:total_slots]

        selected = {entry.mint for entry in priority}
        remaining = [entry for entry in ranked if entry.mint not in selected]
        if not remaining or self.background_refresh_count <= 0:
            return priority

        window = min(max(total_slots - len(priority), 0), len(remaining))
        start = (self._cycle_number * window) % len(remaining) if self.background_refresh_period == 1 else (
            ((self._cycle_number // self.background_refresh_period) * window) % len(remaining)
        )
        rotated = remaining[start:] + remaining[:start]
        background = rotated[:window]
        return priority + background

    def _passes_signal_sample_gates(self, entry: HotlistEntry, components: dict) -> tuple[bool, dict]:
        m5_buys = int(components.get("m5_buys", 0))
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        volume_m5 = float(components.get("volume_m5", 0.0))

        min_buys = self.signal_min_m5_buys
        min_buyers = self.signal_min_m5_buyers
        min_volume_m5 = self.signal_min_volume_m5_usd

        if entry.source == "pump_grad" and entry.source_detail != "watchlist_backed":
            min_buys = self.signal_min_m5_buys_no_context
            min_buyers = self.signal_min_m5_buyers_no_context
            min_volume_m5 = self.signal_min_volume_m5_usd_no_context

        context = {
            "signal_min_m5_buys": min_buys,
            "signal_min_m5_buyers": min_buyers,
            "signal_min_volume_m5_usd": round(min_volume_m5, 2),
        }
        passes = (
            m5_buys >= min_buys
            and volume_m5 >= min_volume_m5
            and (
                (not buyer_identity_available)
                or m5_buyers >= min_buyers
            )
        )
        return passes, context

    def _passes_signal_cycle_gate(self, entry: HotlistEntry, next_cycle_count: int) -> tuple[bool, dict]:
        return evaluate_signal_cycle_gate(
            HotlistSignalCycleGateInput(
                trade_venue=entry.trade_venue.value,
                is_no_context_pump_grad=self._is_no_context_pump_grad(entry),
                next_cycle_count=next_cycle_count,
                signal_min_cycles_no_context_pumpswap=self.signal_min_cycles_no_context_pumpswap,
            )
        )

    def _passes_signal_liquidity_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> tuple[bool, dict]:
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        liq_known = bool(components.get("liq_known", liq_usd > 0.0))
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        return evaluate_signal_liquidity_gate(
            HotlistSignalLiquidityGateInput(
                is_pumpswap_grad=self._is_pumpswap_grad(entry),
                is_early_pumpswap_grad_window=self._is_early_pumpswap_grad_window(entry),
                is_no_context_pump_grad=self._is_no_context_pump_grad(entry),
                conviction=conviction,
                signal_min_liq_usd=self.signal_min_liq_usd,
                broad_sponsorship_signal_threshold=self.broad_sponsorship_signal_threshold,
                liq_usd=liq_usd,
                liq_known=liq_known,
                volume_m5=float(components.get("volume_m5", 0.0) or 0.0),
                volume_m15=float(components.get("volume_m15", 0.0) or 0.0),
                volume_acceleration=float(components.get("volume_acceleration", 0.0) or 0.0),
                m5_buys=int(components.get("m5_buys", 0) or 0),
                m5_buyers=int(components.get("m5_buyers", 0) or 0),
                buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0) or 0.0),
                momentum_score=float(components.get("momentum_score", 0.0) or 0.0),
                maturity_score=float(components.get("maturity_score", 0.0) or 0.0),
                maturity_delta=float(components.get("maturity_delta", 0.0) or 0.0),
                buyer_identity_available=self._buyer_identity_available(components),
                buyer_breadth_ratio=float(components.get("buyer_breadth_ratio", 0.0) or 0.0),
                price_change_m1=price_change_m1,
                pumpswap_grad_recommended_stage=str(
                    components.get("pumpswap_grad_recommended_stage") or ""
                ),
                pumpswap_grad_should_fire=bool(
                    components.get("pumpswap_grad_should_fire", False)
                ),
            )
        )

    def _passes_signal_maturity_gate(self, entry: HotlistEntry, components: dict) -> tuple[bool, dict]:
        if entry.trade_venue != TradeVenue.PUMPSWAP:
            if entry.trade_venue == TradeVenue.RAYDIUM and entry.detection_mode.value == "direct_pool":
                return self._passes_raydium_direct_pool_persistence_gate(
                    entry=entry,
                    next_cycle_count=entry.cycle_count + 1,
                    components=components,
                )
            return True, {}

        if entry.detection_mode.value == "direct_pool":
            direct_pool_passes, direct_pool_context = self._passes_direct_pool_persistence_gate(
                entry=entry,
                next_cycle_count=entry.cycle_count + 1,
                components=components,
            )
            if not direct_pool_passes:
                return False, direct_pool_context
            watch_age_seconds = self._watch_age_seconds(entry)
            signal_profile = str(components.get("signal_profile", "monitor"))
            context = {
                **direct_pool_context,
                "gate_direct_pool_watch_age_seconds": round(watch_age_seconds, 2),
                "gate_direct_pool_max_signal_age_seconds": PUMPSWAP_DIRECT_MAX_SIGNAL_AGE_SECONDS,
                "gate_signal_profile": signal_profile,
            }
            if watch_age_seconds > PUMPSWAP_DIRECT_MAX_SIGNAL_AGE_SECONDS:
                return False, {
                    **context,
                    "maturity_requirement": "direct_pool_early_window",
                }
            if signal_profile == "mature_continuation":
                return False, {
                    **context,
                    "maturity_requirement": "direct_pool_no_mature_continuation",
                }
            return True, {
                **context,
                "maturity_requirement": "direct_pool_early_window",
            }

        momentum_score = float(components.get("momentum_score", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))
        signal_profile = str(components.get("signal_profile", "monitor"))
        continuation_style = str(components.get("continuation_style", "standard_continuation"))
        context = {
            "gate_momentum_score": round(momentum_score, 4),
            "gate_maturity_score": round(maturity_score, 4),
            "gate_maturity_delta": round(maturity_delta, 4),
            "gate_signal_profile": signal_profile,
            "gate_continuation_style": continuation_style,
        }
        if self._is_pumpswap_grad(entry):
            watch_age_seconds = self._watch_age_seconds(entry)
            if watch_age_seconds > PUMPSWAP_GRAD_MAX_SIGNAL_AGE_SECONDS:
                return False, {
                    **context,
                    "gate_pumpswap_grad_watch_age_seconds": round(watch_age_seconds, 2),
                    "gate_pumpswap_grad_max_signal_age_seconds": PUMPSWAP_GRAD_MAX_SIGNAL_AGE_SECONDS,
                    "maturity_requirement": "pumpswap_grad_max_signal_age",
                }
            if watch_age_seconds <= PUMPSWAP_GRAD_EARLY_FLOW_WINDOW_SECONDS:
                return True, {
                    **context,
                    "gate_pumpswap_grad_watch_age_seconds": round(watch_age_seconds, 2),
                    "maturity_requirement": "pumpswap_grad_early_window",
                }
        if maturity_score < self.momentum_signal_min_maturity_score:
            return False, {
                **context,
                "maturity_requirement": f"maturity_score>={self.momentum_signal_min_maturity_score}",
            }
        if maturity_delta < self.momentum_signal_min_maturity_delta:
            return False, {
                **context,
                "maturity_requirement": f"maturity_delta>={self.momentum_signal_min_maturity_delta}",
            }
        if continuation_style == "broad_continuation" and maturity_score >= 65.0:
            return True, {**context, "maturity_requirement": "broad_continuation"}
        if signal_profile in {"mature_continuation", "early_sniper", "developing"}:
            return True, context
        return True, {**context, "maturity_requirement": "maturity_minimum"}

    def _passes_no_context_blowoff_chase_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> tuple[bool, dict]:
        if not (self._is_pumpswap_grad(entry) and self._is_no_context_pump_grad(entry)):
            return True, {}

        price_change_m5 = float(components.get("price_change_m5", 0.0))
        m5_buys = int(components.get("m5_buys", 0))
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        volume_m5 = float(components.get("volume_m5", 0.0))
        liq_usd = float(components.get("liq_usd", 0.0))
        volume_over_liq_ratio = volume_m5 / max(liq_usd, 1.0)

        blocked = (
            price_change_m5 >= self.no_context_blowoff_block_price_change_m5
            and m5_buys >= self.no_context_blowoff_block_m5_buys
            and (
                not buyer_identity_available
                or m5_buyers >= self.no_context_blowoff_block_m5_buyers
            )
            and buy_pressure_ratio >= self.no_context_blowoff_block_buy_pressure_ratio
            and (
                not buyer_identity_available
                or buyer_breadth_ratio >= self.no_context_blowoff_block_buyer_breadth_ratio
            )
            and volume_over_liq_ratio >= self.no_context_blowoff_block_volume_over_liq_ratio
        )
        return (not blocked), {
            "rejection_reason": "blowoff_chase_blocked",
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_m5_buys": m5_buys,
            "gate_m5_buyers": m5_buyers,
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_volume_m5": round(volume_m5, 2),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_volume_over_liq_ratio": round(volume_over_liq_ratio, 4),
            "gate_max_price_change_m5": round(self.no_context_blowoff_block_price_change_m5, 4),
            "gate_max_m5_buys": self.no_context_blowoff_block_m5_buys,
            "gate_max_m5_buyers": self.no_context_blowoff_block_m5_buyers,
            "gate_max_buy_pressure_ratio": round(
                self.no_context_blowoff_block_buy_pressure_ratio, 4
            ),
            "gate_max_buyer_breadth_ratio": round(
                self.no_context_blowoff_block_buyer_breadth_ratio, 4
            ),
            "gate_max_volume_over_liq_ratio": round(
                self.no_context_blowoff_block_volume_over_liq_ratio, 4
            ),
        }

    def _passes_signal_current_tape_gate(
        self,
        *,
        entry: Optional[HotlistEntry] = None,
        components: dict,
    ) -> tuple[bool, dict]:
        passes, context = self._passes_current_tape_gate(
            entry=entry,
            components=components,
            premium=False,
        )
        if passes:
            return True, context
        return False, {**context, "rejection_reason": "weak_current_tape"}

    def _passes_current_tape_gate(
        self,
        *,
        entry: Optional[HotlistEntry] = None,
        components: dict,
        premium: bool,
    ) -> tuple[bool, dict]:
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None
            if price_change_m1_value is None
            else float(price_change_m1_value or 0.0)
        )
        recent_price_context = self._recent_price_pullback_context(
            entry=entry,
            components=components,
            price_change_m1=price_change_m1,
        )
        return evaluate_current_tape_gate(
            HotlistCurrentTapeGateInput(
                trade_venue=(entry.trade_venue if entry is not None else TradeVenue.PUMPSWAP),
                liq_usd=float(components.get("liq_usd", 0.0) or 0.0),
                volume_m5=float(components.get("volume_m5", 0.0) or 0.0),
                volume_m15=float(components.get("volume_m15", 0.0) or 0.0),
                volume_m30=float(components.get("volume_m30", 0.0) or 0.0),
                m5_buys=int(components.get("m5_buys", 0) or 0),
                m5_sells=int(components.get("m5_sells", 0) or 0),
                m5_buyers=int(components.get("m5_buyers", 0) or 0),
                buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0) or 0.0),
                buyer_identity_available=bool(components.get("buyer_identity_available", False)),
                buyer_breadth_ratio=float(components.get("buyer_breadth_ratio", 0.0) or 0.0),
                volume_acceleration=float(components.get("volume_acceleration", 0.0) or 0.0),
                price_change_m5=float(components.get("price_change_m5", 0.0) or 0.0),
                maturity_delta=float(components.get("maturity_delta", 0.0) or 0.0),
                age_seconds=(self._watch_age_seconds(entry) if entry is not None else None),
                momentum_score=float(components.get("momentum_score", 0.0) or 0.0),
                structure_score=(
                    None
                    if components.get("structure_score") is None
                    else float(components.get("structure_score"))
                ),
                price_change_m1=price_change_m1,
                premium=premium,
                is_early_pumpswap_grad_window=(
                    self._is_early_pumpswap_grad_window(entry)
                    if entry is not None
                    else False
                ),
                premium_current_tape_min_momentum_score=self.premium_current_tape_min_momentum_score,
                premium_current_tape_min_structure_score=self.premium_current_tape_min_structure_score,
                signal_current_tape_min_momentum_score=self.signal_current_tape_min_momentum_score,
                signal_current_tape_min_structure_score=self.signal_current_tape_min_structure_score,
                recent_price_pullback_red_candle=bool(
                    recent_price_context["recent_price_pullback_red_candle"]
                ),
                recent_price_pullback_pct=recent_price_context["recent_price_pullback_pct"],
                recent_price_last_tick_change_pct=recent_price_context[
                    "recent_price_last_tick_change_pct"
                ],
                recent_price_window_seconds=recent_price_context["recent_price_window_seconds"],
                recent_price_samples=int(recent_price_context["recent_price_samples"]),
            )
        )

    def _recent_price_pullback_context(
        self,
        *,
        entry: Optional[HotlistEntry],
        components: dict,
        price_change_m1: Optional[float],
    ) -> dict:
        if entry is None:
            return evaluate_recent_price_pullback(
                price_history=[],
                current_price_usd=0.0,
                price_change_m1=price_change_m1,
                now=time.time(),
            )
        return evaluate_recent_price_pullback(
            price_history=list(getattr(entry, "price_usd_history", []) or []),
            current_price_usd=_floatish(components.get("price_usd")),
            price_change_m1=price_change_m1,
            now=time.time(),
        )

    def _passes_broad_continuation_signal_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> tuple[bool, dict]:
        continuation_style = str(components.get("continuation_style", "standard_continuation"))
        momentum_score = float(components.get("momentum_score", 0.0))
        volume_acceleration = float(components.get("volume_acceleration", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None
            if price_change_m1_value is None
            else float(price_change_m1_value or 0.0)
        )
        effective_cycle_count = max(0, int(getattr(entry, "cycle_count", 0) or 0)) + 1
        volume_m5 = float(components.get("volume_m5", 0.0))
        liquidity_usd = float(components.get("liq_usd", 0.0))
        watch_age_seconds = self._watch_age_seconds(entry)
        failures = []
        retention_context = {}
        if continuation_style != "broad_continuation":
            failures.append("continuation_style")
        if self._is_early_pumpswap_grad_window(entry):
            timing_confirmed, timing_context = self._passes_slow_continuation_timing_gate(
                entry=entry,
                components=components,
                effective_cycle_count=effective_cycle_count,
            )
            if momentum_score < 58.0 and "momentum_score" not in failures:
                failures.append("momentum_score")
            if volume_acceleration < 0.75 and "volume_acceleration" not in failures:
                failures.append("volume_acceleration")
            if buy_pressure_ratio < 0.70 and "buy_pressure_ratio" not in failures:
                failures.append("buy_pressure_ratio")
            if buyer_breadth_ratio < 0.55 and "buyer_breadth_ratio" not in failures:
                failures.append("buyer_breadth_ratio")
            if volume_m5 < 25_000.0:
                failures.append("volume_m5")
            if price_change_m5 <= 0.0 or price_change_m5 > 90.0:
                failures.append("price_change_m5")
            if getattr(entry, "tracking_lower_high_streak", 0) > 0:
                failures.append("tracking_lower_high_streak")
            if price_change_m1 is not None and price_change_m1 <= 0.0:
                failures.append("price_change_m1")
            if price_change_m1 is None and price_change_m5 >= 15.0:
                if effective_cycle_count < 5:
                    failures.append("price_change_m1_warmup")
                if momentum_score < 62.0 and "momentum_score" not in failures:
                    failures.append("momentum_score")
                if volume_acceleration < 0.95 and "volume_acceleration" not in failures:
                    failures.append("volume_acceleration")
                if buy_pressure_ratio < 0.74 and "buy_pressure_ratio" not in failures:
                    failures.append("buy_pressure_ratio")
            if price_change_m5 >= 35.0:
                if momentum_score < 60.0 and "momentum_score" not in failures:
                    failures.append("momentum_score")
                if volume_acceleration < 0.95 and "volume_acceleration" not in failures:
                    failures.append("volume_acceleration")
                if buy_pressure_ratio < 0.74 and "buy_pressure_ratio" not in failures:
                    failures.append("buy_pressure_ratio")
                if buyer_breadth_ratio < 0.65 and "buyer_breadth_ratio" not in failures:
                    failures.append("buyer_breadth_ratio")
                if volume_m5 < 40_000.0 and "volume_m5" not in failures:
                    failures.append("volume_m5")
                if liquidity_usd < 75_000.0:
                    failures.append("liq_usd")
                if price_change_m1 is None:
                    failures.append("price_change_m1_unavailable")
            retention_passes, retention_context = self._passes_liquidity_retention_gate(
                entry=entry,
                components=components,
                min_retention=(0.90 if price_change_m5 >= 35.0 else 0.85),
            )
            if not retention_passes:
                failures.append("liquidity_retention")
            if not timing_confirmed:
                failures.append("timing_confirmation")
        else:
            if momentum_score < self.broad_continuation_min_momentum_score:
                failures.append("momentum_score")
            if volume_acceleration < self.broad_continuation_min_volume_acceleration:
                failures.append("volume_acceleration")
            if buy_pressure_ratio < self.broad_continuation_min_buy_pressure_ratio:
                failures.append("buy_pressure_ratio")
            if buyer_breadth_ratio < self.broad_continuation_min_buyer_breadth_ratio:
                failures.append("buyer_breadth_ratio")
            if maturity_score < 65.0:
                failures.append("maturity_score")
        if maturity_delta < -2.0:
            failures.append("maturity_delta")
        lane_policy_passes, lane_policy_context = self._passes_high_risk_continuation_policy_gate(
            entry=entry,
            components=components,
            lane="broad_continuation",
        )
        if not lane_policy_passes:
            failures.extend(lane_policy_context.get("gate_continuation_lane_failures", []))
        return len(failures) == 0, {
            "signal_strategy_gate": "broad_continuation",
            "signal_strategy_failures": failures,
            "gate_continuation_style": continuation_style,
            "gate_momentum_score": round(momentum_score, 4),
            "gate_volume_acceleration": round(volume_acceleration, 4),
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_maturity_score": round(maturity_score, 4),
            "gate_maturity_delta": round(maturity_delta, 4),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_effective_cycle_count": effective_cycle_count,
            "gate_volume_m5": round(volume_m5, 2),
            "gate_liq_usd": round(liquidity_usd, 2),
            "gate_watch_age_seconds": round(watch_age_seconds, 2),
            "gate_tracking_lower_high_streak": int(
                getattr(entry, "tracking_lower_high_streak", 0) or 0
            ),
            "gate_broad_signal_threshold": round(self.broad_continuation_signal_threshold, 4),
            **retention_context,
            **lane_policy_context,
            **(timing_context if self._is_early_pumpswap_grad_window(entry) else {}),
        }

    def _passes_high_risk_continuation_policy_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        lane: str,
    ) -> tuple[bool, dict]:
        if not self._is_no_context_pump_grad(entry):
            return True, {
                "gate_continuation_lane_policy": "not_applicable",
                "gate_continuation_lane": lane,
            }

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_confirmation = max(
            float(components.get("volume_m5", 0.0) or 0.0),
            float(components.get("volume_m15", 0.0) or 0.0),
        )
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        volume_build_streak = int(getattr(entry, "tracking_volume_build_streak", 0) or 0)
        buys_build_streak = int(getattr(entry, "tracking_buys_build_streak", 0) or 0)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        volume_hold_streak = int(getattr(entry, "tracking_volume_hold_streak", 0) or 0)
        buys_hold_streak = int(getattr(entry, "tracking_buys_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        if lane == "broad_continuation":
            min_liq_usd = self.broad_continuation_min_liq_usd_no_context
            min_volume_confirmation = (
                self.broad_continuation_min_volume_confirmation_usd_no_context
            )
            min_hold_streak = self.broad_continuation_min_hold_streak_no_context
            min_volume_acceleration = self.broad_continuation_min_volume_acceleration
            min_buy_pressure_ratio = max(
                self.broad_continuation_min_buy_pressure_ratio, 0.72
            )
            min_momentum_score = self.broad_continuation_min_momentum_score
        else:
            min_liq_usd = self.broad_sponsorship_min_liq_usd_no_context
            min_volume_confirmation = (
                self.broad_sponsorship_min_volume_confirmation_usd_no_context
            )
            min_hold_streak = self.broad_sponsorship_min_hold_streak_no_context
            min_volume_acceleration = max(
                self.broad_sponsorship_min_volume_acceleration, 0.70
            )
            min_buy_pressure_ratio = max(
                self.broad_sponsorship_min_buy_pressure_ratio, 0.76
            )
            min_momentum_score = max(self.broad_sponsorship_min_momentum_score, 60.0)

        supportive_hold = (
            liq_hold_streak >= min_hold_streak
            and max(
                volume_hold_streak,
                buys_hold_streak,
                volume_build_streak,
                buys_build_streak,
            )
            > 0
        )
        fresh_local_tape = price_change_m1 is None or price_change_m1 > 0.0
        failures: list[str] = []
        if liq_usd < min_liq_usd:
            failures.append("continuation_lane_liquidity_floor")
        if volume_confirmation < min_volume_confirmation:
            failures.append("continuation_lane_volume_confirmation")
        if volume_acceleration < min_volume_acceleration:
            failures.append("continuation_lane_volume_acceleration")
        if buy_pressure_ratio < min_buy_pressure_ratio:
            failures.append("continuation_lane_buy_pressure_ratio")
        if momentum_score < min_momentum_score:
            failures.append("continuation_lane_momentum_score")
        if not supportive_hold:
            failures.append("continuation_lane_supportive_hold")
        if liq_fade_streak > 0:
            failures.append("continuation_lane_liq_fade")
        if lower_high_streak > 0:
            failures.append("continuation_lane_lower_high")
        if not fresh_local_tape:
            failures.append("continuation_lane_fresh_local_tape")
        return len(failures) == 0, {
            "gate_continuation_lane_policy": "restricted_first_buy",
            "gate_continuation_lane": lane,
            "gate_continuation_lane_min_liq_usd": round(min_liq_usd, 2),
            "gate_continuation_lane_min_volume_confirmation": round(
                min_volume_confirmation, 2
            ),
            "gate_continuation_lane_min_hold_streak": min_hold_streak,
            "gate_continuation_lane_min_volume_acceleration": round(
                min_volume_acceleration, 4
            ),
            "gate_continuation_lane_min_buy_pressure_ratio": round(
                min_buy_pressure_ratio, 4
            ),
            "gate_continuation_lane_min_momentum_score": round(
                min_momentum_score, 4
            ),
            "gate_continuation_lane_supportive_hold": supportive_hold,
            "gate_continuation_lane_liq_hold_streak": liq_hold_streak,
            "gate_continuation_lane_volume_hold_streak": volume_hold_streak,
            "gate_continuation_lane_buys_hold_streak": buys_hold_streak,
            "gate_continuation_lane_liq_build_streak": liq_build_streak,
            "gate_continuation_lane_volume_build_streak": volume_build_streak,
            "gate_continuation_lane_buys_build_streak": buys_build_streak,
            "gate_continuation_lane_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_continuation_lane_failures": failures,
        }

    def _passes_slow_continuation_timing_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        effective_cycle_count: int,
    ) -> tuple[bool, dict]:
        continuation_style = str(components.get("continuation_style", "standard_continuation"))
        if not self._is_early_pumpswap_grad_window(entry):
            return True, {"gate_continuation_timing_required": False}
        if continuation_style not in {"broad_continuation", "broad_sponsorship_continuation"}:
            return True, {
                "gate_continuation_timing_required": False,
                "gate_continuation_style": continuation_style,
            }
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        volume_build_streak = int(getattr(entry, "tracking_volume_build_streak", 0) or 0)
        buys_build_streak = int(getattr(entry, "tracking_buys_build_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)

        build_confirmed = liq_build_streak >= 1 and (
            volume_build_streak >= 1 or buys_build_streak >= 1
        )
        mature_reclaim = (
            effective_cycle_count >= 5
            and lower_high_streak == 0
            and (price_change_m1 is None or price_change_m1 > 0.0)
        )
        return build_confirmed or mature_reclaim, {
            "gate_continuation_timing_required": True,
            "gate_continuation_style": continuation_style,
            "gate_timing_confirmation": build_confirmed or mature_reclaim,
            "gate_timing_build_confirmed": build_confirmed,
            "gate_timing_mature_reclaim": mature_reclaim,
            "gate_timing_effective_cycle_count": effective_cycle_count,
            "gate_timing_liq_build_streak": liq_build_streak,
            "gate_timing_volume_build_streak": volume_build_streak,
            "gate_timing_buys_build_streak": buys_build_streak,
            "gate_timing_lower_high_streak": lower_high_streak,
        }

    def _passes_broad_sponsorship_signal_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> tuple[bool, dict]:
        continuation_style = str(components.get("continuation_style", "standard_continuation"))
        momentum_score = float(components.get("momentum_score", 0.0))
        volume_acceleration = float(components.get("volume_acceleration", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))
        volume_m15 = float(components.get("volume_m15", 0.0))
        liq_usd = float(components.get("liq_usd", 0.0))
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        signal_profile = str(components.get("signal_profile", "monitor"))
        watch_age_seconds = self._watch_age_seconds(entry)
        volume_confirmation = max(volume_m15, float(components.get("volume_m5", 0.0) or 0.0))
        gap_hold_context = self._gap_and_hold_continuation_context(
            entry=entry,
            components=components,
        )
        failures = []
        if continuation_style != "broad_sponsorship_continuation":
            failures.append("continuation_style")
        if signal_profile == "monitor" and not self._is_early_pumpswap_grad_window(entry):
            failures.append("signal_profile")
        if self._is_early_pumpswap_grad_window(entry):
            timing_confirmed, timing_context = self._passes_slow_continuation_timing_gate(
                entry=entry,
                components=components,
                effective_cycle_count=max(0, int(getattr(entry, "cycle_count", 0) or 0)) + 1,
            )
            if momentum_score < 55.0:
                failures.append("momentum_score")
            if volume_acceleration < 0.35:
                failures.append("volume_acceleration")
            if buy_pressure_ratio < 0.70:
                failures.append("buy_pressure_ratio")
            if buyer_breadth_ratio < 0.55:
                failures.append("buyer_breadth_ratio")
            if not timing_confirmed:
                failures.append("timing_confirmation")
        else:
            if momentum_score < self.broad_sponsorship_min_momentum_score:
                failures.append("momentum_score")
            if volume_acceleration < self.broad_sponsorship_min_volume_acceleration:
                failures.append("volume_acceleration")
            if buy_pressure_ratio < self.broad_sponsorship_min_buy_pressure_ratio:
                failures.append("buy_pressure_ratio")
            if buyer_breadth_ratio < self.broad_sponsorship_min_buyer_breadth_ratio:
                failures.append("buyer_breadth_ratio")
            if maturity_score < self.broad_sponsorship_min_maturity_score:
                failures.append("maturity_score")
        if maturity_delta < 0.0:
            failures.append("maturity_delta")
        if (
            (not self._is_early_pumpswap_grad_window(entry) and volume_m15 < self.broad_sponsorship_min_volume_m15_usd)
            or (self._is_early_pumpswap_grad_window(entry) and volume_confirmation < 30_000.0)
        ):
            failures.append("volume_m15")
        if liq_usd < max(self.signal_min_liq_usd, 20_000.0):
            failures.append("liq_usd")
        if price_change_m5 < self.broad_sponsorship_max_negative_price_change_m5:
            failures.append("price_change_m5")
        if (
            gap_hold_context.get("gap_hold_detected")
            and float(gap_hold_context.get("gap_hold_extension_from_gap") or 0.0)
            > self.pumpswap_gap_hold_spent_extension_from_gap
        ):
            failures.append("spent_gap_hold_extension")
        stale_reconfirmation_blocked = (
            self._is_no_context_pump_grad(entry)
            and continuation_style == "broad_sponsorship_continuation"
            and gap_hold_context.get("gap_hold_detected") is not True
            and (
                int(getattr(entry, "cycle_count", 0) or 0) >= 150
                or watch_age_seconds >= 2_400.0
            )
            and volume_acceleration < 0.60
            and volume_confirmation < 100_000.0
            and liq_usd < 40_000.0
        )
        if stale_reconfirmation_blocked:
            failures.append("stale_late_reconfirmation")
        if getattr(entry, "tracking_lower_high_streak", 0) > 0:
            failures.append("tracking_lower_high_streak")
        lane_policy_passes, lane_policy_context = self._passes_high_risk_continuation_policy_gate(
            entry=entry,
            components=components,
            lane="broad_sponsorship_continuation",
        )
        if not lane_policy_passes:
            failures.extend(lane_policy_context.get("gate_continuation_lane_failures", []))
        return len(failures) == 0, {
            "signal_strategy_gate": "broad_sponsorship_continuation",
            "signal_strategy_failures": failures,
            "gate_continuation_style": continuation_style,
            "gate_signal_profile": signal_profile,
            "gate_momentum_score": round(momentum_score, 4),
            "gate_volume_acceleration": round(volume_acceleration, 4),
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_maturity_score": round(maturity_score, 4),
            "gate_maturity_delta": round(maturity_delta, 4),
            "gate_volume_m15": round(volume_confirmation, 2),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_watch_age_seconds": round(watch_age_seconds, 2),
            "gate_tracking_lower_high_streak": int(
                getattr(entry, "tracking_lower_high_streak", 0) or 0
            ),
            "gate_gap_hold_detected": bool(gap_hold_context.get("gap_hold_detected")),
            "gate_gap_hold_extension_from_gap": (
                round(float(gap_hold_context.get("gap_hold_extension_from_gap") or 0.0), 4)
                if gap_hold_context.get("gap_hold_extension_from_gap") is not None
                else None
            ),
            "gate_stale_late_reconfirmation": stale_reconfirmation_blocked,
            "gate_broad_signal_threshold": round(
                self.broad_sponsorship_signal_threshold, 4
            ),
            **lane_policy_context,
            **(timing_context if self._is_early_pumpswap_grad_window(entry) else {}),
        }

    def _passes_early_breakout_signal_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        next_cycle_count: int,
        components: dict,
    ) -> tuple[bool, dict]:
        shadow_scores = dict(components.get("shadow_archetype_scores") or {})
        breakout_score = float(
            shadow_scores.get(
                "breakout",
                components.get("shadow_archetype_score", 0.0),
            )
        )
        shadow_archetype = str(components.get("shadow_archetype") or "")
        momentum_score = float(components.get("momentum_score", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None
            if price_change_m1_value is None
            else float(price_change_m1_value or 0.0)
        )
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
        liq_usd = float(components.get("liq_usd", 0.0))
        volume_m5 = float(components.get("volume_m5", 0.0))
        volume_acceleration = float(components.get("volume_acceleration", 0.0))
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        pumpswap_grad_recommended_lane = str(
            components.get("pumpswap_grad_recommended_lane") or ""
        )
        ascending_m1_volume_persistence = bool(
            components.get("ascending_m1_volume_persistence", False)
        )

        failures = []
        if not self._is_no_context_pump_grad(entry):
            failures.append("source_detail")
        if shadow_archetype != "breakout":
            failures.append("shadow_archetype")
        if breakout_score < self.early_breakout_min_shadow_breakout_score:
            failures.append("breakout_score")
        if conviction < self.early_breakout_min_conviction:
            failures.append("conviction")
        if not ascending_m1_volume_persistence:
            failures.append("ascending_m1_volume_persistence")
        if momentum_score < self.early_breakout_min_momentum_score:
            failures.append("momentum_score")
        if buy_pressure_ratio < self.early_breakout_min_buy_pressure_ratio:
            failures.append("buy_pressure_ratio")
        if buyer_breadth_ratio < self.early_breakout_min_buyer_breadth_ratio:
            failures.append("buyer_breadth_ratio")
        if maturity_score < self.early_breakout_min_maturity_score:
            failures.append("maturity_score")
        if self._is_pumpswap_grad(entry) and pumpswap_grad_recommended_lane not in {
            "",
            "early_tradeable_spike",
        }:
            failures.append("pumpswap_grad_recommended_lane")
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            failures.append("price_change_m1")
        if price_change_m5 <= 0.0:
            failures.append("price_change_m5")
        if price_change_m5 > self.early_breakout_max_price_change_m5:
            failures.append("price_change_m5")
        if price_change_m15 > self.pre_spike_fast_max_price_change_m15:
            failures.append("price_change_m15")
        classic_passes = len(failures) == 0

        fresh_failures = []
        if not self._is_no_context_pump_grad(entry):
            fresh_failures.append("source_detail")
        if next_cycle_count > self.pumpswap_grad_burst_max_cycle_count:
            fresh_failures.append("cycle_count")
        if conviction < self.early_breakout_min_conviction:
            fresh_failures.append("conviction")
        if liq_usd < self.signal_min_liq_usd:
            fresh_failures.append("liq_usd")
        if volume_m5 < self.ascending_m1_volume_min_volume_m5_usd:
            fresh_failures.append("volume_m5")
        if volume_acceleration < 1.5:
            fresh_failures.append("volume_acceleration")
        if m5_buys < self.ascending_m1_volume_min_m5_buys:
            fresh_failures.append("m5_buys")
        if buyer_identity_available and m5_buyers < self.ascending_m1_volume_min_m5_buyers:
            fresh_failures.append("m5_buyers")
        if momentum_score < self.early_breakout_min_momentum_score:
            fresh_failures.append("momentum_score")
        if buy_pressure_ratio < self.momentum_signal_min_buy_pressure_ratio:
            fresh_failures.append("buy_pressure_ratio")
        if buyer_identity_available and buyer_breadth_ratio < self.momentum_signal_min_buyer_breadth_ratio:
            fresh_failures.append("buyer_breadth_ratio")
        if self._is_pumpswap_grad(entry) and pumpswap_grad_recommended_lane not in {
            "",
            "early_tradeable_spike",
        }:
            fresh_failures.append("pumpswap_grad_recommended_lane")
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            fresh_failures.append("price_change_m1")
        if price_change_m5 <= 0.0:
            fresh_failures.append("price_change_m5")
        if price_change_m5 > self.pre_spike_fast_max_price_change_m5:
            fresh_failures.append("price_change_m5")
        if price_change_m15 > self.pre_spike_fast_max_price_change_m15:
            fresh_failures.append("price_change_m15")
        fresh_passes = len(fresh_failures) == 0

        return classic_passes or fresh_passes, {
            "signal_strategy_gate": "early_breakout",
            "signal_strategy_failures": failures,
            "signal_strategy_classic_passes": classic_passes,
            "signal_strategy_fresh_breakout_passes": fresh_passes,
            "signal_strategy_fresh_breakout_failures": fresh_failures,
            "gate_shadow_archetype": shadow_archetype,
            "gate_breakout_score": round(breakout_score, 4),
            "gate_conviction": round(conviction, 4),
            "gate_momentum_score": round(momentum_score, 4),
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_maturity_score": round(maturity_score, 4),
            "gate_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_volume_m5": round(volume_m5, 2),
            "gate_volume_acceleration": round(volume_acceleration, 4),
            "gate_price_change_m15": round(price_change_m15, 4),
            "gate_m5_buys": m5_buys,
            "gate_m5_buyers": m5_buyers,
            "gate_pumpswap_grad_recommended_lane": pumpswap_grad_recommended_lane or None,
            "gate_cycle_count": next_cycle_count,
            "gate_ascending_m1_volume_persistence": ascending_m1_volume_persistence,
            "gate_min_breakout_score": round(
                self.early_breakout_min_shadow_breakout_score, 4
            ),
            "gate_min_conviction": round(self.early_breakout_min_conviction, 4),
            "gate_max_price_change_m5": round(
                self.early_breakout_max_price_change_m5, 4
            ),
        }

    def _passes_momentum_signal_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> tuple[bool, dict]:
        momentum_score = float(components.get("momentum_score", 0.0))
        volume_acceleration = float(components.get("volume_acceleration", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        passes_current_tape, current_tape_context = self._passes_current_tape_gate(
            entry=entry,
            components=components,
            premium=False,
        )
        if entry.trade_venue == TradeVenue.PUMPSWAP and entry.detection_mode.value == "direct_pool":
            failures = list(current_tape_context.get("current_tape_failures") or [])
            if momentum_score < 55.0:
                failures.append("momentum_score")
            if volume_acceleration < 0.55:
                failures.append("volume_acceleration")
            if buy_pressure_ratio < 0.60:
                failures.append("buy_pressure_ratio")
            if buyer_breadth_ratio < 0.28:
                failures.append("buyer_breadth_ratio")
            if price_change_m5 < self.direct_pool_grind_max_negative_price_change_m5:
                failures.append("price_change_m5")
            unique_failures = []
            for failure in failures:
                if failure not in unique_failures:
                    unique_failures.append(failure)
            return (passes_current_tape and len(unique_failures) == 0), {
                "signal_strategy_gate": "direct_pool_momentum_first",
                "signal_strategy_failures": unique_failures,
                "gate_momentum_score": round(momentum_score, 4),
                "gate_volume_acceleration": round(volume_acceleration, 4),
                "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
                "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
                "gate_price_change_m5": round(price_change_m5, 4),
                "gate_min_momentum_score": 55.0,
                "gate_min_volume_acceleration": 0.55,
                "gate_min_buy_pressure_ratio": 0.60,
                "gate_min_buyer_breadth_ratio": 0.28,
            }
        if entry.trade_venue == TradeVenue.RAYDIUM and entry.detection_mode.value == "direct_pool":
            volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
            volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
            liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
            m5_buys = int(components.get("m5_buys", 0) or 0)
            m5_sells = int(components.get("m5_sells", 0) or 0)
            liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
            liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
            lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
            price_change_m1_value = components.get("price_change_m1")
            price_change_m1 = (
                None
                if price_change_m1_value is None
                else float(price_change_m1_value or 0.0)
            )
            decision = self.raydium_direct_policy_evaluator.evaluate_momentum(
                RaydiumDirectPolicyInput(
                    liq_usd=liq_usd,
                    volume_m5=volume_m5,
                    volume_m15=volume_m15,
                    m5_buys=m5_buys,
                    m5_sells=m5_sells,
                    buy_pressure_ratio=buy_pressure_ratio,
                    momentum_score=momentum_score,
                    maturity_score=maturity_score,
                    price_change_m5=price_change_m5,
                    price_change_m1=price_change_m1,
                    liq_hold_streak=liq_hold_streak,
                    liq_fade_streak=liq_fade_streak,
                    lower_high_streak=lower_high_streak,
                    passes_current_tape=passes_current_tape,
                    current_tape_failures=list(
                        current_tape_context.get("current_tape_failures") or []
                    ),
                    age_seconds=max(0.0, time.time() - float(entry.t_added or 0.0)),
                    tape_fresh=not bool(components.get("_market_data_unusable", False)),
                    market_data_source=str(components.get("_market_data_source") or ""),
                )
            )
            components["raydium_direct_policy_lane"] = decision.lane
            components["raydium_direct_policy_trigger_path"] = decision.trigger_path
            components["raydium_direct_policy_shape"] = decision.evidence.get(
                "gate_raydium_direct_policy_shape"
            )
            return decision.passes, decision.evidence
        failures = list(current_tape_context.get("current_tape_failures") or [])
        liquidity_context = {}
        decisive_tape_override = False
        decisive_tape_context = {}
        if self._is_early_pumpswap_grad_window(entry) and self._is_pumpswap_grad(entry):
            liq_build_passes, liquidity_context = self._passes_liquidity_build_gate(
                entry=entry,
                components=components,
                stretched=(price_change_m5 >= 35.0),
            )
            decisive_tape_override, decisive_tape_context = (
                self._passes_decisive_pumpswap_live_tape_override(
                    entry=entry,
                    components=components,
                )
            )
            if not liq_build_passes and not decisive_tape_override:
                failures.append("liquidity_build")
        if momentum_score < self.momentum_signal_min_momentum_score:
            failures.append("momentum_score")
        if (
            volume_acceleration < self.momentum_signal_min_volume_acceleration
            and not decisive_tape_override
        ):
            failures.append("volume_acceleration")
        if buy_pressure_ratio < self.momentum_signal_min_buy_pressure_ratio:
            failures.append("buy_pressure_ratio")
        if buyer_breadth_ratio < self.momentum_signal_min_buyer_breadth_ratio:
            failures.append("buyer_breadth_ratio")
        if (
            maturity_score < self.momentum_signal_min_maturity_score
            and not decisive_tape_override
        ):
            failures.append("maturity_score")
        if maturity_delta < self.momentum_signal_min_maturity_delta:
            failures.append("maturity_delta")
        if price_change_m5 <= 0.0:
            failures.append("price_change_m5")
        unique_failures = []
        for failure in failures:
            if failure not in unique_failures:
                unique_failures.append(failure)
        return (passes_current_tape and len(unique_failures) == 0), {
            "signal_strategy_gate": "momentum_first",
            "signal_strategy_failures": unique_failures,
            "gate_momentum_score": round(momentum_score, 4),
            "gate_volume_acceleration": round(volume_acceleration, 4),
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_maturity_score": round(maturity_score, 4),
            "gate_maturity_delta": round(maturity_delta, 4),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_min_momentum_score": round(self.momentum_signal_min_momentum_score, 4),
            "gate_min_volume_acceleration": round(
                self.momentum_signal_min_volume_acceleration, 4
            ),
            "gate_min_buy_pressure_ratio": round(
                self.momentum_signal_min_buy_pressure_ratio, 4
            ),
            "gate_min_buyer_breadth_ratio": round(
                self.momentum_signal_min_buyer_breadth_ratio, 4
            ),
            **decisive_tape_context,
            **liquidity_context,
        }

    def _passes_decisive_pumpswap_participation_reclaim(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> tuple[bool, dict]:
        context = {"gate_decisive_participation_reclaim": False}
        if not self._is_no_context_pump_grad(entry):
            return False, context
        if not self._is_early_pumpswap_grad_window(entry):
            return False, context

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = self._buyer_identity_available(components)
        new_buyers_ratio = float(components.get("new_buyers_ratio", 0.0) or 0.0)
        top_wallet_share_estimate = float(
            components.get("top_wallet_share_estimate", 1.0) or 1.0
        )
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        liquidity_context = self._liquidity_trend_context(entry, components)
        retention = liquidity_context.get("gate_liq_retention")
        retention_ok = retention is not None and float(retention) >= 0.93
        liquidity_hold_ok = liq_build_streak > 0 or liq_hold_streak >= 3 or retention_ok

        exceptional_participation_passes = (
            liq_usd >= max(20_000.0, self.signal_min_liq_usd)
            and volume_confirmation >= 90_000.0
            and volume_acceleration >= 0.45
            and momentum_score >= 68.0
            and structure_score >= 78.0
            and buy_pressure_ratio >= 0.82
            and m5_buys >= 750
            and 4.0 <= price_change_m5 <= 24.0
            and price_change_m1 is not None
            and price_change_m1 > 0.0
            and liquidity_hold_ok
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and (
                (
                    buyer_identity_available
                    and m5_buyers >= 500
                    and buyer_breadth_ratio >= 0.76
                )
                or (
                    not buyer_identity_available
                    and volume_confirmation / max(liq_usd, 1.0) >= 4.0
                    and m5_buys >= 1_000
                )
            )
        )
        early_broad_participation_passes = (
            liq_usd >= max(24_000.0, self.signal_min_liq_usd * 1.1)
            and volume_confirmation >= 40_000.0
            and volume_acceleration >= 0.80
            and momentum_score >= 68.0
            and structure_score >= 78.0
            and buy_pressure_ratio >= 0.80
            and m5_buys >= 600
            and 6.0 <= price_change_m5 <= 24.0
            and price_change_m1 is not None
            and price_change_m1 > 0.0
            and liquidity_hold_ok
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and buyer_identity_available
            and m5_buyers >= 250
            and buyer_breadth_ratio >= 0.78
            and new_buyers_ratio >= 0.40
            and top_wallet_share_estimate <= 0.62
        )
        passes = exceptional_participation_passes or early_broad_participation_passes

        return passes, {
            **context,
            "gate_decisive_participation_reclaim": passes,
            "gate_decisive_participation_exceptional": exceptional_participation_passes,
            "gate_decisive_participation_early_broad": early_broad_participation_passes,
            "gate_decisive_participation_liq_usd": round(liq_usd, 2),
            "gate_decisive_participation_volume_confirmation": round(
                volume_confirmation, 2
            ),
            "gate_decisive_participation_volume_acceleration": round(
                volume_acceleration, 4
            ),
            "gate_decisive_participation_momentum_score": round(momentum_score, 4),
            "gate_decisive_participation_structure_score": round(structure_score, 4),
            "gate_decisive_participation_buy_pressure_ratio": round(
                buy_pressure_ratio, 4
            ),
            "gate_decisive_participation_buyer_breadth_ratio": round(
                buyer_breadth_ratio, 4
            ),
            "gate_decisive_participation_price_change_m5": round(price_change_m5, 4),
            "gate_decisive_participation_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_decisive_participation_m5_buys": m5_buys,
            "gate_decisive_participation_m5_buyers": (
                m5_buyers if buyer_identity_available else None
            ),
            "gate_decisive_participation_new_buyers_ratio": round(
                new_buyers_ratio, 4
            ),
            "gate_decisive_participation_top_wallet_share_estimate": round(
                top_wallet_share_estimate, 4
            ),
            "gate_decisive_participation_liq_build_streak": liq_build_streak,
            "gate_decisive_participation_liq_hold_streak": liq_hold_streak,
            "gate_decisive_participation_liq_fade_streak": liq_fade_streak,
            "gate_decisive_participation_lower_high_streak": lower_high_streak,
            "gate_decisive_participation_liq_retention": (
                round(float(retention), 4) if retention is not None else None
            ),
            "gate_decisive_participation_buyer_identity_available": (
                buyer_identity_available
            ),
            **liquidity_context,
        }

    def _passes_sustained_pumpswap_participation_flow(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> tuple[bool, dict]:
        context = {"gate_sustained_participation_flow": False}
        if not self._is_no_context_pump_grad(entry):
            return False, context
        if not self._is_early_pumpswap_grad_window(entry):
            return False, context

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = self._buyer_identity_available(components)
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        liquidity_context = self._liquidity_trend_context(entry, components)
        retention = liquidity_context.get("gate_liq_retention")
        retention_ok = retention is not None and float(retention) >= 0.93
        liquidity_hold_ok = liq_build_streak > 0 or liq_hold_streak >= 5 or retention_ok
        participant_ok = (
            (
                buyer_identity_available
                and m5_buyers >= 600
                and buyer_breadth_ratio >= 0.74
            )
            or (
                not buyer_identity_available
                and volume_confirmation / max(liq_usd, 1.0) >= 2.5
                and m5_buys >= 1_000
            )
        )

        passes = (
            liq_usd >= 18_000.0
            and volume_m5 >= 35_000.0
            and volume_confirmation >= 50_000.0
            and volume_acceleration >= 1.15
            and m5_buys >= 900
            and buy_pressure_ratio >= 0.80
            and momentum_score >= 70.0
            and structure_score >= 70.0
            and 8.0 <= price_change_m5 <= 45.0
            and price_change_m1 is not None
            and price_change_m1 > 0.0
            and liquidity_hold_ok
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and participant_ok
        )

        return passes, {
            **context,
            "gate_sustained_participation_flow": passes,
            "gate_sustained_participation_liq_usd": round(liq_usd, 2),
            "gate_sustained_participation_volume_m5": round(volume_m5, 2),
            "gate_sustained_participation_volume_confirmation": round(
                volume_confirmation, 2
            ),
            "gate_sustained_participation_volume_acceleration": round(
                volume_acceleration, 4
            ),
            "gate_sustained_participation_momentum_score": round(momentum_score, 4),
            "gate_sustained_participation_structure_score": round(structure_score, 4),
            "gate_sustained_participation_buy_pressure_ratio": round(
                buy_pressure_ratio, 4
            ),
            "gate_sustained_participation_buyer_breadth_ratio": round(
                buyer_breadth_ratio, 4
            ),
            "gate_sustained_participation_price_change_m5": round(price_change_m5, 4),
            "gate_sustained_participation_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_sustained_participation_m5_buys": m5_buys,
            "gate_sustained_participation_m5_buyers": (
                m5_buyers if buyer_identity_available else None
            ),
            "gate_sustained_participation_liq_build_streak": liq_build_streak,
            "gate_sustained_participation_liq_hold_streak": liq_hold_streak,
            "gate_sustained_participation_liq_fade_streak": liq_fade_streak,
            "gate_sustained_participation_lower_high_streak": lower_high_streak,
            "gate_sustained_participation_liq_retention": (
                round(float(retention), 4) if retention is not None else None
            ),
            "gate_sustained_participation_buyer_identity_available": (
                buyer_identity_available
            ),
            **liquidity_context,
        }

    def _passes_decisive_pumpswap_live_tape_override(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> tuple[bool, dict]:
        context = {"gate_decisive_live_tape_override": False}
        if not self._is_no_context_pump_grad(entry):
            return False, context
        if not self._is_early_pumpswap_grad_window(entry):
            return False, context

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        m5_buys = int(components.get("m5_buys", 0) or 0)
        buyer_identity_available = self._buyer_identity_available(components)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        liquidity_context = self._liquidity_trend_context(entry, components)
        retention = liquidity_context.get("gate_liq_retention")
        participation_reclaim_passes, participation_reclaim_context = (
            self._passes_decisive_pumpswap_participation_reclaim(
                entry=entry,
                components=components,
            )
        )

        strict_passes = (
            liq_usd >= max(24_000.0, self.signal_min_liq_usd * 1.15)
            and volume_confirmation >= 75_000.0
            and volume_acceleration >= 0.80
            and momentum_score >= 68.0
            and structure_score >= 78.0
            and buy_pressure_ratio >= 0.82
            and m5_buys >= 400
            and 5.0 <= price_change_m5 <= 24.0
            and (price_change_m1 is None or price_change_m1 > -1.0)
            and liq_hold_streak >= 3
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and retention is not None
            and float(retention) >= 0.93
            and (not buyer_identity_available or buyer_breadth_ratio >= 0.78)
        )
        passes = strict_passes or participation_reclaim_passes

        return passes, {
            **context,
            "gate_decisive_live_tape_override": passes,
            "gate_decisive_live_tape_strict_override": strict_passes,
            "gate_decisive_live_tape_liq_usd": round(liq_usd, 2),
            "gate_decisive_live_tape_volume_confirmation": round(volume_confirmation, 2),
            "gate_decisive_live_tape_volume_acceleration": round(volume_acceleration, 4),
            "gate_decisive_live_tape_momentum_score": round(momentum_score, 4),
            "gate_decisive_live_tape_structure_score": round(structure_score, 4),
            "gate_decisive_live_tape_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_decisive_live_tape_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_decisive_live_tape_price_change_m5": round(price_change_m5, 4),
            "gate_decisive_live_tape_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_decisive_live_tape_m5_buys": m5_buys,
            "gate_decisive_live_tape_liq_hold_streak": liq_hold_streak,
            "gate_decisive_live_tape_liq_fade_streak": liq_fade_streak,
            "gate_decisive_live_tape_lower_high_streak": lower_high_streak,
            "gate_decisive_live_tape_liq_retention": (
                round(float(retention), 4) if retention is not None else None
            ),
            "gate_decisive_live_tape_buyer_identity_available": buyer_identity_available,
            **participation_reclaim_context,
        }

    def _blocks_extended_standard_continuation_entry(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> tuple[bool, dict]:
        continuation_style = str(components.get("continuation_style", "standard_continuation"))
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        blocked = (
            self._is_no_context_pump_grad(entry)
            and continuation_style == "standard_continuation"
            and price_change_m5 > self.standard_continuation_max_price_change_m5_for_late_entry
        )
        return blocked, {
            "extension_policy": "extended_standard_continuation",
            "gate_continuation_style": continuation_style,
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_max_price_change_m5": round(
                self.standard_continuation_max_price_change_m5_for_late_entry, 4
            ),
        }

    def _qualifies_late_continuation(
        self,
        entry: HotlistEntry,
        next_cycle_count: int,
        components: dict,
    ) -> bool:
        if entry.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if not self._is_pumpswap_continuation_candidate(entry):
            return False
        passes_current_tape_gate, _ = self._passes_current_tape_gate(
            entry=entry,
            components=components,
            premium=False,
        )
        if not passes_current_tape_gate:
            return False
        liq_usd = float(components.get("liq_usd", 0.0))
        volume_m15 = float(components.get("volume_m15", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        previous_maturity = float(entry.latest_maturity_score or 0.0)
        direct_pool_passes = True
        if entry.detection_mode.value == "direct_pool":
            direct_pool_passes, _ = self._passes_direct_pool_persistence_gate(
                entry=entry,
                next_cycle_count=next_cycle_count,
                components=components,
            )
        return (
            next_cycle_count >= self.late_continuation_min_cycles
            and previous_maturity >= self.late_continuation_min_maturity_score
            and liq_usd >= self.late_continuation_min_liq_usd
            and volume_m15 >= self.late_continuation_min_volume_m15_usd
            and maturity_score >= self.late_continuation_min_maturity_score
            and maturity_delta >= self.late_continuation_min_maturity_delta
            and buy_pressure_ratio >= self.late_continuation_min_buy_pressure_ratio
            and buyer_breadth_ratio >= self.late_continuation_min_buyer_breadth_ratio
            and direct_pool_passes
        )

    def _is_pumpswap_continuation_candidate(self, entry: HotlistEntry) -> bool:
        if entry.trade_venue != TradeVenue.PUMPSWAP:
            return False
        detection_mode = entry.detection_mode.value
        return detection_mode in {"graduation", "direct_pool"}

    def _late_continuation_floor(
        self,
        *,
        entry: HotlistEntry,
        next_cycle_count: int,
        components: dict,
    ) -> float:
        if not self._qualifies_late_continuation(entry, next_cycle_count, components):
            return 0.0
        momentum_score = float(components.get("momentum_score", 0.0))
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        liq_usd = float(components.get("liq_usd", 0.0))
        volume_m5 = float(components.get("volume_m5", 0.0))
        volume_m15 = float(components.get("volume_m15", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        continuation_style = str(
            components.get("continuation_style")
            or self._classify_continuation_style(
                entry=entry,
                components=components,
                next_cycle_count=next_cycle_count,
            )
        )

        if self._is_pumpswap_grad(entry):
            if buy_pressure_ratio < self.pumpswap_grad_floor_min_buy_pressure_ratio:
                return 0.0
            if (
                momentum_score < self.pumpswap_grad_floor_min_momentum_score
                and price_change_m5 < self.pumpswap_grad_floor_min_price_change_m5
            ):
                return 0.0
            if self._is_bursty_early_pumpswap_grad(
                next_cycle_count=next_cycle_count,
                price_change_m5=price_change_m5,
                volume_m5=volume_m5,
                volume_m15=volume_m15,
            ):
                return 0.0
            if not self._passes_no_context_standard_grad_late_continuation_gate(
                entry=entry,
                next_cycle_count=next_cycle_count,
                components=components,
                continuation_style=continuation_style,
            ):
                return 0.0
            if continuation_style == "standard_continuation" and (
                liq_usd < self.pumpswap_grad_standard_floor_min_liq_usd
                or buyer_breadth_ratio < self.pumpswap_grad_standard_floor_min_buyer_breadth_ratio
                or maturity_score < self.pumpswap_grad_standard_floor_min_maturity_score
            ):
                return 0.0

        if (
            liq_usd >= self.late_continuation_strong_liq_usd
            and volume_m15 >= self.late_continuation_strong_volume_m15_usd
            and self._passes_current_tape_gate(
                entry=entry,
                components=components,
                premium=True,
            )[0]
        ):
            if self._is_pumpswap_grad(entry) and (
                buy_pressure_ratio < self.pumpswap_grad_strong_floor_min_buy_pressure_ratio
                or buyer_breadth_ratio < self.pumpswap_grad_strong_floor_min_buyer_breadth_ratio
            ):
                return self.late_continuation_base_conviction_floor
            return self.late_continuation_strong_conviction_floor
        return self.late_continuation_base_conviction_floor

    def _passes_no_context_standard_grad_late_continuation_gate(
        self,
        *,
        entry: HotlistEntry,
        next_cycle_count: int,
        components: dict,
        continuation_style: str,
    ) -> bool:
        if (
            not self._uses_default_pumpswap_grad_policy(entry)
            or continuation_style != "standard_continuation"
            or not self._is_pumpswap_grad(entry)
        ):
            return True

        momentum_score = float(components.get("momentum_score", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        maturity_score = float(components.get("maturity_score", 0.0))
        previous_maturity = float(entry.latest_maturity_score or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0))
        volume_m15 = float(components.get("volume_m15", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))

        if momentum_score < 60.0 or buy_pressure_ratio < 0.65 or buyer_breadth_ratio < 0.58:
            return False

        if maturity_score >= self.pumpswap_grad_standard_floor_min_maturity_score:
            return True

        strong_follow_through = (
            next_cycle_count >= self.signal_min_cycles_no_context_pumpswap
            and volume_m15 >= (volume_m5 * 1.75)
            and maturity_delta >= 4.0
        )
        strong_developing_shape = (
            momentum_score >= 65.0
            and buy_pressure_ratio >= 0.70
            and buyer_breadth_ratio >= 0.62
        )
        return previous_maturity >= self.pumpswap_grad_standard_floor_min_maturity_score and (
            strong_follow_through or strong_developing_shape
        )

    def _is_bursty_early_pumpswap_grad(
        self,
        *,
        next_cycle_count: int,
        price_change_m5: float,
        volume_m5: float,
        volume_m15: float,
    ) -> bool:
        if next_cycle_count > self.pumpswap_grad_burst_max_cycle_count:
            return False
        if price_change_m5 < self.pumpswap_grad_burst_price_change_m5:
            return False
        if volume_m5 <= 0.0:
            return False
        return volume_m15 <= (volume_m5 * self.pumpswap_grad_burst_max_volume_m15_over_m5_ratio)

    def _passes_direct_pool_persistence_gate(
        self,
        *,
        entry: HotlistEntry,
        next_cycle_count: int,
        components: dict,
    ) -> tuple[bool, dict]:
        if entry.trade_venue != TradeVenue.PUMPSWAP or entry.detection_mode.value != "direct_pool":
            return True, {}

        liq_usd = float(components.get("liq_usd", 0.0))
        volume_m5 = float(components.get("volume_m5", 0.0))
        volume_m15 = float(components.get("volume_m15", 0.0))
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        momentum_score = float(components.get("momentum_score", 0.0))
        volume_acceleration = float(components.get("volume_acceleration", 0.0))
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        unique_traders_m5 = int(components.get("unique_traders_m5", 0) or 0)
        two_sided_signer_ratio = float(components.get("two_sided_signer_ratio", 0.0) or 0.0)
        same_signer_flip_ratio = float(components.get("same_signer_flip_ratio", 0.0) or 0.0)
        top_signer_trade_share = float(components.get("top_signer_trade_share", 0.0) or 0.0)
        persistent_by_cycles = next_cycle_count >= self.direct_pool_min_persistence_cycles
        persistent_by_volume_window = (
            volume_m5 > 0.0
            and volume_m15 >= (volume_m5 * self.direct_pool_min_volume_m15_over_m5_ratio)
        )
        context = {
            "maturity_requirement": "direct_pool_participation",
            "gate_direct_pool_liq_usd": round(liq_usd, 2),
            "gate_direct_pool_volume_m5": round(volume_m5, 2),
            "gate_direct_pool_volume_m15": round(volume_m15, 2),
            "gate_direct_pool_m5_buys": m5_buys,
            "gate_direct_pool_m5_buyers": m5_buyers,
            "gate_direct_pool_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_direct_pool_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_direct_pool_momentum_score": round(momentum_score, 4),
            "gate_direct_pool_volume_acceleration": round(volume_acceleration, 4),
            "gate_direct_pool_price_change_m5": round(price_change_m5, 4),
            "gate_direct_pool_min_liq_usd": round(self.direct_pool_min_liq_usd, 2),
            "gate_direct_pool_min_buyer_breadth_ratio": round(
                self.direct_pool_min_buyer_breadth_ratio, 4
            ),
            "gate_direct_pool_min_volume_m5_usd": round(self.direct_pool_min_volume_m5_usd, 2),
            "gate_direct_pool_min_volume_m15_usd": round(self.direct_pool_min_volume_m15_usd, 2),
            "gate_direct_pool_min_m5_buys": self.direct_pool_min_m5_buys,
            "gate_direct_pool_min_m5_buyers": self.direct_pool_min_m5_buyers,
            "gate_direct_pool_min_buy_pressure_ratio": round(
                self.direct_pool_min_buy_pressure_ratio, 4
            ),
            "gate_direct_pool_min_momentum_score": round(
                self.direct_pool_min_momentum_score, 4
            ),
            "gate_direct_pool_min_volume_acceleration": round(
                self.direct_pool_min_volume_acceleration, 4
            ),
            "gate_direct_pool_grind_min_volume_m5_usd": round(
                self.direct_pool_grind_min_volume_m5_usd, 2
            ),
            "gate_direct_pool_grind_min_volume_m15_usd": round(
                self.direct_pool_grind_min_volume_m15_usd, 2
            ),
            "gate_direct_pool_grind_min_m5_buys": self.direct_pool_grind_min_m5_buys,
            "gate_direct_pool_grind_min_m5_buyers": self.direct_pool_grind_min_m5_buyers,
            "gate_direct_pool_grind_min_buy_pressure_ratio": round(
                self.direct_pool_grind_min_buy_pressure_ratio, 4
            ),
            "gate_direct_pool_grind_min_buyer_breadth_ratio": round(
                self.direct_pool_grind_min_buyer_breadth_ratio, 4
            ),
            "gate_direct_pool_grind_min_momentum_score": round(
                self.direct_pool_grind_min_momentum_score, 4
            ),
            "gate_direct_pool_grind_min_volume_acceleration": round(
                self.direct_pool_grind_min_volume_acceleration, 4
            ),
            "gate_direct_pool_grind_max_negative_price_change_m5": round(
                self.direct_pool_grind_max_negative_price_change_m5, 4
            ),
            "gate_direct_pool_unique_traders_m5": unique_traders_m5,
            "gate_direct_pool_two_sided_signer_ratio": round(two_sided_signer_ratio, 4),
            "gate_direct_pool_same_signer_flip_ratio": round(same_signer_flip_ratio, 4),
            "gate_direct_pool_top_signer_trade_share": round(top_signer_trade_share, 4),
            "gate_direct_pool_persistent_by_cycles": persistent_by_cycles,
            "gate_direct_pool_persistent_by_volume_window": persistent_by_volume_window,
        }
        churn_quality_passes = True
        if unique_traders_m5 > 0:
            churn_quality_passes = (
                two_sided_signer_ratio <= self.direct_pool_max_two_sided_signer_ratio
                and same_signer_flip_ratio <= self.direct_pool_max_same_signer_flip_ratio
                and top_signer_trade_share <= self.direct_pool_max_top_signer_trade_share
            )
        context["gate_direct_pool_churn_quality_passes"] = churn_quality_passes
        volume_confirmation_usd = max(volume_m5, volume_m15)
        context["gate_direct_pool_volume_confirmation_usd"] = round(volume_confirmation_usd, 2)

        strong_momentum_passes = (
            liq_usd >= self.direct_pool_min_liq_usd
            and volume_m5 >= self.direct_pool_min_volume_m5_usd
            and volume_confirmation_usd >= self.direct_pool_min_volume_m15_usd
            and m5_buys >= self.direct_pool_min_m5_buys
            and m5_buyers >= self.direct_pool_min_m5_buyers
            and buy_pressure_ratio >= self.direct_pool_min_buy_pressure_ratio
            and buyer_breadth_ratio >= self.direct_pool_min_buyer_breadth_ratio
            and momentum_score >= self.direct_pool_min_momentum_score
            and volume_acceleration >= self.direct_pool_min_volume_acceleration
            and churn_quality_passes
            and price_change_m5 >= 0.0
        )
        broad_grind_passes = (
            liq_usd >= self.direct_pool_min_liq_usd
            and volume_m5 >= self.direct_pool_grind_min_volume_m5_usd
            and volume_confirmation_usd >= self.direct_pool_grind_min_volume_m15_usd
            and m5_buys >= self.direct_pool_grind_min_m5_buys
            and m5_buyers >= self.direct_pool_grind_min_m5_buyers
            and buy_pressure_ratio >= self.direct_pool_grind_min_buy_pressure_ratio
            and buyer_breadth_ratio >= self.direct_pool_grind_min_buyer_breadth_ratio
            and momentum_score >= self.direct_pool_grind_min_momentum_score
            and volume_acceleration >= self.direct_pool_grind_min_volume_acceleration
            and churn_quality_passes
            and price_change_m5 >= self.direct_pool_grind_max_negative_price_change_m5
            and (persistent_by_cycles or persistent_by_volume_window)
        )
        context["gate_direct_pool_strong_momentum_passes"] = strong_momentum_passes
        context["gate_direct_pool_broad_grind_passes"] = broad_grind_passes
        return (strong_momentum_passes or broad_grind_passes), context

    def _passes_raydium_direct_pool_persistence_gate(
        self,
        *,
        entry: HotlistEntry,
        next_cycle_count: int,
        components: dict,
    ) -> tuple[bool, dict]:
        if entry.trade_venue != TradeVenue.RAYDIUM or entry.detection_mode.value != "direct_pool":
            return True, {}

        liq_usd = float(components.get("liq_usd", 0.0))
        momentum_score = float(components.get("momentum_score", 0.0))
        volume_acceleration = float(components.get("volume_acceleration", 0.0))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        volume_m5 = float(components.get("volume_m5", 0.0))
        volume_m15 = float(components.get("volume_m15", 0.0))
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = self._buyer_identity_available(components)
        maturity_score = float(
            components.get("maturity_score", getattr(entry, "latest_maturity_score", 0.0)) or 0.0
        )
        price_change_m5 = float(components.get("price_change_m5", 0.0))
        price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        age_seconds = max(0.0, time.time() - float(entry.t_added or 0.0))
        volume_confirmation_usd = max(volume_m5, volume_m15)
        total_trades = max(0, m5_buys + m5_sells)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        volume_build_streak = int(getattr(entry, "tracking_volume_build_streak", 0) or 0)
        volume_hold_streak = int(getattr(entry, "tracking_volume_hold_streak", 0) or 0)
        buys_build_streak = int(getattr(entry, "tracking_buys_build_streak", 0) or 0)
        buys_hold_streak = int(getattr(entry, "tracking_buys_hold_streak", 0) or 0)
        volume_m15_over_m5_ratio = (
            volume_m15 / max(volume_m5, 1.0)
            if volume_m5 > 0.0
            else 0.0
        )
        price_change_m5_share_of_m15 = (
            price_change_m5 / max(price_change_m15, 0.0001)
            if price_change_m15 > 0.0
            else None
        )
        early_steady_climb = (
            price_change_m5_share_of_m15 is not None
            and price_change_m5_share_of_m15
            > self.raydium_direct_max_price_change_m5_share_of_m15
            and age_seconds <= self.raydium_direct_steady_climb_window_seconds
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and price_change_m1 is not None
            and price_change_m1
            >= self.raydium_direct_steady_climb_max_negative_price_change_m1
        )
        early_tradeable_runner = (
            60.0 <= age_seconds <= 180.0
            and liq_usd >= 75_000.0
            and volume_confirmation_usd >= 40_000.0
            and m5_buys >= 50
            and total_trades >= 90
            and buy_pressure_ratio >= 0.70
            and momentum_score >= 50.0
            and maturity_score >= 35.0
            and 1.0 <= price_change_m5 <= 18.0
            and (price_change_m1 is None or price_change_m1 >= 0.0)
            and liq_hold_streak >= 1
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
        )
        context = {
            "maturity_requirement": "raydium_direct_runner_confirmation",
            "gate_raydium_direct_age_seconds": round(age_seconds, 2),
            "gate_raydium_direct_liq_usd": round(liq_usd, 2),
            "gate_raydium_direct_momentum_score": round(momentum_score, 4),
            "gate_raydium_direct_maturity_score": round(maturity_score, 4),
            "gate_raydium_direct_volume_acceleration": round(volume_acceleration, 4),
            "gate_raydium_direct_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_raydium_direct_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_raydium_direct_buyer_identity_available": buyer_identity_available,
            "gate_raydium_direct_price_change_m15": round(price_change_m15, 4),
            "gate_raydium_direct_volume_m5": round(volume_m5, 2),
            "gate_raydium_direct_volume_m15": round(volume_m15, 2),
            "gate_raydium_direct_volume_m15_over_m5_ratio": round(volume_m15_over_m5_ratio, 4),
            "gate_raydium_direct_volume_confirmation_usd": round(volume_confirmation_usd, 2),
            "gate_raydium_direct_m5_buys": m5_buys,
            "gate_raydium_direct_m5_sells": m5_sells,
            "gate_raydium_direct_m5_buyers": m5_buyers,
            "gate_raydium_direct_total_trades": total_trades,
            "gate_raydium_direct_price_change_m5": round(price_change_m5, 4),
            "gate_raydium_direct_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_raydium_direct_min_age_seconds": round(self.raydium_direct_min_age_seconds, 2),
            "gate_raydium_direct_max_age_seconds": round(self.raydium_direct_max_age_seconds, 2),
            "gate_raydium_direct_min_liq_usd": round(self.raydium_direct_min_liq_usd, 2),
            "gate_raydium_direct_min_maturity_score": round(
                self.raydium_direct_min_maturity_score, 4
            ),
            "gate_raydium_direct_min_persistence_cycles": self.raydium_direct_min_persistence_cycles,
            "gate_raydium_direct_min_buyer_breadth_ratio": round(self.raydium_direct_min_buyer_breadth_ratio, 4),
            "gate_raydium_direct_min_volume_m15_over_m5_ratio": round(
                self.raydium_direct_min_volume_m15_over_m5_ratio, 4
            ),
            "gate_raydium_direct_max_volume_m15_over_m5_ratio": round(
                self.raydium_direct_max_volume_m15_over_m5_ratio, 4
            ),
            "gate_raydium_direct_min_volume_confirmation_usd": round(
                self.raydium_direct_min_volume_confirmation_usd, 2
            ),
            "gate_raydium_direct_min_m5_buys": self.raydium_direct_min_m5_buys,
            "gate_raydium_direct_min_m5_buyers": self.raydium_direct_min_m5_buyers,
            "gate_raydium_direct_min_total_trades": self.raydium_direct_min_m5_total_trades,
            "gate_raydium_direct_min_buy_pressure_ratio": round(
                self.raydium_direct_min_buy_pressure_ratio, 4
            ),
            "gate_raydium_direct_min_momentum_score": round(
                self.raydium_direct_min_momentum_score, 4
            ),
            "gate_raydium_direct_min_volume_acceleration": round(
                self.raydium_direct_min_volume_acceleration, 4
            ),
            "gate_raydium_direct_min_price_change_m5": round(
                self.raydium_direct_min_price_change_m5, 4
            ),
            "gate_raydium_direct_min_price_change_m15": round(
                self.raydium_direct_min_price_change_m15, 4
            ),
            "gate_raydium_direct_max_price_change_m15": round(
                self.raydium_direct_max_price_change_m15, 4
            ),
            "gate_raydium_direct_price_change_m5_share_of_m15": round(
                price_change_m5_share_of_m15, 4
            ) if price_change_m5_share_of_m15 is not None else None,
            "gate_raydium_direct_max_price_change_m5_share_of_m15": round(
                self.raydium_direct_max_price_change_m5_share_of_m15, 4
            ),
            "gate_raydium_direct_max_price_change_m5": round(
                self.raydium_direct_max_price_change_m5, 4
            ),
            "gate_raydium_direct_tracking_liq_fade_streak": liq_fade_streak,
            "gate_raydium_direct_tracking_liq_hold_streak": liq_hold_streak,
            "gate_raydium_direct_tracking_lower_high_streak": lower_high_streak,
            "gate_raydium_direct_tracking_volume_build_streak": volume_build_streak,
            "gate_raydium_direct_tracking_volume_hold_streak": volume_hold_streak,
            "gate_raydium_direct_tracking_buys_build_streak": buys_build_streak,
            "gate_raydium_direct_tracking_buys_hold_streak": buys_hold_streak,
            "gate_raydium_direct_steady_climb_window_seconds": round(
                self.raydium_direct_steady_climb_window_seconds, 2
            ),
            "gate_raydium_direct_steady_climb_max_negative_price_change_m1": round(
                self.raydium_direct_steady_climb_max_negative_price_change_m1, 4
            ),
            "gate_raydium_direct_early_steady_climb": early_steady_climb,
            "gate_raydium_direct_early_tradeable_runner": early_tradeable_runner,
        }
        base_passes = (
            age_seconds >= self.raydium_direct_min_age_seconds
            and (
                self.raydium_direct_max_age_seconds <= 0.0
                or age_seconds <= self.raydium_direct_max_age_seconds
            )
            and liq_usd >= self.raydium_direct_min_liq_usd
            and maturity_score >= self.raydium_direct_min_maturity_score
            and next_cycle_count >= self.raydium_direct_min_persistence_cycles
            and volume_confirmation_usd >= self.raydium_direct_min_volume_confirmation_usd
            and volume_m15_over_m5_ratio >= self.raydium_direct_min_volume_m15_over_m5_ratio
            and volume_m15_over_m5_ratio <= self.raydium_direct_max_volume_m15_over_m5_ratio
            and m5_buys >= self.raydium_direct_min_m5_buys
            and total_trades >= self.raydium_direct_min_m5_total_trades
            and buy_pressure_ratio >= self.raydium_direct_min_buy_pressure_ratio
            and (
                not buyer_identity_available
                or m5_buyers >= self.raydium_direct_min_m5_buyers
            )
            and (
                not buyer_identity_available
                or buyer_breadth_ratio >= self.raydium_direct_min_buyer_breadth_ratio
            )
            and momentum_score >= self.raydium_direct_min_momentum_score
            and price_change_m5 >= self.raydium_direct_min_price_change_m5
            and price_change_m15 >= self.raydium_direct_min_price_change_m15
            and price_change_m15 <= self.raydium_direct_max_price_change_m15
            and (
                price_change_m5_share_of_m15 is None
                or price_change_m5_share_of_m15
                <= self.raydium_direct_max_price_change_m5_share_of_m15
                or early_steady_climb
            )
            and price_change_m5 <= self.raydium_direct_max_price_change_m5
        )
        liq_build_passes, liq_context = self._passes_liquidity_build_gate(
            entry=entry,
            components=components,
            stretched=(price_change_m5 >= 35.0),
        )
        steady_flow_passes = (
            liq_fade_streak <= 0
            and lower_high_streak <= 0
            and (
                max(volume_build_streak, volume_hold_streak) > 0
                or max(buys_build_streak, buys_hold_streak) > 0
            )
        )
        high_liq_steady_runner_min_volume_confirmation_usd = 45_000.0
        high_liq_steady_runner_m1_passes = (
            price_change_m1 is None
            or price_change_m1
            >= self.raydium_direct_steady_climb_max_negative_price_change_m1
        )
        high_liq_steady_runner_override = (
            liq_usd >= 75_000.0
            and volume_confirmation_usd
            >= high_liq_steady_runner_min_volume_confirmation_usd
            and m5_buys >= 100
            and total_trades >= 160
            and buy_pressure_ratio >= 0.70
            and momentum_score >= 50.0
            and maturity_score >= 35.0
            and price_change_m5 >= 2.0
            and price_change_m15 >= self.raydium_direct_min_price_change_m15
            and price_change_m15 <= self.raydium_direct_max_price_change_m15
            and (
                price_change_m5_share_of_m15 is None
                or price_change_m5_share_of_m15 <= 0.50
            )
            and high_liq_steady_runner_m1_passes
            and liq_hold_streak >= 8
            and steady_flow_passes
        )
        liq_retention_passes, liq_retention_context = self._passes_liquidity_retention_gate(
            entry=entry,
            components=components,
            min_retention=0.97,
        )
        if early_tradeable_runner:
            return liq_retention_passes, {
                **context,
                **liq_retention_context,
                "maturity_requirement": "raydium_direct_early_tradeable_runner",
            }
        if high_liq_steady_runner_override:
            context.update(liq_retention_context)
        else:
            context.update(liq_context)
        context["gate_raydium_direct_steady_flow_passes"] = steady_flow_passes
        context["gate_raydium_direct_high_liq_steady_runner_override"] = (
            high_liq_steady_runner_override
        )
        context["gate_raydium_direct_high_liq_steady_runner_liq_retention_passes"] = (
            liq_retention_passes
        )
        context[
            "gate_raydium_direct_high_liq_steady_runner_min_volume_confirmation_usd"
        ] = high_liq_steady_runner_min_volume_confirmation_usd
        context["gate_raydium_direct_high_liq_steady_runner_m1_passes"] = (
            high_liq_steady_runner_m1_passes
        )
        passes = (
            (base_passes and liq_build_passes and steady_flow_passes)
            or (high_liq_steady_runner_override and liq_retention_passes)
        )
        return passes, context

    def _liquidity_trend_context(self, entry: HotlistEntry, components: dict) -> dict:
        current_liq = float(components.get("liq_usd", 0.0) or 0.0)
        previous_liq = float(entry.liq_usd_history[-1]) if entry.liq_usd_history else None
        peak_liq = max(float(entry.tracking_peak_liq_usd or 0.0), current_liq)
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
            "gate_liq_current": round(current_liq, 2),
            "gate_liq_previous": round(previous_liq, 2) if previous_liq is not None else None,
            "gate_liq_peak": round(peak_liq, 2),
            "gate_liq_slope": round(slope, 4) if slope is not None else None,
            "gate_liq_retention": round(retention, 4) if retention is not None else None,
            "gate_liq_build_streak": int(entry.tracking_liq_build_streak or 0),
            "gate_liq_hold_streak": int(getattr(entry, "tracking_liq_hold_streak", 0) or 0),
            "gate_liq_fade_streak": int(entry.tracking_liq_fade_streak or 0),
        }

    def _passes_liquidity_build_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        stretched: bool,
    ) -> tuple[bool, dict]:
        context = self._liquidity_trend_context(entry, components)
        current_liq = float(components.get("liq_usd", 0.0) or 0.0)
        previous_liq = float(entry.liq_usd_history[-1]) if entry.liq_usd_history else None
        slope = context.get("gate_liq_slope")
        retention = context.get("gate_liq_retention")
        build_streak = int(entry.tracking_liq_build_streak or 0)
        hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        fade_streak = int(entry.tracking_liq_fade_streak or 0)
        context["gate_liquidity_policy"] = "build"
        if current_liq <= 0.0:
            return False, context
        if fade_streak > 0:
            return False, context
        if previous_liq is None:
            return True, context
        if stretched:
            if slope is not None and float(slope) < 1.0:
                return False, context
            if retention is not None and float(retention) < 0.95:
                return False, context
            return True, context
        if build_streak > 0:
            return True, context
        if (
            hold_streak > 0
            and fade_streak <= 0
            and retention is not None
            and float(retention) >= 0.96
            and current_liq >= max(18_000.0, self.signal_min_liq_usd * 0.9)
        ):
            context["gate_liquidity_policy"] = "build_or_hold"
            return True, context
        strong_retention_hold = (
            slope is not None
            and float(slope) >= 0.995
            and retention is not None
            and float(retention) >= 0.985
            and current_liq >= max(18_000.0, self.signal_min_liq_usd * 0.9)
        )
        if strong_retention_hold:
            context["gate_liquidity_policy"] = "build_or_retention_hold"
            return True, context
        return (slope is not None and float(slope) >= 1.05), context

    def _passes_liquidity_retention_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        min_retention: float,
    ) -> tuple[bool, dict]:
        context = self._liquidity_trend_context(entry, components)
        current_liq = float(components.get("liq_usd", 0.0) or 0.0)
        retention = context.get("gate_liq_retention")
        fade_streak = int(entry.tracking_liq_fade_streak or 0)
        context["gate_liquidity_policy"] = "retention"
        context["gate_min_liq_retention"] = round(min_retention, 4)
        if current_liq <= 0.0:
            return False, context
        if fade_streak > 0:
            return False, context
        if retention is None:
            return True, context
        return float(retention) >= min_retention, context

    def _priority_score(self, entry: HotlistEntry) -> tuple[float, float, float, float, float]:
        stage_priority = {
            "confirmed": 3.0,
            "arming": 2.0,
            "screening": 1.0,
        }.get(entry.signal_stage, 0.0)
        direct_pool_bootstrap_bonus = (
            2.0
            if entry.trade_venue == TradeVenue.PUMPSWAP
            and entry.detection_mode.value == "direct_pool"
            and int(entry.cycle_count or 0) == 0
            else 0.0
        )
        latest = entry.latest_conviction or 0.0
        peak = entry.peak_conviction or 0.0
        tradeability = entry.latest_tradeability_score or 0.0
        pre_boost = entry.pre_boost or 0.0
        age_seconds = self._watch_age_seconds(entry)
        freshness = max(0.0, 1.0 - (age_seconds / 900.0))
        cold_start_bonus = 1.0 if entry.cycle_count < 3 else 0.0
        threshold_gap = abs(self.signal_threshold - latest)
        closeness = max(0.0, 1.0 - (threshold_gap / 100.0))
        dormant_penalty = 1.0 if entry.status == HotlistStatus.DORMANT else 0.0
        return (
            stage_priority + cold_start_bonus + direct_pool_bootstrap_bonus + closeness - dormant_penalty,
            max(tradeability, latest),
            max(latest, peak),
            pre_boost,
            freshness,
        )

    def _is_pumpswap_grad(self, entry: HotlistEntry) -> bool:
        return (
            entry.trade_venue == TradeVenue.PUMPSWAP
            and entry.detection_mode.value == "graduation"
            and entry.source == "pump_grad"
        )

    def _denylisted_identity_match(self, entry: HotlistEntry, snapshot: dict):
        if not self._is_denylisted_identity_scope(entry):
            return None
        return denylisted_market_identity_match(snapshot, mint=entry.mint)

    def _is_denylisted_identity_scope(self, entry: HotlistEntry) -> bool:
        if entry.trade_venue == TradeVenue.RAYDIUM:
            return entry.detection_mode == DetectionMode.DIRECT_POOL
        return self._is_pumpswap_grad(entry)

    def _watch_started_at(self, entry: HotlistEntry) -> float:
        if self._is_pumpswap_grad(entry):
            return float(entry.t_watch_started or entry.t_added or 0.0)
        return float(entry.t_added or 0.0)

    def _watch_age_seconds(self, entry: HotlistEntry) -> float:
        return max(0.0, time.time() - self._watch_started_at(entry))

    def _pumpswap_grad_age_seconds(self, entry: HotlistEntry) -> float:
        return max(0.0, time.time() - float(entry.t_added or 0.0))

    def _gap_and_hold_continuation_context(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> dict:
        current_price = float(components.get("price_usd", 0.0) or 0.0)
        history = [
            float(point.get("price_usd", 0.0) or 0.0)
            for point in list(getattr(entry, "price_usd_history", []) or [])
            if float(point.get("price_usd", 0.0) or 0.0) > 0.0
        ]
        prices = list(history)
        if current_price > 0.0 and (not prices or abs(prices[-1] - current_price) > 1e-12):
            prices.append(current_price)

        context = {
            "gap_hold_detected": False,
            "gap_hold_price_samples": len(prices),
            "gap_hold_gap_index": None,
            "gap_hold_gap_ratio": None,
            "gap_hold_gap_start_price": None,
            "gap_hold_pre_gap_base_price": None,
            "gap_hold_extension_from_gap": None,
            "gap_hold_post_gap_peak_price": None,
            "gap_hold_post_gap_retention": None,
            "gap_hold_current_vs_peak_ratio": None,
        }
        if len(prices) < self.pumpswap_gap_hold_min_samples:
            return context

        gap_index = None
        for idx in range(1, len(prices)):
            previous_price = max(prices[idx - 1], 1e-12)
            ratio = prices[idx] / previous_price
            if ratio >= self.pumpswap_gap_hold_min_gap_ratio:
                gap_index = idx
                break
        if gap_index is None:
            return context

        pre_gap_prices = prices[:gap_index]
        post_gap_prices = prices[gap_index:]
        if not pre_gap_prices or len(post_gap_prices) < self.pumpswap_gap_hold_min_samples - 1:
            return context

        pre_gap_base_price = min(pre_gap_prices)
        gap_start_price = post_gap_prices[0]
        post_gap_follow_prices = post_gap_prices[1:] if len(post_gap_prices) > 1 else post_gap_prices
        post_gap_floor_price = min(post_gap_follow_prices) if post_gap_follow_prices else gap_start_price
        post_gap_peak_price = max(post_gap_prices)
        extension_from_gap = prices[-1] / max(gap_start_price, 1e-12)
        post_gap_retention = post_gap_floor_price / max(gap_start_price, 1e-12)
        current_vs_peak_ratio = prices[-1] / max(post_gap_peak_price, 1e-12)

        context.update(
            {
                "gap_hold_detected": True,
                "gap_hold_gap_index": gap_index,
                "gap_hold_gap_ratio": gap_start_price / max(pre_gap_base_price, 1e-12),
                "gap_hold_gap_start_price": gap_start_price,
                "gap_hold_pre_gap_base_price": pre_gap_base_price,
                "gap_hold_extension_from_gap": extension_from_gap,
                "gap_hold_post_gap_peak_price": post_gap_peak_price,
                "gap_hold_post_gap_retention": post_gap_retention,
                "gap_hold_current_vs_peak_ratio": current_vs_peak_ratio,
            }
        )
        return context

    def _passes_gap_and_hold_continuation_promotion_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> tuple[bool, dict]:
        context = self._gap_and_hold_continuation_context(entry=entry, components=components)
        if not self._is_no_context_pump_grad(entry):
            return False, context
        if not self._is_early_pumpswap_grad_window(entry):
            return False, context
        if not context.get("gap_hold_detected"):
            return False, context

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        buyer_identity_available = self._buyer_identity_available(components)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        maturity_score = float(components.get("maturity_score", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        hold_streak = max(
            int(getattr(entry, "tracking_liq_hold_streak", 0) or 0),
            int(getattr(entry, "tracking_volume_hold_streak", 0) or 0),
            int(getattr(entry, "tracking_buys_hold_streak", 0) or 0),
        )
        if conviction < max(60.0, self.arming_conviction_min - 2.0):
            return False, context
        if liq_usd < self.pumpswap_gap_hold_min_liq_usd:
            return False, context
        if volume_confirmation < self.pumpswap_gap_hold_min_volume_confirmation_usd:
            return False, context
        if buy_pressure_ratio < self.pumpswap_gap_hold_min_buy_pressure_ratio:
            return False, context
        if buyer_identity_available and buyer_breadth_ratio < self.pumpswap_gap_hold_min_buyer_breadth_ratio:
            return False, context
        if momentum_score < self.pumpswap_gap_hold_min_momentum_score:
            return False, context
        if structure_score < self.pumpswap_gap_hold_min_structure_score:
            return False, context
        if maturity_score < self.pumpswap_gap_hold_min_maturity_score:
            return False, context
        if hold_streak < self.pumpswap_gap_hold_min_hold_streak:
            return False, context
        if getattr(entry, "tracking_liq_fade_streak", 0) > 0:
            return False, context
        if getattr(entry, "tracking_lower_high_streak", 0) > 0:
            return False, context
        if price_change_m5 < 4.0 or price_change_m5 > 18.0:
            return False, context
        if price_change_m1 is not None and price_change_m1 <= 0.0:
            return False, context
        if (
            float(context.get("gap_hold_extension_from_gap") or 0.0)
            < self.pumpswap_gap_hold_min_extension_from_gap
        ):
            return False, context
        if (
            float(context.get("gap_hold_extension_from_gap") or 0.0)
            > self.pumpswap_gap_hold_max_extension_from_gap
        ):
            return False, context
        if (
            float(context.get("gap_hold_post_gap_retention") or 0.0)
            < self.pumpswap_gap_hold_min_post_gap_retention
        ):
            return False, context
        return True, context

    def _build_pumpswap_grad_signal_model_input(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
    ) -> PumpSwapGradSignalModelInput:
        return PumpSwapGradSignalModelInput(
            age_seconds=self._watch_age_seconds(entry),
            has_pregrad_watch_context=bool(self._has_pregrad_watch_context(entry)),
            liq_usd=float(components.get("liq_usd", 0.0) or 0.0),
            volume_m5=float(components.get("volume_m5", 0.0) or 0.0),
            volume_m15=float(components.get("volume_m15", 0.0) or 0.0),
            m5_buys=int(components.get("m5_buys", 0) or 0),
            m5_sells=int(components.get("m5_sells", 0) or 0),
            m5_buyers=int(components.get("m5_buyers", 0) or 0),
            m5_sellers=int(components.get("m5_sellers", 0) or 0),
            buyer_identity_available=self._buyer_identity_available(components),
            buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0) or 0.0),
            buyer_breadth_ratio=float(components.get("buyer_breadth_ratio", 0.0) or 0.0),
            price_change_m5=float(components.get("price_change_m5", 0.0) or 0.0),
            price_change_m1=(
                None
                if components.get("price_change_m1") is None
                else float(components.get("price_change_m1", 0.0) or 0.0)
            ),
            volume_acceleration=float(components.get("volume_acceleration", 0.0) or 0.0),
            momentum_score=float(components.get("momentum_score", 0.0) or 0.0),
            structure_score=float(components.get("structure_score", 0.0) or 0.0),
            maturity_score=float(components.get("maturity_score", 0.0) or 0.0),
            maturity_delta=float(components.get("maturity_delta", 0.0) or 0.0),
            unique_traders_m5=int(components.get("unique_traders_m5", 0) or 0),
            observation_trade_count=0,
            observation_classification=str(
                getattr(entry, "migration_observation_classification", "") or ""
            ),
            observed_unique_buyers=0,
            cycle_count=next_cycle_count,
            liq_build_streak=int(getattr(entry, "tracking_liq_build_streak", 0) or 0),
            liq_fade_streak=int(getattr(entry, "tracking_liq_fade_streak", 0) or 0),
            volume_build_streak=int(getattr(entry, "tracking_volume_build_streak", 0) or 0),
            buys_build_streak=int(getattr(entry, "tracking_buys_build_streak", 0) or 0),
            lower_high_streak=int(getattr(entry, "tracking_lower_high_streak", 0) or 0),
            conviction=conviction,
        )

    def _signal_stage_rank(self, signal_stage: str | None) -> int:
        return {
            "screening": 0,
            "arming": 1,
            "confirmed": 2,
        }.get(str(signal_stage or "screening"), 0)

    def _merge_signal_stage(self, current_stage: str | None, recommended_stage: str | None) -> str:
        current = str(current_stage or "screening")
        recommended = str(recommended_stage or "screening")
        if self._signal_stage_rank(recommended) > self._signal_stage_rank(current):
            return recommended
        return current

    def _buyer_identity_available(self, components: dict) -> bool:
        explicit = components.get("buyer_identity_available")
        if explicit is not None:
            return bool(explicit)
        return bool(
            int(components.get("m5_buyers", 0) or 0) > 0
            or int(components.get("m5_sellers", 0) or 0) > 0
        )

    def _apply_pumpswap_grad_signal_model(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
    ) -> dict:
        if not self._is_pumpswap_grad(entry):
            return {}
        model = evaluate_pumpswap_grad_signal_model(
            self._build_pumpswap_grad_signal_model_input(
                entry=entry,
                conviction=conviction,
                components=components,
                next_cycle_count=next_cycle_count,
            )
        )
        current_stage = (
            components.get("signal_stage")
            or getattr(entry, "signal_stage", None)
            or "screening"
        )
        applied_stage = (
            "arming" if model.recommended_stage == "confirmed" else model.recommended_stage
        )
        current_profile = str(components.get("signal_profile") or "monitor")
        components["signal_stage"] = self._merge_signal_stage(
            current_stage,
            applied_stage,
        )
        if model.recommended_profile != "monitor" and current_profile in {"monitor", "arming"}:
            components["signal_profile"] = model.recommended_profile
        components["pumpswap_grad_recommended_lane"] = model.recommended_lane
        components["pumpswap_grad_recommended_stage"] = model.recommended_stage
        components["pumpswap_grad_applied_stage"] = applied_stage
        components["pumpswap_grad_recommended_profile"] = model.recommended_profile
        components["pumpswap_grad_data_quality_score"] = model.data_quality_score
        components["pumpswap_grad_tape_strength_score"] = model.tape_strength_score
        components["pumpswap_grad_participation_score"] = model.participation_score
        components["pumpswap_grad_persistence_score"] = model.persistence_score
        components["pumpswap_grad_lane_scores"] = dict(model.lane_scores)
        components["pumpswap_grad_reasons"] = list(model.reasons)
        components["pumpswap_grad_trigger_path"] = model.trigger_path
        components["pumpswap_grad_should_fire"] = model.should_fire
        hard_fire_veto_reason = next(
            (
                reason
                for reason in model.reasons
                if str(reason).endswith("_overextended")
                or str(reason).endswith("_too_old")
            ),
            None,
        )
        components["pumpswap_grad_hard_fire_veto"] = hard_fire_veto_reason is not None
        components["pumpswap_grad_hard_fire_veto_reason"] = hard_fire_veto_reason
        return {
            "should_fire": model.should_fire,
            "trigger_path": model.trigger_path,
            "recommended_lane": model.recommended_lane,
            "recommended_stage": applied_stage,
            "recommended_profile": model.recommended_profile,
            "reasons": list(model.reasons),
            "hard_fire_veto": hard_fire_veto_reason is not None,
            "hard_fire_veto_reason": hard_fire_veto_reason,
        }

    async def _sync_pumpswap_active_lifecycle(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        trigger_path: str | None = None,
        keepalive_passed: bool = False,
    ) -> dict:
        transition_input = PumpSwapStateTransitionInput(
            current_state=str(getattr(entry, "lifecycle_state", "") or ""),
            signal_stage=str(
                components.get("signal_stage")
                or getattr(entry, "signal_stage", None)
                or "screening"
            ),
            recommended_lane=str(components.get("pumpswap_grad_recommended_lane") or "monitor"),
            recommended_stage=str(components.get("pumpswap_grad_recommended_stage") or "screening"),
            should_fire=bool(components.get("pumpswap_grad_should_fire", False)),
            trigger_path=trigger_path,
            keepalive_passed=keepalive_passed,
            warmup_active=bool(components.get("liquidity_warmup_active", False)),
        )
        decision = evaluate_pumpswap_active_transition(transition_input)
        await self.hotlist_store.set_lifecycle_state(
            entry.mint,
            lifecycle_state=decision.next_state,
            reason=decision.reason,
            extra={
                "tradeable_signal_lane": components.get("tradeable_signal_lane"),
                "recommended_lane": components.get("pumpswap_grad_recommended_lane"),
                "recommended_stage": components.get("pumpswap_grad_recommended_stage"),
                **decision.evidence,
            },
        )
        return {
            "next_state": decision.next_state,
            "reason": decision.reason,
            "evidence": dict(decision.evidence),
        }

    async def _sync_pumpswap_retreat_lifecycle(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        keepalive_passed: bool,
        trend_reversal: bool = False,
        max_cycles_reached: bool = False,
    ) -> dict:
        transition_input = PumpSwapStateTransitionInput(
            current_state=str(getattr(entry, "lifecycle_state", "") or ""),
            signal_stage=str(
                components.get("signal_stage")
                or getattr(entry, "signal_stage", None)
                or "screening"
            ),
            recommended_lane=str(components.get("pumpswap_grad_recommended_lane") or "monitor"),
            recommended_stage=str(components.get("pumpswap_grad_recommended_stage") or "screening"),
            should_fire=bool(components.get("pumpswap_grad_should_fire", False)),
            keepalive_passed=keepalive_passed,
            trend_reversal=trend_reversal,
            max_cycles_reached=max_cycles_reached,
        )
        decision = evaluate_pumpswap_retreat_transition(transition_input)
        await self.hotlist_store.set_lifecycle_state(
            entry.mint,
            lifecycle_state=decision.next_state,
            reason=decision.reason,
            extra={
                "recommended_lane": components.get("pumpswap_grad_recommended_lane"),
                "recommended_stage": components.get("pumpswap_grad_recommended_stage"),
                **decision.evidence,
            },
        )
        return {
            "next_state": decision.next_state,
            "reason": decision.reason,
            "evidence": dict(decision.evidence),
        }

    async def _sync_entry_retreat_lifecycle(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        reason_override: str | None = None,
        keepalive_passed: bool = False,
        trend_reversal: bool = False,
        max_cycles_reached: bool = False,
    ) -> dict:
        transition_input = HotlistLifecycleTransitionInput(
            current_state=str(getattr(entry, "lifecycle_state", "") or ""),
            status=(
                entry.status.value
                if hasattr(entry.status, "value")
                else str(getattr(entry, "status", "") or "active")
            ),
            signal_stage=str(
                components.get("signal_stage")
                or getattr(entry, "signal_stage", None)
                or "screening"
            ),
            keepalive_passed=keepalive_passed,
            trend_reversal=trend_reversal,
            max_cycles_reached=max_cycles_reached,
        )
        decision = evaluate_hotlist_retreat_transition(transition_input)
        reason = reason_override or decision.reason
        await self.hotlist_store.set_lifecycle_state(
            entry.mint,
            lifecycle_state=decision.next_state,
            reason=reason,
            extra={"signal_stage": components.get("signal_stage")},
        )
        return {
            "next_state": decision.next_state,
            "reason": reason,
            "evidence": dict(decision.evidence),
        }

    def _max_cycles_for_entry(self, entry: HotlistEntry) -> int:
        if self._is_pumpswap_grad(entry):
            return self.pumpswap_grad_max_cycles
        if entry.trade_venue == TradeVenue.RAYDIUM and entry.detection_mode == DetectionMode.DIRECT_POOL:
            return self.raydium_direct_max_cycles
        return self.max_cycles

    def _retention_cold_reason(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        next_cycle_count: int,
        now: float,
    ) -> str | None:
        if entry.status == HotlistStatus.DORMANT:
            t_dormant = float(getattr(entry, "t_dormant", 0.0) or 0.0)
            if t_dormant > 0.0 and (now - t_dormant) >= self.dormant_cold_after_seconds:
                return "dormant_timeout"

        signal_stage = str(
            components.get("signal_stage")
            or getattr(entry, "signal_stage", None)
            or "screening"
        )
        if (
            entry.trade_venue == TradeVenue.RAYDIUM
            and entry.detection_mode == DetectionMode.DIRECT_POOL
            and signal_stage == "screening"
            and next_cycle_count >= self.raydium_direct_screening_max_cycles
        ):
            if self._passes_raydium_direct_screening_keepalive(
                entry=entry,
                components=components,
            ):
                return None
            return "raydium_direct_screening_timeout"
        return None

    def _passes_raydium_direct_screening_keepalive(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        if entry.trade_venue != TradeVenue.RAYDIUM:
            return False
        if entry.detection_mode != DetectionMode.DIRECT_POOL:
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        if liq_usd < 50_000.0:
            return False

        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        volume_hold_streak = int(getattr(entry, "tracking_volume_hold_streak", 0) or 0)
        buys_hold_streak = int(getattr(entry, "tracking_buys_hold_streak", 0) or 0)
        if int(getattr(entry, "tracking_liq_fade_streak", 0) or 0) > 1:
            return False
        if int(getattr(entry, "tracking_lower_high_streak", 0) or 0) > 1:
            return False

        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
        if price_change_m5 < -4.0 or price_change_m15 < -5.0:
            return False

        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        total_trades = m5_buys + m5_sells
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_m30 = float(components.get("volume_m30", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15, volume_m30)
        recent_liq = [
            float(value or 0.0)
            for value in list(getattr(entry, "liq_usd_history", []) or [])[-3:]
        ]
        recent_volume_m5 = [
            float(value or 0.0)
            for value in list(getattr(entry, "volume_m5_history", []) or [])[-3:]
        ]
        recent_m5_buys = [
            int(value or 0)
            for value in list(getattr(entry, "m5_buys_history", []) or [])[-3:]
        ]
        sustained_volume_ladder = volume_m15 >= 20_000.0 and volume_m30 >= 40_000.0
        has_hold_evidence = (
            liq_hold_streak >= 2
            or max(volume_hold_streak, buys_hold_streak) >= 2
            or sustained_volume_ladder
        )
        if not has_hold_evidence:
            return False

        early_buy_heavy_development = (
            m5_buys >= 15
            and m5_sells <= max(3, int(m5_buys * 0.25))
            and buy_pressure_ratio >= 0.70
            and (price_change_m15 >= 3.0 or price_change_m5 >= 0.5)
        )
        sustained_two_sided_development = (
            volume_confirmation >= 10_000.0
            and total_trades >= 100
            and buy_pressure_ratio >= 0.58
            and (price_change_m15 >= -2.0 or price_change_m5 >= 0.0)
        )
        tradeability_score = max(
            float(components.get("tradeability_score", 0.0) or 0.0),
            float(getattr(entry, "latest_tradeability_score", 0.0) or 0.0),
        )
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        high_liq_hold_floor = 50_000.0
        quiet_high_liq_hold_development = (
            liq_usd >= high_liq_hold_floor
            and liq_hold_streak >= max(30, self.raydium_direct_min_persistence_cycles * 6)
            and buys_hold_streak >= max(20, self.raydium_direct_min_persistence_cycles * 5)
            and tradeability_score >= 70.0
            and structure_score >= 75.0
            and buy_pressure_ratio >= 0.65
            and m5_buys >= 5
            and price_change_m5 >= -0.5
            and price_change_m15 >= -1.0
        )
        late_high_liq_participation_reclaim = (
            liq_usd >= high_liq_hold_floor
            and liq_hold_streak >= max(30, self.raydium_direct_min_persistence_cycles * 6)
            and buys_hold_streak >= max(20, self.raydium_direct_min_persistence_cycles * 5)
            and tradeability_score >= 65.0
            and volume_m5 >= 3_000.0
            and total_trades >= 100
            and m5_buys >= 50
            and buy_pressure_ratio >= 0.65
            and float(components.get("momentum_score", 0.0) or 0.0) >= 45.0
            and structure_score >= 40.0
            and price_change_m5 >= -1.5
            and price_change_m15 >= -2.5
        )
        live_high_liq_participation_watch = (
            liq_usd >= high_liq_hold_floor
            and liq_hold_streak >= max(30, self.raydium_direct_min_persistence_cycles * 6)
            and volume_m5 >= 5_000.0
            and total_trades >= 150
            and m5_buys >= 75
            and buy_pressure_ratio >= 0.58
            and structure_score >= 40.0
            and price_change_m5 >= -2.0
            and price_change_m15 >= -3.0
        )
        strong_recent_history_hold = (
            liq_hold_streak >= max(30, self.raydium_direct_min_persistence_cycles * 6)
            and buys_hold_streak >= max(20, self.raydium_direct_min_persistence_cycles * 5)
            and max(recent_liq + [liq_usd], default=0.0) >= high_liq_hold_floor
            and max(recent_volume_m5 + [volume_m5], default=0.0) >= 3_000.0
            and max(recent_m5_buys + [m5_buys], default=0) >= 100
            and price_change_m5 >= -2.0
            and price_change_m15 >= -3.0
        )
        sustained_real_volume_development = (
            sustained_volume_ladder
            and total_trades >= 100
            and (m5_buys >= 50 or volume_m5 >= 5_000.0)
            and tradeability_score >= 65.0
            and (price_change_m15 >= -2.5 or price_change_m5 >= 0.0)
        )
        return (
            early_buy_heavy_development
            or sustained_two_sided_development
            or quiet_high_liq_hold_development
            or late_high_liq_participation_reclaim
            or live_high_liq_participation_watch
            or strong_recent_history_hold
            or sustained_real_volume_development
        )

    def _should_reactivate_entry(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
    ) -> bool:
        if entry.status != HotlistStatus.DORMANT:
            return False
        if self._should_reactivate_raydium_direct_entry(
            entry=entry,
            conviction=conviction,
            components=components,
        ):
            return True
        return self._should_reactivate_pumpswap_entry(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=next_cycle_count,
        )

    def _should_reactivate_pumpswap_entry(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        next_cycle_count: int,
    ) -> bool:
        if entry.trade_venue != TradeVenue.PUMPSWAP:
            return False
        if entry.detection_mode.value == "direct_pool":
            direct_pool_passes, _ = self._passes_direct_pool_persistence_gate(
                entry=entry,
                next_cycle_count=next_cycle_count,
                components=components,
            )
            return direct_pool_passes
        if not self._is_pumpswap_grad(entry):
            return False
        if self._passes_early_pumpswap_grad_flow_gate(
            entry=entry,
            conviction=conviction,
            components=components,
        ):
            return True
        if self._passes_pumpswap_grad_live_market_keepalive(
            entry=entry,
            components=components,
        ):
            return True
        if self._passes_pumpswap_grad_participation_watch_keepalive(
            entry=entry,
            components=components,
        ):
            return True
        if self._passes_pumpswap_grad_high_liq_participation_keepalive(
            entry=entry,
            components=components,
        ):
            return True
        if self._passes_pumpswap_grad_high_churn_breakout_keepalive(
            entry=entry,
            components=components,
        ):
            return True
        if self._passes_pumpswap_grad_arming_survivor_keepalive(
            entry=entry,
            components=components,
        ):
            return True
        if self._passes_pumpswap_grad_tradeable_window_keepalive(
            entry=entry,
            components=components,
        ):
            return True
        if self._passes_pumpswap_grad_strong_vendor_breakout_keepalive(
            entry=entry,
            components=components,
        ):
            return True
        second_leg_passes, _ = self._passes_pumpswap_grad_second_leg_reclaim_gate(
            entry=entry,
            conviction=conviction,
            components=components,
        )
        if second_leg_passes:
            return True
        if self._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=conviction,
            components=components,
        )[0]:
            return True
        if self._passes_momentum_arming_gate(
            entry=entry,
            conviction=conviction,
            components=components,
        )[0]:
            return True
        if self._qualifies_late_continuation(entry, next_cycle_count, components):
            return True
        maturity_score = float(components.get("maturity_score", 0.0))
        maturity_delta = float(components.get("maturity_delta", 0.0))
        volume_m15 = float(components.get("volume_m15", 0.0))
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0))
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        return (
            conviction >= self.pumpswap_grad_reactivation_min_conviction
            and maturity_score >= self.pumpswap_grad_reactivation_min_maturity_score
            and maturity_delta >= self.pumpswap_grad_reactivation_min_maturity_delta
            and volume_m15 >= self.pumpswap_grad_reactivation_min_volume_m15_usd
            and (
                (buyer_breadth_ratio >= self.pumpswap_grad_reactivation_min_buyer_breadth_ratio)
                if buyer_identity_available
                else True
            )
        )

    def _should_reactivate_raydium_direct_entry(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> bool:
        if entry.trade_venue != TradeVenue.RAYDIUM:
            return False
        if entry.detection_mode != DetectionMode.DIRECT_POOL:
            return False
        signal_stage = str(
            components.get("signal_stage")
            or getattr(entry, "signal_stage", None)
            or "screening"
        )
        if signal_stage not in {"arming", "confirmed"}:
            return False
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        if liq_usd < HOTLIST_DEAD_TOKEN_LIQUIDITY_USD:
            return False
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        if price_change_m5 < 0.0:
            return False
        tradeability_score = float(components.get("tradeability_score", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        return (
            conviction >= 45.0
            or tradeability_score >= 65.0
            or m5_buys >= max(80, self.raydium_direct_min_m5_buys)
            or volume_m5 >= 10_000.0
        )

    def _passes_pumpswap_grad_arming_survivor_keepalive(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        if not self._is_no_context_pump_grad(entry):
            return False

        signal_stage = str(
            components.get("signal_stage")
            or getattr(entry, "signal_stage", None)
            or "screening"
        )
        if signal_stage != "arming":
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)

        if liq_usd < max(17_000.0, self.signal_min_liq_usd * 0.85):
            return False
        if volume_confirmation < 45_000.0:
            return False
        if volume_m5 < 9_000.0:
            return False
        if m5_buys < 100:
            return False
        if buy_pressure_ratio < 0.58:
            return False
        if momentum_score < 40.0:
            return False
        if price_change_m5 < -8.0 or price_change_m5 > 35.0:
            return False
        if price_change_m1 is not None and price_change_m1 <= -3.0:
            return False
        if liq_fade_streak > 1:
            return False
        if lower_high_streak > 1:
            return False
        return True

    def _passes_pumpswap_grad_tradeable_window_keepalive(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        if not self._is_pumpswap_grad(entry):
            return False
        if not self._is_early_pumpswap_grad_window(entry):
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        tradeability_score = float(
            components.get("tradeability_score")
            or getattr(entry, "latest_tradeability_score", 0.0)
            or 0.0
        )
        volume_liquidity_ratio = volume_m5 / max(liq_usd, 1.0)
        strong_low_liq_tape = (
            tradeability_score >= 90.0
            and liq_usd >= 20_000.0
            and volume_m5 >= 15_000.0
            and volume_liquidity_ratio >= 0.65
            and m5_buys >= 250
            and buy_pressure_ratio >= 0.70
            and 5.0 <= price_change_m5 <= 26.0
        )

        if liq_usd < 15_000.0:
            return False
        if volume_m5 < 25_000.0 and not strong_low_liq_tape:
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
        if int(getattr(entry, "tracking_liq_fade_streak", 0) or 0) > 0:
            return False
        return True

    def _passes_pumpswap_grad_participation_watch_keepalive(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        """Keep heavily participated PumpSwap grads active even during short m1 cooldowns."""
        if not self._is_pumpswap_grad(entry):
            return False
        if not self._is_early_pumpswap_grad_window(entry):
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_liquidity_ratio = volume_confirmation / max(liq_usd, 1.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)

        if liq_usd < PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_LIQUIDITY_USD:
            return False
        if volume_confirmation < PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_VOLUME_CONFIRMATION_USD:
            return False
        if volume_m5 < PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_VOLUME_M5_USD:
            return False
        if volume_liquidity_ratio < PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_VOLUME_LIQUIDITY_RATIO:
            return False
        if m5_buys < PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_M5_BUYS:
            return False
        if m5_sells > 0 and m5_buys < int(m5_sells * 3.0):
            return False
        if buy_pressure_ratio < PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_BUY_PRESSURE_RATIO:
            return False
        if (
            price_change_m5 < PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_PRICE_CHANGE_M5
            or price_change_m5 > PUMPSWAP_GRAD_PARTICIPATION_WATCH_MAX_PRICE_CHANGE_M5
        ):
            return False
        if (
            price_change_m1 is not None
            and price_change_m1 < PUMPSWAP_GRAD_PARTICIPATION_WATCH_MIN_PRICE_CHANGE_M1
        ):
            return False
        if liq_fade_streak > 2:
            return False
        if lower_high_streak > 2 and (price_change_m1 is None or price_change_m1 <= 0.0):
            return False
        return True

    def _passes_pumpswap_grad_high_liq_participation_keepalive(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        """Retain liquid PumpSwap grads while participation is building through a cooldown."""
        if not self._is_pumpswap_grad(entry):
            return False
        if not self._is_early_pumpswap_grad_window(entry):
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_liquidity_ratio = volume_confirmation / max(liq_usd, 1.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        tradeability_score = float(
            components.get("tradeability_score")
            or getattr(entry, "latest_tradeability_score", 0.0)
            or 0.0
        )
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        liq_hold_streak = int(getattr(entry, "tracking_liq_hold_streak", 0) or 0)
        volume_build_streak = int(getattr(entry, "tracking_volume_build_streak", 0) or 0)
        volume_hold_streak = int(getattr(entry, "tracking_volume_hold_streak", 0) or 0)
        buys_build_streak = int(getattr(entry, "tracking_buys_build_streak", 0) or 0)
        buys_hold_streak = int(getattr(entry, "tracking_buys_hold_streak", 0) or 0)

        persistent_participation = (
            volume_build_streak > 0
            or buys_build_streak > 0
            or volume_hold_streak >= 2
            or buys_hold_streak >= 2
            or liq_hold_streak >= 3
            or volume_liquidity_ratio >= 0.65
        )

        if liq_usd < PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_LIQUIDITY_USD:
            return False
        if volume_confirmation < PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_VOLUME_CONFIRMATION_USD:
            return False
        if volume_m5 < PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_VOLUME_M5_USD:
            return False
        if m5_buys < PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_M5_BUYS:
            return False
        if buy_pressure_ratio < PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MIN_BUY_PRESSURE_RATIO:
            return False
        if m5_sells > 0 and (
            m5_buys < int(m5_sells * 1.25) or (m5_buys - m5_sells) < 100
        ):
            return False
        if price_change_m5 < PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MAX_M5_PULLBACK:
            return False
        if (
            price_change_m1 is not None
            and price_change_m1 < PUMPSWAP_GRAD_HIGH_LIQ_PARTICIPATION_MAX_M1_PULLBACK
        ):
            return False
        if liq_fade_streak > 1:
            return False
        if lower_high_streak > 2 and (price_change_m1 is None or price_change_m1 <= 0.0):
            return False
        if not persistent_participation:
            return False
        if tradeability_score < 75.0 and momentum_score < 45.0 and price_change_m5 < 0.0:
            return False
        return True

    def _passes_pumpswap_grad_high_churn_breakout_keepalive(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        """Keep early breakouts under observation when churn is high but price is still expanding."""
        if not self._is_pumpswap_grad(entry):
            return False
        if not self._is_early_pumpswap_grad_window(entry):
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        tradeability_score = float(
            components.get("tradeability_score")
            or getattr(entry, "latest_tradeability_score", 0.0)
            or 0.0
        )
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)

        if liq_usd < PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_LIQUIDITY_USD:
            return False
        if volume_m5 < PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_VOLUME_M5_USD:
            return False
        if m5_buys < PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_M5_BUYS:
            return False
        if buy_pressure_ratio < PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_BUY_PRESSURE_RATIO:
            return False
        if price_change_m5 < PUMPSWAP_GRAD_HIGH_CHURN_BREAKOUT_MIN_PRICE_CHANGE_M5:
            return False
        if m5_sells > 0 and m5_buys < int(m5_sells * 0.85):
            return False
        if price_change_m1 is not None and price_change_m1 < -3.0:
            return False
        if liq_fade_streak > 1:
            return False
        if lower_high_streak > 1 and (
            price_change_m1 is None or price_change_m1 <= 0.0
        ):
            return False
        if tradeability_score < 70.0 and momentum_score < 55.0 and volume_acceleration < 1.0:
            return False
        return True

    def _passes_pumpswap_grad_strong_vendor_breakout_keepalive(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        if not self._is_pumpswap_grad(entry):
            return False
        if not self._is_early_pumpswap_grad_window(entry):
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )

        if liq_usd < 40_000.0:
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
        if int(getattr(entry, "tracking_liq_fade_streak", 0) or 0) > 0:
            return False
        return True

    def _passes_pumpswap_grad_second_leg_reclaim_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> tuple[bool, dict]:
        if not self._is_pumpswap_grad(entry):
            return False, {}
        if not self._is_early_pumpswap_grad_window(entry):
            return False, {}

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_liquidity_ratio = volume_confirmation / max(liq_usd, 1.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        high_liquidity_second_leg = (
            liq_usd >= self.pumpswap_second_leg_high_liquidity_usd
            and volume_confirmation
            >= self.pumpswap_second_leg_high_liquidity_min_volume_confirmation_usd
            and m5_buys >= self.pumpswap_second_leg_high_liquidity_min_m5_buys
        )

        passes_current_tape_gate, current_tape_context = self._passes_current_tape_gate(
            entry=entry,
            components=components,
            premium=False,
        )
        failures: list[str] = []
        if conviction < self.pumpswap_second_leg_min_conviction:
            failures.append("conviction")
        if liq_usd < self.pumpswap_second_leg_min_liq_usd:
            failures.append("liq_usd")
        if volume_confirmation < self.pumpswap_second_leg_min_volume_confirmation_usd:
            failures.append("volume_confirmation")
        if (
            volume_liquidity_ratio < self.pumpswap_second_leg_min_volume_liquidity_ratio
            and not high_liquidity_second_leg
        ):
            failures.append("volume_liquidity_ratio")
        if (
            m5_buys < self.pumpswap_second_leg_min_m5_buys
            and not high_liquidity_second_leg
        ):
            failures.append("m5_buys")
        if buy_pressure_ratio < self.pumpswap_second_leg_min_buy_pressure_ratio:
            failures.append("buy_pressure_ratio")
        if price_change_m1 is None or price_change_m1 < self.pumpswap_second_leg_min_price_change_m1:
            failures.append("price_change_m1")
        if (
            price_change_m5 < self.pumpswap_second_leg_min_price_change_m5
            or price_change_m5 > self.pumpswap_second_leg_max_price_change_m5
        ):
            failures.append("price_change_m5")
        if momentum_score < self.pumpswap_second_leg_min_momentum_score:
            failures.append("momentum_score")
        if structure_score < self.pumpswap_second_leg_min_structure_score:
            failures.append("structure_score")
        if liq_fade_streak > 0:
            failures.append("tracking_liq_fade_streak")
        if lower_high_streak > 0:
            failures.append("tracking_lower_high_streak")
        if not passes_current_tape_gate:
            failures.extend(list(current_tape_context.get("current_tape_failures") or []))

        unique_failures: list[str] = []
        for failure in failures:
            if failure not in unique_failures:
                unique_failures.append(failure)

        return len(unique_failures) == 0, {
            "second_leg_reclaim_gate": "pumpswap_grad_second_leg_reclaim",
            "second_leg_reclaim_failures": unique_failures,
            "gate_conviction": round(conviction, 4),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_volume_confirmation": round(volume_confirmation, 2),
            "gate_volume_liquidity_ratio": round(volume_liquidity_ratio, 4),
            "gate_high_liquidity_second_leg": high_liquidity_second_leg,
            "gate_m5_buys": m5_buys,
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_momentum_score": round(momentum_score, 4),
            "gate_structure_score": round(structure_score, 4),
            "gate_tracking_liq_fade_streak": liq_fade_streak,
            "gate_tracking_lower_high_streak": lower_high_streak,
            **current_tape_context,
        }

    def _compute_conviction(self, entry: HotlistEntry, dex_data: dict) -> float:
        conviction, _ = self._compute_conviction_detailed(entry, dex_data)
        return conviction

    async def _maybe_backfill_pool_address(self, entry: HotlistEntry, market_data: dict) -> None:
        if entry.pool_address:
            return
        pool_address = self._resolve_pool_address(market_data, entry=entry)
        if not pool_address:
            return
        updated = await self.hotlist_store.update_pool_address(entry.mint, pool_address)
        if updated:
            entry.pool_address = pool_address

    def _market_metrics(self, dex_data: dict, *, entry: HotlistEntry | None = None) -> dict:
        """Read normalized hotlist metrics, falling back to raw pairs if flattening is absent."""
        if not dex_data:
            return self._sanitize_market_metrics({
                "liq_usd": 0.0,
                "liq_known": False,
                "price_usd": 0.0,
                "price_change_m1": None,
                "price_change_m5": 0.0,
                "price_change_m15": 0.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "m5_buyers": None,
                "m5_sellers": None,
                "volume_m1": 0.0,
                "volume_m5": 0.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "buy_volume_m5_usd": 0.0,
                "sell_volume_m5_usd": 0.0,
                "buy_sell_volume_ratio": 0.0,
                "buyer_identity_available": False,
            })
        unavailable_fields = set(dex_data.get("_market_unavailable_fields", []) or [])
        if self._is_pumpswap_grad_pair_not_ready(entry, dex_data):
            return self._blank_market_metrics("pumpswap_grad_pair_not_ready")
        raw_liq_usd = dex_data.get("liq_usd")
        liq_usd = _floatish(raw_liq_usd)
        raw_liq_known = dex_data.get("liq_known")
        liq_known = raw_liq_usd is not None if raw_liq_known is None else bool(raw_liq_known)
        price_usd = dex_data.get("price_usd")
        price_change_m1 = dex_data.get("price_change_m1")
        price_change_m5 = dex_data.get("price_change_m5")
        price_change_m15 = dex_data.get("price_change_m15")
        m5_buys = dex_data.get("m5_buys")
        m5_sells = dex_data.get("m5_sells")
        m5_buyers = dex_data.get("m5_buyers")
        m5_sellers = dex_data.get("m5_sellers")
        volume_m1 = dex_data.get("volume_m1")
        volume_m5 = dex_data.get("volume_m5")
        volume_m15 = dex_data.get("volume_m15")
        volume_m30 = dex_data.get("volume_m30")
        buy_volume_m5_usd = dex_data.get("buy_volume_m5_usd")
        sell_volume_m5_usd = dex_data.get("sell_volume_m5_usd")
        buy_sell_volume_ratio = dex_data.get("buy_sell_volume_ratio")
        buyer_identity_available = (
            "m5_buyers" not in unavailable_fields
            and "m5_sellers" not in unavailable_fields
            and m5_buyers is not None
            and m5_sellers is not None
        )

        if all(
            value is not None
            for value in (
                price_change_m5,
                price_change_m15,
                m5_buys,
                m5_sells,
                volume_m5,
                volume_m15,
                volume_m30,
            )
        ):
            return self._sanitize_market_metrics({
                "liq_usd": liq_usd,
                "liq_known": liq_known,
                "price_usd": _floatish(price_usd),
                "price_change_m1": _floatish(price_change_m1) if price_change_m1 is not None else None,
                "price_change_m5": _floatish(price_change_m5),
                "price_change_m15": _floatish(price_change_m15),
                "m5_buys": _intish(m5_buys),
                "m5_sells": _intish(m5_sells),
                "m5_buyers": (_intish(m5_buyers) if buyer_identity_available else None),
                "m5_sellers": (_intish(m5_sellers) if buyer_identity_available else None),
                "volume_m1": _floatish(volume_m1) if volume_m1 is not None else 0.0,
                "volume_m5": _floatish(volume_m5),
                "volume_m15": _floatish(volume_m15),
                "volume_m30": _floatish(volume_m30),
                "buy_volume_m5_usd": _floatish(buy_volume_m5_usd) if buy_volume_m5_usd is not None else 0.0,
                "sell_volume_m5_usd": _floatish(sell_volume_m5_usd) if sell_volume_m5_usd is not None else 0.0,
                "buy_sell_volume_ratio": _floatish(buy_sell_volume_ratio) if buy_sell_volume_ratio is not None else 0.0,
                "buyer_identity_available": buyer_identity_available,
            })

        entry_pair = self._best_pair_for_entry(entry, dex_data.get("pairs", []))
        if entry_pair:
            return self._market_metrics_from_pair(entry_pair)

        best_pair = self._best_pair(dex_data.get("pairs", []))
        if not best_pair:
            return self._sanitize_market_metrics({
                "liq_usd": liq_usd,
                "liq_known": liq_known,
                "price_usd": _floatish(price_usd),
                "price_change_m1": None,
                "price_change_m5": 0.0,
                "price_change_m15": 0.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "m5_buyers": None,
                "m5_sellers": None,
                "volume_m1": 0.0,
                "volume_m5": 0.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "buy_volume_m5_usd": 0.0,
                "sell_volume_m5_usd": 0.0,
                "buy_sell_volume_ratio": 0.0,
                "buyer_identity_available": False,
            })

        return self._market_metrics_from_pair(best_pair)

    def _blank_market_metrics(self, reason: str) -> dict:
        return self._sanitize_market_metrics({
            "liq_usd": 0.0,
            "liq_known": False,
            "price_usd": 0.0,
            "price_change_m1": None,
            "price_change_m5": 0.0,
            "price_change_m15": 0.0,
            "m5_buys": 0,
            "m5_sells": 0,
            "m5_buyers": None,
            "m5_sellers": None,
            "volume_m1": 0.0,
            "volume_m5": 0.0,
            "volume_m15": 0.0,
            "volume_m30": 0.0,
            "buy_volume_m5_usd": 0.0,
            "sell_volume_m5_usd": 0.0,
            "buy_sell_volume_ratio": 0.0,
            "buyer_identity_available": False,
            "_market_data_unusable": True,
            "_market_unusable_reason": reason,
        })

    def _market_metrics_from_pair(self, pair: dict) -> dict:
        txns_m5 = pair.get("txns", {}).get("m5", {})
        volume = pair.get("volume", {})
        price_change = pair.get("priceChange", {})
        raw_buyer_count = txns_m5.get("buyers")
        raw_seller_count = txns_m5.get("sellers")
        raw_buyer_identity_available = raw_buyer_count is not None and raw_seller_count is not None
        return self._sanitize_market_metrics({
            "liq_usd": _floatish((pair.get("liquidity") or {}).get("usd", 0.0)),
            "liq_known": True,
            "price_usd": _floatish(pair.get("priceUsd", 0.0)),
            "price_change_m1": (_floatish(price_change.get("m1", 0.0)) if price_change.get("m1") is not None else None),
            "price_change_m5": _floatish(price_change.get("m5", 0.0)),
            "price_change_m15": _floatish(price_change.get("m15", 0.0)),
            "m5_buys": _intish(txns_m5.get("buys", 0)),
            "m5_sells": _intish(txns_m5.get("sells", 0)),
            "m5_buyers": (_intish(raw_buyer_count) if raw_buyer_identity_available else None),
            "m5_sellers": (_intish(raw_seller_count) if raw_buyer_identity_available else None),
            "volume_m1": _floatish(volume.get("m1", 0.0)),
            "volume_m5": _floatish(volume.get("m5", 0.0)),
            "volume_m15": _floatish(volume.get("m15", 0.0)),
            "volume_m30": _floatish(volume.get("m30", 0.0)),
            "buy_volume_m5_usd": _floatish(pair.get("buy_volume_m5_usd", 0.0)),
            "sell_volume_m5_usd": _floatish(pair.get("sell_volume_m5_usd", 0.0)),
            "buy_sell_volume_ratio": _floatish(pair.get("buy_sell_volume_ratio", 0.0)),
            "buyer_identity_available": raw_buyer_identity_available,
        })

    def _is_pumpswap_grad_pair_not_ready(
        self,
        entry: HotlistEntry | None,
        market_data: dict,
    ) -> bool:
        if entry is None or not self._is_pumpswap_grad(entry):
            return False
        pairs = market_data.get("pairs") or []
        if not pairs:
            return False
        pool_address = canonical_pool_address(str(getattr(entry, "pool_address", "") or ""))
        for pair in pairs:
            dex_id = str(pair.get("dexId", "") or pair.get("dex_id", "") or "").lower()
            if not dex_id.startswith("pumpswap"):
                continue
            if not pool_address:
                return False
            if canonical_pool_address(str(pair.get("pairAddress", "") or "")) == pool_address:
                return False
        return True

    def _sanitize_market_metrics(self, metrics: dict) -> dict:
        sanitized = dict(metrics)
        liq_usd = float(sanitized.get("liq_usd", 0.0) or 0.0)
        price_change_m5 = abs(float(sanitized.get("price_change_m5", 0.0) or 0.0))
        price_change_m15 = abs(float(sanitized.get("price_change_m15", 0.0) or 0.0))
        volume_m5 = float(sanitized.get("volume_m5", 0.0) or 0.0)

        extreme_outlier = (
            (liq_usd <= 100.0 and (price_change_m5 >= 100.0 or price_change_m15 >= 150.0))
            or (liq_usd <= 1_000.0 and price_change_m5 >= 250.0)
            or (liq_usd <= 500.0 and volume_m5 > 0.0 and price_change_m5 >= 150.0)
        )
        if not extreme_outlier:
            return sanitized

        sanitized["_market_outlier_sanitized"] = True
        for key in (
            "price_change_m1",
            "price_change_m5",
            "price_change_m15",
            "volume_m1",
            "volume_m5",
            "volume_m15",
            "volume_m30",
            "buy_volume_m5_usd",
            "sell_volume_m5_usd",
            "buy_sell_volume_ratio",
        ):
            sanitized[key] = 0.0
        for key in ("m5_buys", "m5_sells"):
            sanitized[key] = 0
        sanitized["m5_buyers"] = None
        sanitized["m5_sellers"] = None
        sanitized["buyer_breadth_ratio"] = None
        sanitized["buyer_identity_available"] = False
        return sanitized

    def _merge_pumpswap_market_structure_components(
        self,
        *,
        entry: HotlistEntry,
        market_data: dict,
        components: dict,
    ) -> dict:
        if entry.trade_venue != TradeVenue.PUMPSWAP:
            return components
        if not isinstance(market_data, dict):
            return components

        merged = dict(components)
        for key in (
            "_market_data_source",
            "_market_data_primary",
            "_market_data_vendor",
            "_market_data_fallback",
            "_market_unavailable_fields",
            "_market_data_complete",
            "_market_data_disagreements",
        ):
            if key in market_data:
                if key not in merged:
                    merged[key] = market_data.get(key)

        for key in (
            "liq_usd",
            "liq_known",
            "price_change_m5",
            "price_change_m15",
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
        ):
            if key not in market_data:
                continue
            current_value = merged.get(key)
            market_value = market_data.get(key)
            if key == "liq_known":
                if not bool(current_value) and bool(market_value):
                    merged[key] = True
                continue
            if self._market_value_missing(current_value) and not self._market_value_missing(market_value):
                merged[key] = market_value

        if market_data.get("volume_m1") is not None:
            merged["volume_m1"] = float(market_data.get("volume_m1") or 0.0)
            merged["_has_true_m1_volume"] = True
        if market_data.get("price_usd") is not None:
            merged["price_usd"] = float(market_data.get("price_usd") or 0.0)
        if market_data.get("price_change_m1") is not None:
            merged["price_change_m1"] = float(market_data.get("price_change_m1") or 0.0)
        if market_data.get("unique_traders_m5") is not None:
            merged["unique_traders_m5"] = int(market_data.get("unique_traders_m5") or 0)
        if market_data.get("two_sided_signer_ratio") is not None:
            merged["two_sided_signer_ratio"] = float(
                market_data.get("two_sided_signer_ratio") or 0.0
            )
        if market_data.get("same_signer_flip_ratio") is not None:
            merged["same_signer_flip_ratio"] = float(
                market_data.get("same_signer_flip_ratio") or 0.0
            )
        if market_data.get("top_signer_trade_share") is not None:
            top_signer_trade_share = float(market_data.get("top_signer_trade_share") or 0.0)
            merged["top_signer_trade_share"] = top_signer_trade_share
            if float(merged.get("top_wallet_share_estimate", 0.0) or 0.0) <= 0.0:
                merged["top_wallet_share_estimate"] = top_signer_trade_share
        return merged

    def _has_degraded_pumpswap_grad_live_vendor_flow(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        if not self._is_pumpswap_grad(entry):
            return False
        if not self._is_early_pumpswap_grad_window(entry):
            return False
        if not self._is_no_context_pump_grad(entry):
            return False
        if bool(components.get("buyer_identity_available", False)):
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = None if price_change_m1_value is None else float(price_change_m1_value or 0.0)

        building_vendor_flow = self._has_pumpswap_grad_building_vendor_flow(entry=entry, components=components)
        if liq_usd < 18_000.0 and not building_vendor_flow:
            return False
        if volume_confirmation < 25_000.0:
            return False
        if m5_buys < 140:
            return False
        if buy_pressure_ratio < 0.62:
            return False
        if price_change_m5 < 4.0 or price_change_m5 > 80.0:
            return False
        if volume_acceleration < 0.75 and (price_change_m1 is None or price_change_m1 <= 0.0):
            return False
        if price_change_m1 is not None and price_change_m1 < -1.5:
            return False
        if getattr(entry, "tracking_liq_fade_streak", 0) > 1 and (price_change_m1 is None or price_change_m1 <= 0.0):
            return False
        if getattr(entry, "tracking_lower_high_streak", 0) > 0 and (price_change_m1 is None or price_change_m1 <= 0.0):
            return False
        return True

    def _has_pumpswap_grad_building_vendor_flow(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        if not self._is_pumpswap_grad(entry):
            return False
        volume_build_streak = int(getattr(entry, "tracking_volume_build_streak", 0) or 0)
        buys_build_streak = int(getattr(entry, "tracking_buys_build_streak", 0) or 0)
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        return (
            volume_m5 >= 25_000.0
            and m5_buys >= 140
            and buy_pressure_ratio >= 0.58
            and liq_build_streak >= 1
            and (volume_build_streak >= 2 or buys_build_streak >= 2)
            and (price_change_m1 is None or price_change_m1 > -2.0)
        )

    def _passes_early_dump_no_recovery_gate(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        next_cycle_count: int,
    ) -> tuple[bool, dict]:
        if not self._is_pumpswap_grad(entry):
            return False, {}
        if not self._is_early_pumpswap_grad_window(entry):
            return False, {}

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        liq_known = components.get("liq_known")
        if liq_known is None:
            liq_known = liq_usd > 0.0
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_sells = int(components.get("m5_sells", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        m5_sellers = int(components.get("m5_sellers", 0) or 0)
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        volume_build_streak = int(getattr(entry, "tracking_volume_build_streak", 0) or 0)
        buys_build_streak = int(getattr(entry, "tracking_buys_build_streak", 0) or 0)
        liq_history = [float(x or 0.0) for x in list(getattr(entry, "liq_usd_history", []) or []) if float(x or 0.0) > 0.0]
        peak_liq = max([float(getattr(entry, "tracking_peak_liq_usd", 0.0) or 0.0), liq_usd, *liq_history])
        liq_retention = (liq_usd / max(peak_liq, 1.0)) if liq_usd > 0.0 and peak_liq > 0.0 else None

        failures = []
        if next_cycle_count < 3:
            failures.append("cycle_count")
        if not liq_known:
            failures.append("liq_known")
        if liq_usd >= 10_000.0:
            failures.append("liq_usd")
        if price_change_m5 > -15.0:
            failures.append("price_change_m5")
        if buy_pressure_ratio >= 0.50:
            failures.append("buy_pressure_ratio")
        if m5_sells < m5_buys:
            failures.append("m5_sells")
        if liq_retention is not None and liq_retention >= 0.65:
            failures.append("liq_retention")
        if liq_build_streak > 0:
            failures.append("tracking_liq_build_streak")
        if volume_build_streak > 0:
            failures.append("tracking_volume_build_streak")
        if buys_build_streak > 0:
            failures.append("tracking_buys_build_streak")
        if liq_fade_streak <= 0 and liq_retention is not None and liq_retention >= 0.50:
            failures.append("tracking_liq_fade_streak")
        if price_change_m1 is not None and price_change_m1 > 0.0:
            failures.append("price_change_m1")
        if buyer_identity_available and m5_sellers < m5_buyers:
            failures.append("m5_sellers_identity")

        return len(failures) == 0, {
            "early_dump_no_recovery_gate": True,
            "early_dump_no_recovery_failures": failures,
            "gate_liq_known": bool(liq_known),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_peak_liq_usd": round(peak_liq, 2),
            "gate_liq_retention": (round(liq_retention, 4) if liq_retention is not None else None),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_price_change_m1": (round(price_change_m1, 4) if price_change_m1 is not None else None),
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_m5_buys": m5_buys,
            "gate_m5_sells": m5_sells,
            "gate_buyer_identity_available": buyer_identity_available,
            "gate_m5_buyers": (m5_buyers if buyer_identity_available else None),
            "gate_m5_sellers": (m5_sellers if buyer_identity_available else None),
            "gate_tracking_liq_build_streak": liq_build_streak,
            "gate_tracking_liq_fade_streak": liq_fade_streak,
            "gate_tracking_volume_build_streak": volume_build_streak,
            "gate_tracking_buys_build_streak": buys_build_streak,
        }

    def _passes_pumpswap_grad_live_market_keepalive(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
    ) -> bool:
        if not self._is_pumpswap_grad(entry):
            return False
        if not self._is_early_pumpswap_grad_window(entry):
            return False

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None
            if price_change_m1_value is None
            else float(price_change_m1_value or 0.0)
        )

        if liq_usd < 15_000.0:
            return False
        if volume_confirmation < 15_000.0:
            return False
        if m5_buys < 90:
            return False
        if buyer_identity_available and m5_buyers < 40:
            return False
        if buy_pressure_ratio < 0.54:
            return False
        if buyer_identity_available and buyer_breadth_ratio < 0.40:
            return False
        if (
            price_change_m5 < 3.0
            and volume_acceleration < 0.75
            and (price_change_m1 is None or price_change_m1 <= 0.0)
        ):
            return False
        if (
            getattr(entry, "tracking_liq_fade_streak", 0) > 1
            and (price_change_m1 is None or price_change_m1 <= 0.0)
        ):
            return False
        if getattr(entry, "tracking_lower_high_streak", 0) > 0 and (
            price_change_m1 is None or price_change_m1 <= 0.0
        ):
            return False
        if price_change_m1 is not None and price_change_m1 < -1.5:
            return False
        if self._has_degraded_pumpswap_grad_live_vendor_flow(entry=entry, components=components):
            return True
        if self._has_pumpswap_grad_building_vendor_flow(entry=entry, components=components):
            return True
        return True

    def _passes_pumpswap_grad_live_recovery_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> tuple[bool, dict]:
        if not self._is_pumpswap_grad(entry):
            return False, {}
        if not self._is_early_pumpswap_grad_window(entry):
            return False, {}

        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = bool(components.get("buyer_identity_available", False))
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        signal_profile = str(components.get("signal_profile") or "monitor")
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None
            if price_change_m1_value is None
            else float(price_change_m1_value or 0.0)
        )
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        passes_current_tape_gate, current_tape_context = self._passes_current_tape_gate(
            entry=entry,
            components=components,
            premium=False,
        )
        decisive_participation_reclaim_pass, decisive_participation_reclaim_context = (
            self._passes_decisive_pumpswap_participation_reclaim(
                entry=entry,
                components=components,
            )
        )
        sustained_participation_flow_pass, sustained_participation_flow_context = (
            self._passes_sustained_pumpswap_participation_flow(
                entry=entry,
                components=components,
            )
        )

        failures: list[str] = []
        degraded_live_flow = self._has_degraded_pumpswap_grad_live_vendor_flow(
            entry=entry,
            components=components,
        )
        building_vendor_flow = self._has_pumpswap_grad_building_vendor_flow(
            entry=entry,
            components=components,
        )
        continuation_style = str(
            components.get("continuation_style")
            or self._classify_continuation_style(
                entry=entry,
                components=components,
                next_cycle_count=max(0, int(getattr(entry, "cycle_count", 0) or 0)) + 1,
            )
        )
        strict_standard_continuation = continuation_style == "standard_continuation"
        runner_lane = continuation_style in {
            "broad_continuation",
            "broad_sponsorship_continuation",
        }
        high_extension_live_recovery = price_change_m5 >= 35.0
        high_extension_runner_confirmation = (
            high_extension_live_recovery
            and runner_lane
            and conviction >= 70.0
            and liq_usd >= 38_000.0
            and volume_confirmation >= 85_000.0
            and volume_acceleration >= 1.15
            and m5_buys >= 320
            and buy_pressure_ratio >= 0.70
            and momentum_score >= 62.0
            and structure_score >= 67.0
            and (
                price_change_m1 is None
                or price_change_m1 > 0.0
                or liq_build_streak > 0
            )
            and (
                not buyer_identity_available
                or (m5_buyers >= 220 and buyer_breadth_ratio >= 0.66)
            )
        )
        min_conviction = (
            max(56.0, self.signal_threshold - 18.0)
            if (degraded_live_flow or building_vendor_flow)
            else max(64.0, self.signal_threshold - 10.0)
        )
        min_liq_usd = max(16_000.0, self.signal_min_liq_usd * 0.8) if (degraded_live_flow or building_vendor_flow) else max(18_000.0, self.signal_min_liq_usd * 0.9)
        min_volume_confirmation = 25_000.0 if (degraded_live_flow or building_vendor_flow) else 35_000.0
        min_m5_buys = 110 if (degraded_live_flow or building_vendor_flow) else 120
        if strict_standard_continuation:
            min_conviction = max(min_conviction, 68.0)
            min_liq_usd = max(min_liq_usd, 20_000.0)
            min_volume_confirmation = max(min_volume_confirmation, 35_000.0)
            min_m5_buys = max(min_m5_buys, 140)
        if sustained_participation_flow_pass:
            min_liq_usd = min(min_liq_usd, 18_000.0)
        if signal_profile == "mature_continuation":
            failures.append("mature_continuation_profile")
        if conviction < min_conviction:
            failures.append("conviction")
        if liq_usd < min_liq_usd:
            failures.append("liq_usd")
        if volume_confirmation < min_volume_confirmation:
            failures.append("volume_confirmation")
        if m5_buys < min_m5_buys:
            failures.append("m5_buys")
        if buyer_identity_available and m5_buyers < 55:
            failures.append("m5_buyers")
        min_buy_pressure_ratio = 0.68 if strict_standard_continuation else 0.62
        if buy_pressure_ratio < min_buy_pressure_ratio:
            failures.append("buy_pressure_ratio")
        if buyer_identity_available and buyer_breadth_ratio < 0.48:
            failures.append("buyer_breadth_ratio")
        if momentum_score < 42.0:
            failures.append("momentum_score")
        if volume_acceleration < 0.9 and not decisive_participation_reclaim_pass:
            failures.append("volume_acceleration")
        if price_change_m5 < 8.0 or price_change_m5 > 140.0:
            failures.append("price_change_m5")
        if strict_standard_continuation and price_change_m5 > 45.0:
            failures.append("price_change_m5")
        if high_extension_live_recovery and not high_extension_runner_confirmation:
            failures.append("high_extension_runner_confirmation")
        if lower_high_streak > 0 and (price_change_m1 is None or price_change_m1 <= 0.0):
            failures.append("tracking_lower_high_streak")
        if liq_fade_streak > 1 and (price_change_m1 is None or price_change_m1 <= 0.0):
            failures.append("tracking_liq_fade_streak")
        if price_change_m1 is not None and price_change_m1 < -1.0:
            failures.append("price_change_m1")
        if liq_build_streak <= 0 and (price_change_m1 is None or price_change_m1 <= 0.0):
            failures.append("liquidity_build_or_m1")
        if (
            strict_standard_continuation
            and not building_vendor_flow
            and liq_build_streak <= 0
            and not decisive_participation_reclaim_pass
            and not sustained_participation_flow_pass
        ):
            failures.append("building_vendor_flow")
        if not passes_current_tape_gate:
            failures.extend(list(current_tape_context.get("current_tape_failures") or []))

        unique_failures: list[str] = []
        for failure in failures:
            if failure not in unique_failures:
                unique_failures.append(failure)
        return len(unique_failures) == 0, {
            "live_recovery_gate": "pumpswap_grad_live_recovery",
            "live_recovery_failures": unique_failures,
            "gate_conviction": round(conviction, 4),
            "gate_min_conviction": round(min_conviction, 4),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_volume_confirmation": round(volume_confirmation, 2),
            "gate_volume_acceleration": round(volume_acceleration, 4),
            "gate_m5_buys": m5_buys,
            "gate_m5_buyers": m5_buyers,
            "gate_buyer_identity_available": buyer_identity_available,
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_continuation_style": continuation_style,
            "gate_signal_profile": signal_profile,
            "gate_strict_standard_continuation": strict_standard_continuation,
            "gate_high_extension_live_recovery": high_extension_live_recovery,
            "gate_high_extension_runner_confirmation": high_extension_runner_confirmation,
            "gate_degraded_live_flow": degraded_live_flow,
            "gate_building_vendor_flow": building_vendor_flow,
            "gate_momentum_score": round(momentum_score, 4),
            "gate_structure_score": round(structure_score, 4),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_tracking_liq_build_streak": liq_build_streak,
            "gate_tracking_liq_fade_streak": liq_fade_streak,
            "gate_tracking_lower_high_streak": lower_high_streak,
            **current_tape_context,
            **decisive_participation_reclaim_context,
            **sustained_participation_flow_context,
        }

    def _passes_developing_continuation_reacceleration_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        liq_build_streak: int,
        liq_fade_streak: int,
        lower_high_streak: int,
    ) -> bool:
        if not self._is_no_context_pump_grad(entry):
            return False

        continuation_style = str(
            components.get("continuation_style") or "standard_continuation"
        )
        if continuation_style not in {
            "standard_continuation",
            "broad_sponsorship_continuation",
        }:
            return False

        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_identity_available = self._buyer_identity_available(components)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        maturity_score = float(components.get("maturity_score", 0.0) or 0.0)
        shadow_archetype = str(components.get("shadow_archetype") or "")
        shadow_scores = dict(components.get("shadow_archetype_scores") or {})
        developing_continuation_score = float(
            shadow_scores.get(
                "developing_continuation",
                components.get("shadow_archetype_score", 0.0),
            )
        )

        if conviction < max(64.0, self.arming_conviction_min + 2.0):
            return False
        if volume_confirmation < 120_000.0:
            return False
        if volume_acceleration < 0.80:
            return False
        if liq_usd < 35_000.0:
            return False
        if m5_buys < 500:
            return False
        if buy_pressure_ratio < 0.82:
            return False
        if momentum_score < 65.0:
            return False
        if structure_score < 70.0:
            return False
        if maturity_score < 42.0:
            return False
        if developing_continuation_score < 80.0:
            return False
        if shadow_archetype != "developing_continuation":
            return False
        if price_change_m5 < 8.0 or price_change_m5 > 22.0:
            return False
        if liq_fade_streak > 0 or lower_high_streak > 0:
            return False
        if buyer_identity_available and m5_buyers < 220:
            return False
        if buyer_identity_available and buyer_breadth_ratio < 0.78:
            return False
        if price_change_m1 is not None and price_change_m1 <= 0.0 and liq_build_streak <= 0:
            return False
        return True

    def _passes_tradeable_direct_signal_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
    ) -> tuple[bool, dict]:
        if (
            entry.trade_venue == TradeVenue.RAYDIUM
            and entry.detection_mode.value == "direct_pool"
        ):
            decision = self.raydium_direct_policy_evaluator.tradeable_lane(
                str(components.get("raydium_direct_policy_lane") or "")
                or None
            )
            return decision.passes, decision.evidence
        if not self._is_pumpswap_grad(entry):
            return True, {
                "tradeable_signal_lane": "non_pumpswap_grad",
                "direct_signal_action": "emit",
                "tradeability_failures": [],
            }
        if not self._is_early_pumpswap_grad_window(entry):
            return True, {
                "tradeable_signal_lane": "outside_early_window",
                "direct_signal_action": "emit",
                "tradeability_failures": [],
            }

        continuation_style = str(
            components.get("continuation_style") or "standard_continuation"
        )
        signal_profile = str(components.get("signal_profile") or "monitor")
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        buyer_identity_available = self._buyer_identity_available(components)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        maturity_score = float(components.get("maturity_score", 0.0) or 0.0)
        new_buyers_ratio = float(components.get("new_buyers_ratio", 0.0) or 0.0)
        shadow_archetype = str(components.get("shadow_archetype") or "")
        shadow_scores = dict(components.get("shadow_archetype_scores") or {})
        developing_continuation_score = float(
            shadow_scores.get(
                "developing_continuation",
                components.get("shadow_archetype_score", 0.0),
            )
        )
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        volume_liquidity_ratio = volume_confirmation / max(liq_usd, 1.0)
        developing_continuation_reacceleration_pass = (
            self._passes_developing_continuation_reacceleration_gate(
                entry=entry,
                conviction=conviction,
                components=components,
                liq_build_streak=liq_build_streak,
                liq_fade_streak=liq_fade_streak,
                lower_high_streak=lower_high_streak,
            )
        )
        decisive_participation_reclaim_pass, decisive_participation_reclaim_context = (
            self._passes_decisive_pumpswap_participation_reclaim(
                entry=entry,
                components=components,
            )
        )
        pre_spike_fast_pass, pre_spike_fast_context = (
            self._passes_pre_spike_fast_pumpswap_gate(
                entry=entry,
                conviction=conviction,
                components=components,
            )
        )
        second_leg_reclaim_pass, second_leg_reclaim_context = (
            self._passes_pumpswap_grad_second_leg_reclaim_gate(
                entry=entry,
                conviction=conviction,
                components=components,
            )
        )

        runner_lane = continuation_style in {
            "broad_continuation",
            "broad_sponsorship_continuation",
        }
        runner_pass = (
            runner_lane
            and liq_usd >= 30_000.0
            and volume_confirmation >= 60_000.0
            and m5_buys >= 250
            and buy_pressure_ratio >= 0.68
            and momentum_score >= 60.0
            and structure_score >= 64.0
            and (
                not buyer_identity_available
                or buyer_breadth_ratio >= 0.60
            )
            and (
                price_change_m1 is None
                or price_change_m1 > 0.0
                or liq_build_streak > 0
            )
        )
        mature_runner_pass = (
            runner_lane
            and signal_profile == "mature_continuation"
            and liq_usd >= 50_000.0
            and volume_confirmation >= 80_000.0
            and buy_pressure_ratio >= 0.68
            and momentum_score >= 58.0
            and structure_score >= 68.0
            and maturity_score >= 68.0
            and price_change_m5 <= 24.0
            and (
                price_change_m1 is None
                or price_change_m1 > 0.0
                or liq_build_streak > 0
            )
            and (
                not buyer_identity_available
                or buyer_breadth_ratio >= 0.60
            )
        )
        dex_only_proxy_tradeable_pass = (
            not buyer_identity_available
            and liq_usd >= 24_000.0
            and volume_confirmation >= 45_000.0
            and volume_liquidity_ratio >= 1.7
            and volume_acceleration >= 1.0
            and m5_buys >= 250
            and buy_pressure_ratio >= 0.75
            and momentum_score >= 60.0
            and structure_score >= 66.0
            and 8.0 <= price_change_m5 <= 24.0
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and (
                price_change_m1 is None
                or price_change_m1 > 0.0
                or liq_build_streak > 0
            )
        )
        developing_continuation_pass = (
            self._is_no_context_pump_grad(entry)
            and continuation_style in {
                "standard_continuation",
                "broad_continuation",
                "broad_sponsorship_continuation",
            }
            and signal_profile in {"developing_breakout", "arming"}
            and liq_usd >= 25_000.0
            and volume_confirmation >= 45_000.0
            and volume_acceleration >= 0.65
            and m5_buys >= 220
            and buy_pressure_ratio >= 0.74
            and momentum_score >= 58.0
            and structure_score >= 60.0
            and maturity_score >= 45.0
            and developing_continuation_score >= 72.0
            and shadow_archetype == "developing_continuation"
            and -2.5 <= price_change_m5 <= 12.0
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and (
                not buyer_identity_available
                or (
                    m5_buyers >= 160
                    and buyer_breadth_ratio >= 0.68
                    and new_buyers_ratio >= 0.84
                )
            )
            and (
                price_change_m1 is None
                or price_change_m1 > 0.0
                or liq_build_streak > 0
            )
        )
        if developing_continuation_reacceleration_pass or decisive_participation_reclaim_pass:
            developing_continuation_pass = True
        if runner_pass or mature_runner_pass:
            return True, {
                "tradeable_signal_lane": (
                    "runner_continuation"
                    if runner_pass
                    else "mature_runner_continuation"
                ),
                "direct_signal_action": "emit",
                "direct_trigger_path": (
                    "direct_runner_continuation"
                    if runner_pass
                    else "direct_mature_runner_continuation"
                ),
                "tradeability_failures": [],
                "gate_price_change_m5": round(price_change_m5, 4),
                "gate_liq_usd": round(liq_usd, 2),
                "gate_volume_confirmation": round(volume_confirmation, 2),
                "gate_m5_buys": m5_buys,
                "gate_m5_buyers": m5_buyers,
            }
        if dex_only_proxy_tradeable_pass:
            return True, {
                "tradeable_signal_lane": "dex_only_proxy_tradeable",
                "direct_signal_action": "emit",
                "direct_trigger_path": "direct_dex_only_proxy_tradeable",
                "tradeability_failures": [],
                "gate_price_change_m5": round(price_change_m5, 4),
                "gate_liq_usd": round(liq_usd, 2),
                "gate_volume_confirmation": round(volume_confirmation, 2),
                "gate_volume_acceleration": round(volume_acceleration, 4),
                "gate_volume_liquidity_ratio": round(volume_liquidity_ratio, 4),
                "gate_m5_buys": m5_buys,
                "gate_m5_buyers": None,
            }
        if pre_spike_fast_pass:
            return True, pre_spike_fast_context
        if developing_continuation_pass:
            return True, {
                "tradeable_signal_lane": "developing_continuation",
                "direct_signal_action": "emit",
                "direct_trigger_path": "direct_developing_continuation",
                "tradeability_failures": [],
                "gate_price_change_m5": round(price_change_m5, 4),
                "gate_liq_usd": round(liq_usd, 2),
                "gate_volume_confirmation": round(volume_confirmation, 2),
                "gate_volume_acceleration": round(volume_acceleration, 4),
                "gate_m5_buys": m5_buys,
                "gate_m5_buyers": (m5_buyers if buyer_identity_available else None),
                "gate_momentum_score": round(momentum_score, 4),
                "gate_structure_score": round(structure_score, 4),
                "gate_maturity_score": round(maturity_score, 4),
                "gate_reacceleration_override": developing_continuation_reacceleration_pass,
                "gate_decisive_participation_reclaim": (
                    decisive_participation_reclaim_pass
                ),
                "gate_developing_continuation_score": round(
                    developing_continuation_score, 4
                ),
                **decisive_participation_reclaim_context,
            }
        if second_leg_reclaim_pass:
            return True, {
                "tradeable_signal_lane": "second_leg_reclaim",
                "direct_signal_action": "emit",
                "direct_trigger_path": "direct_second_leg_reclaim",
                "tradeability_failures": [],
                **second_leg_reclaim_context,
            }

        failures: list[str] = []
        tradeable_signal_lane = (
            "dex_only_proxy_tradeable" if not buyer_identity_available else "early_spike_tradeable"
        )
        if conviction < 66.0:
            failures.append("conviction")
        if liq_usd < 24_000.0:
            failures.append("liq_usd")
        if volume_confirmation < 35_000.0:
            failures.append("volume_confirmation")
        if m5_buys < 180:
            failures.append("m5_buys")
        if buy_pressure_ratio < 0.68:
            failures.append("buy_pressure_ratio")
        if momentum_score < 50.0:
            failures.append("momentum_score")
        if structure_score < 58.0:
            failures.append("structure_score")
        if price_change_m5 > 35.0:
            failures.append("price_change_m5")
        price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
        if (
            price_change_m15 > self.pre_spike_fast_max_price_change_m15
            and (
                volume_confirmation < self.pre_spike_fast_min_volume_confirmation_usd
                or volume_acceleration < self.pre_spike_fast_min_volume_acceleration
            )
        ):
            failures.append("post_spike_reclaim")
        if continuation_style == "standard_continuation" and price_change_m5 > 28.0:
            failures.append("standard_continuation_extension")
        if buyer_identity_available and m5_buyers < 120:
            failures.append("m5_buyers")
        if buyer_identity_available and buyer_breadth_ratio < 0.62:
            failures.append("buyer_breadth_ratio")
        if buyer_identity_available and new_buyers_ratio < 0.76:
            failures.append("new_buyers_ratio")
        if not buyer_identity_available:
            if volume_liquidity_ratio < 1.7:
                failures.append("proxy_volume_liquidity_ratio")
            if volume_acceleration < 1.0:
                failures.append("proxy_volume_acceleration")
            if m5_buys < 250:
                failures.append("proxy_m5_buys")
            if buy_pressure_ratio < 0.75:
                failures.append("proxy_buy_pressure_ratio")
            if momentum_score < 60.0:
                failures.append("proxy_momentum_score")
            if structure_score < 66.0:
                failures.append("proxy_structure_score")
            if price_change_m5 < 8.0 or price_change_m5 > 24.0:
                failures.append("proxy_price_change_m5")
            if liq_fade_streak > 0:
                failures.append("proxy_tracking_liq_fade_streak")
            if lower_high_streak > 0:
                failures.append("proxy_tracking_lower_high_streak")
        if price_change_m1 is not None and price_change_m1 <= 0.0 and liq_build_streak <= 0:
            failures.append("reclaim_quality")

        return len(failures) == 0, {
            "tradeable_signal_lane": tradeable_signal_lane,
            "direct_signal_action": "emit" if not failures else "demote_to_arming",
            "direct_trigger_path": (
                "direct_dex_only_proxy_tradeable"
                if tradeable_signal_lane == "dex_only_proxy_tradeable"
                else "direct_early_spike_tradeable"
            ),
            "tradeability_failures": failures,
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_liq_usd": round(liq_usd, 2),
            "gate_volume_confirmation": round(volume_confirmation, 2),
            "gate_volume_acceleration": round(volume_acceleration, 4),
            "gate_volume_liquidity_ratio": round(volume_liquidity_ratio, 4),
            "gate_m5_buys": m5_buys,
            "gate_m5_buyers": m5_buyers,
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_new_buyers_ratio": round(new_buyers_ratio, 4),
            "gate_momentum_score": round(momentum_score, 4),
            "gate_structure_score": round(structure_score, 4),
            "gate_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_price_change_m15": round(price_change_m15, 4),
            "gate_tracking_liq_build_streak": liq_build_streak,
            "gate_tracking_liq_fade_streak": liq_fade_streak,
            "gate_tracking_lower_high_streak": lower_high_streak,
        }

    def _passes_tradeable_arming_promotion_gate(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        next_cycle_count: int,
        components: dict,
        tradeable_direct_signal_context: dict,
    ) -> tuple[bool, dict]:
        signal_stage = str(
            components.get("signal_stage")
            or getattr(entry, "signal_stage", None)
            or "screening"
        )
        if signal_stage != "arming":
            return False, {}
        if not self._is_pumpswap_grad(entry):
            return False, {}
        if not self._is_early_pumpswap_grad_window(entry):
            return False, {}
        direct_signal_action = str(
            tradeable_direct_signal_context.get("direct_signal_action") or ""
        )
        tradeable_signal_lane = str(
            tradeable_direct_signal_context.get("tradeable_signal_lane") or ""
        )
        model_trigger_path = str(components.get("pumpswap_grad_trigger_path") or "")
        model_lane = str(components.get("pumpswap_grad_recommended_lane") or "")
        model_should_fire = bool(components.get("pumpswap_grad_should_fire", False))
        if model_should_fire and model_trigger_path == "arming_runner_promotion":
            if model_lane == "developing_continuation":
                tradeable_signal_lane = "developing_continuation"
            elif model_lane == "runner_continuation":
                tradeable_signal_lane = "runner_continuation"
        elif model_should_fire and model_trigger_path == "arming_tradeable_spike_promotion":
            if tradeable_signal_lane not in {"pre_spike_fast_momentum", "early_spike_tradeable"}:
                tradeable_signal_lane = "early_spike_tradeable"
        if direct_signal_action not in {"emit", "demote_to_arming"} or not tradeable_signal_lane:
            return False, {
                "tradeable_promotion_gate": "arming_tradeable_promotion",
                "promotion_failures": ["tradeable_direct_signal_gate"],
            }

        continuation_style = str(
            components.get("continuation_style") or "standard_continuation"
        )
        liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
        price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
        price_change_m1_value = components.get("price_change_m1")
        price_change_m1 = (
            None if price_change_m1_value is None else float(price_change_m1_value or 0.0)
        )
        volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
        volume_confirmation = max(volume_m5, volume_m15)
        volume_liquidity_ratio = volume_confirmation / max(liq_usd, 1.0)
        volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
        m5_buys = int(components.get("m5_buys", 0) or 0)
        buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
        buyer_identity_available = self._buyer_identity_available(components)
        buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
        m5_buyers = int(components.get("m5_buyers", 0) or 0)
        momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
        structure_score = float(components.get("structure_score", 0.0) or 0.0)
        new_buyers_ratio = float(components.get("new_buyers_ratio", 0.0) or 0.0)
        top_wallet_share_estimate = float(
            components.get("top_wallet_share_estimate", 0.0) or 0.0
        )
        buy_volume_m5_usd = float(
            components.get("buy_volume_m5_usd", components.get("buy_volume_m5", 0.0))
            or 0.0
        )
        sell_volume_m5_usd = float(
            components.get("sell_volume_m5_usd", components.get("sell_volume_m5", 0.0))
            or 0.0
        )
        buy_sell_volume_ratio = float(components.get("buy_sell_volume_ratio", 0.0) or 0.0)
        if buy_sell_volume_ratio <= 0.0 and buy_volume_m5_usd > 0.0:
            buy_sell_volume_ratio = buy_volume_m5_usd / max(sell_volume_m5_usd, 1.0)
        side_volume_total = max(0.0, buy_volume_m5_usd) + max(0.0, sell_volume_m5_usd)
        buy_volume_share = buy_volume_m5_usd / max(side_volume_total, 1.0)
        market_data_source = str(
            components.get("_market_data_source") or components.get("market_data_source") or ""
        ).lower()
        has_fresh_pumpswap_tape = "pumpswap_tape" in market_data_source
        dex_only_no_context_grad = (
            self._is_no_context_pump_grad(entry) and not has_fresh_pumpswap_tape
        )
        dex_only_buy_volume_confirmed = (
            side_volume_total > 0.0
            and buy_volume_share >= 0.68
            and buy_sell_volume_ratio >= 1.5
        )
        signal_profile = str(components.get("signal_profile") or "monitor")
        pumpswap_grad_age_seconds = (
            self._pumpswap_grad_age_seconds(entry)
            if self._is_pumpswap_grad(entry)
            else None
        )
        liq_build_streak = int(getattr(entry, "tracking_liq_build_streak", 0) or 0)
        liq_fade_streak = int(getattr(entry, "tracking_liq_fade_streak", 0) or 0)
        lower_high_streak = int(getattr(entry, "tracking_lower_high_streak", 0) or 0)
        volume_build_streak = int(getattr(entry, "tracking_volume_build_streak", 0) or 0)
        buys_build_streak = int(getattr(entry, "tracking_buys_build_streak", 0) or 0)
        build_confirmed = (
            liq_build_streak >= 1
            or volume_build_streak >= 1
            or buys_build_streak >= 1
        )
        shadow_archetype = str(components.get("shadow_archetype") or "")
        shadow_scores = dict(components.get("shadow_archetype_scores") or {})
        developing_continuation_score = float(
            shadow_scores.get(
                "developing_continuation",
                components.get("shadow_archetype_score", 0.0),
            )
        )
        developing_continuation_reacceleration_pass = (
            self._passes_developing_continuation_reacceleration_gate(
                entry=entry,
                conviction=conviction,
                components=components,
                liq_build_streak=liq_build_streak,
                liq_fade_streak=liq_fade_streak,
                lower_high_streak=lower_high_streak,
            )
        )
        decisive_participation_reclaim_pass, decisive_participation_reclaim_context = (
            self._passes_decisive_pumpswap_participation_reclaim(
                entry=entry,
                components=components,
            )
        )
        gap_hold_continuation_pass, gap_hold_context = (
            self._passes_gap_and_hold_continuation_promotion_gate(
                entry=entry,
                conviction=conviction,
                components=components,
            )
        )
        first_runup_participation_pass = (
            tradeable_signal_lane == "early_spike_tradeable"
            and self._is_no_context_pump_grad(entry)
            and buyer_identity_available
            and liq_usd >= max(20_000.0, self.signal_min_liq_usd)
            and volume_confirmation >= 100_000.0
            and volume_liquidity_ratio >= 4.0
            and volume_acceleration >= 1.25
            and m5_buys >= 1_000
            and m5_buyers >= 600
            and buy_pressure_ratio >= 0.78
            and buyer_breadth_ratio >= 0.78
            and new_buyers_ratio >= 0.70
            and top_wallet_share_estimate <= 0.45
            and (not dex_only_no_context_grad or dex_only_buy_volume_confirmed)
            and momentum_score >= 70.0
            and structure_score >= 68.0
            and 18.0 <= price_change_m5 <= 35.0
            and price_change_m1 is not None
            and price_change_m1 > 0.0
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and (
                not self._is_no_context_pump_grad(entry)
                or self._pumpswap_grad_age_seconds(entry)
                <= self.pumpswap_grad_early_spike_max_age_seconds
            )
        )
        first_runup_momentum_min_liq_usd = max(20_000.0, self.signal_min_liq_usd)
        first_runup_momentum_min_volume_confirmation = 35_000.0
        first_runup_momentum_min_volume_liquidity_ratio = 1.5
        first_runup_momentum_min_m5_buys = 1_000
        first_runup_momentum_min_m5_buyers = 150
        first_runup_momentum_min_buy_pressure_ratio = 0.80
        first_runup_momentum_min_buyer_breadth_ratio = 0.75
        first_runup_momentum_min_momentum_score = 70.0
        first_runup_momentum_min_structure_score = 55.0
        first_runup_momentum_min_price_change_m5 = 8.0
        first_runup_momentum_pass = (
            tradeable_signal_lane == "early_spike_tradeable"
            and self._is_no_context_pump_grad(entry)
            and model_should_fire
            and model_trigger_path == "arming_tradeable_spike_promotion"
            and model_lane == "early_tradeable_spike"
            and buyer_identity_available
            and conviction >= 64.0
            and liq_usd >= first_runup_momentum_min_liq_usd
            and volume_confirmation >= first_runup_momentum_min_volume_confirmation
            and volume_liquidity_ratio >= first_runup_momentum_min_volume_liquidity_ratio
            and m5_buys >= first_runup_momentum_min_m5_buys
            and m5_buyers >= first_runup_momentum_min_m5_buyers
            and buy_pressure_ratio >= first_runup_momentum_min_buy_pressure_ratio
            and buyer_breadth_ratio >= first_runup_momentum_min_buyer_breadth_ratio
            and new_buyers_ratio >= 0.60
            and top_wallet_share_estimate <= 0.50
            and (not dex_only_no_context_grad or dex_only_buy_volume_confirmed)
            and momentum_score >= first_runup_momentum_min_momentum_score
            and structure_score >= first_runup_momentum_min_structure_score
            and price_change_m5 >= first_runup_momentum_min_price_change_m5
            and price_change_m1 is not None
            and price_change_m1 > 0.0
            and liq_fade_streak <= 0
            and lower_high_streak <= 0
            and self._pumpswap_grad_age_seconds(entry)
            <= self.pumpswap_grad_early_spike_max_age_seconds
        )

        failures: list[str] = []
        promotion_trigger_path = "arming_promotion"
        developing_continuation_subtype = None
        if tradeable_signal_lane in {"runner_continuation", "mature_runner_continuation"}:
            promotion_trigger_path = "arming_runner_promotion"
            sponsorship_runner = continuation_style == "broad_sponsorship_continuation"
            near_floor_liquidity = liq_usd < max(22_000.0, self.signal_min_liq_usd * 1.1)
            min_conviction = (
                max(66.0, self.broad_sponsorship_signal_threshold - 2.0)
                if sponsorship_runner
                else max(70.0, self.broad_continuation_signal_threshold - 4.0)
            )
            if conviction < min_conviction:
                failures.append("conviction")
            if volume_confirmation < (70_000.0 if sponsorship_runner else 60_000.0):
                failures.append("volume_confirmation")
            if momentum_score < (62.0 if sponsorship_runner else 60.0):
                failures.append("momentum_score")
            if structure_score < (72.0 if sponsorship_runner else 64.0):
                failures.append("structure_score")
            if sponsorship_runner and buy_pressure_ratio < 0.78:
                failures.append("buy_pressure_ratio")
            if sponsorship_runner and (price_change_m5 <= 0.0 or price_change_m5 > 24.0):
                failures.append("price_change_m5")
            if sponsorship_runner and buyer_identity_available and m5_buyers < 140:
                failures.append("m5_buyers")
            if sponsorship_runner and buyer_identity_available and buyer_breadth_ratio < 0.72:
                failures.append("buyer_breadth_ratio")
            if sponsorship_runner and not buyer_identity_available:
                if volume_liquidity_ratio < 1.7:
                    failures.append("proxy_volume_liquidity_ratio")
                if m5_buys < 300:
                    failures.append("proxy_m5_buys")
            if near_floor_liquidity and volume_acceleration < 0.6:
                failures.append("near_floor_volume_acceleration")
            if near_floor_liquidity and price_change_m1 is not None and price_change_m1 <= 0.0:
                failures.append("near_floor_price_change_m1")
            if not build_confirmed and (price_change_m1 is None or price_change_m1 <= 0.0):
                failures.append("confirmation")
        elif tradeable_signal_lane == "pre_spike_fast_momentum":
            promotion_trigger_path = "arming_pre_spike_fast_momentum"
            price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
            maturity_delta = float(components.get("maturity_delta", 0.0) or 0.0)
            new_buyers_ratio = float(components.get("new_buyers_ratio", 0.0) or 0.0)
            top_wallet_share_estimate = float(
                components.get("top_wallet_share_estimate", 0.0) or 0.0
            )
            shadow_archetype = str(components.get("shadow_archetype") or "")
            shadow_scores = dict(components.get("shadow_archetype_scores") or {})
            breakout_score = float(
                shadow_scores.get(
                    "breakout",
                    components.get("shadow_archetype_score", 0.0),
                )
            )
            shadow_would_fire = bool(components.get("shadow_archetype_would_fire", False))
            shadow_trigger = str(components.get("shadow_archetype_trigger") or "")
            cycle_count = max(
                int(getattr(entry, "cycle_count", 0) or 0),
                int(components.get("cycle_count", 0) or 0),
            )
            if conviction < max(60.0, self.arming_conviction_min - 2.0):
                failures.append("conviction")
            if liq_usd < self.pre_spike_fast_min_liq_usd:
                failures.append("liq_usd")
            if volume_confirmation < self.pre_spike_fast_min_volume_confirmation_usd:
                failures.append("volume_confirmation")
            if volume_acceleration < self.pre_spike_fast_min_volume_acceleration:
                failures.append("volume_acceleration")
            if m5_buys < self.pre_spike_fast_min_m5_buys:
                failures.append("m5_buys")
            if buy_pressure_ratio < self.pre_spike_fast_min_buy_pressure_ratio:
                failures.append("buy_pressure_ratio")
            if momentum_score < self.pre_spike_fast_min_momentum_score:
                failures.append("momentum_score")
            if structure_score < self.pre_spike_fast_min_structure_score:
                failures.append("structure_score")
            if (
                price_change_m5 < self.pre_spike_fast_min_price_change_m5
                or price_change_m5 > self.pre_spike_fast_max_price_change_m5
            ):
                failures.append("price_change_m5")
            if price_change_m15 > self.pre_spike_fast_max_price_change_m15:
                failures.append("price_change_m15")
            if buyer_identity_available and m5_buyers < self.pre_spike_fast_min_m5_buyers:
                failures.append("m5_buyers")
            if (
                buyer_identity_available
                and buyer_breadth_ratio < self.pre_spike_fast_min_buyer_breadth_ratio
            ):
                failures.append("buyer_breadth_ratio")
            if cycle_count > self.pumpswap_grad_burst_max_cycle_count:
                failures.append("cycle_count")
            if maturity_delta < 0.0:
                failures.append("maturity_delta")
            if shadow_archetype != "breakout":
                failures.append("shadow_archetype")
            if breakout_score < self.early_breakout_min_shadow_breakout_score:
                failures.append("breakout_score")
            if not shadow_would_fire:
                failures.append("shadow_would_fire")
            if shadow_trigger != "direct":
                failures.append("shadow_trigger")
            if (
                buyer_identity_available
                and new_buyers_ratio < 0.25
                and top_wallet_share_estimate > 0.75
            ):
                failures.append("buyer_concentration")
            if liq_fade_streak > 0:
                failures.append("tracking_liq_fade_streak")
            if lower_high_streak > 0:
                failures.append("tracking_lower_high_streak")
            if price_change_m1 is not None and price_change_m1 <= 0.0:
                failures.append("price_change_m1")
        elif tradeable_signal_lane == "early_spike_tradeable":
            promotion_trigger_path = (
                "arming_first_runup_participation"
                if first_runup_participation_pass
                else (
                    "arming_first_runup_momentum"
                    if first_runup_momentum_pass
                    else "arming_tradeable_spike_promotion"
                )
            )
            lane_profile_mismatch = (
                signal_profile == "mature_continuation"
                or continuation_style in {
                    "broad_continuation",
                    "broad_sponsorship_continuation",
                }
            )
            if not first_runup_participation_pass and not first_runup_momentum_pass:
                if lane_profile_mismatch:
                    failures.append("lane_profile_mismatch")
                if (
                    self._is_no_context_pump_grad(entry)
                    and self._pumpswap_grad_age_seconds(entry)
                    > self.pumpswap_grad_early_spike_max_age_seconds
                ):
                    failures.append("pumpswap_grad_age_seconds")
                if conviction < max(65.0, self.arming_conviction_min + 3.0):
                    failures.append("conviction")
                if volume_confirmation < 50_000.0:
                    failures.append("volume_confirmation")
                if volume_acceleration < 1.0:
                    failures.append("volume_acceleration")
                if buy_pressure_ratio < 0.74:
                    failures.append("buy_pressure_ratio")
                if momentum_score < 62.0:
                    failures.append("momentum_score")
                if structure_score < 68.0:
                    failures.append("structure_score")
                if price_change_m5 < 10.0 or price_change_m5 > 26.0:
                    failures.append("price_change_m5")
                price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
                if (
                    price_change_m15 > self.pre_spike_fast_max_price_change_m15
                    and (
                        volume_confirmation < self.pre_spike_fast_min_volume_confirmation_usd
                        or volume_acceleration < self.pre_spike_fast_min_volume_acceleration
                    )
                ):
                    failures.append("post_spike_reclaim")
                if buyer_identity_available and m5_buyers < 110:
                    failures.append("m5_buyers")
                if buyer_identity_available and buyer_breadth_ratio < 0.66:
                    failures.append("buyer_breadth_ratio")
                if buyer_identity_available and top_wallet_share_estimate > 0.50:
                    failures.append("top_wallet_share_estimate")
                if buyer_identity_available and new_buyers_ratio < 0.60:
                    failures.append("new_buyers_ratio")
                if (
                    dex_only_no_context_grad
                    and buyer_identity_available
                    and (
                        top_wallet_share_estimate > 0.50
                        or new_buyers_ratio < 0.65
                    )
                ):
                    failures.append("dex_only_buyer_distribution")
                if dex_only_no_context_grad:
                    if side_volume_total <= 0.0:
                        failures.append("dex_only_buy_volume_unavailable")
                    elif not dex_only_buy_volume_confirmed:
                        failures.append("dex_only_buy_volume_dominance")
                if liq_fade_streak > 0:
                    failures.append("tracking_liq_fade_streak")
                if lower_high_streak > 0:
                    failures.append("tracking_lower_high_streak")
                if not build_confirmed and (price_change_m1 is None or price_change_m1 <= 0.0):
                    failures.append("confirmation")
                if (
                    model_should_fire
                    and model_trigger_path == "arming_tradeable_spike_promotion"
                    and model_lane == "early_tradeable_spike"
                ):
                    if liq_usd < first_runup_momentum_min_liq_usd:
                        failures.append("liq_usd")
                    if volume_confirmation < first_runup_momentum_min_volume_confirmation:
                        failures.append("volume_confirmation")
                    if (
                        volume_liquidity_ratio
                        < first_runup_momentum_min_volume_liquidity_ratio
                    ):
                        failures.append("volume_liquidity_ratio")
                    if m5_buys < first_runup_momentum_min_m5_buys:
                        failures.append("m5_buys")
                    if (
                        buyer_identity_available
                        and m5_buyers < first_runup_momentum_min_m5_buyers
                    ):
                        failures.append("m5_buyers")
                    if (
                        buyer_identity_available
                        and buyer_breadth_ratio
                        < first_runup_momentum_min_buyer_breadth_ratio
                    ):
                        failures.append("buyer_breadth_ratio")
                    if price_change_m1 is None or price_change_m1 <= 0.0:
                        failures.append("price_change_m1")
        elif tradeable_signal_lane == "dex_only_proxy_tradeable":
            promotion_trigger_path = "arming_tradeable_spike_promotion"
            if (
                self._is_no_context_pump_grad(entry)
                and self._pumpswap_grad_age_seconds(entry)
                > self.pumpswap_grad_early_spike_max_age_seconds
            ):
                failures.append("pumpswap_grad_age_seconds")
            if conviction < max(64.0, self.arming_conviction_min + 2.0):
                failures.append("conviction")
            if volume_confirmation < 50_000.0:
                failures.append("volume_confirmation")
            if volume_liquidity_ratio < 1.7:
                failures.append("proxy_volume_liquidity_ratio")
            if volume_acceleration < 1.0:
                failures.append("proxy_volume_acceleration")
            if m5_buys < 250:
                failures.append("proxy_m5_buys")
            if buy_pressure_ratio < 0.75:
                failures.append("proxy_buy_pressure_ratio")
            if momentum_score < 60.0:
                failures.append("proxy_momentum_score")
            if structure_score < 66.0:
                failures.append("proxy_structure_score")
            if price_change_m5 < 8.0 or price_change_m5 > 24.0:
                failures.append("proxy_price_change_m5")
            if liq_fade_streak > 0:
                failures.append("proxy_tracking_liq_fade_streak")
            if lower_high_streak > 0:
                failures.append("proxy_tracking_lower_high_streak")
            if not build_confirmed and (price_change_m1 is None or price_change_m1 <= 0.0):
                failures.append("confirmation")
        elif tradeable_signal_lane == "second_leg_reclaim":
            promotion_trigger_path = "arming_second_leg_reclaim_promotion"
            second_leg_reclaim_pass, second_leg_reclaim_context = (
                self._passes_pumpswap_grad_second_leg_reclaim_gate(
                    entry=entry,
                    conviction=conviction,
                    components=components,
                )
            )
            if not second_leg_reclaim_pass:
                failures.extend(
                    list(second_leg_reclaim_context.get("second_leg_reclaim_failures") or [])
                )
        elif tradeable_signal_lane == "developing_continuation":
            price_change_m15 = float(components.get("price_change_m15", 0.0) or 0.0)
            late_continuation_age = (
                pumpswap_grad_age_seconds is not None
                and pumpswap_grad_age_seconds > 18 * 60
            )
            early_decisive_participation_reclaim = (
                decisive_participation_reclaim_pass
                and not late_continuation_age
                and signal_profile != "mature_continuation"
            )
            if gap_hold_continuation_pass:
                developing_continuation_subtype = "gap_and_hold"
            elif developing_continuation_reacceleration_pass:
                developing_continuation_subtype = "fresh_reacceleration"
            elif early_decisive_participation_reclaim:
                developing_continuation_subtype = "early_decisive_participation_reclaim"
            promotion_trigger_path = (
                "arming_gap_and_hold_promotion"
                if developing_continuation_subtype == "gap_and_hold"
                else (
                    "arming_reacceleration_promotion"
                    if developing_continuation_subtype == "fresh_reacceleration"
                    else (
                        "arming_decisive_participation_reclaim"
                        if developing_continuation_subtype
                        == "early_decisive_participation_reclaim"
                        else "arming_developing_continuation_blocked"
                    )
                )
            )
            protected_late_second_leg = (
                gap_hold_continuation_pass
                or (
                    developing_continuation_reacceleration_pass
                    and signal_profile != "mature_continuation"
                    and (has_fresh_pumpswap_tape or dex_only_buy_volume_confirmed)
                )
            )
            stale_low_liq_continuation = (
                late_continuation_age
                and liq_usd < max(22_000.0, self.signal_min_liq_usd * 1.1)
                and signal_profile == "mature_continuation"
                and continuation_style in {
                    "standard_continuation",
                    "broad_continuation",
                    "broad_sponsorship_continuation",
                }
                and not protected_late_second_leg
            )
            if stale_low_liq_continuation:
                failures.append("stale_low_liq_continuation")
            if developing_continuation_subtype is None:
                failures.append("developing_continuation_requires_named_subtype")
            if signal_profile == "mature_continuation":
                failures.append("mature_continuation_profile")
            late_mature_continuation = (
                late_continuation_age
                and signal_profile == "mature_continuation"
                and continuation_style in {
                    "standard_continuation",
                    "broad_continuation",
                    "broad_sponsorship_continuation",
                }
                and not protected_late_second_leg
            )
            late_dex_only_continuation = (
                late_continuation_age
                and dex_only_no_context_grad
                and not dex_only_buy_volume_confirmed
                and not protected_late_second_leg
            )
            late_extended_continuation = (
                late_continuation_age
                and price_change_m5 > 12.0
                and price_change_m15 >= 25.0
                and not protected_late_second_leg
            )
            if late_mature_continuation:
                failures.append("late_mature_continuation")
            if late_dex_only_continuation:
                failures.append("late_dex_only_continuation")
            if late_extended_continuation:
                failures.append("late_extended_continuation")
            if conviction < (
                max(60.0, self.arming_conviction_min - 2.0)
                if gap_hold_continuation_pass
                else max(63.0, self.arming_conviction_min + 1.0)
            ):
                failures.append("conviction")
            min_developing_volume_confirmation = (
                40_000.0
                if decisive_participation_reclaim_pass
                else (80_000.0 if gap_hold_continuation_pass else 45_000.0)
            )
            if volume_confirmation < min_developing_volume_confirmation:
                failures.append("volume_confirmation")
            if (
                volume_acceleration < 0.65
                and not developing_continuation_reacceleration_pass
                and not gap_hold_continuation_pass
                and not decisive_participation_reclaim_pass
            ):
                failures.append("volume_acceleration")
            if m5_buys < (180 if gap_hold_continuation_pass else 220):
                failures.append("m5_buys")
            if buy_pressure_ratio < (0.70 if gap_hold_continuation_pass else 0.74):
                failures.append("buy_pressure_ratio")
            if momentum_score < (56.0 if gap_hold_continuation_pass else 58.0):
                failures.append("momentum_score")
            if structure_score < (78.0 if gap_hold_continuation_pass else 60.0):
                failures.append("structure_score")
            maturity_floor = (
                55.0
                if gap_hold_continuation_pass
                else (42.0 if developing_continuation_reacceleration_pass else 45.0)
            )
            if (
                float(components.get("maturity_score", 0.0) or 0.0) < maturity_floor
                and not decisive_participation_reclaim_pass
            ):
                failures.append("maturity_score")
            if (
                developing_continuation_score < 72.0
                and not decisive_participation_reclaim_pass
            ):
                failures.append("developing_continuation_score")
            if (
                shadow_archetype != "developing_continuation"
                and not decisive_participation_reclaim_pass
            ):
                failures.append("shadow_archetype")
            if (
                price_change_m5 < (4.0 if gap_hold_continuation_pass else -2.5)
                or (
                    developing_continuation_reacceleration_pass
                    and price_change_m5 > 22.0
                )
                or (
                    gap_hold_continuation_pass
                    and price_change_m5 > 18.0
                )
                or (
                    not developing_continuation_reacceleration_pass
                    and not decisive_participation_reclaim_pass
                    and not gap_hold_continuation_pass
                    and price_change_m5 > 12.0
                )
            ):
                failures.append("price_change_m5")
            if buyer_identity_available and m5_buyers < (150 if gap_hold_continuation_pass else 160):
                failures.append("m5_buyers")
            if buyer_identity_available and buyer_breadth_ratio < (0.70 if gap_hold_continuation_pass else 0.68):
                failures.append("buyer_breadth_ratio")
            if (
                buyer_identity_available
                and float(components.get("new_buyers_ratio", 0.0) or 0.0) < 0.84
                and not decisive_participation_reclaim_pass
            ):
                failures.append("new_buyers_ratio")
            if liq_fade_streak > 0:
                failures.append("tracking_liq_fade_streak")
            if lower_high_streak > 0:
                failures.append("tracking_lower_high_streak")
            if (
                not build_confirmed
                and not developing_continuation_reacceleration_pass
                and not gap_hold_continuation_pass
                and not decisive_participation_reclaim_pass
                and (price_change_m1 is None or price_change_m1 <= 0.0)
            ):
                failures.append("confirmation")
        else:
            failures.append("tradeable_signal_lane")

        return len(failures) == 0, {
            "tradeable_promotion_gate": "arming_tradeable_promotion",
            "promotion_failures": failures,
            "promotion_trigger_path": promotion_trigger_path,
            "tradeable_signal_lane": tradeable_signal_lane,
            "gate_direct_signal_action": direct_signal_action,
            "gate_signal_stage": signal_stage,
            "gate_reacceleration_override": developing_continuation_reacceleration_pass,
            "gate_decisive_participation_reclaim": decisive_participation_reclaim_pass,
            "gate_gap_hold_override": gap_hold_continuation_pass,
            "gate_developing_continuation_subtype": developing_continuation_subtype,
            "gate_conviction": round(conviction, 4),
            "gate_next_cycle_count": next_cycle_count,
            "gate_liq_usd": round(liq_usd, 2),
            "gate_volume_confirmation": round(volume_confirmation, 2),
            "gate_volume_liquidity_ratio": round(volume_liquidity_ratio, 4),
            "gate_volume_acceleration": round(volume_acceleration, 4),
            "gate_m5_buys": m5_buys,
            "gate_buy_pressure_ratio": round(buy_pressure_ratio, 4),
            "gate_buyer_breadth_ratio": round(buyer_breadth_ratio, 4),
            "gate_m5_buyers": (m5_buyers if buyer_identity_available else None),
            "gate_new_buyers_ratio": round(new_buyers_ratio, 4),
            "gate_top_wallet_share_estimate": round(top_wallet_share_estimate, 4),
            "gate_buy_volume_m5_usd": round(buy_volume_m5_usd, 2),
            "gate_sell_volume_m5_usd": round(sell_volume_m5_usd, 2),
            "gate_buy_sell_volume_ratio": round(buy_sell_volume_ratio, 4),
            "gate_buy_volume_share": round(buy_volume_share, 4),
            "gate_market_data_source": market_data_source,
            "gate_has_fresh_pumpswap_tape": has_fresh_pumpswap_tape,
            "gate_dex_only_buy_volume_confirmed": dex_only_buy_volume_confirmed,
            "gate_momentum_score": round(momentum_score, 4),
            "gate_structure_score": round(structure_score, 4),
            "gate_price_change_m5": round(price_change_m5, 4),
            "gate_price_change_m1": (
                round(price_change_m1, 4) if price_change_m1 is not None else None
            ),
            "gate_build_confirmed": build_confirmed,
            "gate_pumpswap_grad_age_seconds": (
                round(pumpswap_grad_age_seconds, 2)
                if pumpswap_grad_age_seconds is not None
                else None
            ),
            "gate_pumpswap_grad_early_spike_max_age_seconds": (
                round(self.pumpswap_grad_early_spike_max_age_seconds, 2)
                if self._is_pumpswap_grad(entry)
                else None
            ),
            "gate_tracking_liq_fade_streak": liq_fade_streak,
            "gate_tracking_lower_high_streak": lower_high_streak,
            "gate_gap_hold_extension_from_gap": (
                round(float(gap_hold_context.get("gap_hold_extension_from_gap") or 0.0), 4)
                if gap_hold_context.get("gap_hold_extension_from_gap") is not None
                else None
            ),
            **decisive_participation_reclaim_context,
        }

    def _merge_direct_pool_market_snapshot(
        self,
        *,
        base_snapshot: dict,
        tape_snapshot: dict | None,
    ) -> dict:
        if not tape_snapshot:
            return base_snapshot

        merged = dict(base_snapshot)
        if merged:
            merged["_market_data_source"] = str(
                merged.get("_market_data_source") or "market"
            )
        else:
            merged["_market_data_source"] = "pumpswap_tape"

        for key in (
            "volume_m1",
            "price_change_m1",
            "unique_traders_m5",
            "two_sided_signer_ratio",
            "same_signer_flip_ratio",
            "top_signer_trade_share",
        ):
            if key in tape_snapshot and tape_snapshot.get(key) is not None:
                merged[key] = tape_snapshot.get(key)

        for key in (
            "liq_usd",
            "liq_known",
            "price_change_m5",
            "price_change_m15",
            "volume_m5",
            "volume_m15",
            "volume_m30",
            "m5_buys",
            "m5_sells",
            "m5_buyers",
            "m5_sellers",
            "buy_pressure_ratio",
            "buyer_breadth_ratio",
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

        if base_snapshot and tape_snapshot:
            merged["_market_data_source"] = f'{merged["_market_data_source"]}+pumpswap_tape'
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

    def _resolve_pool_address(self, market_data: dict, *, entry: HotlistEntry | None = None) -> str:
        pairs = market_data.get("pairs", [])
        best_pair = self._best_pair_for_entry(entry, pairs) if entry else self._best_pair(pairs)
        return canonical_pool_address(best_pair.get("pairAddress", ""))

    def _best_pair_for_entry(self, entry: HotlistEntry | None, pairs: list[dict]) -> dict:
        if not entry or not pairs:
            return {}
        pool_address = canonical_pool_address(str(getattr(entry, "pool_address", "") or ""))
        if pool_address:
            for pair in pairs:
                if canonical_pool_address(str(pair.get("pairAddress", "") or "")) == pool_address:
                    return pair
        if entry.trade_venue == TradeVenue.RAYDIUM and entry.detection_mode == DetectionMode.DIRECT_POOL:
            raydium_pairs = [
                pair
                for pair in pairs
                if str(pair.get("dexId", "") or "").lower().startswith("raydium")
            ]
            return self._best_pair(raydium_pairs)
        if entry.trade_venue == TradeVenue.PUMPSWAP:
            pumpswap_pairs = [
                pair
                for pair in pairs
                if str(pair.get("dexId", "") or "").lower().startswith("pumpswap")
            ]
            return self._best_pair(pumpswap_pairs)
        return self._best_pair(pairs)

    def _best_pair(self, pairs: list[dict]) -> dict:
        if not pairs:
            return {}
        return max(
            pairs,
            key=lambda pair: _floatish((pair.get("liquidity") or {}).get("usd", 0.0)),
        )
