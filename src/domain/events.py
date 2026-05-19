"""Domain events for meme-hunter."""

from dataclasses import dataclass, field
import time
from typing import Optional

from src.domain.models import (
    PreWatchlistEntry,
    WatchlistEntry,
    HotlistEntry,
    BuySignal,
    TokenCandidate,
    SourcePlatform,
    TradeVenue,
    DetectionMode,
)


@dataclass
class NewMintEvent:
    """Emitted by PumpPortal watcher when subscribeNewToken fires."""

    signature: str
    mint: str
    name: str
    symbol: str
    uri: str
    bonding_curve_key: str
    trader_public_key: str
    initial_buy: float  # amount of tokens bought in creation tx
    sol_amount: float  # SOL spent in creation tx
    v_tokens_in_bonding_curve: float
    v_sol_in_bonding_curve: float
    market_cap_sol: float
    pool: str  # "pump" always for new mints
    received_at: float = field(default_factory=time.time)


@dataclass
class GraduationEvent:
    """Emitted by Raydium watcher when a pump.fun token graduates."""

    signature: str
    mint: str
    raydium_pool: str
    is_pump_migration: bool  # True if signer == pump migration account
    received_at: float = field(default_factory=time.time)
    # Pre-score from watchlist if token was already being tracked
    pre_watchlist_entry: Optional[WatchlistEntry] = None
    lp_mint: Optional[str] = None
    pool_base_token_account: Optional[str] = None
    pool_quote_token_account: Optional[str] = None
    initial_sol_reserve: Optional[float] = None
    initial_token_reserve: Optional[float] = None
    migration_timestamp: Optional[float] = None
    source_platform: SourcePlatform = SourcePlatform.PUMPFUN
    trade_venue: TradeVenue = TradeVenue.RAYDIUM
    detection_mode: DetectionMode = DetectionMode.GRADUATION


@dataclass
class PreWatchlistAddedEvent:
    entry: PreWatchlistEntry
    added_at: float = field(default_factory=time.time)


@dataclass
class WatchlistPromotedEvent:
    entry: WatchlistEntry
    from_pre_watchlist: bool = True
    promoted_at: float = field(default_factory=time.time)


@dataclass
class HotlistEnteredEvent:
    entry: HotlistEntry
    source: str  # "graduation" | "watchlist_promotion"
    entered_at: float = field(default_factory=time.time)


@dataclass
class SignalEmittedEvent:
    signal: BuySignal
    emitted_at: float = field(default_factory=time.time)


@dataclass
class DiscardedEvent:
    mint: str
    stage: str  # "pre_watchlist" | "watchlist" | "hotlist"
    reason: str  # from DiscardReason enum
    discarded_at: float = field(default_factory=time.time)


@dataclass
class NewRaydiumPoolEvent:
    """Emitted by Raydium watcher when an organic (non-pump) pool is created."""

    mint: str
    pool_address: str
    creator: str       # accountKeys[0] — fee payer
    pool_program: str = "raydium_amm_v4"
    quote_mint: Optional[str] = None
    pool_base_token_account: Optional[str] = None
    pool_quote_token_account: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    source_platform: SourcePlatform = SourcePlatform.RAYDIUM_DIRECT
    trade_venue: TradeVenue = TradeVenue.RAYDIUM
    detection_mode: DetectionMode = DetectionMode.DIRECT_POOL


@dataclass
class NewPumpSwapPoolEvent:
    """Emitted by PumpSwap watcher when a PumpSwap pool is created."""

    mint: str
    pool_address: str
    creator: str
    lp_mint: Optional[str] = None
    base_mint: Optional[str] = None
    quote_mint: Optional[str] = None
    pool_base_token_account: Optional[str] = None
    pool_quote_token_account: Optional[str] = None
    initial_sol_reserve: Optional[float] = None
    initial_token_reserve: Optional[float] = None
    token_decimals: Optional[int] = None
    quote_decimals: Optional[int] = None
    migration_timestamp: Optional[float] = None
    pool_origin: str = "manual_pool"
    signature: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    source_platform: SourcePlatform = SourcePlatform.PUMPSWAP_DIRECT
    trade_venue: TradeVenue = TradeVenue.PUMPSWAP
    detection_mode: DetectionMode = DetectionMode.DIRECT_POOL


@dataclass
class PumpSwapTapeTradeEvent:
    """Normalized PumpSwap pool trade emitted by the shared tape worker."""

    mint: str
    pool_address: str
    signature: str
    quote_mint: str
    signer: str
    direction: str
    quote_amount: float
    volume_usd: float
    price_usd: float
    current_quote_reserve: float
    current_token_reserve: float
    source_platform: str
    trade_venue: str
    detection_mode: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class PumpSwapObservationCompletedEvent:
    """Marks completion of the early PumpSwap migration observation window."""

    mint: str
    pool_address: str
    trade_count: int
    classification: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class PumpSwapPoolRemovedEvent:
    """PumpSwap pool removal/close detected from live pool logs."""

    mint: str
    pool_address: str
    signature: Optional[str] = None
    source_platform: Optional[str] = None
    trade_venue: Optional[str] = None
    detection_mode: Optional[str] = None
    reason: str = "remove_instruction"
    timestamp: float = field(default_factory=time.time)


@dataclass
class TokenCandidateDetectedEvent:
    """Normalized detection event for the redesigned unified signal pipeline."""

    candidate: TokenCandidate
    detected_at: float = field(default_factory=time.time)


@dataclass
class TradeSignalEvent:
    """Emitted by HotlistMomentumWorker when conviction reaches threshold."""

    mint: str
    conviction: float
    source: str
    peak_prescore: float
    pre_boost: float
    liq_usd: float
    price_change_m5: float
    pool_address: Optional[str] = None
    lp_mint: Optional[str] = None
    base_mint: Optional[str] = None
    quote_mint: Optional[str] = None
    pool_base_token_account: Optional[str] = None
    pool_quote_token_account: Optional[str] = None
    token_decimals: Optional[int] = None
    quote_decimals: Optional[int] = None
    execution_route: Optional[str] = None
    execution_venue: Optional[str] = None
    execution_pool_account: Optional[str] = None
    amm_program_id: Optional[str] = None
    amm_pool_account: Optional[str] = None
    price_usd_at_signal: Optional[float] = None
    volume_m5: float = 0.0
    volume_m15: float = 0.0
    volume_acceleration: float = 0.0
    buy_volume_m5_usd: float = 0.0
    sell_volume_m5_usd: float = 0.0
    buy_sell_volume_ratio: float = 0.0
    buy_volume_dominance_uplift: float = 0.0
    m5_buys: int = 0
    m5_sells: int = 0
    m5_buyers: int = 0
    m5_sellers: int = 0
    buy_pressure_ratio: float = 0.0
    buyer_breadth_ratio: float = 0.0
    momentum_score: float = 0.0
    structure_score: float = 0.0
    maturity_score: float = 0.0
    maturity_delta: float = 0.0
    maturity_phase: Optional[str] = None
    signal_profile: Optional[str] = None
    continuation_style: Optional[str] = None
    is_mature: Optional[bool] = None
    tradeable_signal_lane: Optional[str] = None
    signal_stage_at_fire: Optional[str] = None
    signal_time_horizon: Optional[str] = None
    expected_development_window_seconds: Optional[float] = None
    buyer_identity_available: Optional[bool] = None
    market_data_source: Optional[str] = None
    new_buyers_ratio: float = 0.0
    top_wallet_share_estimate: float = 0.0
    unique_traders_m5: int = 0
    two_sided_signer_ratio: float = 0.0
    same_signer_flip_ratio: float = 0.0
    conviction_model: Optional[str] = None
    pre_floor_conviction: float = 0.0
    trigger_path: Optional[str] = None
    current_tape_gate: Optional[str] = None
    current_tape_failures: list[str] = field(default_factory=list)
    late_continuation_uplift: float = 0.0
    tradeability_uplift: float = 0.0
    mature_tradeability_uplift: float = 0.0
    ascending_m1_volume_persistence: bool = False
    ascending_m1_volume_fast_track: bool = False
    shadow_archetype: Optional[str] = None
    shadow_archetype_score: float = 0.0
    shadow_archetype_scores: dict[str, float] = field(default_factory=dict)
    shadow_archetype_would_fire: bool = False
    shadow_archetype_trigger: Optional[str] = None
    cycle_count: int = 0
    source_detail: Optional[str] = None
    source_platform: Optional[str] = None
    trade_venue: Optional[str] = None
    detection_mode: Optional[str] = None
    risk_flags: list[str] = field(default_factory=list)
    structure_warnings: list[str] = field(default_factory=list)
    gate_first_true_at: Optional[float] = None
    gate_to_signal_seconds: Optional[float] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class AggressiveSpikeSignalEvent:
    """Emitted by the aggressive spike lane for short-duration scalp execution."""

    mint: str
    conviction: float
    source: str
    peak_prescore: float
    pre_boost: float
    liq_usd: float
    price_change_m5: float
    pool_address: Optional[str] = None
    lp_mint: Optional[str] = None
    price_usd_at_signal: Optional[float] = None
    volume_m5: float = 0.0
    volume_m15: float = 0.0
    volume_acceleration: float = 0.0
    m5_buys: int = 0
    m5_sells: int = 0
    m5_buyers: int = 0
    m5_sellers: int = 0
    buy_pressure_ratio: float = 0.0
    buyer_breadth_ratio: float = 0.0
    momentum_score: float = 0.0
    signal_profile: str = "aggressive_spike_stream"
    continuation_style: Optional[str] = None
    is_mature: Optional[bool] = None
    new_buyers_ratio: float = 0.0
    top_wallet_share_estimate: float = 0.0
    unique_traders_m5: int = 0
    two_sided_signer_ratio: float = 0.0
    same_signer_flip_ratio: float = 0.0
    conviction_model: Optional[str] = None
    cycle_count: int = 0
    source_detail: Optional[str] = None
    source_platform: Optional[str] = None
    trade_venue: Optional[str] = None
    detection_mode: Optional[str] = None
    risk_flags: list[str] = field(default_factory=list)
    position_size_pct: float = 0.25
    stop_loss_pct: float = 0.25
    tp1_pct: float = 0.10
    trailing_stop_pct: float = 0.08
    max_hold_seconds: int = 900
    signal_lane: str = "aggressive_spike_stream"
    execution_policy: str = "spike_scalp"
    phase: str = "TRIGGERED"
    migration_timestamp: Optional[float] = None
    migration_price_usd: float = 0.0
    current_price_usd: float = 0.0
    spike_high_usd: float = 0.0
    pullback_low_usd: float = 0.0
    market_cap_usd: float = 0.0
    pool_depth_usd: float = 0.0
    mc_to_liq: float = 0.0
    buy_volume_sol: float = 0.0
    sell_volume_sol: float = 0.0
    unique_buyer_count: int = 0
    largest_single_sell_sol: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class SignalUpdateEvent:
    """Periodic post-signal market-state update for an already signaled mint."""

    signal_id: str
    mint: str
    source: str
    conviction: float
    pool_address: Optional[str] = None
    price_usd: Optional[float] = None
    liq_usd: float = 0.0
    price_change_m5: float = 0.0
    volume_m5: float = 0.0
    volume_m15: float = 0.0
    volume_acceleration: float = 0.0
    m5_buys: int = 0
    m5_sells: int = 0
    m5_buyers: int = 0
    m5_sellers: int = 0
    buy_pressure_ratio: float = 0.0
    buyer_breadth_ratio: float = 0.0
    momentum_score: float = 0.0
    structure_score: float = 0.0
    maturity_score: float = 0.0
    maturity_delta: float = 0.0
    maturity_phase: Optional[str] = None
    signal_profile: Optional[str] = None
    continuation_style: Optional[str] = None
    is_mature: Optional[bool] = None
    tradeable_signal_lane: Optional[str] = None
    signal_time_horizon: Optional[str] = None
    expected_development_window_seconds: Optional[float] = None
    new_buyers_ratio: float = 0.0
    top_wallet_share_estimate: float = 0.0
    conviction_model: Optional[str] = None
    cycle_count: int = 0
    source_detail: Optional[str] = None
    source_platform: Optional[str] = None
    trade_venue: Optional[str] = None
    detection_mode: Optional[str] = None
    pool_base_reserve_raw: Optional[int] = None
    pool_quote_reserve_raw: Optional[int] = None
    pool_base_reserve_delta_pct: Optional[float] = None
    pool_quote_reserve_delta_pct: Optional[float] = None
    exit_liquidity_status: Optional[str] = None
    exit_liquidity_reason: Optional[str] = None
    market_posture: str = "healthy"
    posture_reasons: list[str] = field(default_factory=list)
    structure_warnings: list[str] = field(default_factory=list)
    participation: str = "normal"
    data_confidence: str = "full"
    extension_state: str = "none"
    se_degraded: bool = False
    provider_health: Optional[str] = None
    provider_health_components: dict[str, str] = field(default_factory=dict)
    provider_rate_limited: bool = False
    provider_fallback: bool = False
    market_data_source: Optional[str] = None
    realtime_structure_confidence: Optional[str] = None
    realtime_structure_reason: Optional[str] = None
    price_extension_pct_from_signal: Optional[float] = None
    post_signal_peak_conviction: float = 0.0
    post_signal_peak_volume_m5: float = 0.0
    post_signal_peak_liq_usd: float = 0.0
    post_signal_peak_price_change_m5: float = 0.0
    conviction_from_peak_pct: Optional[float] = None
    volume_from_peak_pct: Optional[float] = None
    liq_from_peak_pct: Optional[float] = None
    price_from_peak_pct: Optional[float] = None
    tracking_status: str = "active"
    tracking_reason: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
