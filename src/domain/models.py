"""Domain models for meme-hunter."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import time


class TokenStage(str, Enum):
    PRE_WATCHLIST = "pre_watchlist"
    WATCHLIST = "watchlist"
    HOTLIST = "hotlist"
    SIGNALED = "signaled"
    DISCARDED = "discarded"


class SourcePlatform(str, Enum):
    PUMPFUN = "pumpfun"
    LETSBONK = "letsbonk"
    PUMPSWAP_DIRECT = "pumpswap_direct"
    RAYDIUM_DIRECT = "raydium_direct"
    UNKNOWN = "unknown"


class TradeVenue(str, Enum):
    PUMPSWAP = "pumpswap"
    RAYDIUM = "raydium"
    UNKNOWN = "unknown"


class DetectionMode(str, Enum):
    BONDING = "bonding"
    GRADUATION = "graduation"
    DIRECT_POOL = "direct_pool"
    UNKNOWN = "unknown"


class DiscardReason(str, Enum):
    RAYDIUM_PAIR_EXISTS = "raydium_pair_exists"
    NO_SOCIAL_AFTER_GRACE = "no_social_after_grace"
    LOW_LIQUIDITY_AFTER_GRACE = "low_liquidity_after_grace"
    WHALE_CONCENTRATION = "whale_concentration"
    RUG_DETECTED = "rug_detected"
    SCORE_TOO_LOW = "score_too_low"
    EXPIRED = "expired"


@dataclass
class SocialLinks:
    twitter: Optional[str] = None
    telegram: Optional[str] = None
    website: Optional[str] = None

    @property
    def has_any(self) -> bool:
        """True if any field is non-empty."""
        return bool(self.twitter or self.telegram or self.website)

    @property
    def score(self) -> float:
        """Calculate social completeness score (0-100).
        
        twitter=40, telegram=35, website=25, max=100
        """
        score = 0.0
        if self.twitter:
            score += 40.0
        if self.telegram:
            score += 35.0
        if self.website:
            score += 25.0
        return score


@dataclass
class TokenCandidate:
    """Normalized candidate model shared across detection sources.

    This is the target object for the redesigned pipeline:
    detection source and trading venue are captured explicitly, while
    later filter/scoring stages fill in optional quality/momentum fields.
    """

    mint: str
    name: str = ""
    symbol: str = ""
    source_platform: SourcePlatform = SourcePlatform.UNKNOWN
    trade_venue: TradeVenue = TradeVenue.UNKNOWN
    detection_mode: DetectionMode = DetectionMode.UNKNOWN
    source_detail: str = ""
    detected_at: float = field(default_factory=time.time)
    pool_address: str = ""
    lp_mint: str = ""
    base_mint: str = ""
    quote_mint: str = ""
    pool_base_token_account: str = ""
    pool_quote_token_account: str = ""
    token_decimals: Optional[int] = None
    quote_decimals: Optional[int] = None
    creator: str = ""
    initial_liquidity_sol: float = 0.0
    initial_liquidity_usd: float = 0.0
    current_liquidity_usd: float = 0.0
    initial_pool_sol_reserve: float = 0.0
    initial_pool_sol_reserve_source: str = ""
    initial_pool_sol_reserve_exact: bool = False
    bootstrap_pool_sol_reserve: float = 0.0
    bootstrap_pool_sol_reserve_source: str = ""
    bootstrap_pool_sol_reserve_at: float = 0.0
    initial_token_reserve: float = 0.0
    bootstrap_token_reserve: float = 0.0
    initial_reserve_pending: bool = False
    migration_timestamp: float = 0.0
    migration_observation_complete: bool = False
    migration_observation_score: float = 0.0
    migration_observation_trade_count: int = 0
    migration_observation_classification: str = ""
    migration_observed_unique_buyers: int = 0
    migration_buy_ratio: float = 0.0
    migration_sell_ratio: float = 0.0
    migration_immediate_dump: bool = False
    migration_large_sniper: bool = False
    bonding_duration_secs: Optional[float] = None
    unique_buyers_during_bonding: Optional[int] = None
    bonding_score: Optional[float] = None
    bundler_score: Optional[float] = None
    holder_score: Optional[float] = None
    momentum_score: Optional[float] = None
    structure_score: Optional[float] = None
    maturity_score: Optional[float] = None
    maturity_delta: Optional[float] = None
    maturity_phase: Optional[str] = None
    signal_profile: Optional[str] = None
    final_score: Optional[float] = None
    liq_known: bool = False
    current_price_usd: float = 0.0
    price_change_m1: Optional[float] = None
    price_change_m5: float = 0.0
    volume_m5: float = 0.0
    volume_m15: float = 0.0
    volume_m1: float = 0.0
    buy_volume_m5_usd: float = 0.0
    sell_volume_m5_usd: float = 0.0
    buy_sell_volume_ratio: float = 0.0
    volume_acceleration: float = 0.0
    m5_buys: int = 0
    m5_sells: int = 0
    m5_buyers: Optional[int] = None
    m5_sellers: Optional[int] = None
    buyer_identity_available: bool = False
    buy_pressure_ratio: float = 0.0
    buyer_breadth_ratio: Optional[float] = None
    new_buyers_ratio: float = 0.0
    top_wallet_share_estimate: float = 0.0
    unique_traders_m5: int = 0
    two_sided_signer_ratio: float = 0.0
    same_signer_flip_ratio: float = 0.0
    wss_log_events_m5: int = 0
    wss_log_buys_m5: int = 0
    wss_log_sells_m5: int = 0
    decoded_trade_count_m5: int = 0
    tape_decode_coverage_ratio: float = 0.0
    tape_coverage_quality: str = ""

    def exact_initial_pool_sol_reserve_value(self) -> Optional[float]:
        """Return the exact launch SOL reserve when provenance confirms it."""
        reserve = float(self.initial_pool_sol_reserve or 0.0)
        if reserve > 0.0 and bool(self.initial_pool_sol_reserve_exact):
            return reserve
        return None

    def effective_pool_sol_reserve_value(self) -> Optional[float]:
        """Return the best known reserve without conflating unknown with zero."""
        exact = self.exact_initial_pool_sol_reserve_value()
        if exact is not None:
            return exact
        bootstrap = float(self.bootstrap_pool_sol_reserve or 0.0)
        if bootstrap > 0.0:
            return bootstrap
        reserve = float(self.initial_pool_sol_reserve or 0.0)
        if reserve > 0.0:
            return reserve
        return None

    def effective_initial_liquidity_sol_value(self) -> Optional[float]:
        """Return the best known liquidity estimate derived from launch reserves."""
        liq_sol = float(self.initial_liquidity_sol or 0.0)
        if liq_sol > 0.0:
            return liq_sol
        effective_reserve = self.effective_pool_sol_reserve_value()
        if effective_reserve is not None:
            return effective_reserve * 2.0
        return None


@dataclass
class PreWatchlistEntry:
    mint: str
    name: str
    symbol: str
    uri: str  # IPFS metadata URI from PumpPortal event
    discovered_at: float  # unix timestamp
    bonding_curve_key: str
    v_sol_in_bonding_curve: float  # SOL (not lamports) from PumpPortal event
    market_cap_sol: float  # from PumpPortal event
    initial_buy_sol: float  # solAmount from PumpPortal event

    # Check tracking
    check_count: int = 0  # number of batch checks run on this token
    last_checked_at: Optional[float] = None
    social_checked: bool = False  # True once any social found
    socials: SocialLinks = field(default_factory=SocialLinks)
    liq_usd: float = 0.0  # from DexScreener batch result
    has_raydium_pair: bool = False  # True if DexScreener returns a Raydium pair

    @property
    def age_seconds(self) -> float:
        """Return elapsed time since discovery in seconds."""
        return time.time() - self.discovered_at

    def liq_pass(self, min_liq_gate: float) -> bool:
        """Check if liquidity passes threshold.
        
        Args:
            min_liq_gate: Minimum liquidity threshold in USD
            
        Returns:
            True if liq_usd > min_liq_gate
        """
        return self.liq_usd > min_liq_gate

    @property
    def social_pass(self) -> bool:
        """Check if social requirements are met.
        
        Returns:
            True if social_checked == True
        """
        return self.social_checked


@dataclass
class WatchlistEntry:
    mint: str
    name: str
    symbol: str
    socials: SocialLinks
    discovered_at: float
    promoted_at: float  # when it was promoted from pre-watchlist
    liq_usd: float
    social_score: float
    liq_score: float
    prescore: float  # initial combined score at promotion

    # Extended fields populated during watchlist observation (Phase 3+)
    v_sol_in_bonding_curve: float = 0.0
    buy_count: int = 0
    sell_count: int = 0
    unique_buyers: int = 0
    volume_sol: float = 0.0


@dataclass
class HotlistEntry:
    mint: str
    name: str
    symbol: str
    socials: SocialLinks
    entered_at: float
    liq_usd: float
    prescore: float

    # Hotlist scoring (Phase 4+)
    momentum_score: float = 0.0
    score_cycles: int = 0
    last_scored_at: Optional[float] = None


@dataclass
class BuySignal:
    mint: str
    name: str
    symbol: str
    socials: SocialLinks
    signal_at: float
    liq_usd: float
    momentum_score: float
    conviction: float
    source: str  # "graduation_fast_path" | "hotlist_momentum"
