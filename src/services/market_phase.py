"""Shared market-phase scoring helpers for PumpSwap/Raydium signal evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from src.domain.models import TradeVenue


def clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(value, max_value))


def norm(value: float, lower: float, upper: float) -> float:
    if upper <= lower:
        return 0.0
    return clamp((value - lower) / (upper - lower), 0.0, 1.0)


def sweet_spot(
    value: float,
    low: float,
    ideal_low: float,
    ideal_high: float,
    high: float,
) -> float:
    if high <= low or ideal_low < low or ideal_high > high or ideal_low > ideal_high:
        return 0.0
    if value <= low or value >= high:
        return 0.0
    if ideal_low <= value <= ideal_high:
        return 1.0
    if value < ideal_low:
        return norm(value, low, ideal_low)
    return 1.0 - norm(value, ideal_high, high)


@dataclass(frozen=True)
class MarketPhaseSnapshot:
    momentum_score: float
    structure_score: float
    maturity_score: float
    maturity_phase: str
    new_buyers_ratio: float
    top_wallet_share_estimate: float
    is_mature: bool
    signal_profile: str


@dataclass(frozen=True)
class UnifiedConvictionSnapshot:
    conviction: float
    buyer_quality_score: float
    delta_score: float
    base_conviction: float
    conviction_model: str


def compute_market_phase(
    *,
    trade_venue: TradeVenue,
    liq_usd: float,
    volume_m5: float,
    volume_m15: float,
    volume_m30: float,
    m5_buys: int,
    m5_sells: int,
    m5_buyers: int,
    buy_pressure_ratio: float,
    buyer_identity_available: bool = False,
    buyer_breadth_ratio: float,
    volume_acceleration: float,
    price_change_m5: float,
    age_seconds: float | None = None,
    maturity_delta: float = 0.0,
) -> MarketPhaseSnapshot:
    """Return 0-100 momentum/maturity signals and a simple profile label."""
    venue = trade_venue if isinstance(trade_venue, TradeVenue) else TradeVenue(str(trade_venue))
    total_trades = max(m5_buys + m5_sells, 0)
    if buyer_identity_available:
        new_buyers_ratio = clamp(m5_buyers / max(m5_buys, 1), 0.0, 1.0)
        top_wallet_share_estimate = clamp(1.0 - new_buyers_ratio, 0.0, 1.0)
    else:
        new_buyers_ratio = 0.5
        top_wallet_share_estimate = 0.5
    sustained_volume = max(volume_m15, volume_m30 / 2.0, volume_m5)

    if venue == TradeVenue.RAYDIUM:
        liq_component = norm(liq_usd, 30_000.0, 180_000.0)
        volume_component = norm(sustained_volume, 25_000.0, 220_000.0)
        buyer_component = (norm(float(m5_buyers), 8.0, 40.0) if buyer_identity_available else 0.5)
        trade_component = norm(float(total_trades), 10.0, 90.0)
    else:
        liq_component = norm(liq_usd, 20_000.0, 150_000.0)
        volume_component = norm(sustained_volume, 20_000.0, 200_000.0)
        buyer_component = (norm(float(m5_buyers), 10.0, 50.0) if buyer_identity_available else 0.5)
        trade_component = norm(float(total_trades), 12.0, 120.0)

    bp_component = norm(buy_pressure_ratio, 0.50, 0.85)
    va_component = norm(volume_acceleration, 1.0, 3.0)
    breadth_component = (
        norm(buyer_breadth_ratio, 0.15, 0.60) if buyer_identity_available else 0.5
    )
    trade_price_component = norm(price_change_m5, 0.0, 40.0)
    mature_price_shape_component = sweet_spot(price_change_m5, 0.0, 4.0, 18.0, 45.0)
    young_price_shape_component = sweet_spot(price_change_m5, 0.0, 4.0, 28.0, 65.0)
    sustained_support_raw = norm(volume_m15 / max(volume_m5, 1.0), 1.2, 3.0)
    if age_seconds is None:
        price_shape_component = mature_price_shape_component
        sustained_support_component = sustained_support_raw
    else:
        age_factor = clamp(float(age_seconds) / 900.0, 0.0, 1.0)
        # Fresh pools can remain structurally healthy through a wider m5 range.
        price_shape_component = ((1.0 - age_factor) * young_price_shape_component) + (
            age_factor * mature_price_shape_component
        )
        # Fresh mints should not be penalized for lacking a real 15m context yet.
        sustained_support_component = ((1.0 - age_factor) * 0.5) + (
            age_factor * sustained_support_raw
        )
    new_buyer_component = norm(new_buyers_ratio, 0.20, 0.80)
    anti_concentration_component = 1.0 - norm(top_wallet_share_estimate, 0.20, 0.60)

    momentum_score = 100.0 * (
        0.40 * bp_component
        + 0.30 * va_component
        + 0.20 * trade_component
        + 0.10 * breadth_component
    )
    structure_score = 100.0 * (
        0.30 * price_shape_component
        + 0.25 * breadth_component
        + 0.20 * sustained_support_component
        + 0.15 * bp_component
        + 0.10 * trade_price_component
    )
    maturity_score = 100.0 * (
        0.30 * liq_component
        + 0.20 * volume_component
        + 0.20 * buyer_component
        + 0.20 * new_buyer_component
        + 0.10 * anti_concentration_component
    )

    if maturity_score >= 60.0 and momentum_score >= 62.0 and structure_score >= 52.0:
        signal_profile = "mature_continuation"
    elif (
        maturity_score >= 45.0
        and momentum_score >= 78.0
        and structure_score >= 55.0
        and maturity_delta >= 8.0
    ):
        signal_profile = "early_sniper"
    else:
        signal_profile = "monitor"

    if maturity_score < 40.0:
        maturity_phase = "noise"
    elif maturity_score < 60.0:
        maturity_phase = "ignition"
    elif maturity_score < 75.0:
        maturity_phase = "developing"
    else:
        maturity_phase = "mature"

    return MarketPhaseSnapshot(
        momentum_score=round(momentum_score, 4),
        structure_score=round(structure_score, 4),
        maturity_score=round(maturity_score, 4),
        maturity_phase=maturity_phase,
        new_buyers_ratio=round(new_buyers_ratio, 4),
        top_wallet_share_estimate=round(top_wallet_share_estimate, 4),
        is_mature=maturity_score >= 60.0,
        signal_profile=signal_profile,
    )


def compute_unified_conviction(
    *,
    phase: MarketPhaseSnapshot,
    buyer_breadth_ratio: float,
    buyer_identity_available: bool = False,
    maturity_delta: float = 0.0,
    conviction_mode: str = "default",
    pre_boost_score: float = 0.0,
    bootstrap_bonus: float = 0.0,
    trend_boost: float = 0.0,
    quality_bonus: float = 0.0,
    churn_penalty: float = 0.0,
    negative_price_penalty: float = 0.0,
    blowoff_penalty: float = 0.0,
) -> UnifiedConvictionSnapshot:
    """Compute one unified 0-100 conviction score from market phase plus overlays."""
    buyer_quality_score = 100.0 * (
        0.45 * norm(phase.new_buyers_ratio, 0.20, 0.80)
        + 0.30 * (norm(buyer_breadth_ratio, 0.15, 0.60) if buyer_identity_available else 0.5)
        + 0.25 * (1.0 - norm(phase.top_wallet_share_estimate, 0.20, 0.60))
    )
    delta_score = 100.0 * norm(maturity_delta, 8.0, 20.0)

    resolved_mode = conviction_mode
    if resolved_mode == "default" and phase.signal_profile == "early_sniper":
        resolved_mode = "momentum_priority"

    if resolved_mode == "momentum_priority":
        base = (
            0.50 * phase.momentum_score
            + 0.25 * phase.structure_score
            + 0.15 * delta_score
            + 0.10 * buyer_quality_score
        )
        conviction_model = "unified_momentum_priority"
    elif phase.signal_profile == "early_sniper":
        base = (
            0.40 * phase.momentum_score
            + 0.15 * phase.structure_score
            + 0.25 * phase.maturity_score
            + 0.10 * delta_score
            + 0.10 * buyer_quality_score
        )
        conviction_model = "unified_maturity"
    elif phase.signal_profile == "mature_continuation":
        base = (
            0.25 * phase.momentum_score
            + 0.20 * phase.structure_score
            + 0.35 * phase.maturity_score
            + 0.10 * delta_score
            + 0.10 * buyer_quality_score
        )
        conviction_model = "unified_maturity"
    else:
        base = (
            0.30 * phase.momentum_score
            + 0.15 * phase.structure_score
            + 0.35 * phase.maturity_score
            + 0.10 * delta_score
            + 0.10 * buyer_quality_score
        )
        conviction_model = "unified_maturity"

    conviction = clamp(
        base
        + pre_boost_score
        + bootstrap_bonus
        + trend_boost
        + quality_bonus
        - churn_penalty
        - negative_price_penalty
        - blowoff_penalty,
        0.0,
        100.0,
    )
    return UnifiedConvictionSnapshot(
        conviction=round(conviction, 4),
        buyer_quality_score=round(buyer_quality_score, 4),
        delta_score=round(delta_score, 4),
        base_conviction=round(base, 4),
        conviction_model=conviction_model,
    )
