from src.domain.models import TradeVenue
from src.services.market_phase import (
    MarketPhaseSnapshot,
    compute_market_phase,
    compute_unified_conviction,
)


def test_market_phase_separates_flow_from_structure():
    phase = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=50_000.0,
        volume_m5=140_000.0,
        volume_m15=180_000.0,
        volume_m30=220_000.0,
        m5_buys=420,
        m5_sells=120,
        m5_buyers=240,
        buy_pressure_ratio=0.78,
        buyer_breadth_ratio=0.44,
        volume_acceleration=2.3,
        price_change_m5=41.0,
        maturity_delta=9.0,
    )

    assert phase.momentum_score > 75.0
    assert phase.structure_score < phase.momentum_score


def test_market_phase_requires_structure_for_early_sniper():
    phase = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=55_000.0,
        volume_m5=130_000.0,
        volume_m15=170_000.0,
        volume_m30=240_000.0,
        m5_buys=380,
        m5_sells=90,
        m5_buyers=250,
        buy_pressure_ratio=0.81,
        buyer_breadth_ratio=0.39,
        volume_acceleration=2.2,
        price_change_m5=43.0,
        maturity_delta=10.0,
    )

    assert phase.momentum_score > 78.0
    assert phase.structure_score < 55.0
    assert phase.signal_profile == "monitor"


def test_unified_conviction_uses_structure_score():
    phase = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=80_000.0,
        volume_m5=45_000.0,
        volume_m15=120_000.0,
        volume_m30=220_000.0,
        m5_buys=150,
        m5_sells=35,
        m5_buyers=100,
        buy_pressure_ratio=0.71,
        buyer_breadth_ratio=0.53,
        volume_acceleration=1.4,
        price_change_m5=12.0,
        maturity_delta=9.0,
    )
    conviction = compute_unified_conviction(
        phase=phase,
        buyer_breadth_ratio=0.53,
        maturity_delta=9.0,
    )

    assert phase.structure_score > 55.0
    assert conviction.conviction > 0.0


def test_market_phase_fresh_age_does_not_require_mature_m15_support():
    fresh_phase = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=56_000.0,
        volume_m5=29_000.0,
        volume_m15=29_000.0,
        volume_m30=29_000.0,
        m5_buys=131,
        m5_sells=49,
        m5_buyers=100,
        buy_pressure_ratio=0.749,
        buyer_breadth_ratio=0.556,
        volume_acceleration=3.0,
        price_change_m5=43.5,
        age_seconds=300.0,
    )
    mature_phase = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=56_000.0,
        volume_m5=29_000.0,
        volume_m15=29_000.0,
        volume_m30=29_000.0,
        m5_buys=131,
        m5_sells=49,
        m5_buyers=100,
        buy_pressure_ratio=0.749,
        buyer_breadth_ratio=0.556,
        volume_acceleration=3.0,
        price_change_m5=43.5,
        age_seconds=1200.0,
    )

    assert fresh_phase.structure_score > mature_phase.structure_score


def test_market_phase_fresh_age_uses_wider_price_shape_window():
    fresh_phase = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=56_000.0,
        volume_m5=29_000.0,
        volume_m15=29_000.0,
        volume_m30=29_000.0,
        m5_buys=131,
        m5_sells=49,
        m5_buyers=100,
        buy_pressure_ratio=0.749,
        buyer_breadth_ratio=0.556,
        volume_acceleration=3.0,
        price_change_m5=32.0,
        age_seconds=300.0,
    )
    mature_phase = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=56_000.0,
        volume_m5=29_000.0,
        volume_m15=29_000.0,
        volume_m30=29_000.0,
        m5_buys=131,
        m5_sells=49,
        m5_buyers=100,
        buy_pressure_ratio=0.749,
        buyer_breadth_ratio=0.556,
        volume_acceleration=3.0,
        price_change_m5=32.0,
        age_seconds=1200.0,
    )

    assert fresh_phase.structure_score > mature_phase.structure_score


def test_market_phase_treats_missing_buyer_identity_as_neutral_not_bearish():
    phase_without_identity = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=40_000.0,
        volume_m5=55_000.0,
        volume_m15=70_000.0,
        volume_m30=90_000.0,
        m5_buys=220,
        m5_sells=120,
        m5_buyers=0,
        buy_pressure_ratio=0.647,
        buyer_identity_available=False,
        buyer_breadth_ratio=0.0,
        volume_acceleration=1.6,
        price_change_m5=16.0,
        age_seconds=300.0,
    )
    conviction_without_identity = compute_unified_conviction(
        phase=phase_without_identity,
        buyer_breadth_ratio=0.0,
        buyer_identity_available=False,
        maturity_delta=6.0,
    )
    phase_with_fake_zero_breadth = compute_market_phase(
        trade_venue=TradeVenue.PUMPSWAP,
        liq_usd=40_000.0,
        volume_m5=55_000.0,
        volume_m15=70_000.0,
        volume_m30=90_000.0,
        m5_buys=220,
        m5_sells=120,
        m5_buyers=0,
        buy_pressure_ratio=0.647,
        buyer_identity_available=True,
        buyer_breadth_ratio=0.0,
        volume_acceleration=1.6,
        price_change_m5=16.0,
        age_seconds=300.0,
    )
    conviction_with_fake_zero_breadth = compute_unified_conviction(
        phase=phase_with_fake_zero_breadth,
        buyer_breadth_ratio=0.0,
        buyer_identity_available=True,
        maturity_delta=6.0,
    )

    assert phase_without_identity.structure_score > phase_with_fake_zero_breadth.structure_score
    assert phase_without_identity.maturity_score > phase_with_fake_zero_breadth.maturity_score
    assert conviction_without_identity.buyer_quality_score > conviction_with_fake_zero_breadth.buyer_quality_score


def test_early_sniper_conviction_no_longer_depends_on_maturity_score():
    low_maturity = MarketPhaseSnapshot(
        momentum_score=84.0,
        structure_score=62.0,
        maturity_score=28.0,
        maturity_phase="noise",
        new_buyers_ratio=0.72,
        top_wallet_share_estimate=0.11,
        is_mature=False,
        signal_profile="early_sniper",
    )
    high_maturity = MarketPhaseSnapshot(
        momentum_score=84.0,
        structure_score=62.0,
        maturity_score=78.0,
        maturity_phase="mature",
        new_buyers_ratio=0.72,
        top_wallet_share_estimate=0.11,
        is_mature=True,
        signal_profile="early_sniper",
    )

    low_conviction = compute_unified_conviction(
        phase=low_maturity,
        buyer_breadth_ratio=0.58,
        buyer_identity_available=True,
        maturity_delta=10.0,
    )
    high_conviction = compute_unified_conviction(
        phase=high_maturity,
        buyer_breadth_ratio=0.58,
        buyer_identity_available=True,
        maturity_delta=10.0,
    )

    assert low_conviction.conviction_model == "unified_momentum_priority"
    assert high_conviction.conviction_model == "unified_momentum_priority"
    assert low_conviction.base_conviction == high_conviction.base_conviction


def test_momentum_priority_mode_ignores_maturity_score():
    low_maturity = MarketPhaseSnapshot(
        momentum_score=74.0,
        structure_score=69.0,
        maturity_score=24.0,
        maturity_phase="noise",
        new_buyers_ratio=0.68,
        top_wallet_share_estimate=0.13,
        is_mature=False,
        signal_profile="monitor",
    )
    high_maturity = MarketPhaseSnapshot(
        momentum_score=74.0,
        structure_score=69.0,
        maturity_score=82.0,
        maturity_phase="mature",
        new_buyers_ratio=0.68,
        top_wallet_share_estimate=0.13,
        is_mature=True,
        signal_profile="monitor",
    )

    low_conviction = compute_unified_conviction(
        phase=low_maturity,
        buyer_breadth_ratio=0.57,
        buyer_identity_available=True,
        maturity_delta=12.0,
        conviction_mode="momentum_priority",
    )
    high_conviction = compute_unified_conviction(
        phase=high_maturity,
        buyer_breadth_ratio=0.57,
        buyer_identity_available=True,
        maturity_delta=12.0,
        conviction_mode="momentum_priority",
    )

    assert low_conviction.base_conviction == high_conviction.base_conviction
    assert low_conviction.conviction_model == "unified_momentum_priority"
