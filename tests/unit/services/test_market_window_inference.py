from src.domain.models import DetectionMode, TradeVenue
from src.services.market_window_inference import infer_sustained_volume_windows


def test_infers_raydium_direct_sustained_volume_from_hold_flow():
    inferred = infer_sustained_volume_windows(
        trade_venue=TradeVenue.RAYDIUM,
        detection_mode=DetectionMode.DIRECT_POOL,
        volume_m5=18_649.07,
        volume_m15=0.0,
        volume_m30=0.0,
        liq_hold_streak=200,
        volume_hold_streak=3,
        buys_hold_streak=199,
        liq_fade_streak=0,
        lower_high_streak=0,
    )

    assert inferred.inferred is True
    assert inferred.reason == "raydium_direct_hold_flow_proxy"
    assert inferred.volume_m15 == 55_947.21
    assert inferred.volume_m30 == 111_894.42


def test_does_not_infer_without_steady_hold_flow():
    inferred = infer_sustained_volume_windows(
        trade_venue=TradeVenue.RAYDIUM,
        detection_mode=DetectionMode.DIRECT_POOL,
        volume_m5=18_649.07,
        volume_m15=0.0,
        volume_m30=0.0,
        liq_hold_streak=2,
        volume_hold_streak=0,
        buys_hold_streak=0,
        liq_fade_streak=1,
        lower_high_streak=0,
    )

    assert inferred.inferred is False
    assert inferred.volume_m15 == 0.0
    assert inferred.volume_m30 == 0.0


def test_infers_raydium_direct_sustained_volume_from_active_participation():
    inferred = infer_sustained_volume_windows(
        trade_venue=TradeVenue.RAYDIUM,
        detection_mode=DetectionMode.DIRECT_POOL,
        volume_m5=6_181.65,
        volume_m15=0.0,
        volume_m30=0.0,
        m5_buys=117,
        m5_sells=69,
        buy_pressure_ratio=0.629,
        liq_hold_streak=89,
        volume_hold_streak=0,
        buys_hold_streak=0,
        liq_fade_streak=0,
        lower_high_streak=0,
    )

    assert inferred.inferred is True
    assert inferred.reason == "raydium_direct_active_participation_proxy"
    assert inferred.volume_m15 == 18_544.95
    assert inferred.volume_m30 == 37_089.9
