from __future__ import annotations

from dataclasses import dataclass

from src.domain.models import DetectionMode, TradeVenue


@dataclass(frozen=True)
class SustainedVolumeWindowInference:
    volume_m15: float
    volume_m30: float
    inferred: bool = False
    reason: str | None = None


def infer_sustained_volume_windows(
    *,
    trade_venue: TradeVenue,
    detection_mode: DetectionMode,
    volume_m5: float,
    volume_m15: float,
    volume_m30: float,
    m5_buys: int = 0,
    m5_sells: int = 0,
    buy_pressure_ratio: float = 0.0,
    liq_hold_streak: int = 0,
    volume_hold_streak: int = 0,
    buys_hold_streak: int = 0,
    liq_fade_streak: int = 0,
    lower_high_streak: int = 0,
) -> SustainedVolumeWindowInference:
    inferred_m15 = float(volume_m15 or 0.0)
    inferred_m30 = float(volume_m30 or 0.0)

    if trade_venue != TradeVenue.RAYDIUM or detection_mode != DetectionMode.DIRECT_POOL:
        return SustainedVolumeWindowInference(
            volume_m15=inferred_m15,
            volume_m30=inferred_m30,
        )

    steady_hold = (
        liq_hold_streak >= 8
        and max(volume_hold_streak, buys_hold_streak) >= 2
        and liq_fade_streak <= 0
        and lower_high_streak <= 0
    )
    total_trades = max(0, int(m5_buys or 0) + int(m5_sells or 0))
    active_participation_hold = (
        liq_hold_streak >= 8
        and float(volume_m5 or 0.0) >= 5_000.0
        and int(m5_buys or 0) >= 75
        and total_trades >= 120
        and float(buy_pressure_ratio or 0.0) >= 0.58
        and liq_fade_streak <= 0
        and lower_high_streak <= 0
    )
    if not (steady_hold or active_participation_hold) or float(volume_m5 or 0.0) <= 0.0:
        return SustainedVolumeWindowInference(
            volume_m15=inferred_m15,
            volume_m30=inferred_m30,
        )

    if inferred_m15 <= 0.0:
        inferred_m15 = float(volume_m5) * 3.0
    if inferred_m30 <= 0.0 and inferred_m15 > 0.0:
        inferred_m30 = inferred_m15 * 2.0

    inferred = inferred_m15 > float(volume_m15 or 0.0) or inferred_m30 > float(volume_m30 or 0.0)
    return SustainedVolumeWindowInference(
        volume_m15=round(inferred_m15, 4),
        volume_m30=round(inferred_m30, 4),
        inferred=inferred,
        reason=(
            (
                "raydium_direct_active_participation_proxy"
                if active_participation_hold and not steady_hold
                else "raydium_direct_hold_flow_proxy"
            )
            if inferred
            else None
        ),
    )
