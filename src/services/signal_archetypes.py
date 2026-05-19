"""Shadow archetype scoring for signal analysis.

This module does not influence live firing decisions. It classifies an already
computed market snapshot into a small set of explicit entry archetypes so we
can compare those explanations against live outcomes before changing execution.
"""

from __future__ import annotations

from dataclasses import dataclass


def _clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(value, max_value))


def _norm(value: float, lower: float, upper: float) -> float:
    if upper <= lower:
        return 0.0
    return _clamp((value - lower) / (upper - lower), 0.0, 1.0)


def _band(value: float, low: float, ideal_low: float, ideal_high: float, high: float) -> float:
    if high <= low or ideal_low < low or ideal_high > high or ideal_low > ideal_high:
        return 0.0
    if value <= low or value >= high:
        return 0.0
    if ideal_low <= value <= ideal_high:
        return 1.0
    if value < ideal_low:
        return _norm(value, low, ideal_low)
    return 1.0 - _norm(value, ideal_high, high)


@dataclass(frozen=True)
class ArchetypeSnapshot:
    best_archetype: str | None
    best_score: float
    scores: dict[str, float]
    would_fire: bool
    trigger: str | None


def evaluate_shadow_archetypes(*, components: dict) -> ArchetypeSnapshot:
    liq_usd = float(components.get("liq_usd", 0.0) or 0.0)
    volume_m5 = float(components.get("volume_m5", 0.0) or 0.0)
    volume_m15 = float(components.get("volume_m15", 0.0) or 0.0)
    buy_pressure_ratio = float(components.get("buy_pressure_ratio", 0.0) or 0.0)
    buyer_breadth_ratio = float(components.get("buyer_breadth_ratio", 0.0) or 0.0)
    momentum_score = float(components.get("momentum_score", 0.0) or 0.0)
    structure_score = float(components.get("structure_score", 0.0) or 0.0)
    maturity_score = float(components.get("maturity_score", 0.0) or 0.0)
    maturity_delta = float(components.get("maturity_delta", 0.0) or 0.0)
    volume_acceleration = float(components.get("volume_acceleration", 0.0) or 0.0)
    price_change_m5 = float(components.get("price_change_m5", 0.0) or 0.0)
    new_buyers_ratio = float(components.get("new_buyers_ratio", 0.0) or 0.0)
    top_wallet_share_estimate = float(components.get("top_wallet_share_estimate", 1.0) or 1.0)

    volume_ratio = volume_m15 / max(volume_m5, 1.0) if volume_m5 > 0.0 else 0.0
    liq_component = _norm(liq_usd, 15_000.0, 60_000.0)
    sustained_volume_component = _norm(volume_m15, 12_000.0, 120_000.0)
    bp_component = _norm(buy_pressure_ratio, 0.50, 0.80)
    breadth_component = _norm(buyer_breadth_ratio, 0.20, 0.65)
    accel_component = _norm(volume_acceleration, 0.8, 2.5)
    volume_ratio_component = _norm(volume_ratio, 1.0, 3.0)
    momentum_component = _norm(momentum_score, 0.0, 100.0)
    structure_component = _norm(structure_score, 0.0, 100.0)
    maturity_component = _norm(maturity_score, 0.0, 100.0)
    maturity_delta_component = _norm(maturity_delta, -2.0, 8.0)
    new_buyer_component = _norm(new_buyers_ratio, 0.20, 0.85)
    anti_concentration_component = 1.0 - _norm(top_wallet_share_estimate, 0.20, 0.70)

    breakout_score = 100.0 * (
        0.24 * momentum_component
        + 0.18 * structure_component
        + 0.14 * bp_component
        + 0.10 * breadth_component
        + 0.10 * accel_component
        + 0.08 * _band(price_change_m5, 0.0, 4.0, 18.0, 35.0)
        + 0.06 * liq_component
        + 0.04 * sustained_volume_component
        + 0.03 * new_buyer_component
        + 0.03 * anti_concentration_component
    )

    developing_score = 100.0 * (
        0.20 * structure_component
        + 0.18 * _band(momentum_score, 45.0, 55.0, 72.0, 85.0)
        + 0.16 * _band(maturity_score, 40.0, 48.0, 62.0, 75.0)
        + 0.14 * volume_ratio_component
        + 0.10 * sustained_volume_component
        + 0.08 * liq_component
        + 0.06 * breadth_component
        + 0.04 * bp_component
        + 0.02 * maturity_delta_component
        + 0.02 * anti_concentration_component
    )

    mature_pullback_score = 100.0 * (
        0.24 * maturity_component
        + 0.16 * structure_component
        + 0.14 * _band(price_change_m5, -16.0, -8.0, 2.0, 10.0)
        + 0.12 * liq_component
        + 0.12 * sustained_volume_component
        + 0.08 * bp_component
        + 0.06 * breadth_component
        + 0.04 * _band(momentum_score, 20.0, 30.0, 55.0, 70.0)
        + 0.02 * new_buyer_component
        + 0.02 * anti_concentration_component
    )

    scores = {
        "breakout": round(_clamp(breakout_score, 0.0, 100.0), 4),
        "developing_continuation": round(_clamp(developing_score, 0.0, 100.0), 4),
        "mature_pullback": round(_clamp(mature_pullback_score, 0.0, 100.0), 4),
    }
    best_archetype = max(scores, key=scores.get)
    best_score = scores[best_archetype]

    breakout_qualifies = (
        scores["breakout"] >= 75.0
        and momentum_score >= 65.0
        and structure_score >= 60.0
        and buy_pressure_ratio >= 0.62
    )
    developing_qualifies = (
        scores["developing_continuation"] >= 74.0
        and momentum_score >= 55.0
        and structure_score >= 60.0
        and maturity_delta >= 0.0
        and volume_ratio >= 1.5
    )
    mature_pullback_qualifies = (
        scores["mature_pullback"] >= 76.0
        and maturity_score >= 65.0
        and structure_score >= 58.0
        and -12.0 <= price_change_m5 <= 8.0
        and buy_pressure_ratio >= 0.54
    )

    qualifies = {
        "breakout": breakout_qualifies,
        "developing_continuation": developing_qualifies,
        "mature_pullback": mature_pullback_qualifies,
    }
    qualifying = [name for name, passed in qualifies.items() if passed]
    would_fire = bool(qualifying)

    if would_fire:
        best_archetype = max(qualifying, key=lambda name: scores[name])
        best_score = scores[best_archetype]
        trigger = "direct" if best_archetype == "breakout" else "persistence"
    else:
        trigger = None

    return ArchetypeSnapshot(
        best_archetype=best_archetype,
        best_score=best_score,
        scores=scores,
        would_fire=would_fire,
        trigger=trigger,
    )
