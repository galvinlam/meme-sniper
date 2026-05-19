from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.services.market_phase import clamp, norm, sweet_spot


@dataclass(frozen=True)
class PumpSwapGradSignalModelInput:
    age_seconds: float
    has_pregrad_watch_context: bool
    liq_usd: float
    volume_m5: float
    volume_m15: float
    m5_buys: int
    m5_sells: int
    m5_buyers: int
    m5_sellers: int
    buyer_identity_available: bool
    buy_pressure_ratio: float
    buyer_breadth_ratio: float
    price_change_m5: float
    price_change_m1: Optional[float]
    volume_acceleration: float
    momentum_score: float
    structure_score: float
    maturity_score: float
    maturity_delta: float
    unique_traders_m5: int
    observation_trade_count: int
    observation_classification: str
    observed_unique_buyers: int
    cycle_count: int
    liq_build_streak: int
    liq_fade_streak: int
    volume_build_streak: int
    buys_build_streak: int
    lower_high_streak: int
    conviction: float = 0.0


@dataclass(frozen=True)
class PumpSwapGradSignalModelResult:
    data_quality_score: float
    tape_strength_score: float
    participation_score: float
    persistence_score: float
    lane_scores: dict[str, float] = field(default_factory=dict)
    recommended_lane: str = "monitor"
    recommended_stage: str = "screening"
    recommended_profile: str = "monitor"
    candidate_score: float = 0.0
    should_fire: bool = False
    trigger_path: Optional[str] = None
    reasons: list[str] = field(default_factory=list)


def evaluate_pumpswap_grad_signal_model(
    signal: PumpSwapGradSignalModelInput,
) -> PumpSwapGradSignalModelResult:
    volume_confirmation = max(signal.volume_m5, signal.volume_m15)
    total_trades = max(signal.m5_buys + signal.m5_sells, 0)
    volume_liquidity_ratio = volume_confirmation / max(signal.liq_usd, 1.0)
    build_confirmed = (
        signal.liq_build_streak > 0
        or signal.volume_build_streak > 0
        or signal.buys_build_streak > 0
    )
    positive_m1 = signal.price_change_m1 is not None and signal.price_change_m1 > 0.0
    breakout_m1 = signal.price_change_m1 is not None and signal.price_change_m1 >= 6.0

    data_quality_score = 60.0
    data_quality_score += 8.0 * norm(float(signal.observation_trade_count), 0.0, 6.0)
    data_quality_score += 8.0 * norm(float(signal.observed_unique_buyers), 0.0, 6.0)
    data_quality_score += 6.0 if signal.buyer_identity_available else -2.0
    if signal.observation_classification == "thin_initial_activity":
        data_quality_score -= 5.0
    if signal.has_pregrad_watch_context:
        data_quality_score += 2.0
    data_quality_score = clamp(data_quality_score, 0.0, 100.0)

    tape_strength_score = 100.0 * (
        0.20 * norm(signal.liq_usd, 15_000.0, 60_000.0)
        + 0.22 * norm(volume_confirmation, 20_000.0, 120_000.0)
        + 0.18 * norm(float(signal.m5_buys), 90.0, 550.0)
        + 0.16 * norm(signal.buy_pressure_ratio, 0.54, 0.80)
        + 0.08 * norm(signal.volume_acceleration, 0.0, 1.6)
        + 0.10 * sweet_spot(signal.price_change_m5, 0.0, 4.0, 24.0, 65.0)
        + 0.06 * norm(float(signal.price_change_m1 or 0.0), -1.0, 8.0)
    )
    tape_strength_score = clamp(tape_strength_score, 0.0, 100.0)

    if signal.buyer_identity_available:
        participation_score = 100.0 * (
            0.40 * norm(signal.buyer_breadth_ratio, 0.20, 0.75)
            + 0.35 * norm(float(signal.m5_buyers), 20.0, 180.0)
            + 0.25 * norm(float(signal.unique_traders_m5), 25.0, 220.0)
        )
    else:
        participation_score = 100.0 * (
            0.45 * norm(float(total_trades), 80.0, 900.0)
            + 0.35 * norm(signal.buy_pressure_ratio, 0.54, 0.82)
            + 0.20 * norm(float(signal.m5_buys - signal.m5_sells), 20.0, 240.0)
        )
    participation_score = clamp(participation_score, 0.0, 100.0)

    build_component = max(
        norm(float(signal.liq_build_streak), 0.0, 2.0),
        norm(float(signal.volume_build_streak), 0.0, 2.0),
        norm(float(signal.buys_build_streak), 0.0, 2.0),
    )
    short_term_price_component = (
        norm(float(signal.price_change_m1), -1.0, 8.0)
        if signal.price_change_m1 is not None
        else 0.45
    )
    fade_penalty = 0.18 if signal.liq_fade_streak > 0 else 0.0
    lower_high_penalty = 0.14 if signal.lower_high_streak > 0 else 0.0
    persistence_score = 100.0 * clamp(
        0.16 * norm(float(signal.cycle_count), 0.0, 4.0)
        + 0.22 * build_component
        + 0.18 * norm(signal.structure_score, 32.0, 78.0)
        + 0.16 * short_term_price_component
        + 0.12 * norm(signal.momentum_score, 30.0, 72.0)
        + 0.10 * norm(signal.buy_pressure_ratio, 0.54, 0.80)
        + 0.06 * norm(volume_liquidity_ratio, 0.40, 2.20)
        - fade_penalty
        - lower_high_penalty,
        0.0,
        1.0,
    )

    quality_adjustment = 0.0
    if data_quality_score < 45.0:
        quality_adjustment = 6.0
    if data_quality_score < 35.0:
        quality_adjustment = 10.0

    early_tradeable_spike = 100.0 * clamp(
        0.28 * (tape_strength_score / 100.0)
        + 0.16 * (participation_score / 100.0)
        + 0.16 * (persistence_score / 100.0)
        + 0.14 * sweet_spot(signal.price_change_m5, 0.0, 5.0, 22.0, 65.0)
        + 0.08 * (1.0 - norm(signal.age_seconds, 240.0, 1800.0))
        + 0.10 * norm(signal.conviction, 30.0, 82.0)
        + 0.08 * norm(float(signal.price_change_m1 or 0.0), -1.0, 10.0),
        0.0,
        1.0,
    )

    developing_continuation = 100.0 * clamp(
        0.24 * (tape_strength_score / 100.0)
        + 0.16 * (participation_score / 100.0)
        + 0.24 * (persistence_score / 100.0)
        + 0.12 * sweet_spot(signal.price_change_m5, 0.0, 8.0, 24.0, 44.0)
        + 0.10 * norm(signal.momentum_score, 30.0, 75.0)
        + 0.08 * norm(signal.conviction, 30.0, 80.0)
        + 0.06 * norm(volume_liquidity_ratio, 0.50, 2.50),
        0.0,
        1.0,
    )

    runner_continuation = 100.0 * clamp(
        0.22 * (tape_strength_score / 100.0)
        + 0.16 * (participation_score / 100.0)
        + 0.24 * (persistence_score / 100.0)
        + 0.16 * norm(signal.liq_usd, 30_000.0, 100_000.0)
        + 0.10 * sweet_spot(signal.price_change_m5, 8.0, 18.0, 35.0, 60.0)
        + 0.06 * norm(signal.conviction, 35.0, 82.0)
        + 0.06 * norm(volume_liquidity_ratio, 0.60, 3.00),
        0.0,
        1.0,
    )

    lane_scores = {
        "early_tradeable_spike": round(early_tradeable_spike, 4),
        "developing_continuation": round(developing_continuation, 4),
        "runner_continuation": round(runner_continuation, 4),
    }
    recommended_lane = max(lane_scores, key=lane_scores.get)
    candidate_score = lane_scores[recommended_lane]

    reasons: list[str] = []
    recommended_stage = "screening"
    recommended_profile = "monitor"
    should_fire = False
    trigger_path: Optional[str] = None
    build_or_breakout = (
        build_confirmed
        or positive_m1
        or signal.cycle_count >= 2
        or signal.volume_acceleration >= 0.75
    )
    high_conviction_early = (
        signal.conviction >= 68.0
        and signal.price_change_m5 <= 38.0
        and volume_confirmation >= 45_000.0
        and signal.buy_pressure_ratio >= 0.68
    )

    if recommended_lane == "early_tradeable_spike":
        if signal.price_change_m5 > 70.0:
            reasons.append("early_spike_overextended")
        elif signal.price_change_m5 > 45.0 and not breakout_m1 and not build_confirmed:
            reasons.append("early_spike_needs_breakout_confirmation")
        if signal.age_seconds > 2400.0:
            reasons.append("early_spike_too_old")
        if tape_strength_score < 32.0:
            reasons.append("weak_tape")
        if signal.volume_acceleration <= 0.05 and not positive_m1 and not build_confirmed:
            reasons.append("no_fresh_confirmation")
        if persistence_score < 24.0 + quality_adjustment and not build_or_breakout:
            reasons.append("weak_persistence")
        if not reasons and (
            high_conviction_early
            or (
                candidate_score >= 52.0
                and (
                    signal.conviction >= 45.0
                    or volume_confirmation >= 50_000.0
                    or breakout_m1
                    or build_confirmed
                )
            )
        ):
            recommended_stage = "confirmed"
            recommended_profile = "early_sniper"
            should_fire = True
            trigger_path = "arming_tradeable_spike_promotion"
        elif candidate_score >= 36.0 and "no_fresh_confirmation" not in reasons:
            recommended_stage = "arming"
            recommended_profile = "arming"
    elif recommended_lane == "developing_continuation":
        if signal.price_change_m5 > 52.0:
            reasons.append("developing_continuation_overextended")
        if tape_strength_score < 30.0:
            reasons.append("weak_tape")
        if signal.volume_acceleration <= 0.05 and not positive_m1 and not build_confirmed:
            reasons.append("no_fresh_confirmation")
        if persistence_score < 24.0 + quality_adjustment and not build_or_breakout:
            reasons.append("weak_persistence")
        if signal.momentum_score < 28.0 and not breakout_m1:
            reasons.append("weak_momentum")
        if not reasons and (
            candidate_score >= 42.0
            and (
                build_confirmed
                or breakout_m1
                or signal.cycle_count >= 2
                or (volume_confirmation >= 60_000.0 and signal.m5_buys >= 250)
            )
        ):
            recommended_stage = "confirmed"
            recommended_profile = "developing_breakout"
            should_fire = True
            trigger_path = "arming_runner_promotion"
        elif candidate_score >= 34.0 and "no_fresh_confirmation" not in reasons:
            recommended_stage = "arming"
            recommended_profile = "arming"
    else:
        if signal.price_change_m5 > 58.0:
            reasons.append("runner_overextended")
        if signal.liq_usd < 28_000.0:
            reasons.append("runner_liquidity")
        if volume_confirmation < 55_000.0:
            reasons.append("runner_volume")
        if signal.volume_acceleration <= 0.05 and not positive_m1 and not build_confirmed:
            reasons.append("no_fresh_confirmation")
        if persistence_score < 30.0 + quality_adjustment:
            reasons.append("weak_persistence")
        if not reasons and candidate_score >= 50.0:
            recommended_stage = "confirmed"
            recommended_profile = "mature_continuation"
            should_fire = True
            trigger_path = "arming_runner_promotion"
        elif candidate_score >= 42.0 and "no_fresh_confirmation" not in reasons:
            recommended_stage = "arming"
            recommended_profile = "arming"

    if recommended_stage == "confirmed":
        floor = 80.0 if recommended_profile == "mature_continuation" else 78.0
        if recommended_profile == "early_sniper" and (
            volume_confirmation >= 100_000.0 or signal.liq_usd >= 45_000.0
        ):
            floor = 84.0
        candidate_score = max(candidate_score, floor)
    elif recommended_stage == "arming":
        candidate_score = max(candidate_score, 74.0)

    return PumpSwapGradSignalModelResult(
        data_quality_score=round(data_quality_score, 4),
        tape_strength_score=round(tape_strength_score, 4),
        participation_score=round(participation_score, 4),
        persistence_score=round(persistence_score, 4),
        lane_scores=lane_scores,
        recommended_lane=recommended_lane,
        recommended_stage=recommended_stage,
        recommended_profile=recommended_profile,
        candidate_score=round(candidate_score, 4),
        should_fire=should_fire,
        trigger_path=trigger_path,
        reasons=reasons,
    )
