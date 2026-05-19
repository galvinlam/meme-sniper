from dataclasses import dataclass
from typing import Optional

from src.domain.models import TradeVenue
from src.services.market_phase import compute_market_phase


@dataclass(frozen=True)
class HotlistSignalCycleGateInput:
    trade_venue: str
    is_no_context_pump_grad: bool
    next_cycle_count: int
    signal_min_cycles_no_context_pumpswap: int


@dataclass(frozen=True)
class HotlistSignalLiquidityGateInput:
    is_pumpswap_grad: bool
    is_early_pumpswap_grad_window: bool
    is_no_context_pump_grad: bool
    conviction: float
    signal_min_liq_usd: float
    broad_sponsorship_signal_threshold: float
    liq_usd: float
    liq_known: bool
    volume_m5: float
    volume_m15: float
    volume_acceleration: float
    m5_buys: int
    m5_buyers: int
    buy_pressure_ratio: float
    momentum_score: float
    maturity_score: float
    maturity_delta: float
    buyer_identity_available: bool
    buyer_breadth_ratio: float
    price_change_m1: Optional[float]
    pumpswap_grad_recommended_stage: str
    pumpswap_grad_should_fire: bool


@dataclass(frozen=True)
class HotlistCurrentTapeGateInput:
    trade_venue: TradeVenue
    liq_usd: float
    volume_m5: float
    volume_m15: float
    volume_m30: float
    m5_buys: int
    m5_sells: int
    m5_buyers: int
    buy_pressure_ratio: float
    buyer_identity_available: bool
    buyer_breadth_ratio: float
    volume_acceleration: float
    price_change_m5: float
    maturity_delta: float
    age_seconds: Optional[float]
    momentum_score: float
    structure_score: Optional[float]
    price_change_m1: Optional[float]
    premium: bool
    is_early_pumpswap_grad_window: bool
    premium_current_tape_min_momentum_score: float
    premium_current_tape_min_structure_score: float
    signal_current_tape_min_momentum_score: float
    signal_current_tape_min_structure_score: float
    recent_price_pullback_red_candle: bool = False
    recent_price_pullback_pct: Optional[float] = None
    recent_price_last_tick_change_pct: Optional[float] = None
    recent_price_window_seconds: Optional[float] = None
    recent_price_samples: int = 0


def evaluate_signal_cycle_gate(
    gate_input: HotlistSignalCycleGateInput,
) -> tuple[bool, dict]:
    if gate_input.trade_venue == "pumpswap" and gate_input.is_no_context_pump_grad:
        minimum = gate_input.signal_min_cycles_no_context_pumpswap
        return gate_input.next_cycle_count >= minimum, {
            "signal_min_cycles": minimum,
        }
    return True, {}


def evaluate_signal_liquidity_gate(
    gate_input: HotlistSignalLiquidityGateInput,
) -> tuple[bool, dict]:
    floor = float(gate_input.signal_min_liq_usd)
    near_floor = max(18_000.0, floor * 0.9)
    volume_confirmation = max(gate_input.volume_m5, gate_input.volume_m15)
    context = {
        "signal_min_liq_usd": round(floor, 4),
        "gate_signal_liq_floor": round(floor, 4),
        "gate_signal_liq_usd": round(gate_input.liq_usd, 2),
        "gate_signal_liq_known": gate_input.liq_known,
        "gate_signal_liquidity_policy": "hard_floor",
        "gate_signal_near_floor_min_liq_usd": round(near_floor, 4),
    }
    if not gate_input.liq_known:
        return False, context
    if gate_input.liq_usd >= floor:
        return True, context
    if not (
        gate_input.is_pumpswap_grad
        and gate_input.is_early_pumpswap_grad_window
        and gate_input.is_no_context_pump_grad
    ):
        return False, context

    strong_near_floor_exception = (
        gate_input.liq_usd >= near_floor
        and (
            gate_input.pumpswap_grad_recommended_stage == "confirmed"
            or gate_input.pumpswap_grad_should_fire
        )
        and gate_input.conviction >= max(64.0, gate_input.broad_sponsorship_signal_threshold - 1.0)
        and volume_confirmation >= 40_000.0
        and gate_input.volume_acceleration >= 1.5
        and gate_input.m5_buys >= 600
        and gate_input.buy_pressure_ratio >= 0.78
        and gate_input.momentum_score >= 70.0
        and gate_input.maturity_score >= 50.0
        and (
            gate_input.price_change_m1 is None
            or gate_input.price_change_m1 > 0.0
        )
        and (
            not gate_input.buyer_identity_available
            or (
                gate_input.m5_buyers >= 300
                and gate_input.buyer_breadth_ratio >= 0.70
            )
        )
    )
    elite_twenty_k_grad_exception = (
        gate_input.liq_usd >= 20_000.0
        and gate_input.liq_usd < floor
        and floor >= 24_000.0
        and (
            gate_input.pumpswap_grad_recommended_stage == "confirmed"
            or gate_input.pumpswap_grad_should_fire
        )
        and gate_input.conviction >= 72.0
        and volume_confirmation >= 75_000.0
        and gate_input.volume_acceleration >= 1.0
        and gate_input.m5_buys >= 900
        and gate_input.buy_pressure_ratio >= 0.82
        and gate_input.momentum_score >= 68.0
        and gate_input.maturity_score >= 50.0
        and gate_input.maturity_delta >= 4.0
        and gate_input.price_change_m1 is not None
        and gate_input.price_change_m1 > 0.0
        and (
            not gate_input.buyer_identity_available
            or (
                gate_input.m5_buyers >= 500
                and gate_input.buyer_breadth_ratio >= 0.78
            )
        )
    )
    elite_continuation_near_floor_exception = (
        gate_input.liq_usd >= near_floor
        and (
            gate_input.pumpswap_grad_recommended_stage == "confirmed"
            or gate_input.pumpswap_grad_should_fire
        )
        and gate_input.conviction >= 70.0
        and gate_input.volume_m15 >= 100_000.0
        and volume_confirmation >= 100_000.0
        and gate_input.volume_acceleration >= 1.1
        and gate_input.m5_buys >= 1_000
        and gate_input.buy_pressure_ratio >= 0.80
        and gate_input.momentum_score >= 65.0
        and gate_input.maturity_score >= 52.0
        and gate_input.maturity_delta >= 8.0
        and (
            gate_input.price_change_m1 is None
            or gate_input.price_change_m1 > -0.5
        )
        and (
            not gate_input.buyer_identity_available
            or (
                gate_input.m5_buyers >= 500
                and gate_input.buyer_breadth_ratio >= 0.80
            )
        )
    )
    elite_near_floor_participation_exception = (
        gate_input.liq_usd >= near_floor
        and (
            gate_input.pumpswap_grad_recommended_stage == "confirmed"
            or gate_input.pumpswap_grad_should_fire
        )
        and gate_input.conviction >= max(66.0, gate_input.broad_sponsorship_signal_threshold - 2.0)
        and gate_input.volume_m15 >= 100_000.0
        and volume_confirmation >= 100_000.0
        and gate_input.volume_acceleration >= 0.75
        and gate_input.m5_buys >= 1_500
        and gate_input.buy_pressure_ratio >= 0.84
        and gate_input.momentum_score >= 68.0
        and gate_input.maturity_score >= 50.0
        and gate_input.maturity_delta >= 4.0
        and (
            gate_input.price_change_m1 is None
            or gate_input.price_change_m1 >= -3.0
        )
        and (
            not gate_input.buyer_identity_available
            or (
                gate_input.m5_buyers >= 1_000
                and gate_input.buyer_breadth_ratio >= 0.82
            )
        )
    )
    near_floor_participation_exception = (
        gate_input.liq_usd >= near_floor
        and (
            gate_input.pumpswap_grad_recommended_stage == "confirmed"
            or gate_input.pumpswap_grad_should_fire
        )
        and gate_input.conviction >= max(64.0, gate_input.broad_sponsorship_signal_threshold - 1.0)
        and volume_confirmation >= 20_000.0
        and (volume_confirmation / max(gate_input.liq_usd, 1.0)) >= 1.15
        and gate_input.m5_buys >= 1_200
        and gate_input.buy_pressure_ratio >= 0.75
        and gate_input.momentum_score >= 55.0
        and (
            gate_input.price_change_m1 is None
            or gate_input.price_change_m1 >= 1.0
        )
        and (
            not gate_input.buyer_identity_available
            or (
                gate_input.m5_buyers >= 500
                and gate_input.buyer_breadth_ratio >= 0.70
            )
        )
    )
    if (
        not strong_near_floor_exception
        and not elite_twenty_k_grad_exception
        and not elite_continuation_near_floor_exception
        and not elite_near_floor_participation_exception
        and not near_floor_participation_exception
    ):
        return False, context
    if strong_near_floor_exception:
        policy = "near_floor_exception"
    elif elite_twenty_k_grad_exception:
        policy = "elite_twenty_k_grad_exception"
    elif elite_continuation_near_floor_exception:
        policy = "elite_continuation_near_floor_exception"
    elif elite_near_floor_participation_exception:
        policy = "elite_near_floor_participation_exception"
    else:
        policy = "near_floor_participation_exception"
    return True, {
        **context,
        "gate_signal_liquidity_policy": policy,
        "gate_signal_volume_confirmation": round(volume_confirmation, 2),
        "gate_signal_volume_m15": round(gate_input.volume_m15, 2),
        "gate_signal_volume_acceleration": round(gate_input.volume_acceleration, 4),
        "gate_signal_m5_buys": gate_input.m5_buys,
        "gate_signal_buy_pressure_ratio": round(gate_input.buy_pressure_ratio, 4),
        "gate_signal_momentum_score": round(gate_input.momentum_score, 4),
        "gate_signal_maturity_score": round(gate_input.maturity_score, 4),
        "gate_signal_maturity_delta": round(gate_input.maturity_delta, 4),
        "gate_signal_price_change_m1": (
            round(gate_input.price_change_m1, 4)
            if gate_input.price_change_m1 is not None
            else None
        ),
    }


def evaluate_current_tape_gate(
    gate_input: HotlistCurrentTapeGateInput,
) -> tuple[bool, dict]:
    if gate_input.structure_score is None:
        phase = compute_market_phase(
            trade_venue=gate_input.trade_venue,
            liq_usd=gate_input.liq_usd,
            volume_m5=gate_input.volume_m5,
            volume_m15=gate_input.volume_m15,
            volume_m30=gate_input.volume_m30,
            m5_buys=gate_input.m5_buys,
            m5_sells=gate_input.m5_sells,
            m5_buyers=gate_input.m5_buyers,
            buy_pressure_ratio=gate_input.buy_pressure_ratio,
            buyer_identity_available=gate_input.buyer_identity_available,
            buyer_breadth_ratio=gate_input.buyer_breadth_ratio,
            volume_acceleration=gate_input.volume_acceleration,
            price_change_m5=gate_input.price_change_m5,
            age_seconds=gate_input.age_seconds,
            maturity_delta=gate_input.maturity_delta,
        )
        structure_score = float(phase.structure_score)
    else:
        structure_score = float(gate_input.structure_score)

    if gate_input.premium:
        thresholds = {
            "momentum_score": gate_input.premium_current_tape_min_momentum_score,
            "structure_score": gate_input.premium_current_tape_min_structure_score,
        }
        gate_type = "premium"
    else:
        thresholds = {
            "momentum_score": gate_input.signal_current_tape_min_momentum_score,
            "structure_score": gate_input.signal_current_tape_min_structure_score,
        }
        gate_type = "supportive"

    if gate_input.is_early_pumpswap_grad_window:
        thresholds["momentum_score"] = min(
            thresholds["momentum_score"],
            45.0 if gate_input.premium else 40.0,
        )
        thresholds["structure_score"] = min(
            thresholds["structure_score"],
            48.0 if gate_input.premium else 42.0,
        )
        volume_confirmation = max(gate_input.volume_m5, gate_input.volume_m15)
        volume_liquidity_ratio = volume_confirmation / max(gate_input.liq_usd, 1.0)
        high_liquidity_second_leg = (
            gate_input.liq_usd >= 60_000.0
            and volume_confirmation >= 65_000.0
            and gate_input.m5_buys >= 400
        )
        decisive_second_leg_tape = (
            not gate_input.premium
            and gate_input.liq_usd >= 24_000.0
            and volume_confirmation >= 50_000.0
            and (
                volume_liquidity_ratio >= 1.50
                or high_liquidity_second_leg
            )
            and (
                gate_input.m5_buys >= 450
                or high_liquidity_second_leg
            )
            and gate_input.buy_pressure_ratio >= 0.58
            and gate_input.price_change_m1 is not None
            and gate_input.price_change_m1 >= 8.0
            and 5.0 <= gate_input.price_change_m5 <= 85.0
        )
        if decisive_second_leg_tape:
            thresholds["momentum_score"] = min(thresholds["momentum_score"], 32.0)

    failures = []
    if gate_input.momentum_score < thresholds["momentum_score"]:
        failures.append("momentum_score")
    if structure_score < thresholds["structure_score"]:
        failures.append("structure_score")
    if gate_input.price_change_m1 is not None and gate_input.price_change_m1 < 0.0:
        failures.append("price_change_m1")
    if gate_input.recent_price_pullback_red_candle:
        failures.append("recent_price_red_candle")

    context = {
        "current_tape_gate": gate_type,
        "current_tape_failures": failures,
        "gate_momentum_score": round(gate_input.momentum_score, 4),
        "gate_structure_score": round(structure_score, 4),
        "gate_price_change_m1": (
            round(gate_input.price_change_m1, 4)
            if gate_input.price_change_m1 is not None
            else None
        ),
        "gate_min_momentum_score": round(thresholds["momentum_score"], 4),
        "gate_min_structure_score": round(thresholds["structure_score"], 4),
        "gate_recent_price_pullback_pct": (
            round(gate_input.recent_price_pullback_pct, 4)
            if gate_input.recent_price_pullback_pct is not None
            else None
        ),
        "gate_recent_price_last_tick_change_pct": (
            round(gate_input.recent_price_last_tick_change_pct, 4)
            if gate_input.recent_price_last_tick_change_pct is not None
            else None
        ),
        "gate_recent_price_window_seconds": (
            round(gate_input.recent_price_window_seconds, 4)
            if gate_input.recent_price_window_seconds is not None
            else None
        ),
        "gate_recent_price_samples": gate_input.recent_price_samples,
    }
    return len(failures) == 0, context
