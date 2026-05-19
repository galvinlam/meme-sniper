from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class LanePolicyDecision:
    passes: bool
    lane: str
    action: str
    trigger_path: Optional[str]
    failures: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RaydiumDirectPolicyInput:
    liq_usd: float
    volume_m5: float
    volume_m15: float
    m5_buys: int
    m5_sells: int
    buy_pressure_ratio: float
    momentum_score: float
    maturity_score: float
    price_change_m5: float
    price_change_m1: Optional[float]
    liq_hold_streak: int
    liq_fade_streak: int
    lower_high_streak: int
    passes_current_tape: bool
    current_tape_failures: list[str] = field(default_factory=list)
    age_seconds: Optional[float] = None
    tape_fresh: bool = True
    market_data_source: Optional[str] = None


class RaydiumDirectPolicyEvaluator:
    """Raydium direct high-liquidity runner policy."""

    lane = "raydium_direct_runner"

    def evaluate_momentum(
        self,
        policy_input: RaydiumDirectPolicyInput,
    ) -> LanePolicyDecision:
        volume_confirmation = max(policy_input.volume_m5, policy_input.volume_m15)
        total_trades = max(0, policy_input.m5_buys + policy_input.m5_sells)
        failures = list(policy_input.current_tape_failures or [])
        age_seconds = policy_input.age_seconds
        early_tradeable_runner = (
            age_seconds is not None
            and 60.0 <= age_seconds <= 180.0
            and policy_input.tape_fresh
            and policy_input.liq_usd >= 75_000.0
            and volume_confirmation >= 40_000.0
            and policy_input.m5_buys >= 50
            and total_trades >= 90
            and policy_input.buy_pressure_ratio >= 0.70
            and policy_input.momentum_score >= 50.0
            and policy_input.maturity_score >= 35.0
            and 1.0 <= policy_input.price_change_m5 <= 18.0
            and (
                policy_input.price_change_m1 is None
                or policy_input.price_change_m1 >= 0.0
            )
            and policy_input.liq_hold_streak >= 1
            and policy_input.liq_fade_streak <= 0
            and policy_input.lower_high_streak <= 0
        )
        policy_shape = (
            "early_tradeable_runner" if early_tradeable_runner else "steady_runner"
        )

        if not early_tradeable_runner:
            if policy_input.liq_usd < 75_000.0:
                failures.append("liq_usd")
            if volume_confirmation < 45_000.0:
                failures.append("volume_confirmation")
            if policy_input.m5_buys < 100:
                failures.append("m5_buys")
            if total_trades < 160:
                failures.append("total_trades")
            if policy_input.buy_pressure_ratio < 0.68:
                failures.append("buy_pressure_ratio")
            if policy_input.momentum_score < 50.0:
                failures.append("momentum_score")
            if policy_input.maturity_score < 35.0:
                failures.append("maturity_score")
            if policy_input.price_change_m5 < 1.0 or policy_input.price_change_m5 > 14.0:
                failures.append("price_change_m5")
            if (
                policy_input.price_change_m1 is not None
                and policy_input.price_change_m1 < -1.0
            ):
                failures.append("price_change_m1")
            if policy_input.liq_hold_streak < 8:
                failures.append("liq_hold_streak")
            if policy_input.liq_fade_streak > 0:
                failures.append("liquidity_fade")
            if policy_input.lower_high_streak > 0:
                failures.append("lower_high")

        unique_failures = []
        for failure in failures:
            if failure not in unique_failures:
                unique_failures.append(failure)

        evidence = {
            "signal_strategy_gate": self.lane,
            "signal_strategy_failures": unique_failures,
            "gate_liq_usd": round(policy_input.liq_usd, 2),
            "gate_volume_confirmation": round(volume_confirmation, 2),
            "gate_m5_buys": policy_input.m5_buys,
            "gate_total_trades": total_trades,
            "gate_buy_pressure_ratio": round(policy_input.buy_pressure_ratio, 4),
            "gate_momentum_score": round(policy_input.momentum_score, 4),
            "gate_maturity_score": round(policy_input.maturity_score, 4),
            "gate_price_change_m5": round(policy_input.price_change_m5, 4),
            "gate_price_change_m1": (
                round(policy_input.price_change_m1, 4)
                if policy_input.price_change_m1 is not None
                else None
            ),
            "gate_liq_hold_streak": policy_input.liq_hold_streak,
            "gate_liq_fade_streak": policy_input.liq_fade_streak,
            "gate_lower_high_streak": policy_input.lower_high_streak,
            "gate_raydium_direct_policy_shape": policy_shape,
            "gate_raydium_direct_age_seconds": (
                round(age_seconds, 2) if age_seconds is not None else None
            ),
            "gate_raydium_direct_tape_fresh": policy_input.tape_fresh,
            "gate_market_data_source": policy_input.market_data_source,
        }
        return LanePolicyDecision(
            passes=policy_input.passes_current_tape and len(unique_failures) == 0,
            lane=(
                "raydium_direct_early_tradeable_runner"
                if early_tradeable_runner
                else self.lane
            ),
            action="momentum",
            trigger_path=(
                "raydium_direct_early_tradeable_runner"
                if early_tradeable_runner
                else self.lane
            ),
            failures=unique_failures,
            evidence=evidence,
        )

    def tradeable_lane(self, lane: str | None = None) -> LanePolicyDecision:
        selected_lane = lane or self.lane
        return LanePolicyDecision(
            passes=True,
            lane=selected_lane,
            action="emit",
            trigger_path=selected_lane,
            failures=[],
            evidence={
                "tradeable_signal_lane": selected_lane,
                "direct_signal_action": "emit",
                "direct_trigger_path": selected_lane,
                "tradeability_failures": [],
            },
        )
