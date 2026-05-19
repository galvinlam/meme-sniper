from src.services.screening_lane_policies import (
    RaydiumDirectPolicyEvaluator,
    RaydiumDirectPolicyInput,
)


def _base_raydium_input(**overrides) -> RaydiumDirectPolicyInput:
    values = {
        "liq_usd": 100_000.0,
        "volume_m5": 24_000.0,
        "volume_m15": 52_000.0,
        "m5_buys": 135,
        "m5_sells": 45,
        "buy_pressure_ratio": 0.75,
        "momentum_score": 58.0,
        "maturity_score": 42.0,
        "price_change_m5": 6.0,
        "price_change_m1": 0.4,
        "liq_hold_streak": 9,
        "liq_fade_streak": 0,
        "lower_high_streak": 0,
        "passes_current_tape": True,
        "current_tape_failures": [],
    }
    values.update(overrides)
    return RaydiumDirectPolicyInput(**values)


def test_raydium_direct_policy_accepts_high_liq_participation_runner():
    decision = RaydiumDirectPolicyEvaluator().evaluate_momentum(_base_raydium_input())

    assert decision.passes is True
    assert decision.lane == "raydium_direct_runner"
    assert decision.trigger_path == "raydium_direct_runner"
    assert decision.failures == []


def test_raydium_direct_policy_accepts_4xqb_high_liq_slow_runner_shape():
    decision = RaydiumDirectPolicyEvaluator().evaluate_momentum(
        _base_raydium_input(
            liq_usd=90_197.03,
            volume_m5=17_097.95,
            volume_m15=51_293.85,
            m5_buys=131,
            m5_sells=49,
            buy_pressure_ratio=0.7278,
            momentum_score=51.0317,
            maturity_score=37.2362,
            price_change_m5=7.99,
            price_change_m1=2.1701,
            liq_hold_streak=19,
        )
    )

    assert decision.passes is True
    assert decision.lane == "raydium_direct_runner"
    assert decision.failures == []
    assert decision.evidence["gate_volume_confirmation"] == 51_293.85
    assert decision.evidence["gate_total_trades"] == 180


def test_raydium_direct_policy_accepts_early_tradeable_runner_shape():
    decision = RaydiumDirectPolicyEvaluator().evaluate_momentum(
        _base_raydium_input(
            age_seconds=85.0,
            liq_usd=118_600.0,
            volume_m5=59_500.0,
            volume_m15=68_400.0,
            m5_buys=95,
            m5_sells=22,
            buy_pressure_ratio=0.812,
            momentum_score=55.0,
            maturity_score=38.0,
            price_change_m5=9.2,
            price_change_m1=1.1,
            liq_hold_streak=2,
        )
    )

    assert decision.passes is True
    assert decision.evidence["gate_raydium_direct_policy_shape"] == "early_tradeable_runner"
    assert decision.failures == []


def test_raydium_direct_policy_keeps_current_tape_failures_blocking():
    decision = RaydiumDirectPolicyEvaluator().evaluate_momentum(
        _base_raydium_input(
            passes_current_tape=False,
            current_tape_failures=["structure_score"],
        )
    )

    assert decision.passes is False
    assert decision.failures == ["structure_score"]
    assert decision.evidence["signal_strategy_failures"] == ["structure_score"]


def test_raydium_direct_policy_blocks_low_liquidity_and_negative_m1():
    decision = RaydiumDirectPolicyEvaluator().evaluate_momentum(
        _base_raydium_input(
            liq_usd=50_000.0,
            price_change_m1=-1.2,
        )
    )

    assert decision.passes is False
    assert "liq_usd" in decision.failures
    assert "price_change_m1" in decision.failures
