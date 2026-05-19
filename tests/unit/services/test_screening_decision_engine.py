from src.services.screening_decision_engine import (
    ScreeningDecisionEngine,
    ScreeningGateSnapshot,
)


def _base_snapshot(**overrides) -> ScreeningGateSnapshot:
    values = {
        "is_signaled": False,
        "is_arming_stage": False,
        "direct_pool_signal_allowed": True,
        "passes_signal_liquidity_gate": True,
        "passes_signal_sample_gates": True,
        "passes_signal_current_tape_gate": True,
        "passes_slow_continuation_timing_gate": True,
        "passes_signal_maturity_gate": True,
        "passes_broad_continuation_gate": False,
        "passes_broad_sponsorship_gate": False,
        "passes_early_breakout_gate": False,
        "passes_tradeable_arming_promotion_gate": False,
        "passes_blowoff_chase_gate": True,
        "passes_sellability_gate": True,
        "passes_signal_cycle_gate": True,
        "early_pumpswap_grad_window": False,
        "conviction": 80.0,
        "signal_threshold": 75.0,
        "broad_continuation_signal_threshold": 74.0,
        "broad_sponsorship_signal_threshold": 68.0,
        "no_context_persistence_threshold": 68.0,
        "passes_momentum_signal_gate": True,
        "ascending_m1_volume_fast_track": False,
        "blocks_extended_standard_continuation_entry": False,
        "passes_live_recovery_gate": False,
        "is_pumpswap_grad": False,
        "pumpswap_model_should_fire": False,
        "pumpswap_model_allows_arming_promotion": False,
        "pumpswap_model_hard_veto": False,
        "is_no_context_pump_grad": False,
        "passes_no_context_persistence_signal_gate": False,
        "passes_no_context_persistence_trigger": False,
        "passes_tradeable_direct_signal_gate": True,
        "direct_trigger_path": None,
        "promotion_trigger_path": None,
        "lane": None,
        "evidence": {},
    }
    values.update(overrides)
    return ScreeningGateSnapshot(**values)


def test_engine_preserves_pumpswap_arming_promotion_trigger():
    decision = ScreeningDecisionEngine().evaluate(
        _base_snapshot(
            early_pumpswap_grad_window=True,
            is_pumpswap_grad=True,
            passes_signal_maturity_gate=False,
            passes_signal_cycle_gate=False,
            passes_tradeable_arming_promotion_gate=True,
            pumpswap_model_allows_arming_promotion=True,
            promotion_trigger_path="arming_pre_spike_fast_momentum",
            lane="pre_spike_fast_momentum",
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "arming_pre_spike_fast_momentum"
    assert decision.lane == "pre_spike_fast_momentum"
    assert decision.blocked_reason is None


def test_engine_preserves_raydium_direct_runner_trigger_below_generic_threshold():
    decision = ScreeningDecisionEngine().evaluate(
        _base_snapshot(
            conviction=68.0,
            signal_threshold=75.0,
            broad_sponsorship_signal_threshold=68.0,
            direct_trigger_path="raydium_direct_runner",
            lane="raydium_direct_runner",
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "raydium_direct_runner"
    assert decision.lane == "raydium_direct_runner"


def test_engine_preserves_raydium_direct_early_runner_trigger_below_generic_threshold():
    decision = ScreeningDecisionEngine().evaluate(
        _base_snapshot(
            conviction=68.0,
            signal_threshold=75.0,
            broad_sponsorship_signal_threshold=68.0,
            direct_trigger_path="raydium_direct_early_tradeable_runner",
            lane="raydium_direct_early_tradeable_runner",
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "raydium_direct_early_tradeable_runner"
    assert decision.lane == "raydium_direct_early_tradeable_runner"


def test_engine_blocks_raydium_direct_runner_when_current_tape_fails():
    decision = ScreeningDecisionEngine().evaluate(
        _base_snapshot(
            conviction=68.0,
            signal_threshold=75.0,
            broad_sponsorship_signal_threshold=68.0,
            passes_signal_current_tape_gate=False,
            direct_trigger_path="raydium_direct_runner",
            lane="raydium_direct_runner",
            evidence={"current_tape_failures": ["momentum_score"]},
        )
    )

    assert decision.should_fire is False
    assert decision.trigger_path is None
    assert decision.blocked_reason == "trade_signal_blocked_current_tape_gate"
    assert decision.evidence["current_tape_failures"] == ["momentum_score"]
