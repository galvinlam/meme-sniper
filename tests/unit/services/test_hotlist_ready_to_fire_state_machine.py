from src.services.hotlist_ready_to_fire_state_machine import (
    HotlistReadyToFireInput,
    evaluate_hotlist_ready_to_fire,
)


def _base_input(**overrides) -> HotlistReadyToFireInput:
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
        "broad_continuation_signal_threshold": 80.0,
        "broad_sponsorship_signal_threshold": 78.0,
        "no_context_persistence_threshold": 72.0,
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
    }
    values.update(overrides)
    return HotlistReadyToFireInput(**values)


def test_selects_arming_promotion_trigger_when_tradeability_promotion_passes():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            early_pumpswap_grad_window=True,
            is_pumpswap_grad=True,
            passes_signal_maturity_gate=False,
            passes_signal_cycle_gate=False,
            passes_tradeable_arming_promotion_gate=True,
            pumpswap_model_allows_arming_promotion=True,
            promotion_trigger_path="arming_tradeable_spike_promotion",
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "arming_tradeable_spike_promotion"
    assert decision.blocked_reason is None


def test_selects_no_context_persistence_trigger_for_non_pumpswap_path():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            conviction=73.0,
            is_no_context_pump_grad=True,
            is_pumpswap_grad=False,
            passes_no_context_persistence_signal_gate=True,
            passes_no_context_persistence_trigger=True,
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "no_context_persistence"


def test_selects_raydium_direct_runner_below_generic_signal_threshold():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            conviction=68.0,
            signal_threshold=75.0,
            broad_sponsorship_signal_threshold=68.0,
            passes_signal_maturity_gate=True,
            passes_momentum_signal_gate=True,
            passes_tradeable_direct_signal_gate=True,
            direct_trigger_path="raydium_direct_runner",
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "raydium_direct_runner"


def test_selects_raydium_direct_early_runner_below_generic_signal_threshold():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            conviction=68.0,
            signal_threshold=75.0,
            broad_sponsorship_signal_threshold=68.0,
            passes_signal_maturity_gate=True,
            passes_momentum_signal_gate=True,
            passes_tradeable_direct_signal_gate=True,
            direct_trigger_path="raydium_direct_early_tradeable_runner",
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "raydium_direct_early_tradeable_runner"


def test_demotes_live_recovery_when_tradeability_direct_gate_fails():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            passes_signal_maturity_gate=False,
            passes_signal_cycle_gate=False,
            early_pumpswap_grad_window=True,
            passes_live_recovery_gate=True,
            passes_tradeable_direct_signal_gate=False,
        )
    )

    assert decision.should_fire is False
    assert decision.trigger_path is None
    assert decision.blocked_reason == "trade_signal_demoted_to_arming_tradeability_gate"


def test_reports_liquidity_gate_as_first_high_conviction_blocker():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            passes_signal_liquidity_gate=False,
        )
    )

    assert decision.should_fire is False
    assert decision.blocked_reason == "trade_signal_blocked_liquidity_gate"


def test_reports_momentum_gate_after_core_safety_gates_pass():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            passes_momentum_signal_gate=False,
            conviction=76.0,
        )
    )

    assert decision.should_fire is False
    assert decision.blocked_reason == "trade_signal_blocked_momentum_gate"


def test_blocks_pumpswap_fire_when_shared_model_has_hard_veto():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            is_pumpswap_grad=True,
            early_pumpswap_grad_window=True,
            conviction=80.0,
            passes_early_breakout_gate=True,
            pumpswap_model_hard_veto=True,
        )
    )

    assert decision.should_fire is False
    assert decision.trigger_path is None
    assert decision.blocked_reason == "trade_signal_blocked_pumpswap_model_veto"


def test_blocks_non_promotion_pumpswap_fire_when_shared_model_has_not_confirmed():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            is_pumpswap_grad=True,
            early_pumpswap_grad_window=True,
            conviction=80.0,
            passes_signal_maturity_gate=False,
            passes_early_breakout_gate=True,
            passes_tradeable_arming_promotion_gate=False,
            passes_momentum_signal_gate=True,
            pumpswap_model_should_fire=False,
        )
    )

    assert decision.should_fire is False
    assert decision.trigger_path is None
    assert decision.blocked_reason == "trade_signal_blocked_pumpswap_model_alignment"


def test_allows_pumpswap_arming_promotion_when_model_allows_arming_but_not_fire_yet():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            is_pumpswap_grad=True,
            early_pumpswap_grad_window=True,
            conviction=80.0,
            passes_signal_maturity_gate=False,
            passes_signal_cycle_gate=False,
            passes_tradeable_arming_promotion_gate=True,
            pumpswap_model_should_fire=False,
            pumpswap_model_allows_arming_promotion=True,
            promotion_trigger_path="arming_pre_spike_fast_momentum",
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "arming_pre_spike_fast_momentum"


def test_pumpswap_direct_fire_uses_canonical_direct_trigger_path():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            is_pumpswap_grad=True,
            early_pumpswap_grad_window=True,
            passes_signal_maturity_gate=False,
            passes_signal_cycle_gate=False,
            passes_early_breakout_gate=True,
            pumpswap_model_should_fire=True,
            direct_trigger_path="direct_pre_spike_fast_momentum",
        )
    )

    assert decision.should_fire is True
    assert decision.trigger_path == "direct_pre_spike_fast_momentum"


def test_pumpswap_legacy_fire_paths_do_not_bypass_canonical_trigger_path():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            is_pumpswap_grad=True,
            early_pumpswap_grad_window=True,
            passes_signal_maturity_gate=False,
            passes_signal_cycle_gate=False,
            passes_early_breakout_gate=True,
            pumpswap_model_should_fire=True,
            direct_trigger_path=None,
        )
    )

    assert decision.should_fire is False
    assert decision.trigger_path is None


def test_blocks_early_breakout_when_extension_policy_marks_entry_as_spent():
    decision = evaluate_hotlist_ready_to_fire(
        _base_input(
            is_pumpswap_grad=True,
            early_pumpswap_grad_window=True,
            passes_signal_maturity_gate=False,
            passes_early_breakout_gate=True,
            blocks_extended_standard_continuation_entry=True,
            pumpswap_model_should_fire=True,
        )
    )

    assert decision.should_fire is False
    assert decision.trigger_path is None


def test_all_fire_paths_require_generic_current_tape_gate():
    fireable_inputs = [
        _base_input(
            early_pumpswap_grad_window=True,
            conviction=80.0,
            passes_momentum_signal_gate=True,
            ascending_m1_volume_fast_track=True,
            passes_signal_cycle_gate=True,
            passes_signal_maturity_gate=True,
            is_pumpswap_grad=False,
        ),
        _base_input(
            early_pumpswap_grad_window=True,
            passes_signal_maturity_gate=False,
            passes_signal_cycle_gate=False,
            passes_tradeable_arming_promotion_gate=True,
            promotion_trigger_path="arming_tradeable_spike_promotion",
            is_pumpswap_grad=False,
        ),
        _base_input(
            early_pumpswap_grad_window=True,
            conviction=80.0,
            passes_momentum_signal_gate=True,
            is_pumpswap_grad=False,
        ),
        _base_input(
            early_pumpswap_grad_window=True,
            passes_signal_maturity_gate=True,
            passes_signal_cycle_gate=True,
            passes_live_recovery_gate=True,
            passes_tradeable_direct_signal_gate=True,
            is_pumpswap_grad=False,
        ),
        _base_input(
            conviction=80.0,
            is_no_context_pump_grad=True,
            passes_no_context_persistence_signal_gate=True,
            passes_no_context_persistence_trigger=True,
            passes_momentum_signal_gate=True,
            is_pumpswap_grad=False,
        ),
        _base_input(
            passes_broad_continuation_gate=True,
            conviction=80.0,
            is_pumpswap_grad=False,
        ),
        _base_input(
            passes_broad_sponsorship_gate=True,
            conviction=78.0,
            is_pumpswap_grad=False,
        ),
        _base_input(
            passes_signal_maturity_gate=False,
            passes_early_breakout_gate=True,
            passes_signal_cycle_gate=False,
            is_pumpswap_grad=False,
        ),
        _base_input(
            conviction=80.0,
            passes_momentum_signal_gate=True,
            passes_tradeable_direct_signal_gate=True,
            is_pumpswap_grad=False,
        ),
    ]

    for ready_input in fireable_inputs:
        decision = evaluate_hotlist_ready_to_fire(ready_input)
        assert decision.should_fire is True

        blocked = evaluate_hotlist_ready_to_fire(
            HotlistReadyToFireInput(
                **{**ready_input.__dict__, "passes_signal_current_tape_gate": False}
            )
        )
        assert blocked.should_fire is False
        assert blocked.trigger_path is None
