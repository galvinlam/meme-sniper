from src.services.hotlist_store import HotlistLifecycleState
from src.services.pumpswap_state_machine import (
    PumpSwapStateTransitionInput,
    evaluate_pumpswap_active_transition,
    evaluate_pumpswap_retreat_transition,
)


def test_active_transition_enters_ready_to_fire_when_trigger_exists():
    decision = evaluate_pumpswap_active_transition(
        PumpSwapStateTransitionInput(
            current_state="armed",
            signal_stage="arming",
            recommended_lane="developing_continuation",
            recommended_stage="confirmed",
            should_fire=True,
            trigger_path="arming_reacceleration_promotion",
        )
    )

    assert decision.next_state == HotlistLifecycleState.READY_TO_FIRE.value
    assert decision.reason == "ready_to_fire:arming_reacceleration_promotion"


def test_active_transition_arms_when_lane_is_confirmed_without_trigger():
    decision = evaluate_pumpswap_active_transition(
        PumpSwapStateTransitionInput(
            current_state="screening",
            signal_stage="arming",
            recommended_lane="runner_continuation",
            recommended_stage="confirmed",
            should_fire=True,
        )
    )

    assert decision.next_state == HotlistLifecycleState.ARMED.value
    assert decision.reason == "armed:runner_continuation"


def test_active_transition_does_not_demote_armed_grad_back_to_warmup():
    decision = evaluate_pumpswap_active_transition(
        PumpSwapStateTransitionInput(
            current_state="armed",
            signal_stage="arming",
            recommended_lane="developing_continuation",
            recommended_stage="confirmed",
            should_fire=False,
            warmup_active=True,
        )
    )

    assert decision.next_state == HotlistLifecycleState.ARMED.value
    assert decision.reason == "armed:developing_continuation"


def test_retreat_transition_retracts_to_screening_on_trend_reversal_without_keepalive():
    decision = evaluate_pumpswap_retreat_transition(
        PumpSwapStateTransitionInput(
            current_state="armed",
            signal_stage="arming",
            recommended_lane="developing_continuation",
            recommended_stage="confirmed",
            should_fire=False,
            trend_reversal=True,
            keepalive_passed=False,
        )
    )

    assert decision.next_state == HotlistLifecycleState.SCREENING.value
    assert decision.reason == "screening:trend_reversal:developing_continuation"


def test_retreat_transition_stays_armed_when_keepalive_is_present():
    decision = evaluate_pumpswap_retreat_transition(
        PumpSwapStateTransitionInput(
            current_state="armed",
            signal_stage="arming",
            recommended_lane="developing_continuation",
            recommended_stage="confirmed",
            should_fire=False,
            trend_reversal=True,
            keepalive_passed=True,
        )
    )

    assert decision.next_state == HotlistLifecycleState.ARMED.value
    assert decision.reason == "armed:developing_continuation"
