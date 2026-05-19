from src.services.hotlist_state_machine import (
    HotlistStateTransitionInput,
    evaluate_hotlist_active_transition,
    evaluate_hotlist_retreat_transition,
)


def test_dormant_entry_stays_in_screening_even_if_signal_stage_is_arming():
    decision = evaluate_hotlist_active_transition(
        HotlistStateTransitionInput(
            current_state="screening",
            status="dormant",
            signal_stage="arming",
            cycle_count=6,
            latest_conviction=46.0,
            latest_tradeability_score=71.0,
        )
    )

    assert decision.next_state == "screening"
    assert decision.reason == "screening:dormant"


def test_retreat_transition_marks_generic_trend_reversal_as_screening():
    decision = evaluate_hotlist_retreat_transition(
        HotlistStateTransitionInput(
            current_state="armed",
            status="dormant",
            signal_stage="screening",
            trend_reversal=True,
        )
    )

    assert decision.next_state == "screening"
    assert decision.reason == "screening:trend_reversal:monitor"
