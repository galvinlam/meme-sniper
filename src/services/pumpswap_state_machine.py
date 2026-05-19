from dataclasses import dataclass, field
from typing import Optional

from src.services.hotlist_store import HotlistLifecycleState


@dataclass(frozen=True)
class PumpSwapStateTransitionInput:
    current_state: str
    signal_stage: str
    recommended_lane: str
    recommended_stage: str
    should_fire: bool
    trigger_path: Optional[str] = None
    keepalive_passed: bool = False
    trend_reversal: bool = False
    max_cycles_reached: bool = False
    warmup_active: bool = False


@dataclass(frozen=True)
class PumpSwapStateTransitionDecision:
    next_state: str
    reason: str
    evidence: dict = field(default_factory=dict)


def evaluate_pumpswap_active_transition(
    transition_input: PumpSwapStateTransitionInput,
) -> PumpSwapStateTransitionDecision:
    lane = str(transition_input.recommended_lane or "monitor")
    signal_stage = str(transition_input.signal_stage or "screening")
    recommended_stage = str(transition_input.recommended_stage or "screening")

    if transition_input.trigger_path:
        return PumpSwapStateTransitionDecision(
            next_state=HotlistLifecycleState.READY_TO_FIRE.value,
            reason=f"ready_to_fire:{transition_input.trigger_path}",
            evidence={
                "recommended_lane": lane,
                "recommended_stage": recommended_stage,
                "trigger_path": transition_input.trigger_path,
            },
        )

    if (
        signal_stage in {"arming", "confirmed"}
        or recommended_stage == "confirmed"
        or transition_input.should_fire
        or transition_input.keepalive_passed
    ):
        reason = f"armed:{lane}"
        if transition_input.keepalive_passed and lane == "monitor":
            reason = "armed:keepalive"
        return PumpSwapStateTransitionDecision(
            next_state=HotlistLifecycleState.ARMED.value,
            reason=reason,
            evidence={
                "recommended_lane": lane,
                "recommended_stage": recommended_stage,
                "signal_stage": signal_stage,
                "should_fire": bool(transition_input.should_fire),
            },
        )

    if transition_input.warmup_active:
        return PumpSwapStateTransitionDecision(
            next_state=HotlistLifecycleState.LAUNCH_WARMUP.value,
            reason="warmup_detected",
            evidence={"recommended_lane": lane},
        )

    return PumpSwapStateTransitionDecision(
        next_state=HotlistLifecycleState.SCREENING.value,
        reason=f"screening:{lane}",
        evidence={
            "recommended_lane": lane,
            "recommended_stage": recommended_stage,
            "signal_stage": signal_stage,
        },
    )


def evaluate_pumpswap_retreat_transition(
    transition_input: PumpSwapStateTransitionInput,
) -> PumpSwapStateTransitionDecision:
    lane = str(transition_input.recommended_lane or "monitor")
    if transition_input.max_cycles_reached:
        return PumpSwapStateTransitionDecision(
            next_state=HotlistLifecycleState.COLD.value,
            reason="cold:max_cycles_reached",
            evidence={"recommended_lane": lane},
        )
    if transition_input.keepalive_passed:
        return PumpSwapStateTransitionDecision(
            next_state=HotlistLifecycleState.ARMED.value,
            reason=f"armed:{lane if lane != 'monitor' else 'keepalive'}",
            evidence={"recommended_lane": lane},
        )
    if transition_input.trend_reversal:
        return PumpSwapStateTransitionDecision(
            next_state=HotlistLifecycleState.SCREENING.value,
            reason=f"screening:trend_reversal:{lane}",
            evidence={"recommended_lane": lane},
        )
    return PumpSwapStateTransitionDecision(
        next_state=HotlistLifecycleState.SCREENING.value,
        reason=f"screening:{lane}",
        evidence={"recommended_lane": lane},
    )
