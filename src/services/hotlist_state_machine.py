from dataclasses import dataclass, field
from typing import Optional

DETECTED = "detected"
LAUNCH_WARMUP = "launch_warmup"
SCREENING = "screening"
ARMED = "armed"
READY_TO_FIRE = "ready_to_fire"
SIGNALED = "signaled"
REENTRY_WATCH = "reentry_watch"
COLD = "cold"
EXPIRED = "expired"
DISCARDED = "discarded"

ACTIVE_STATUS = "active"
DORMANT_STATUS = "dormant"
COLD_STATUS = "cold"
SIGNAL_TRACKING_STATUS = "signal_tracking"
SIGNALED_STATUS = "signaled"
EXPIRED_STATUS = "expired"
DISCARDED_STATUS = "discarded"


@dataclass(frozen=True)
class HotlistStateTransitionInput:
    current_state: str
    status: str
    signal_stage: str
    cycle_count: int = 0
    latest_conviction: float = 0.0
    latest_tradeability_score: float = 0.0
    warmup_active: bool = False
    reentry_signal_count: int = 0
    trigger_path: Optional[str] = None
    keepalive_passed: bool = False
    trend_reversal: bool = False
    max_cycles_reached: bool = False


@dataclass(frozen=True)
class HotlistStateTransitionDecision:
    next_state: str
    reason: str
    evidence: dict = field(default_factory=dict)


def _normalize_status(status: str) -> str:
    return str(status or ACTIVE_STATUS)


def evaluate_hotlist_active_transition(
    transition_input: HotlistStateTransitionInput,
) -> HotlistStateTransitionDecision:
    current_state = str(transition_input.current_state or "")
    status = _normalize_status(transition_input.status)
    signal_stage = str(transition_input.signal_stage or "screening")

    if status == EXPIRED_STATUS:
        return HotlistStateTransitionDecision(
            next_state=EXPIRED,
            reason="expired",
        )
    if status == DISCARDED_STATUS:
        return HotlistStateTransitionDecision(
            next_state=DISCARDED,
            reason="discarded",
        )
    if status == COLD_STATUS:
        return HotlistStateTransitionDecision(
            next_state=COLD,
            reason="cold",
        )
    if status in {SIGNAL_TRACKING_STATUS, SIGNALED_STATUS}:
        next_state = (
            REENTRY_WATCH
            if int(transition_input.reentry_signal_count or 0) > 0
            else SIGNALED
        )
        return HotlistStateTransitionDecision(
            next_state=next_state,
            reason="signal_emitted",
        )
    if transition_input.warmup_active:
        return HotlistStateTransitionDecision(
            next_state=LAUNCH_WARMUP,
            reason="warmup_detected",
        )
    if status == DORMANT_STATUS:
        return HotlistStateTransitionDecision(
            next_state=SCREENING,
            reason="screening:dormant",
        )
    if transition_input.trigger_path:
        return HotlistStateTransitionDecision(
            next_state=READY_TO_FIRE,
            reason=f"ready_to_fire:{transition_input.trigger_path}",
            evidence={"trigger_path": transition_input.trigger_path},
        )
    if signal_stage in {"arming", "confirmed"} or transition_input.keepalive_passed:
        reason = (
            "armed:keepalive"
            if transition_input.keepalive_passed and signal_stage == "screening"
            else "arming_started"
        )
        if current_state == LAUNCH_WARMUP:
            reason = "market_data_ready"
        return HotlistStateTransitionDecision(
            next_state=ARMED,
            reason=reason,
            evidence={"signal_stage": signal_stage},
        )
    if (
        int(transition_input.cycle_count or 0) <= 1
        and float(transition_input.latest_conviction or 0.0) <= 0.0
        and float(transition_input.latest_tradeability_score or 0.0) <= 0.0
    ):
        return HotlistStateTransitionDecision(
            next_state=DETECTED,
            reason="detected",
        )
    if current_state == LAUNCH_WARMUP:
        return HotlistStateTransitionDecision(
            next_state=SCREENING,
            reason="market_data_ready",
        )
    if current_state == DETECTED:
        return HotlistStateTransitionDecision(
            next_state=SCREENING,
            reason="screening_started",
        )
    return HotlistStateTransitionDecision(
        next_state=SCREENING,
        reason="screening",
    )


def evaluate_hotlist_retreat_transition(
    transition_input: HotlistStateTransitionInput,
) -> HotlistStateTransitionDecision:
    signal_stage = str(transition_input.signal_stage or "screening")
    if transition_input.max_cycles_reached:
        return HotlistStateTransitionDecision(
            next_state=COLD,
            reason="cold:max_cycles_reached",
        )
    if transition_input.keepalive_passed:
        return HotlistStateTransitionDecision(
            next_state=ARMED,
            reason=(
                "armed:keepalive"
                if signal_stage == "screening"
                else "arming_started"
            ),
            evidence={"signal_stage": signal_stage},
        )
    if transition_input.trend_reversal:
        return HotlistStateTransitionDecision(
            next_state=SCREENING,
            reason="screening:trend_reversal:monitor",
        )
    return evaluate_hotlist_active_transition(transition_input)
