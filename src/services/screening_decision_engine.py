from dataclasses import dataclass, field
from typing import Optional

from src.services.hotlist_ready_to_fire_state_machine import (
    HotlistReadyToFireInput,
    evaluate_hotlist_ready_to_fire,
)


@dataclass(frozen=True)
class ScreeningGateSnapshot:
    is_signaled: bool
    is_arming_stage: bool
    direct_pool_signal_allowed: bool
    passes_signal_liquidity_gate: bool
    passes_signal_sample_gates: bool
    passes_signal_current_tape_gate: bool
    passes_slow_continuation_timing_gate: bool
    passes_signal_maturity_gate: bool
    passes_broad_continuation_gate: bool
    passes_broad_sponsorship_gate: bool
    passes_early_breakout_gate: bool
    passes_tradeable_arming_promotion_gate: bool
    passes_blowoff_chase_gate: bool
    passes_sellability_gate: bool
    passes_signal_cycle_gate: bool
    early_pumpswap_grad_window: bool
    conviction: float
    signal_threshold: float
    broad_continuation_signal_threshold: float
    broad_sponsorship_signal_threshold: float
    no_context_persistence_threshold: float
    passes_momentum_signal_gate: bool
    ascending_m1_volume_fast_track: bool
    blocks_extended_standard_continuation_entry: bool
    passes_live_recovery_gate: bool
    is_pumpswap_grad: bool
    pumpswap_model_should_fire: bool
    pumpswap_model_allows_arming_promotion: bool
    pumpswap_model_hard_veto: bool
    is_no_context_pump_grad: bool
    passes_no_context_persistence_signal_gate: bool
    passes_no_context_persistence_trigger: bool
    passes_tradeable_direct_signal_gate: bool
    direct_trigger_path: Optional[str] = None
    promotion_trigger_path: Optional[str] = None
    lane: Optional[str] = None
    evidence: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ScreeningDecision:
    should_fire: bool
    trigger_path: Optional[str] = None
    blocked_reason: Optional[str] = None
    lane: Optional[str] = None
    evidence: dict = field(default_factory=dict)


class ScreeningDecisionEngine:
    """Single final-fire boundary for hotlist screening decisions."""

    def evaluate(self, snapshot: ScreeningGateSnapshot) -> ScreeningDecision:
        ready_decision = evaluate_hotlist_ready_to_fire(
            HotlistReadyToFireInput(
                is_signaled=snapshot.is_signaled,
                is_arming_stage=snapshot.is_arming_stage,
                direct_pool_signal_allowed=snapshot.direct_pool_signal_allowed,
                passes_signal_liquidity_gate=snapshot.passes_signal_liquidity_gate,
                passes_signal_sample_gates=snapshot.passes_signal_sample_gates,
                passes_signal_current_tape_gate=snapshot.passes_signal_current_tape_gate,
                passes_slow_continuation_timing_gate=(
                    snapshot.passes_slow_continuation_timing_gate
                ),
                passes_signal_maturity_gate=snapshot.passes_signal_maturity_gate,
                passes_broad_continuation_gate=snapshot.passes_broad_continuation_gate,
                passes_broad_sponsorship_gate=snapshot.passes_broad_sponsorship_gate,
                passes_early_breakout_gate=snapshot.passes_early_breakout_gate,
                passes_tradeable_arming_promotion_gate=(
                    snapshot.passes_tradeable_arming_promotion_gate
                ),
                passes_blowoff_chase_gate=snapshot.passes_blowoff_chase_gate,
                passes_sellability_gate=snapshot.passes_sellability_gate,
                passes_signal_cycle_gate=snapshot.passes_signal_cycle_gate,
                early_pumpswap_grad_window=snapshot.early_pumpswap_grad_window,
                conviction=snapshot.conviction,
                signal_threshold=snapshot.signal_threshold,
                broad_continuation_signal_threshold=(
                    snapshot.broad_continuation_signal_threshold
                ),
                broad_sponsorship_signal_threshold=(
                    snapshot.broad_sponsorship_signal_threshold
                ),
                no_context_persistence_threshold=snapshot.no_context_persistence_threshold,
                passes_momentum_signal_gate=snapshot.passes_momentum_signal_gate,
                ascending_m1_volume_fast_track=snapshot.ascending_m1_volume_fast_track,
                blocks_extended_standard_continuation_entry=(
                    snapshot.blocks_extended_standard_continuation_entry
                ),
                passes_live_recovery_gate=snapshot.passes_live_recovery_gate,
                is_pumpswap_grad=snapshot.is_pumpswap_grad,
                pumpswap_model_should_fire=snapshot.pumpswap_model_should_fire,
                pumpswap_model_allows_arming_promotion=(
                    snapshot.pumpswap_model_allows_arming_promotion
                ),
                pumpswap_model_hard_veto=snapshot.pumpswap_model_hard_veto,
                is_no_context_pump_grad=snapshot.is_no_context_pump_grad,
                passes_no_context_persistence_signal_gate=(
                    snapshot.passes_no_context_persistence_signal_gate
                ),
                passes_no_context_persistence_trigger=(
                    snapshot.passes_no_context_persistence_trigger
                ),
                passes_tradeable_direct_signal_gate=(
                    snapshot.passes_tradeable_direct_signal_gate
                ),
                direct_trigger_path=snapshot.direct_trigger_path,
                promotion_trigger_path=snapshot.promotion_trigger_path,
            )
        )
        return ScreeningDecision(
            should_fire=ready_decision.should_fire,
            trigger_path=ready_decision.trigger_path,
            blocked_reason=ready_decision.blocked_reason,
            lane=snapshot.lane,
            evidence=dict(snapshot.evidence or {}),
        )
