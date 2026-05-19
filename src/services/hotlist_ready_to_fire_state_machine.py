from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class HotlistReadyToFireInput:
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


@dataclass(frozen=True)
class HotlistReadyToFireDecision:
    should_fire: bool
    trigger_path: Optional[str] = None
    blocked_reason: Optional[str] = None


def _minimum_high_conviction_threshold(
    ready_input: HotlistReadyToFireInput,
) -> float:
    return min(
        ready_input.signal_threshold,
        ready_input.broad_continuation_signal_threshold,
        ready_input.broad_sponsorship_signal_threshold,
    )


def _shared_fire_prerequisites_pass(
    ready_input: HotlistReadyToFireInput,
    *,
    has_path_open: bool,
    has_cycle_confirmation: bool,
) -> bool:
    return (
        not ready_input.is_signaled
        and ready_input.direct_pool_signal_allowed
        and ready_input.passes_signal_liquidity_gate
        and ready_input.passes_signal_sample_gates
        and ready_input.passes_signal_current_tape_gate
        and ready_input.passes_slow_continuation_timing_gate
        and has_path_open
        and ready_input.passes_blowoff_chase_gate
        and ready_input.passes_sellability_gate
        and has_cycle_confirmation
    )


def _evaluate_canonical_pumpswap_paths(
    ready_input: HotlistReadyToFireInput,
    *,
    pumpswap_model_hard_block: bool,
) -> HotlistReadyToFireDecision:
    if (
        ready_input.early_pumpswap_grad_window
        and ready_input.conviction >= ready_input.no_context_persistence_threshold
        and ready_input.passes_momentum_signal_gate
        and ready_input.ascending_m1_volume_fast_track
        and not ready_input.blocks_extended_standard_continuation_entry
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path="ascending_m1_volume_persistence",
        )

    if (
        ready_input.early_pumpswap_grad_window
        and ready_input.passes_tradeable_arming_promotion_gate
        and not pumpswap_model_hard_block
        and (
            ready_input.pumpswap_model_should_fire
            or ready_input.pumpswap_model_allows_arming_promotion
        )
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path=ready_input.promotion_trigger_path or "arming_promotion",
        )

    if (
        not ready_input.is_arming_stage
        and ready_input.passes_tradeable_direct_signal_gate
        and ready_input.direct_trigger_path
        and not pumpswap_model_hard_block
        and ready_input.pumpswap_model_should_fire
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path=ready_input.direct_trigger_path,
        )

    return HotlistReadyToFireDecision(should_fire=False)


def _evaluate_non_pumpswap_fallback_paths(
    ready_input: HotlistReadyToFireInput,
) -> HotlistReadyToFireDecision:
    if (
        ready_input.early_pumpswap_grad_window
        and ready_input.conviction >= ready_input.signal_threshold
        and ready_input.passes_momentum_signal_gate
        and not ready_input.blocks_extended_standard_continuation_entry
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path="early_grad_momentum",
        )

    if (
        ready_input.early_pumpswap_grad_window
        and ready_input.passes_live_recovery_gate
        and ready_input.passes_tradeable_direct_signal_gate
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path="live_recovery",
        )

    if (
        ready_input.direct_trigger_path
        in {
            "raydium_direct_runner",
            "raydium_direct_early_tradeable_runner",
        }
        and ready_input.passes_signal_maturity_gate
        and ready_input.passes_momentum_signal_gate
        and ready_input.passes_tradeable_direct_signal_gate
        and ready_input.conviction >= ready_input.broad_sponsorship_signal_threshold
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path=ready_input.direct_trigger_path,
        )

    if (
        ready_input.is_no_context_pump_grad
        and ready_input.conviction >= ready_input.no_context_persistence_threshold
        and ready_input.passes_momentum_signal_gate
        and (
            ready_input.passes_no_context_persistence_signal_gate
            or ready_input.ascending_m1_volume_fast_track
        )
        and not ready_input.blocks_extended_standard_continuation_entry
        and (
            ready_input.passes_no_context_persistence_trigger
            or ready_input.ascending_m1_volume_fast_track
        )
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path=(
                "ascending_m1_volume_persistence"
                if ready_input.ascending_m1_volume_fast_track
                else "no_context_persistence"
            ),
        )

    if (
        ready_input.passes_broad_continuation_gate
        and ready_input.conviction >= ready_input.broad_continuation_signal_threshold
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path="broad_continuation",
        )

    if (
        ready_input.passes_broad_sponsorship_gate
        and ready_input.conviction >= ready_input.broad_sponsorship_signal_threshold
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path="broad_sponsorship_continuation",
        )

    if (
        ready_input.passes_early_breakout_gate
        and not ready_input.blocks_extended_standard_continuation_entry
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path="early_breakout",
        )

    if (
        ready_input.conviction >= ready_input.signal_threshold
        and ready_input.passes_momentum_signal_gate
        and not ready_input.blocks_extended_standard_continuation_entry
        and ready_input.passes_tradeable_direct_signal_gate
    ):
        return HotlistReadyToFireDecision(
            should_fire=True,
            trigger_path="threshold",
        )

    return HotlistReadyToFireDecision(should_fire=False)


def evaluate_hotlist_ready_to_fire(
    ready_input: HotlistReadyToFireInput,
) -> HotlistReadyToFireDecision:
    has_path_open = (
        ready_input.passes_signal_maturity_gate
        or ready_input.passes_broad_continuation_gate
        or ready_input.passes_broad_sponsorship_gate
        or ready_input.passes_early_breakout_gate
        or ready_input.passes_tradeable_arming_promotion_gate
    )
    has_cycle_confirmation = (
        ready_input.passes_broad_continuation_gate
        or ready_input.passes_broad_sponsorship_gate
        or ready_input.passes_signal_cycle_gate
        or ready_input.passes_early_breakout_gate
        or ready_input.passes_tradeable_arming_promotion_gate
    )
    high_conviction_floor = _minimum_high_conviction_threshold(ready_input)
    pumpswap_model_hard_block = (
        ready_input.is_pumpswap_grad and ready_input.pumpswap_model_hard_veto
    )
    pumpswap_model_alignment_block = (
        ready_input.is_pumpswap_grad
        and has_path_open
        and not ready_input.pumpswap_model_should_fire
        and not ready_input.pumpswap_model_allows_arming_promotion
    )

    if _shared_fire_prerequisites_pass(
        ready_input,
        has_path_open=has_path_open,
        has_cycle_confirmation=has_cycle_confirmation,
    ):
        if ready_input.is_pumpswap_grad:
            decision = _evaluate_canonical_pumpswap_paths(
                ready_input,
                pumpswap_model_hard_block=pumpswap_model_hard_block,
            )
        else:
            # These named fallback trigger paths remain for non-PumpSwap flows.
            # PumpSwap now emits only through canonical direct or arming-promotion paths.
            decision = _evaluate_non_pumpswap_fallback_paths(ready_input)
        if decision.should_fire:
            return decision

    if (
        ready_input.early_pumpswap_grad_window
        and ready_input.passes_live_recovery_gate
        and not ready_input.passes_tradeable_direct_signal_gate
    ):
        return HotlistReadyToFireDecision(
            should_fire=False,
            blocked_reason="trade_signal_demoted_to_arming_tradeability_gate",
        )

    if (
        not ready_input.direct_pool_signal_allowed
        and ready_input.conviction >= high_conviction_floor
    ):
        return HotlistReadyToFireDecision(
            should_fire=False,
            blocked_reason="trade_signal_blocked_direct_pool_evaluation_only",
        )

    if pumpswap_model_hard_block and ready_input.conviction >= high_conviction_floor:
        return HotlistReadyToFireDecision(
            should_fire=False,
            blocked_reason="trade_signal_blocked_pumpswap_model_veto",
        )

    if pumpswap_model_alignment_block and ready_input.conviction >= high_conviction_floor:
        return HotlistReadyToFireDecision(
            should_fire=False,
            blocked_reason="trade_signal_blocked_pumpswap_model_alignment",
        )

    if ready_input.conviction < high_conviction_floor or ready_input.is_signaled:
        return HotlistReadyToFireDecision(should_fire=False)

    if not ready_input.passes_signal_liquidity_gate:
        blocked_reason = "trade_signal_blocked_liquidity_gate"
    elif not ready_input.passes_signal_sample_gates:
        blocked_reason = "trade_signal_blocked_sample_gate"
    elif not ready_input.passes_signal_cycle_gate:
        blocked_reason = "trade_signal_blocked_cycle_gate"
    elif not ready_input.passes_signal_maturity_gate:
        blocked_reason = "trade_signal_blocked_maturity_gate"
    elif not ready_input.passes_signal_current_tape_gate:
        blocked_reason = "trade_signal_blocked_current_tape_gate"
    elif not ready_input.passes_slow_continuation_timing_gate:
        blocked_reason = "trade_signal_blocked_continuation_timing_gate"
    elif (
        not ready_input.passes_momentum_signal_gate
        and not ready_input.passes_broad_continuation_gate
    ):
        blocked_reason = "trade_signal_blocked_momentum_gate"
    elif ready_input.early_pumpswap_grad_window and not ready_input.passes_live_recovery_gate:
        blocked_reason = "trade_signal_blocked_live_recovery_gate"
    elif not ready_input.passes_no_context_persistence_signal_gate:
        blocked_reason = "trade_signal_blocked_no_context_persistence_gate"
    elif ready_input.blocks_extended_standard_continuation_entry:
        blocked_reason = "trade_signal_blocked_extension_policy"
    elif not ready_input.passes_blowoff_chase_gate:
        blocked_reason = "blowoff_chase_blocked"
    elif not ready_input.passes_sellability_gate:
        blocked_reason = "trade_signal_blocked_sellability_gate"
    else:
        blocked_reason = None

    return HotlistReadyToFireDecision(
        should_fire=False,
        blocked_reason=blocked_reason,
    )
