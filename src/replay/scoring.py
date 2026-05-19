"""Comparison helpers for AI decisions versus SE status and outcomes."""

from __future__ import annotations

from typing import Any

EXIT_ORDER = {
    "hold": 0,
    "hold_runner": 0,
    "soft_trim": 1,
    "trim_runner": 1,
    "hard_trim": 2,
    "exit_runner": 2,
    "exit": 3,
    "exit_confirmed": 3,
}

SE_ACTION_ALIASES = {
    "protect_only": "hold",
    "hold_runner": "hold",
    "trim_runner": "soft_trim",
    "trim_small": "soft_trim",
    "trim_medium": "hard_trim",
    "exit_runner": "exit",
    "exit_confirmed": "exit",
}


def canonical_action(action: str | None) -> str:
    if not action:
        return "unknown"
    action_norm = action.strip().lower()
    action_norm = SE_ACTION_ALIASES.get(action_norm, action_norm)
    posture_aliases = {"healthy": "hold", "holding": "hold", "weakening": "soft_trim", "fading": "soft_trim", "broken": "exit", "dead": "exit"}
    return posture_aliases.get(action_norm, action_norm)


def action_aggressiveness(action: str | None) -> int:
    return EXIT_ORDER.get(canonical_action(action), -1)


def _comparison_aggressiveness(action: str | None) -> int:
    canonical = canonical_action(action)
    if canonical in {"unknown", "dry_run"}:
        return 0
    return EXIT_ORDER.get(canonical, 0)


def _ordered_forward_horizons(outcome: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    forward_horizons = outcome.get("forward_horizons")
    ordered: list[tuple[str, dict[str, Any]]] = []

    if isinstance(forward_horizons, dict) and forward_horizons:
        for label in ("m5", "m10", "m15", "m30"):
            item = forward_horizons.get(label)
            if isinstance(item, dict):
                ordered.append((label, dict(item)))
        seen = {item[0] for item in ordered}
        for label, item in forward_horizons.items():
            if label not in seen and isinstance(item, dict):
                ordered.append((str(label), dict(item)))
        return ordered

    market_horizons = outcome.get("market_horizons")
    if isinstance(market_horizons, list) and market_horizons:
        for item in market_horizons:
            if not isinstance(item, dict):
                continue
            label = str(item.get("horizon") or item.get("label") or "")
            if not label:
                continue
            normalized = dict(item)
            normalized.setdefault("horizon", label)
            normalized.setdefault("source_labels", [str(normalized.get("label") or label)])
            ordered.append((label, normalized))
        return ordered

    horizon_returns = outcome.get("horizon_returns")
    if isinstance(horizon_returns, dict) and horizon_returns:
        for label in ("m5", "m10", "m15", "m30"):
            if label in horizon_returns:
                ordered.append((label, {"price_change_pct": float(horizon_returns[label] or 0.0)}))
        for label, value in horizon_returns.items():
            if label not in {item[0] for item in ordered}:
                ordered.append((str(label), {"price_change_pct": float(value or 0.0)}))
    return ordered


def compare_ai_to_se(
    ai_decision: str,
    se_status: dict[str, Any] | None,
    outcome: dict[str, Any] | None,
) -> dict[str, Any]:
    """Produce a small comparable summary for replay results."""

    se_status = se_status or {}
    outcome = outcome or {}
    se_action = canonical_action(
        se_status.get("market_posture")
        or se_status.get("market_state")
    )
    ai_action = canonical_action(ai_decision)
    agreement = ai_action == se_action
    aggression_delta = _comparison_aggressiveness(ai_action) - _comparison_aggressiveness(se_action)
    final_action = canonical_action(outcome.get("final_action"))

    realized_pnl = float(outcome.get("realized_pnl_pct") or 0.0)
    mfe = float(outcome.get("max_favorable_excursion_pct") or 0.0)
    mae = float(outcome.get("max_adverse_excursion_pct") or 0.0)
    final_price_change = float(outcome.get("final_price_change_pct") or 0.0)
    ordered_horizons = _ordered_forward_horizons(outcome)
    final_horizon_label = ordered_horizons[-1][0] if ordered_horizons else None
    final_horizon_return = float(ordered_horizons[-1][1].get("price_change_pct") or 0.0) if ordered_horizons else (final_price_change if final_price_change != 0.0 else realized_pnl)

    if final_horizon_return > 0:
        outcome_label = "profitable"
    elif final_horizon_return < 0:
        outcome_label = "loss"
    else:
        outcome_label = "flat_or_unclear"

    approximate_horizons: list[str] = []
    if ordered_horizons:
        approximate_horizons = [
            str(label)
            for label, item in ordered_horizons
            if bool(item.get("approximate"))
        ]

    return {
        "agreement": agreement,
        "ai_action": ai_action,
        "se_action": se_action,
        "aggression_delta": aggression_delta,
        "ai_more_aggressive": aggression_delta > 0,
        "ai_more_conservative": aggression_delta < 0,
        "final_action": final_action,
        "outcome_label": outcome_label,
        "realized_pnl_pct": realized_pnl,
        "max_favorable_excursion_pct": mfe,
        "max_adverse_excursion_pct": mae,
        "final_price_change_pct": final_price_change,
        "forward_horizon_label": final_horizon_label,
        "forward_horizon_return_pct": final_horizon_return,
        "forward_horizon_count": len(ordered_horizons),
        "approximate_forward_horizons": approximate_horizons,
        "forward_horizons": {label: item for label, item in ordered_horizons},
        "horizon_returns": {label: float(item.get("price_change_pct") or 0.0) for label, item in ordered_horizons},
    }
