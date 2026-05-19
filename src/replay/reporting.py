"""Summary reporting helpers for offline AI replay results."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping

from .scoring import compare_ai_to_se


def load_results_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load replay results written as JSONL."""

    results: list[dict[str, Any]] = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        results.append(json.loads(line))
    return results


def _has_outcome_content(outcome: Mapping[str, Any]) -> bool:
    return bool(
        outcome.get("final_action")
        or outcome.get("realized_pnl_pct")
        or outcome.get("max_favorable_excursion_pct")
        or outcome.get("max_adverse_excursion_pct")
        or outcome.get("final_price_change_pct")
        or outcome.get("price_path")
        or outcome.get("forward_price_path")
        or outcome.get("market_horizons")
        or outcome.get("forward_horizons")
        or outcome.get("horizon_returns")
        or outcome.get("raw")
    )


def _ai_summary_for_result(result: Mapping[str, Any]) -> dict[str, Any]:
    ai_summary = result.get("ai_summary")
    if isinstance(ai_summary, Mapping):
        return dict(ai_summary)

    ai_decision = result.get("ai_decision")
    if not isinstance(ai_decision, Mapping):
        return {}

    reason_codes = ai_decision.get("reason_codes") or []
    if not isinstance(reason_codes, list):
        reason_codes = [str(reason_codes)]
    return {
        "decision": str(ai_decision.get("decision") or "unknown"),
        "confidence": float(ai_decision.get("confidence") or 0.0),
        "reason_codes": [str(item) for item in reason_codes],
    }


def _comparison_for_result(result: Mapping[str, Any]) -> dict[str, Any]:
    ai_summary = _ai_summary_for_result(result)
    se_status = result.get("se_status") or {}
    market_outcome = result.get("market_outcome")
    trade_outcome = result.get("trade_outcome") or {}

    if isinstance(market_outcome, Mapping) and _has_outcome_content(market_outcome):
        return compare_ai_to_se(str(ai_summary.get("decision") or "unknown"), se_status, market_outcome)

    comparison = result.get("comparison")
    if isinstance(comparison, Mapping):
        return dict(comparison)

    return compare_ai_to_se(str(ai_summary.get("decision") or "unknown"), se_status, trade_outcome)


def summarize_results(results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize replay results from a results JSONL payload."""

    items = list(results)
    comparisons = [_comparison_for_result(result) for result in items]
    total = len(items)

    def _rate(count: int) -> float:
        return (count / total) if total else 0.0

    deltas = [float(comp.get("aggression_delta") or 0.0) for comp in comparisons]
    confidences = [float(_ai_summary_for_result(result).get("confidence") or 0.0) for result in items]
    agreement_count = sum(1 for comp in comparisons if bool(comp.get("agreement")))
    ai_more_aggressive_count = sum(1 for comp in comparisons if bool(comp.get("ai_more_aggressive")))
    ai_more_conservative_count = sum(1 for comp in comparisons if bool(comp.get("ai_more_conservative")))
    neutral_count = total - ai_more_aggressive_count - ai_more_conservative_count

    outcome_labels = Counter(str(comp.get("outcome_label") or "unknown") for comp in comparisons)
    ai_actions = Counter(str(comp.get("ai_action") or "unknown") for comp in comparisons)
    se_actions = Counter(str(comp.get("se_action") or "unknown") for comp in comparisons)
    final_actions = Counter(str(comp.get("final_action") or "unknown") for comp in comparisons)
    forward_horizon_labels = Counter(str(comp.get("forward_horizon_label") or "unknown") for comp in comparisons)
    normalized_forward_horizon_labels = Counter(
        label
        for comp in comparisons
        for label in ((comp.get("forward_horizons") or {}).keys() if isinstance(comp.get("forward_horizons"), Mapping) else [])
        if label
    )
    approximate_forward_horizons = Counter(
        horizon
        for comp in comparisons
        for horizon in (comp.get("approximate_forward_horizons") or [])
        if horizon
    )
    pair_counts = Counter(
        f"{str(comp.get('ai_action') or 'unknown')} -> {str(comp.get('se_action') or 'unknown')}"
        for comp in comparisons
    )

    agreement_by_outcome: dict[str, dict[str, Any]] = {}
    for _result, comp in zip(items, comparisons, strict=False):
        label = str(comp.get("outcome_label") or "unknown")
        bucket = agreement_by_outcome.setdefault(label, {"cases": 0, "agreements": 0})
        bucket["cases"] += 1
        if bool(comp.get("agreement")):
            bucket["agreements"] += 1

    for bucket in agreement_by_outcome.values():
        bucket["agreement_rate"] = (bucket["agreements"] / bucket["cases"]) if bucket["cases"] else 0.0

    top_pairs = [
        {"ai_action": pair.split(" -> ", 1)[0], "se_action": pair.split(" -> ", 1)[1], "count": count}
        for pair, count in pair_counts.most_common(8)
    ]

    confidence_buckets = {
        "0-20%": 0,
        "20-40%": 0,
        "40-60%": 0,
        "60-80%": 0,
        "80-100%": 0,
    }
    for confidence in confidences:
        if confidence < 0.2:
            confidence_buckets["0-20%"] += 1
        elif confidence < 0.4:
            confidence_buckets["20-40%"] += 1
        elif confidence < 0.6:
            confidence_buckets["40-60%"] += 1
        elif confidence < 0.8:
            confidence_buckets["60-80%"] += 1
        else:
            confidence_buckets["80-100%"] += 1

    confidence_distribution = {
        "buckets": confidence_buckets,
        "min": min(confidences) if confidences else 0.0,
        "median": median(confidences) if confidences else 0.0,
        "mean": mean(confidences) if confidences else 0.0,
        "max": max(confidences) if confidences else 0.0,
    }

    return {
        "cases": total,
        "agreement_count": agreement_count,
        "agreement_rate": _rate(agreement_count),
        "ai_more_aggressive_count": ai_more_aggressive_count,
        "ai_more_aggressive_rate": _rate(ai_more_aggressive_count),
        "ai_more_conservative_count": ai_more_conservative_count,
        "ai_more_conservative_rate": _rate(ai_more_conservative_count),
        "neutral_count": neutral_count,
        "neutral_rate": _rate(neutral_count),
        "average_aggression_delta": (sum(deltas) / total) if total else 0.0,
        "median_aggression_delta": median(deltas) if deltas else 0.0,
        "outcome_labels": dict(outcome_labels),
        "ai_actions": dict(ai_actions),
        "se_actions": dict(se_actions),
        "final_actions": dict(final_actions),
        "forward_horizon_labels": dict(forward_horizon_labels),
        "normalized_forward_horizon_labels": dict(normalized_forward_horizon_labels),
        "approximate_forward_horizons": dict(approximate_forward_horizons),
        "agreement_by_outcome_label": agreement_by_outcome,
        "action_pairings": dict(pair_counts),
        "top_ai_se_pairs": top_pairs,
        "confidence_distribution": confidence_distribution,
    }


def format_report(summary: Mapping[str, Any]) -> str:
    """Render a compact human-readable replay report."""

    cases = int(summary.get("cases") or 0)
    agreement_count = int(summary.get("agreement_count") or 0)
    aggressive_count = int(summary.get("ai_more_aggressive_count") or 0)
    conservative_count = int(summary.get("ai_more_conservative_count") or 0)
    neutral_count = int(summary.get("neutral_count") or 0)

    lines = [
        "AI replay report",
        "outcome basis: normalized forward_horizons (market_outcome preferred; legacy trade_outcome fallback for old JSONL)",
        "horizon coverage: exact signal_quality snapshots are typically m5 and m15; m10 and m30 are derived approximations when direct snapshots are missing",
        f"cases: {cases}",
        f"agreement: {agreement_count}/{cases} ({_percent(summary.get('agreement_rate'))})",
        (
            "aggression delta: "
            f"more_aggressive={aggressive_count}, more_conservative={conservative_count}, "
            f"neutral={neutral_count}, avg={_signed(summary.get('average_aggression_delta'))}, "
            f"median={_signed(summary.get('median_aggression_delta'))}"
        ),
        f"confidence distribution: {json.dumps(summary.get('confidence_distribution') or {}, sort_keys=True)}",
        f"outcome labels: {json.dumps(summary.get('outcome_labels') or {}, sort_keys=True)}",
        f"AI actions: {json.dumps(summary.get('ai_actions') or {}, sort_keys=True)}",
        f"SE actions: {json.dumps(summary.get('se_actions') or {}, sort_keys=True)}",
        f"action pairings: {json.dumps(summary.get('action_pairings') or {}, sort_keys=True)}",
        f"final actions: {json.dumps(summary.get('final_actions') or {}, sort_keys=True)}",
        f"forward horizon labels: {json.dumps(summary.get('forward_horizon_labels') or {}, sort_keys=True)}",
        f"normalized forward horizon labels: {json.dumps(summary.get('normalized_forward_horizon_labels') or {}, sort_keys=True)}",
        f"approximate forward horizons: {json.dumps(summary.get('approximate_forward_horizons') or {}, sort_keys=True)}",
    ]

    agreement_by_outcome = summary.get("agreement_by_outcome_label") or {}
    if isinstance(agreement_by_outcome, Mapping) and agreement_by_outcome:
        lines.append("agreement by outcome:")
        for label in sorted(agreement_by_outcome):
            bucket = agreement_by_outcome[label]
            if not isinstance(bucket, Mapping):
                continue
            lines.append(
                f"  - {label}: {bucket.get('agreements', 0)}/{bucket.get('cases', 0)} "
                f"({_percent(bucket.get('agreement_rate'))})"
            )

    top_pairs = summary.get("top_ai_se_pairs") or []
    if isinstance(top_pairs, list) and top_pairs:
        lines.append("top AI vs SE action pairs:")
        for pair in top_pairs[:5]:
            if not isinstance(pair, Mapping):
                continue
            lines.append(
                f"  - {pair.get('ai_action')} -> {pair.get('se_action')}: {pair.get('count', 0)}"
            )

    return "\n".join(lines)


def _percent(value: Any) -> str:
    try:
        return f"{float(value or 0.0) * 100:.1f}%"
    except Exception:
        return "0.0%"


def _signed(value: Any) -> str:
    try:
        return f"{float(value or 0.0):+.2f}"
    except Exception:
        return "+0.00"
