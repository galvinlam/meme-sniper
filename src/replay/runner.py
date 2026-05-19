"""Replay runner and JSONL helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .client import OpenAICompatibleReplayClient
from .models import ReplayCase, ReplayDecision, ReplayOutcome, ReplayUpdate
from .prompt import build_prompt_payload, render_prompt_json
from .scoring import compare_ai_to_se


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _fallback_decision(mode: str, reason: str) -> ReplayDecision:
    return ReplayDecision(
        decision="unknown",
        confidence=0.0,
        reason_codes=["ai_request_failed"],
        data_quality_risk="high",
        requires_confirmation=True,
        raw={"mode": mode, "error": reason, "fallback": True},
    )


def _load_outcome(payload: Mapping[str, Any], key: str, fallback_key: str | None = None) -> ReplayOutcome:
    outcome_payload = payload.get(key) or (payload.get(fallback_key) if fallback_key else None) or {}
    return ReplayOutcome(
        final_action=str(outcome_payload.get("final_action") or ""),
        realized_pnl_pct=float(outcome_payload.get("realized_pnl_pct") or 0.0),
        max_favorable_excursion_pct=float(outcome_payload.get("max_favorable_excursion_pct") or 0.0),
        max_adverse_excursion_pct=float(outcome_payload.get("max_adverse_excursion_pct") or 0.0),
        final_price_change_pct=float(outcome_payload.get("final_price_change_pct") or 0.0),
        price_path=list(outcome_payload.get("price_path") or []),
        forward_price_path=list(outcome_payload.get("forward_price_path") or []),
        market_horizons=list(outcome_payload.get("market_horizons") or []),
        forward_horizons={str(k): dict(v) for k, v in dict(outcome_payload.get("forward_horizons") or {}).items()},
        horizon_returns={str(k): float(v) for k, v in dict(outcome_payload.get("horizon_returns") or {}).items()},
        raw={k: v for k, v in outcome_payload.items() if k not in {
            "final_action",
            "realized_pnl_pct",
            "max_favorable_excursion_pct",
            "max_adverse_excursion_pct",
            "final_price_change_pct",
            "price_path",
            "forward_price_path",
            "market_horizons",
            "forward_horizons",
            "horizon_returns",
        }},
    )


def load_case_json(payload: dict[str, Any]) -> ReplayCase:
    updates = [
        ReplayUpdate(
            age_s=float(item.get("age_s") or 0.0),
            conviction=float(item.get("conviction") or 0.0),
            timestamp=item.get("timestamp"),
            market_posture=str(item.get("market_posture") or item.get("market_state") or ""),
            posture_reasons=list(item.get("posture_reasons") or []),
            participation=str(item.get("participation") or ""),
            data_confidence=str(item.get("data_confidence") or ""),
            extension_state=str(item.get("extension_state") or ""),
            data_quality_risk=item.get("data_quality_risk"),
            raw={k: v for k, v in item.items() if k not in {
                "age_s",
                "conviction",
                "timestamp",
                "market_posture",
                "market_state",
                "posture_reasons",
                "participation",
                "data_confidence",
                "extension_state",
                "data_quality_risk",
            }},
        )
        for item in payload.get("se_updates", [])
    ]
    market_outcome = _load_outcome(payload, "market_outcome", "trade_outcome")
    trade_outcome = _load_outcome(payload, "trade_outcome", "market_outcome")
    return ReplayCase(
        mint=str(payload["mint"]),
        signal_id=str(payload["signal_id"]),
        signal_time=str(payload["signal_time"]),
        signal_snapshot=dict(payload.get("signal_snapshot") or {}),
        se_updates=updates,
        market_outcome=market_outcome,
        trade_outcome=trade_outcome,
        provider_context=dict(payload.get("provider_context") or {}),
        strategy_context=dict(payload.get("strategy_context") or {}),
        metadata=dict(payload.get("metadata") or {}),
    )


def load_cases_jsonl(path: Path) -> list[ReplayCase]:
    cases: list[ReplayCase] = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cases.append(load_case_json(json.loads(line)))
    return cases


def _json_safe(value: Any, _seen: set[int] | None = None) -> Any:
    if _seen is None:
        _seen = set()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    obj_id = id(value)
    if obj_id in _seen:
        return "[Circular]"

    if isinstance(value, dict):
        _seen.add(obj_id)
        try:
            return {str(key): _json_safe(item, _seen) for key, item in value.items()}
        finally:
            _seen.discard(obj_id)

    if isinstance(value, list):
        _seen.add(obj_id)
        try:
            return [_json_safe(item, _seen) for item in value]
        finally:
            _seen.discard(obj_id)

    if isinstance(value, tuple):
        _seen.add(obj_id)
        try:
            return [_json_safe(item, _seen) for item in value]
        finally:
            _seen.discard(obj_id)

    if isinstance(value, set):
        _seen.add(obj_id)
        try:
            return [_json_safe(item, _seen) for item in sorted(value, key=str)]
        finally:
            _seen.discard(obj_id)

    if hasattr(value, "as_dict") and callable(getattr(value, "as_dict")):
        return _json_safe(value.as_dict(), _seen)

    return str(value)


def write_results_jsonl(path: Path, results: Iterable[dict[str, Any]]) -> None:
    lines = [json.dumps(_json_safe(result), sort_keys=True, default=str) for result in results]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def evaluate_case(
    case: ReplayCase,
    client: OpenAICompatibleReplayClient | None = None,
    mode: str = "exit",
    dry_run: bool = False,
) -> dict[str, Any]:
    payload = build_prompt_payload(case, mode=mode)
    prompt_json = render_prompt_json(case, mode=mode)

    ai_decision = ReplayDecision(decision="dry_run", raw={"dry_run": True})
    ai_response: dict[str, Any] | None = None
    ai_error: str | None = None
    if not dry_run:
        if client is None:
            client = OpenAICompatibleReplayClient.from_env()
        try:
            if hasattr(client, "generate_with_response"):
                judged = client.generate_with_response(payload["system_prompt"], prompt_json)
                ai_decision = judged.decision
                ai_response = judged.raw_response
            else:
                ai_decision = client.generate(payload["system_prompt"], prompt_json)
        except Exception as exc:  # pragma: no cover - defensive fallback
            ai_error = str(exc)
            ai_decision = _fallback_decision(mode, ai_error)

    latest_update = case.se_updates[-1].as_dict() if case.se_updates else {}
    case_payload = case.as_dict()
    market_outcome = case_payload.get("market_outcome") or case_payload.get("trade_outcome") or {}
    trade_outcome = case_payload.get("trade_outcome") or market_outcome
    comparison = compare_ai_to_se(ai_decision.decision, latest_update, market_outcome)
    ai_summary = {
        "decision": ai_decision.decision,
        "confidence": ai_decision.confidence,
        "reason_codes": list(ai_decision.reason_codes),
    }

    return {
        "mint": case.mint,
        "signal_id": case.signal_id,
        "signal_time": case.signal_time,
        "mode": mode,
        "prompt": payload,
        "ai_decision": ai_decision.as_dict(),
        "ai_response": ai_response,
        "raw_ai_response": ai_response,
        "ai_error": ai_error,
        "ai_summary": ai_summary,
        "se_status": latest_update,
        "comparison": comparison,
        "market_outcome": market_outcome,
        "trade_outcome": trade_outcome,
        "market_horizons": market_outcome.get("market_horizons") or [],
        "forward_horizons": market_outcome.get("forward_horizons") or {},
        "forward_price_path": market_outcome.get("forward_price_path") or [],
        "horizon_returns": market_outcome.get("horizon_returns") or {},
        "provider_context": case.provider_context,
        "strategy_context": case.strategy_context,
        "metadata": case.metadata,
    }


def evaluate_cases(
    cases: Iterable[ReplayCase],
    client: OpenAICompatibleReplayClient | None = None,
    mode: str = "exit",
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    return [evaluate_case(case, client=client, mode=mode, dry_run=dry_run) for case in cases]
