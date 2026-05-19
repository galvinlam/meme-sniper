"""Prompt and packet builders for replaying historical exit decisions."""

from __future__ import annotations

import json
from typing import Any

from .models import ReplayCase

DEFAULT_EXIT_SYSTEM_PROMPT = (
    "You are an exit-quality assistant for a Solana meme trading system. "
    "Your job is to classify a structured decision packet into a small action set. "
    "Be conservative about full exit when provider degradation or fallback may distort participant fields. "
    "Judge against the actual forward market horizons after the signal timestamp, not any bot trade result. "
    "Use the normalized forward_horizons section when present, but preserve exact source labels from signal_quality in each horizon entry. "
    "Prefer exact 5m and 15m horizon snapshots when present; treat 10m and 30m as interpolated/extrapolated if derived from signal_quality. "
    "Do not override catastrophic liquidity failure or inactive tracking. "
    "Return valid JSON only."
)

DEFAULT_RUNNER_SYSTEM_PROMPT = (
    "You are a runner-management assistant for a Solana meme trading system. "
    "Your job is to recommend hold vs trim vs exit for a de-risked runner. "
    "Use only the supplied structured packet and compare against the actual forward market horizons after the signal timestamp. "
    "Use the normalized forward_horizons section when present, but preserve exact source labels from signal_quality in each horizon entry. "
    "Prefer exact 5m and 15m horizon snapshots when present; treat 10m and 30m as interpolated/extrapolated if derived from signal_quality. "
    "Return valid JSON only."
)


def _update_window(case: ReplayCase, max_updates: int = 6) -> list[dict[str, Any]]:
    updates = case.se_updates[:]
    if not updates:
        return []
    return [u.as_dict() for u in updates[-max_updates:]]




def _normalized_forward_horizons(case: ReplayCase) -> dict[str, dict[str, Any]]:
    if case.market_outcome.forward_horizons:
        return case.market_outcome.forward_horizons
    if case.market_outcome.market_horizons:
        normalized: dict[str, dict[str, Any]] = {}
        for entry in case.market_outcome.market_horizons:
            if not isinstance(entry, dict):
                continue
            label = str(entry.get("horizon") or entry.get("label") or "")
            if not label:
                continue
            item = dict(entry)
            item.setdefault("horizon", label)
            item.setdefault("source_labels", [str(item.get("label") or label)])
            normalized[label] = item
        return normalized
    return {}


def build_decision_packet(case: ReplayCase, mode: str = "exit") -> dict[str, Any]:
    """Create the compact structured packet the AI should judge."""

    latest_update = case.se_updates[-1].as_dict() if case.se_updates else None
    normalized_forward_horizons = _normalized_forward_horizons(case)
    packet = {
        "packet_type": "ai_exit_assist_replay",
        "mode": mode,
        "mint": case.mint,
        "signal_id": case.signal_id,
        "signal_time": case.signal_time,
        "signal_snapshot": case.signal_snapshot,
        "recent_updates": _update_window(case),
        "latest_update": latest_update,
        "provider_context": case.provider_context,
        "strategy_context": case.strategy_context,
        "market_outcome": case.market_outcome.as_dict(),
        "trade_outcome": case.trade_outcome.as_dict(),
        "market_horizons": case.market_outcome.market_horizons,
        "forward_horizons": normalized_forward_horizons,
        "forward_price_path": case.market_outcome.forward_price_path,
        "horizon_returns": case.market_outcome.horizon_returns,
        "forward_horizon_notes": {
            "exact_source_labels": case.provider_context.get("signal_quality", {}).get("horizon_labels", []) or [
                str(entry.get("horizon") or entry.get("label") or "")
                for entry in case.market_outcome.market_horizons
                if isinstance(entry, dict) and not bool(entry.get("approximate"))
            ],
            "normalized_horizons": ["m5", "m10", "m15", "m30"],
        },
        "metadata": case.metadata,
    }
    return packet


def build_prompt_payload(case: ReplayCase, mode: str = "exit") -> dict[str, Any]:
    """Build a provider-agnostic payload for an OpenAI-compatible API."""

    packet = build_decision_packet(case, mode=mode)
    system_prompt = DEFAULT_EXIT_SYSTEM_PROMPT if mode == "exit" else DEFAULT_RUNNER_SYSTEM_PROMPT
    decision_schema = (
        "hold|soft_trim|hard_trim|exit" if mode == "exit" else "hold_runner|trim_runner|exit_runner"
    )
    return {
        "system_prompt": system_prompt,
        "user_packet": packet,
        "expected_schema": {
            "decision": decision_schema,
            "confidence": "number from 0 to 1",
            "reason_codes": "list[str]",
            "data_quality_risk": "low|medium|high",
            "requires_confirmation": "optional bool",
            "suggested_hold_seconds": "optional int",
            "parabolic_exhaustion_risk": "optional low|medium|high",
            "giveback_protection": "optional light|medium|strong",
        },
    }


def render_prompt_json(case: ReplayCase, mode: str = "exit") -> str:
    """Render the prompt payload as compact JSON for the model request."""

    return json.dumps(
        build_prompt_payload(case, mode=mode),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
