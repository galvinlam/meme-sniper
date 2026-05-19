"""Historical replay case builder for offline AI exit evaluation.

This module turns existing Valkey-backed signal history into replay-ready
``ReplayCase`` objects without touching live SE runtime logic.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.replay.models import ReplayCase, ReplayOutcome, ReplayUpdate
from src.services.ledger import Ledger, SignalRecord
from src.services.signal_quality_metrics import HORIZON_SPECS
from src.services.signal_quality_store import SignalQualityStore

QualityRecord = dict[str, Any]
EnrichmentHook = Callable[[SignalRecord, QualityRecord], Mapping[str, Any] | None]
FORWARD_HORIZON_TARGETS: list[tuple[str, int]] = [
    ("m5", 5 * 60),
    ("m10", 10 * 60),
    ("m15", 15 * 60),
    ("m30", 30 * 60),
]


def _floatish(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _signal_epoch(signal_time: str) -> float:
    try:
        return datetime.fromisoformat(signal_time.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def _snapshot_epoch(snapshot: Mapping[str, Any], fallback: float) -> float:
    captured_at = snapshot.get("captured_at")
    if captured_at:
        try:
            return datetime.fromisoformat(str(captured_at).replace("Z", "+00:00")).timestamp()
        except Exception:
            pass

    age_seconds = snapshot.get("age_seconds")
    if isinstance(age_seconds, (int, float)):
        return fallback + float(age_seconds)
    return fallback


def _update_age_seconds(signal_time: str, snapshot: Mapping[str, Any], *, fallback: float) -> float:
    signal_epoch = _signal_epoch(signal_time)
    snapshot_epoch = _snapshot_epoch(snapshot, fallback=fallback)
    if signal_epoch > 0.0 and snapshot_epoch > 0.0:
        return max(0.0, snapshot_epoch - signal_epoch)
    age_seconds = snapshot.get("age_seconds")
    if isinstance(age_seconds, (int, float)):
        return max(0.0, float(age_seconds))
    return max(0.0, fallback)


def _ordered_horizons(quality_record: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    horizons = quality_record.get("horizons") or {}
    if not isinstance(horizons, Mapping):
        return []

    ordered: list[tuple[str, Mapping[str, Any]]] = []
    seen: set[str] = set()
    for label, _seconds in HORIZON_SPECS:
        snapshot = horizons.get(label)
        if isinstance(snapshot, Mapping):
            ordered.append((label, snapshot))
            seen.add(label)

    for label, snapshot in horizons.items():
        if label not in seen and isinstance(snapshot, Mapping):
            ordered.append((str(label), snapshot))

    return ordered


def _map_market_state(snapshot: Mapping[str, Any] | None) -> str:
    if snapshot is None:
        return ""
    market_state = str(snapshot.get("market_state") or snapshot.get("market_posture") or "").strip().lower()
    if market_state:
        return market_state
    return ""


def _market_state_to_action(market_state: str) -> str:
    if market_state == "dead":
        return "exit"
    if market_state == "fading":
        return "trim"
    if market_state == "holding":
        return "hold"
    return "hold"


def _confidence_from_market_state(market_state: str) -> str:
    if market_state == "dead":
        return "low"
    if market_state == "fading":
        return "medium"
    if market_state == "holding":
        return "high"
    return "medium"


def _market_state_from_price_change(price_change_pct: float) -> str:
    if price_change_pct <= -15.0:
        return "dead"
    if price_change_pct < 0.0:
        return "fading"
    return "holding"

def _market_state_to_posture(market_state: str) -> str:
    if market_state == "dead":
        return "broken"
    if market_state == "fading":
        return "weakening"
    if market_state == "holding":
        return "healthy"
    return market_state



def _collect_market_observations(signal_time: str, quality_record: Mapping[str, Any]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    fallback_signal_epoch = _signal_epoch(signal_time)

    latest = quality_record.get("latest")
    latest_snapshot = latest if isinstance(latest, Mapping) else None
    if latest_snapshot is not None:
        observations.append(
            {
                "label": "latest",
                "captured_at": latest_snapshot.get("captured_at"),
                "age_s": _update_age_seconds(signal_time, latest_snapshot, fallback=fallback_signal_epoch),
                "market_state": _map_market_state(latest_snapshot),
                "price_change_pct": _price_proxy(latest_snapshot),
                "liq_usd": _floatish(latest_snapshot.get("liq_usd")),
                "volume_m5": _floatish(latest_snapshot.get("volume_m5")),
                "approximate": False,
                "source": "signal_quality.latest",
            }
        )

    for label, snapshot in _ordered_horizons(quality_record):
        observations.append(
            {
                "label": label,
                "captured_at": snapshot.get("captured_at"),
                "age_s": _update_age_seconds(signal_time, snapshot, fallback=fallback_signal_epoch),
                "market_state": _map_market_state(snapshot),
                "price_change_pct": _price_proxy(snapshot),
                "liq_usd": _floatish(snapshot.get("liq_usd")),
                "volume_m5": _floatish(snapshot.get("volume_m5")),
                "approximate": False,
                "source": f"signal_quality.{label}",
            }
        )

    observations.sort(key=lambda item: (float(item.get("age_s") or 0.0), str(item.get("label") or "")))
    return observations


def _estimate_forward_horizon(
    target_label: str,
    target_seconds: int,
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    if not observations:
        return {
            "horizon": target_label,
            "target_age_s": target_seconds,
            "age_s": target_seconds,
            "captured_at": None,
            "market_state": "",
            "price_change_pct": 0.0,
            "liq_usd": 0.0,
            "volume_m5": 0.0,
            "approximate": True,
            "approximation_method": "unavailable",
            "source_labels": [],
        }

    exact = next(
        (
            obs
            for obs in observations
            if obs.get("label") == target_label or abs(float(obs.get("age_s") or 0.0) - target_seconds) <= 1.0
        ),
        None,
    )
    if exact is not None:
        entry = dict(exact)
        entry.update(
            {
                "horizon": target_label,
                "target_age_s": target_seconds,
                "approximate": False,
                "approximation_method": "exact",
                "source_labels": [str(exact.get("label") or target_label)],
            }
        )
        return entry

    lower = max(
        (obs for obs in observations if float(obs.get("age_s") or 0.0) <= target_seconds),
        default=None,
        key=lambda item: float(item.get("age_s") or 0.0),
    )
    upper = min(
        (obs for obs in observations if float(obs.get("age_s") or 0.0) >= target_seconds),
        default=None,
        key=lambda item: float(item.get("age_s") or 0.0),
    )

    if lower is not None and upper is not None and lower is not upper:
        lower_age = float(lower.get("age_s") or 0.0)
        upper_age = float(upper.get("age_s") or 0.0)
        ratio = 0.0 if upper_age == lower_age else (target_seconds - lower_age) / (upper_age - lower_age)
        price_change = float(lower.get("price_change_pct") or 0.0) + ratio * (
            float(upper.get("price_change_pct") or 0.0) - float(lower.get("price_change_pct") or 0.0)
        )
        market_state = _market_state_from_price_change(price_change)
        return {
            "horizon": target_label,
            "target_age_s": target_seconds,
            "age_s": target_seconds,
            "captured_at": None,
            "market_state": market_state,
            "price_change_pct": price_change,
            "liq_usd": float(lower.get("liq_usd") or 0.0),
            "volume_m5": float(lower.get("volume_m5") or 0.0),
            "approximate": True,
            "approximation_method": "interpolated",
            "source_labels": [str(lower.get("label") or ""), str(upper.get("label") or "")],
        }

    source_pair: list[dict[str, Any]] = []
    if len(observations) >= 2:
        if target_seconds >= float(observations[-1].get("age_s") or 0.0):
            source_pair = [observations[-2], observations[-1]]
        else:
            source_pair = [observations[0], observations[1]]
    elif len(observations) == 1:
        source_pair = [observations[0], observations[0]]

    if source_pair:
        lower_obs, upper_obs = source_pair
        lower_age = float(lower_obs.get("age_s") or 0.0)
        upper_age = float(upper_obs.get("age_s") or 0.0)
        if upper_age == lower_age:
            price_change = float(lower_obs.get("price_change_pct") or 0.0)
        else:
            ratio = (target_seconds - lower_age) / (upper_age - lower_age)
            price_change = float(lower_obs.get("price_change_pct") or 0.0) + ratio * (
                float(upper_obs.get("price_change_pct") or 0.0) - float(lower_obs.get("price_change_pct") or 0.0)
            )
        market_state = _market_state_from_price_change(price_change)
        return {
            "horizon": target_label,
            "target_age_s": target_seconds,
            "age_s": target_seconds,
            "captured_at": None,
            "market_state": market_state,
            "price_change_pct": price_change,
            "liq_usd": float(lower_obs.get("liq_usd") or 0.0),
            "volume_m5": float(lower_obs.get("volume_m5") or 0.0),
            "approximate": True,
            "approximation_method": "extrapolated",
            "source_labels": [str(lower_obs.get("label") or ""), str(upper_obs.get("label") or "")],
        }

    only = observations[0]
    price_change = float(only.get("price_change_pct") or 0.0)
    return {
        "horizon": target_label,
        "target_age_s": target_seconds,
        "age_s": target_seconds,
        "captured_at": None,
        "market_state": _market_state_from_price_change(price_change),
        "price_change_pct": price_change,
        "liq_usd": float(only.get("liq_usd") or 0.0),
        "volume_m5": float(only.get("volume_m5") or 0.0),
        "approximate": True,
        "approximation_method": "carried_forward",
        "source_labels": [str(only.get("label") or "")],
    }


def _build_forward_market_horizons(signal_time: str, quality_record: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    observations = _collect_market_observations(signal_time, quality_record)
    market_horizons: list[dict[str, Any]] = []
    forward_horizons: dict[str, dict[str, Any]] = {}
    for label, seconds in FORWARD_HORIZON_TARGETS:
        entry = _estimate_forward_horizon(label, seconds, observations)
        market_horizons.append(entry)
        forward_horizons[label] = {
            "horizon": entry["horizon"],
            "target_age_s": entry["target_age_s"],
            "age_s": entry["age_s"],
            "captured_at": entry.get("captured_at"),
            "market_state": entry["market_state"],
            "price_change_pct": entry["price_change_pct"],
            "liq_usd": entry["liq_usd"],
            "volume_m5": entry["volume_m5"],
            "approximate": entry["approximate"],
            "approximation_method": entry["approximation_method"],
            "source_labels": list(entry.get("source_labels") or []),
        }
    forward_price_path = [
        {
            "horizon": entry["horizon"],
            "target_age_s": entry["target_age_s"],
            "age_s": entry["age_s"],
            "captured_at": entry.get("captured_at"),
            "price_change_pct": entry["price_change_pct"],
            "market_state": entry["market_state"],
            "approximate": entry["approximate"],
            "approximation_method": entry["approximation_method"],
            "source_labels": entry.get("source_labels", []),
        }
        for entry in market_horizons
    ]
    horizon_returns = {str(entry["horizon"]): float(entry["price_change_pct"] or 0.0) for entry in market_horizons}
    return market_horizons, forward_horizons, forward_price_path, horizon_returns


def _price_proxy(snapshot: Mapping[str, Any] | None) -> float:
    if snapshot is None:
        return 0.0
    for key in ("realized_pnl_pct", "pnl_pct", "price_change_pct", "price_change_m15", "price_change_m5"):
        if key in snapshot:
            value = _floatish(snapshot.get(key))
            if value or key in snapshot:
                return value
    return 0.0


def _quality_joined(quality_record: Mapping[str, Any]) -> bool:
    return bool(
        quality_record.get("signal_id")
        and (
            quality_record.get("latest") is not None
            or bool(_ordered_horizons(quality_record))
            or quality_record.get("created_at") is not None
            or quality_record.get("last_checked_at") is not None
        )
    )


def _build_price_path(
    signal_time: str,
    quality_record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    path: list[dict[str, Any]] = []
    fallback_signal_epoch = _signal_epoch(signal_time)

    latest = quality_record.get("latest")
    latest_snapshot = latest if isinstance(latest, Mapping) else None
    if latest_snapshot is not None:
        path.append(
            {
                "label": "latest",
                "captured_at": latest_snapshot.get("captured_at"),
                "age_s": _update_age_seconds(signal_time, latest_snapshot, fallback=fallback_signal_epoch),
                "market_state": _map_market_state(latest_snapshot),
                "price_change_pct": _price_proxy(latest_snapshot),
                "liq_usd": _floatish(latest_snapshot.get("liq_usd")),
                "volume_m5": _floatish(latest_snapshot.get("volume_m5")),
            }
        )

    for label, snapshot in _ordered_horizons(quality_record):
        path.append(
            {
                "label": label,
                "captured_at": snapshot.get("captured_at"),
                "age_s": _update_age_seconds(signal_time, snapshot, fallback=fallback_signal_epoch),
                "market_state": _map_market_state(snapshot),
                "price_change_pct": _price_proxy(snapshot),
                "liq_usd": _floatish(snapshot.get("liq_usd")),
                "volume_m5": _floatish(snapshot.get("volume_m5")),
            }
        )

    path.sort(key=lambda item: (float(item.get("age_s") or 0.0), str(item.get("label") or "")))
    return path


def _build_updates(signal_time: str, quality_record: Mapping[str, Any]) -> list[ReplayUpdate]:
    updates: list[ReplayUpdate] = []
    fallback_signal_epoch = _signal_epoch(signal_time)

    latest = quality_record.get("latest")
    latest_snapshot = latest if isinstance(latest, Mapping) else None
    if latest_snapshot is not None:
        market_state = _map_market_state(latest_snapshot)
        updates.append(
            _snapshot_to_update(
                signal_time,
                latest_snapshot,
                label="latest",
                market_state=market_state,
                fallback=fallback_signal_epoch,
            )
        )

    for label, snapshot in _ordered_horizons(quality_record):
        updates.append(
            _snapshot_to_update(
                signal_time,
                snapshot,
                label=label,
                market_state=_map_market_state(snapshot),
                fallback=fallback_signal_epoch,
            )
        )

    updates.sort(key=lambda item: (item.age_s, item.timestamp or "", item.market_posture or ""))
    return updates


def _snapshot_to_update(
    signal_time: str,
    snapshot: Mapping[str, Any],
    *,
    label: str,
    market_state: str,
    fallback: float,
) -> ReplayUpdate:
    timestamp = snapshot.get("captured_at")
    age_s = _update_age_seconds(signal_time, snapshot, fallback=fallback)

    market_posture = str(snapshot.get("market_posture") or _market_state_to_posture(market_state) or "")
    posture_reasons = list(snapshot.get("posture_reasons") or [])
    participation = str(snapshot.get("participation") or snapshot.get("volume_state") or "")
    data_confidence = str(snapshot.get("data_confidence") or "")
    extension_state = str(snapshot.get("extension_state") or _market_state_to_posture(market_state) or "")

    raw_keys = {
        "captured_at",
        "age_seconds",
        "horizon",
        "market_state",
        "market_posture",
        "posture_reasons",
        "participation",
        "data_confidence",
        "extension_state",
        "data_quality_risk",
        "conviction",
        "timestamp",
    }
    raw = {k: v for k, v in snapshot.items() if k not in raw_keys}
    raw.setdefault("label", label)

    return ReplayUpdate(
        age_s=age_s,
        conviction=_floatish(snapshot.get("conviction")),
        timestamp=str(timestamp) if timestamp is not None else None,
        market_posture=market_posture,
        posture_reasons=posture_reasons,
        participation=participation,
        data_confidence=data_confidence,
        extension_state=extension_state,
        data_quality_risk=snapshot.get("data_quality_risk"),
        raw=raw,
    )


def _quality_snapshot_summary(quality_record: Mapping[str, Any]) -> dict[str, Any]:
    latest = quality_record.get("latest")
    latest_snapshot = latest if isinstance(latest, Mapping) else None
    horizons = _ordered_horizons(quality_record)
    exact_horizon_labels = [label for label, _snapshot in horizons]
    return {
        "quality_signal_id": quality_record.get("signal_id"),
        "quality_created_at": quality_record.get("created_at"),
        "quality_last_checked_at": quality_record.get("last_checked_at"),
        "has_latest": latest_snapshot is not None,
        "latest_market_state": _map_market_state(latest_snapshot) if latest_snapshot is not None else None,
        "horizon_labels": exact_horizon_labels,
        "horizon_count": len(horizons),
        "forward_horizon_targets": [label for label, _seconds in FORWARD_HORIZON_TARGETS],
        "approximate_forward_horizons": ["m10", "m30"],
        "exact_forward_horizons": [label for label in exact_horizon_labels if label in {"m5", "m15"}],
    }


def _default_strategy_context(signal: SignalRecord, quality_record: Mapping[str, Any]) -> dict[str, Any]:
    latest = quality_record.get("latest")
    latest_snapshot = latest if isinstance(latest, Mapping) else None
    horizon_labels = [label for label, _snapshot in _ordered_horizons(quality_record)]
    return {
        "conviction": signal.conviction,
        "conviction_level": signal.conviction_level,
        "momentum_score": signal.momentum_score,
        "maturity_score": signal.maturity_score,
        "maturity_delta": signal.maturity_delta,
        "maturity_phase": signal.maturity_phase,
        "signal_profile": signal.signal_profile,
        "continuation_style": signal.continuation_style,
        "is_mature": signal.is_mature,
        "horizon_labels": horizon_labels,
        "latest_market_state": _map_market_state(latest_snapshot),
        "latest_price_change_pct": _price_proxy(latest_snapshot),
    }


def _build_market_outcome(signal: SignalRecord, quality_record: Mapping[str, Any], updates: list[ReplayUpdate]) -> ReplayOutcome:
    price_path = _build_price_path(signal.timestamp, quality_record)
    market_horizons, forward_horizons, forward_price_path, horizon_returns = _build_forward_market_horizons(signal.timestamp, quality_record)
    forward_returns = list(horizon_returns.values())
    final_horizon = market_horizons[-1] if market_horizons else None
    final_price_change = float(final_horizon.get("price_change_pct") or 0.0) if final_horizon else 0.0
    max_favorable = max([value for value in forward_returns if value > 0.0], default=0.0)
    max_adverse = min([value for value in forward_returns if value < 0.0], default=0.0)

    final_action = "hold"
    if final_horizon is not None:
        final_action = _market_state_to_action(str(final_horizon.get("market_state") or ""))

    if updates:
        last_update = updates[-1]
        if last_update.market_posture == "broken":
            final_action = "exit"
        elif last_update.market_posture == "weakening" and final_action == "hold":
            final_action = "trim"

    return ReplayOutcome(
        final_action=final_action,
        realized_pnl_pct=final_price_change,
        max_favorable_excursion_pct=max_favorable,
        max_adverse_excursion_pct=max_adverse,
        final_price_change_pct=final_price_change,
        price_path=price_path,
        forward_price_path=forward_price_path,
        market_horizons=market_horizons,
        forward_horizons=forward_horizons,
        horizon_returns=horizon_returns,
        raw={
            "trajectory_source": "signal_quality",
            "trajectory_points": len(price_path),
            "forward_horizon_count": len(market_horizons),
            "approximate_forward_horizons": [entry["horizon"] for entry in market_horizons if entry.get("approximate")],
            "signal_quality_signal_id": quality_record.get("signal_id"),
        },
    )


class HistoricalReplayCaseBuilder:
    """Build replay cases from Valkey-backed ledger and signal-quality snapshots."""

    def __init__(
        self,
        ledger: Ledger,
        quality_store: SignalQualityStore,
        *,
        enrichment_hook: EnrichmentHook | None = None,
    ) -> None:
        self.ledger = ledger
        self.quality_store = quality_store
        self.enrichment_hook = enrichment_hook

    async def build_recent_cases(
        self,
        *,
        limit: int = 50,
        include_missing_quality: bool = False,
    ) -> tuple[list[ReplayCase], dict[str, Any]]:
        signals = await self.ledger.list_recent(limit=limit)
        cases: list[ReplayCase] = []
        summary = {
            "signals_scanned": len(signals),
            "quality_matched": 0,
            "quality_missing": 0,
            "cases_built": 0,
            "horizon_updates": 0,
        }

        for signal in signals:
            quality = await self.quality_store.get(signal.signal_id)
            if quality is None:
                summary["quality_missing"] += 1
                if not include_missing_quality:
                    continue
                quality = self._empty_quality_record(signal)
            else:
                summary["quality_matched"] += 1

            case = self.build_case(signal, quality)
            cases.append(case)
            summary["cases_built"] += 1
            summary["horizon_updates"] += len(case.se_updates)

        summary["signal_limit"] = limit
        summary["include_missing_quality"] = include_missing_quality
        return cases, summary

    def build_case(self, signal: SignalRecord, quality_record: Mapping[str, Any]) -> ReplayCase:
        quality_record = dict(quality_record)
        quality_joined = _quality_joined(quality_record)
        updates = _build_updates(signal.timestamp, quality_record)
        market_outcome = _build_market_outcome(signal, quality_record, updates)
        trade_outcome = market_outcome
        signal_snapshot = self._build_signal_snapshot(signal, quality_record, quality_joined)
        provider_context = self._build_provider_context(signal, quality_record, quality_joined)
        strategy_context = _default_strategy_context(signal, quality_record)
        metadata = self._build_metadata(signal, quality_record, updates, quality_joined)

        enrichment_payload: Mapping[str, Any] | None = None
        if self.enrichment_hook is not None:
            enrichment_payload = self.enrichment_hook(signal, quality_record)

        if enrichment_payload:
            signal_snapshot = self._merge_section(signal_snapshot, enrichment_payload.get("signal_snapshot"))
            provider_context = self._merge_section(provider_context, enrichment_payload.get("provider_context"))
            strategy_context = self._merge_section(strategy_context, enrichment_payload.get("strategy_context"))
            metadata = self._merge_section(metadata, enrichment_payload.get("metadata"))
            market_outcome = self._merge_outcome(market_outcome, enrichment_payload.get("market_outcome"))
            trade_outcome = self._merge_outcome(trade_outcome, enrichment_payload.get("trade_outcome"))
            if not trade_outcome.as_dict():
                trade_outcome = market_outcome
            elif not market_outcome.as_dict():
                market_outcome = trade_outcome
            metadata["enrichment_used"] = True
        else:
            metadata["enrichment_used"] = False

        return ReplayCase(
            mint=signal.mint,
            signal_id=signal.signal_id,
            signal_time=signal.timestamp,
            signal_snapshot=signal_snapshot,
            se_updates=updates,
            market_outcome=market_outcome,
            trade_outcome=trade_outcome,
            provider_context=provider_context,
            strategy_context=strategy_context,
            metadata=metadata,
        )

    def write_jsonl(self, path: Path, cases: Iterable[ReplayCase]) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(case.as_dict(), sort_keys=True, default=str) for case in cases]
        path.write_text("\n".join(lines) + ("\n" if lines else ""))
        return len(lines)

    def summarize_cases(self, cases: Iterable[ReplayCase]) -> dict[str, Any]:
        case_list = list(cases)
        horizon_counts: dict[str, int] = {}
        for case in case_list:
            for update in case.se_updates:
                label = str(update.raw.get("label") or update.market_posture or "unknown")
                horizon_counts[label] = horizon_counts.get(label, 0) + 1

        return {
            "cases": len(case_list),
            "signals": len(case_list),
            "horizon_updates": sum(len(case.se_updates) for case in case_list),
            "horizon_labels": horizon_counts,
        }

    def _empty_quality_record(self, signal: SignalRecord) -> QualityRecord:
        return {
            "signal_id": signal.signal_id,
            "mint": signal.mint,
            "score": signal.conviction,
            "conviction": signal.conviction,
            "signal_timestamp": signal.timestamp,
            "created_at": None,
            "last_checked_at": None,
            "latest": None,
            "horizons": {},
        }

    def _build_signal_snapshot(
        self,
        signal: SignalRecord,
        quality_record: Mapping[str, Any],
        quality_joined: bool,
    ) -> dict[str, Any]:
        snapshot = asdict(signal)
        snapshot.update(
            {
                "signal_source": "ledger",
                "signal_quality_joined": quality_joined,
                "signal_quality_record_id": quality_record.get("signal_id"),
            }
        )
        return snapshot

    def _build_provider_context(
        self,
        signal: SignalRecord,
        quality_record: Mapping[str, Any],
        quality_joined: bool,
    ) -> dict[str, Any]:
        quality_summary = _quality_snapshot_summary(quality_record)
        return {
            "data_source": "ledger+signal_quality",
            "ledger_source": signal.source,
            "source_detail": signal.source_detail,
            "source_platform": signal.source_platform,
            "trade_venue": signal.trade_venue,
            "signal_quality_joined": quality_joined,
            "signal_quality": quality_summary,
        }

    def _build_metadata(
        self,
        signal: SignalRecord,
        quality_record: Mapping[str, Any],
        updates: list[ReplayUpdate],
        quality_joined: bool,
    ) -> dict[str, Any]:
        return {
            "builder": "historical_replay_case_builder",
            "builder_version": 1,
            "built_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "quality_signal_id": quality_record.get("signal_id"),
            "quality_joined": quality_joined,
            "quality_horizon_count": len(_ordered_horizons(quality_record)),
            "quality_has_latest": isinstance(quality_record.get("latest"), Mapping),
            "forward_horizon_labels": [label for label, _seconds in FORWARD_HORIZON_TARGETS],
            "forward_horizon_exact_labels": [label for label, _seconds in FORWARD_HORIZON_TARGETS if label in {"m5", "m15"}],
            "forward_horizon_approximate_labels": ["m10", "m30"],
            "update_count": len(updates),
            "signal_source": signal.source,
            "signal_bot_id": signal.bot_id,
        }

    @staticmethod
    def _merge_section(base: dict[str, Any], overlay: Mapping[str, Any] | None) -> dict[str, Any]:
        if not overlay:
            return base
        merged = dict(base)
        merged.update(dict(overlay))
        return merged

    @staticmethod
    def _merge_outcome(base: ReplayOutcome, overlay: Mapping[str, Any] | None) -> ReplayOutcome:
        if not overlay:
            return base
        payload = base.as_dict()
        payload.update(dict(overlay))
        price_path = payload.get("price_path") or []
        if not isinstance(price_path, list):
            price_path = list(price_path)
        return ReplayOutcome(
            final_action=str(payload.get("final_action") or ""),
            realized_pnl_pct=_floatish(payload.get("realized_pnl_pct")),
            max_favorable_excursion_pct=_floatish(payload.get("max_favorable_excursion_pct")),
            max_adverse_excursion_pct=_floatish(payload.get("max_adverse_excursion_pct")),
            final_price_change_pct=_floatish(payload.get("final_price_change_pct")),
            price_path=price_path,
            forward_price_path=list(payload.get("forward_price_path") or []),
            market_horizons=list(payload.get("market_horizons") or []),
            forward_horizons={str(k): dict(v) for k, v in dict(payload.get("forward_horizons") or {}).items()},
            horizon_returns={str(k): float(v) for k, v in dict(payload.get("horizon_returns") or {}).items()},
            raw={
                k: v
                for k, v in payload.items()
                if k
                not in {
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
                }
            },
        )


def format_summary(summary: Mapping[str, Any]) -> str:
    return json.dumps(dict(summary), sort_keys=True)
