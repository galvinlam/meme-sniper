"""Data models for offline AI replay of exit / runner decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(slots=True)
class ReplayUpdate:
    """A single SE signal_update snapshot used for replay."""

    age_s: float
    conviction: float = 0.0
    timestamp: Optional[str] = None
    market_posture: str = ""
    posture_reasons: list[str] = field(default_factory=list)
    participation: str = ""
    data_confidence: str = ""
    extension_state: str = ""
    data_quality_risk: Optional[str] = None
    raw: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data = {
            "age_s": self.age_s,
            "conviction": self.conviction,
            "timestamp": self.timestamp,
            "market_posture": self.market_posture,
            "posture_reasons": self.posture_reasons,
            "participation": self.participation,
            "data_confidence": self.data_confidence,
            "extension_state": self.extension_state,
            "data_quality_risk": self.data_quality_risk,
        }
        data.update(self.raw)
        return data


@dataclass(slots=True)
class ReplayOutcome:
    """Observed post-decision outcome metrics."""

    final_action: str = ""
    realized_pnl_pct: float = 0.0
    max_favorable_excursion_pct: float = 0.0
    max_adverse_excursion_pct: float = 0.0
    final_price_change_pct: float = 0.0
    price_path: list[dict[str, Any]] = field(default_factory=list)
    forward_price_path: list[dict[str, Any]] = field(default_factory=list)
    market_horizons: list[dict[str, Any]] = field(default_factory=list)
    forward_horizons: dict[str, dict[str, Any]] = field(default_factory=dict)
    horizon_returns: dict[str, float] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data = {
            "final_action": self.final_action,
            "realized_pnl_pct": self.realized_pnl_pct,
            "max_favorable_excursion_pct": self.max_favorable_excursion_pct,
            "max_adverse_excursion_pct": self.max_adverse_excursion_pct,
            "final_price_change_pct": self.final_price_change_pct,
            "price_path": self.price_path,
            "forward_price_path": self.forward_price_path,
            "market_horizons": self.market_horizons,
            "forward_horizons": self.forward_horizons,
            "horizon_returns": self.horizon_returns,
        }
        data.update(self.raw)
        return data


@dataclass(slots=True)
class ReplayDecision:
    """AI output parsed from the model response."""

    decision: str
    confidence: float = 0.0
    reason_codes: list[str] = field(default_factory=list)
    data_quality_risk: Optional[str] = None
    requires_confirmation: Optional[bool] = None
    suggested_hold_seconds: Optional[int] = None
    parabolic_exhaustion_risk: Optional[str] = None
    giveback_protection: Optional[str] = None
    raw: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data = {
            "decision": self.decision,
            "confidence": self.confidence,
            "reason_codes": self.reason_codes,
            "data_quality_risk": self.data_quality_risk,
            "requires_confirmation": self.requires_confirmation,
            "suggested_hold_seconds": self.suggested_hold_seconds,
            "parabolic_exhaustion_risk": self.parabolic_exhaustion_risk,
            "giveback_protection": self.giveback_protection,
        }
        data.update(self.raw)
        return data


def _outcome_has_content(outcome: ReplayOutcome) -> bool:
    return bool(
        outcome.final_action
        or outcome.realized_pnl_pct
        or outcome.max_favorable_excursion_pct
        or outcome.max_adverse_excursion_pct
        or outcome.final_price_change_pct
        or outcome.price_path
        or outcome.forward_price_path
        or outcome.market_horizons
        or outcome.forward_horizons
        or outcome.horizon_returns
        or outcome.raw
    )


@dataclass(slots=True)
class ReplayCase:
    """A single historical signal + update trajectory to replay."""

    mint: str
    signal_id: str
    signal_time: str
    signal_snapshot: dict[str, Any]
    se_updates: list[ReplayUpdate] = field(default_factory=list)
    market_outcome: ReplayOutcome = field(default_factory=ReplayOutcome)
    trade_outcome: ReplayOutcome = field(default_factory=ReplayOutcome)
    provider_context: dict[str, Any] = field(default_factory=dict)
    strategy_context: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "mint": self.mint,
            "signal_id": self.signal_id,
            "signal_time": self.signal_time,
            "signal_snapshot": self.signal_snapshot,
            "se_updates": [update.as_dict() for update in self.se_updates],
            "provider_context": self.provider_context,
            "strategy_context": self.strategy_context,
            "metadata": self.metadata,
        }
        if _outcome_has_content(self.market_outcome):
            payload["market_outcome"] = self.market_outcome.as_dict()
        if _outcome_has_content(self.trade_outcome):
            payload["trade_outcome"] = self.trade_outcome.as_dict()
        return payload
