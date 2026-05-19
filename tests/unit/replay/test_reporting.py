from __future__ import annotations

import json
from pathlib import Path

from src.replay.reporting import format_report, load_results_jsonl, summarize_results


def make_result(
    *,
    ai_action: str,
    se_action: str,
    agreement: bool,
    aggression_delta: int,
    outcome_label: str,
    market_final_action: str,
    trade_final_action: str,
    market_realized_pnl_pct: float = 12.5,
    trade_realized_pnl_pct: float = -12.5,
    market_final_price_change_pct: float | None = None,
    trade_final_price_change_pct: float | None = None,
    confidence: float = 0.0,
) -> dict[str, object]:
    horizon_returns = {
        "m5": market_realized_pnl_pct * 0.25,
        "m10": market_realized_pnl_pct * 0.5,
        "m15": market_realized_pnl_pct * 0.75,
        "m30": market_realized_pnl_pct,
    }
    market_horizons = [
        {
            "horizon": "m5",
            "target_age_s": 300,
            "age_s": 300,
            "price_change_pct": horizon_returns["m5"],
            "market_state": "holding" if horizon_returns["m5"] >= 0 else "fading",
            "approximate": False,
            "approximation_method": "exact",
            "source_labels": ["m5"],
        },
        {
            "horizon": "m10",
            "target_age_s": 600,
            "age_s": 600,
            "price_change_pct": horizon_returns["m10"],
            "market_state": "holding" if horizon_returns["m10"] >= 0 else "fading",
            "approximate": True,
            "approximation_method": "interpolated",
            "source_labels": ["m5", "m15"],
        },
        {
            "horizon": "m15",
            "target_age_s": 900,
            "age_s": 900,
            "price_change_pct": horizon_returns["m15"],
            "market_state": "holding" if horizon_returns["m15"] >= 0 else "fading",
            "approximate": False,
            "approximation_method": "exact",
            "source_labels": ["m15"],
        },
        {
            "horizon": "m30",
            "target_age_s": 1800,
            "age_s": 1800,
            "price_change_pct": horizon_returns["m30"],
            "market_state": "holding" if horizon_returns["m30"] >= 0 else "fading",
            "approximate": True,
            "approximation_method": "extrapolated",
            "source_labels": ["m15", "latest"],
        },
    ]
    return {
        "mint": "mint-1",
        "signal_id": "sig-1",
        "signal_time": "2026-04-01T18:00:00Z",
        "ai_summary": {"decision": ai_action, "confidence": confidence, "reason_codes": ["test_case"]},
        "se_status": {"market_posture": se_action},
        "market_outcome": {
            "final_action": market_final_action,
            "realized_pnl_pct": market_realized_pnl_pct,
            "final_price_change_pct": market_final_price_change_pct
            if market_final_price_change_pct is not None
            else market_realized_pnl_pct,
            "market_horizons": market_horizons,
            "forward_horizons": {item["horizon"]: item for item in market_horizons},
            "forward_price_path": [
                {
                    "horizon": item["horizon"],
                    "target_age_s": item["target_age_s"],
                    "price_change_pct": item["price_change_pct"],
                    "approximate": item["approximate"],
                }
                for item in market_horizons
            ],
            "horizon_returns": horizon_returns,
        },
        "trade_outcome": {
            "final_action": trade_final_action,
            "realized_pnl_pct": trade_realized_pnl_pct,
            "final_price_change_pct": trade_final_price_change_pct
            if trade_final_price_change_pct is not None
            else trade_realized_pnl_pct,
        },
        "comparison": {
            "agreement": agreement,
            "ai_action": ai_action,
            "se_action": se_action,
            "aggression_delta": aggression_delta,
            "ai_more_aggressive": aggression_delta > 0,
            "ai_more_conservative": aggression_delta < 0,
            "final_action": market_final_action,
            "outcome_label": outcome_label,
            "forward_horizon_label": "m30",
            "forward_horizon_return_pct": market_realized_pnl_pct,
            "forward_horizon_count": 4,
            "approximate_forward_horizons": ["m10", "m30"],
            "horizon_returns": horizon_returns,
        },
    }


def test_summarize_results_counts_alignment_and_outcomes():
    summary = summarize_results(
        [
            make_result(
                ai_action="exit",
                se_action="healthy",
                agreement=False,
                aggression_delta=3,
                outcome_label="profitable",
                market_final_action="exit",
                trade_final_action="hold",
                market_realized_pnl_pct=12.5,
                trade_realized_pnl_pct=-12.5,
                confidence=0.9,
            ),
            make_result(
                ai_action="soft_trim",
                se_action="weakening",
                agreement=False,
                aggression_delta=-1,
                outcome_label="loss",
                market_final_action="trim",
                trade_final_action="hold",
                market_realized_pnl_pct=-8.0,
                trade_realized_pnl_pct=-12.5,
                confidence=0.5,
            ),
            make_result(
                ai_action="hold_runner",
                se_action="healthy",
                agreement=True,
                aggression_delta=0,
                outcome_label="flat_or_unclear",
                market_final_action="hold",
                trade_final_action="exit",
                market_realized_pnl_pct=0.0,
                trade_realized_pnl_pct=12.5,
                confidence=0.1,
            ),
        ]
    )

    assert summary["cases"] == 3
    assert summary["agreement_count"] == 2
    assert summary["agreement_rate"] == 2 / 3
    assert summary["ai_more_aggressive_count"] == 1
    assert summary["ai_more_conservative_count"] == 0
    assert summary["neutral_count"] == 2
    assert summary["outcome_labels"] == {
        "profitable": 1,
        "loss": 1,
        "flat_or_unclear": 1,
    }
    assert summary["agreement_by_outcome_label"]["flat_or_unclear"]["agreement_rate"] == 1.0
    assert summary["action_pairings"] == {
        "exit -> hold": 1,
        "soft_trim -> soft_trim": 1,
        "hold -> hold": 1,
    }
    assert summary["confidence_distribution"]["buckets"] == {
        "0-20%": 1,
        "20-40%": 0,
        "40-60%": 1,
        "60-80%": 0,
        "80-100%": 1,
    }
    assert summary["forward_horizon_labels"] == {"m30": 3}
    assert summary["normalized_forward_horizon_labels"] == {"m5": 3, "m10": 3, "m15": 3, "m30": 3}
    assert summary["approximate_forward_horizons"] == {"m10": 3, "m30": 3}
    assert summary["top_ai_se_pairs"][0] == {
        "ai_action": "exit",
        "se_action": "hold",
        "count": 1,
    }


def test_summarize_results_falls_back_to_existing_schema():
    summary = summarize_results(
        [
            {
                "ai_decision": {"decision": "exit"},
                "se_status": {"market_posture": "healthy"},
                "market_outcome": {"final_action": "exit", "realized_pnl_pct": 12.5},
                "trade_outcome": {"final_action": "hold", "realized_pnl_pct": -12.5},
            }
        ]
    )

    assert summary["agreement_count"] == 0
    assert summary["ai_actions"] == {"exit": 1}
    assert summary["se_actions"] == {"hold": 1}
    assert summary["outcome_labels"] == {"profitable": 1}
    assert summary["confidence_distribution"]["buckets"]["0-20%"] == 1


def test_summarize_results_falls_back_to_trade_outcome_only():
    summary = summarize_results(
        [
            {
                "ai_decision": {"decision": "exit"},
                "se_status": {"market_posture": "healthy"},
                "trade_outcome": {"final_action": "exit", "realized_pnl_pct": 12.5},
            }
        ]
    )

    assert summary["agreement_count"] == 0
    assert summary["ai_actions"] == {"exit": 1}
    assert summary["se_actions"] == {"hold": 1}
    assert summary["outcome_labels"] == {"profitable": 1}
    assert summary["confidence_distribution"]["buckets"]["0-20%"] == 1


def test_load_results_jsonl_and_format_report(tmp_path: Path):
    path = tmp_path / "results.jsonl"
    path.write_text(
        json.dumps(
            make_result(
                ai_action="exit",
                se_action="healthy",
                agreement=False,
                aggression_delta=3,
                outcome_label="profitable",
                market_final_action="exit",
                trade_final_action="hold",
                confidence=0.9,
            )
        )
        + "\n"
    )

    results = load_results_jsonl(path)
    summary = summarize_results(results)
    report = format_report(summary)

    assert len(results) == 1
    assert "AI replay report" in report
    assert "outcome basis: normalized forward_horizons" in report
    assert "horizon coverage" in report
    assert "agreement: 0/1" in report
    assert "confidence distribution" in report
    assert "action pairings" in report
    assert "top AI vs SE action pairs" in report
