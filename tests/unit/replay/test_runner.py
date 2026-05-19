import json
from pathlib import Path

from src.replay.models import ReplayCase, ReplayOutcome, ReplayUpdate
from src.replay.runner import evaluate_case, load_case_json, load_cases_jsonl, write_results_jsonl


class FakeClient:
    def __init__(self):
        self.calls = []

    def generate(self, system_prompt: str, user_json: str):
        self.calls.append((system_prompt, user_json))
        from src.replay.models import ReplayDecision

        return ReplayDecision(
            decision="hold_runner",
            confidence=0.81,
            reason_codes=["runner_after_tp2"],
            data_quality_risk="medium",
        )


class FakeClientWithResponse(FakeClient):
    def generate_with_response(self, system_prompt: str, user_json: str):
        self.calls.append((system_prompt, user_json))
        from src.replay.client import ReplayJudgeResult
        from src.replay.models import ReplayDecision

        return ReplayJudgeResult(
            decision=ReplayDecision(
                decision="hold_runner",
                confidence=0.91,
                reason_codes=["runner_after_tp2"],
                data_quality_risk="low",
                raw={"parsed_response": {"decision": "hold_runner"}},
            ),
            raw_response={"id": "chatcmpl-123", "choices": []},
            response_content='{"decision":"hold_runner"}',
        )


class FailingClient:
    def generate(self, system_prompt: str, user_json: str):
        raise RuntimeError("boom")


def make_case() -> ReplayCase:
    return ReplayCase(
        mint="MINT2",
        signal_id="sig-2",
        signal_time="2026-04-01T18:10:00Z",
        signal_snapshot={"conviction": 77.5},
        se_updates=[ReplayUpdate(age_s=0, conviction=77.5, market_posture="healthy")],
        market_outcome=ReplayOutcome(
            final_action="exit",
            realized_pnl_pct=14.0,
            market_horizons=[{"horizon": "m30", "price_change_pct": 14.0, "approximate": True, "source_labels": ["m15", "latest"]}],
            forward_horizons={"m30": {"horizon": "m30", "price_change_pct": 14.0, "approximate": True, "source_labels": ["m15", "latest"]}},
            forward_price_path=[{"horizon": "m30", "price_change_pct": 14.0}],
            horizon_returns={"m30": 14.0},
        ),
        trade_outcome=ReplayOutcome(final_action="hold", realized_pnl_pct=-14.0),
        provider_context={"fallback_used": False},
    )


def test_load_case_json_parses_case():
    case = load_case_json(
        {
            "mint": "MINT3",
            "signal_id": "sig-3",
            "signal_time": "2026-04-01T18:20:00Z",
            "signal_snapshot": {"conviction": 70},
            "se_updates": [{"age_s": 0, "conviction": 70, "market_posture": "healthy"}],
            "market_outcome": {
                "final_action": "exit",
                "realized_pnl_pct": 9.0,
                "market_horizons": [{"horizon": "m30", "price_change_pct": 9.0, "approximate": True, "source_labels": ["m15", "latest"]}],
                "forward_horizons": {"m30": {"horizon": "m30", "price_change_pct": 9.0, "approximate": True, "source_labels": ["m15", "latest"]}},
                "forward_price_path": [{"horizon": "m30", "price_change_pct": 9.0}],
                "horizon_returns": {"m30": 9.0},
            },
            "trade_outcome": {"final_action": "hold", "realized_pnl_pct": 1.0},
            "provider_context": {"gecko_429_recent": False},
        }
    )
    assert case.mint == "MINT3"
    assert case.se_updates[0].market_posture == "healthy"
    assert case.market_outcome.realized_pnl_pct == 9.0
    assert case.market_outcome.forward_horizons["m30"]["source_labels"] == ["m15", "latest"]
    assert case.market_outcome.horizon_returns["m30"] == 9.0
    assert case.trade_outcome.realized_pnl_pct == 1.0


def test_load_cases_jsonl(tmp_path: Path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "mint": "MINT4",
                "signal_id": "sig-4",
                "signal_time": "2026-04-01T18:30:00Z",
                "signal_snapshot": {"conviction": 74},
                "se_updates": [],
                "trade_outcome": {"final_action": "exit"},
                "provider_context": {},
            }
        )
        + "\n"
    )
    cases = load_cases_jsonl(path)
    assert len(cases) == 1
    assert cases[0].signal_id == "sig-4"
    assert cases[0].market_outcome.final_action == "exit"


def test_evaluate_case_dry_run(tmp_path: Path):
    case = make_case()
    result = evaluate_case(case, dry_run=True)
    assert result["ai_decision"]["decision"] == "dry_run"
    assert result["ai_response"] is None
    assert result["raw_ai_response"] is None
    assert result["comparison"]["se_action"] == "hold"
    assert result["comparison"]["final_action"] == "exit"
    assert result["comparison"]["outcome_label"] == "profitable"
    assert result["mint"] == "MINT2"


def test_evaluate_case_with_client():
    case = make_case()
    client = FakeClient()
    result = evaluate_case(case, client=client, dry_run=False)
    assert result["ai_decision"]["decision"] == "hold_runner"
    assert result["market_outcome"]["final_action"] == "exit"
    assert result["forward_horizons"]["m30"]["source_labels"] == ["m15", "latest"]
    assert result["market_horizons"][0]["horizon"] == "m30"
    assert result["horizon_returns"]["m30"] == 14.0
    assert result["trade_outcome"]["final_action"] == "hold"
    assert result["ai_response"] is None
    assert client.calls


def test_evaluate_case_persists_raw_ai_response():
    case = make_case()
    client = FakeClientWithResponse()
    result = evaluate_case(case, client=client, dry_run=False)
    assert result["ai_decision"]["confidence"] == 0.91
    assert result["ai_response"]["id"] == "chatcmpl-123"
    assert result["raw_ai_response"]["id"] == "chatcmpl-123"
    assert result["ai_decision"]["parsed_response"]["decision"] == "hold_runner"


def test_evaluate_case_falls_back_on_ai_failure():
    case = make_case()
    result = evaluate_case(case, client=FailingClient(), dry_run=False)
    assert result["ai_decision"]["decision"] == "unknown"
    assert result["ai_error"] == "boom"
    assert result["comparison"]["agreement"] is False


def test_write_results_jsonl(tmp_path: Path):
    path = tmp_path / "results.jsonl"
    write_results_jsonl(path, [{"a": 1}, {"b": 2}])
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["a"] == 1
