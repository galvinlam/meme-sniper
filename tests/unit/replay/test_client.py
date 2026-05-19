from __future__ import annotations

import json
from unittest.mock import patch

from src.replay.client import OpenAICompatibleReplayClient, ReplayClientConfig


class _FakeResponse:
    def __init__(self, body: str):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        return False

    def read(self) -> bytes:
        return self._body.encode("utf-8")


def test_generate_with_response_parses_fenced_json_and_returns_raw_response():
    client = OpenAICompatibleReplayClient(
        ReplayClientConfig(
            base_url="https://example.invalid/v1",
            api_key="test-key",
            model="test-model",
            timeout_seconds=5.0,
        )
    )
    response_body = json.dumps(
        {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "message": {
                        "content": "```json\n{\"decision\":\"hold_runner\",\"confidence\":0.91,\"reason_codes\":[\"runner_after_tp2\"],\"data_quality_risk\":\"low\"}\n```"
                    }
                }
            ],
        }
    )
    with patch("src.replay.client.request.urlopen", return_value=_FakeResponse(response_body)) as mocked:
        result = client.generate_with_response("system", "{}")

    assert result.decision.decision == "hold_runner"
    assert result.decision.confidence == 0.91
    assert result.raw_response["id"] == "chatcmpl-1"
    assert result.decision.raw["parsed_response"]["decision"] == "hold_runner"
    assert result.decision.raw["raw_response"]["id"] == "chatcmpl-1"
    assert mocked.called


def test_generate_returns_decision_only():
    client = OpenAICompatibleReplayClient(
        ReplayClientConfig(
            base_url="https://example.invalid/v1",
            api_key="test-key",
            model="test-model",
            timeout_seconds=5.0,
        )
    )
    response_body = json.dumps(
        {"choices": [{"message": {"content": "{\"decision\":\"exit\"}"}}]}
    )
    with patch("src.replay.client.request.urlopen", return_value=_FakeResponse(response_body)):
        decision = client.generate("system", "{}")

    assert decision.decision == "exit"


def test_from_env_accepts_openai_style_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("AI_REPLAY_MODEL", "test-model")
    client = OpenAICompatibleReplayClient.from_env()

    assert client.config.api_key == "k"
    assert client.config.base_url == "https://api.example.com/v1"
    assert client.config.model == "test-model"
