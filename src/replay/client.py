"""OpenAI-compatible client for offline replay experiments."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib import error, request

from .models import ReplayDecision


@dataclass(slots=True)
class ReplayClientConfig:
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 30.0
    temperature: float = 0.0


@dataclass(slots=True)
class ReplayJudgeResult:
    decision: ReplayDecision
    raw_response: dict[str, Any]
    response_content: str


class OpenAICompatibleReplayClient:
    """Tiny OpenAI-compatible chat client used by the replay harness."""

    def __init__(self, config: ReplayClientConfig):
        self.config = config

    @classmethod
    def from_env(
        cls,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> "OpenAICompatibleReplayClient":
        resolved_api_key = api_key or os.environ.get("AI_REPLAY_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        resolved_base_url = (
            base_url
            or os.environ.get("AI_REPLAY_API_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or "https://api.openai.com/v1"
        )
        resolved_model = model or os.environ.get("AI_REPLAY_MODEL") or "gpt-4o-mini"
        timeout_env = os.environ.get("AI_REPLAY_TIMEOUT_SECONDS")
        resolved_timeout = timeout_seconds
        if timeout_env:
            try:
                resolved_timeout = float(timeout_env)
            except ValueError:
                pass
        return cls(
            ReplayClientConfig(
                base_url=resolved_base_url.rstrip("/"),
                api_key=resolved_api_key,
                model=resolved_model,
                timeout_seconds=resolved_timeout,
            )
        )

    def generate(self, system_prompt: str, user_json: str) -> ReplayDecision:
        return self.generate_with_response(system_prompt, user_json).decision

    def generate_with_response(self, system_prompt: str, user_json: str) -> ReplayJudgeResult:
        response = self._chat_completion(system_prompt, user_json)
        content = _extract_content(response)
        parsed = _parse_json_object(content)
        decision = _decision_from_payload(parsed)
        decision.raw.setdefault("parsed_response", parsed)
        decision.raw.setdefault("raw_response", response)
        decision.raw.setdefault("response_content", content)
        return ReplayJudgeResult(decision=decision, raw_response=response, response_content=content)

    def _chat_completion(self, system_prompt: str, user_json: str) -> dict[str, Any]:
        if not self.config.api_key:
            raise RuntimeError("AI replay request failed: missing API key")

        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_json},
            ],
            "response_format": {"type": "json_object"},
        }
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self.config.base_url}/chat/completions",
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
        )
        try:
            with request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise RuntimeError(f"AI replay request failed: {exc.code} {body}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"AI replay request failed: {exc.reason}") from exc

        return json.loads(raw)


def _extract_content(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("AI replay response missing choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("AI replay response message.content must be a string")
    return content


def _parse_json_object(content: str) -> dict[str, Any]:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
            stripped = "\n".join(lines[1:-1]).strip()
    return json.loads(stripped)


def _decision_from_payload(payload: dict[str, Any]) -> ReplayDecision:
    reason_codes = payload.get("reason_codes") or []
    if not isinstance(reason_codes, list):
        reason_codes = [str(reason_codes)]
    return ReplayDecision(
        decision=str(payload.get("decision") or "unknown"),
        confidence=float(payload.get("confidence") or 0.0),
        reason_codes=[str(item) for item in reason_codes],
        data_quality_risk=payload.get("data_quality_risk"),
        requires_confirmation=payload.get("requires_confirmation"),
        suggested_hold_seconds=payload.get("suggested_hold_seconds"),
        parabolic_exhaustion_risk=payload.get("parabolic_exhaustion_risk"),
        giveback_protection=payload.get("giveback_protection"),
        raw=payload,
    )
