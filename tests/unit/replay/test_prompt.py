from src.replay.models import ReplayCase, ReplayOutcome, ReplayUpdate
from src.replay.prompt import build_decision_packet, build_prompt_payload, render_prompt_json


def make_case() -> ReplayCase:
    return ReplayCase(
        mint="MINT1",
        signal_id="sig-1",
        signal_time="2026-04-01T18:00:00Z",
        signal_snapshot={"conviction": 72.5, "liq_usd": 41000.0},
        se_updates=[
            ReplayUpdate(age_s=0, conviction=72.5, market_posture="healthy"),
            ReplayUpdate(age_s=60, conviction=68.2, market_posture="weakening"),
        ],
        market_outcome=ReplayOutcome(
            final_action="exit",
            realized_pnl_pct=12.5,
            market_horizons=[{"horizon": "m30", "price_change_pct": 12.5, "approximate": True}],
            forward_price_path=[{"horizon": "m30", "price_change_pct": 12.5}],
            horizon_returns={"m30": 12.5},
        ),
        trade_outcome=ReplayOutcome(final_action="legacy_exit", realized_pnl_pct=-99.0),
        provider_context={"gecko_429_recent": True, "fallback_used": True, "signal_quality": {"horizon_labels": ["m5", "m15"]}},
        strategy_context={"decision_scope": "post_tp2_runner_management"},
    )


def test_build_decision_packet_uses_latest_update():
    packet = build_decision_packet(make_case())
    assert packet["mint"] == "MINT1"
    assert packet["latest_update"]["age_s"] == 60
    assert packet["recent_updates"][0]["age_s"] == 0
    assert packet["recent_updates"][1]["market_posture"] == "weakening"
    assert packet["market_outcome"]["final_action"] == "exit"
    assert packet["forward_horizons"]["m30"]["source_labels"] == ["m30"]
    assert packet["forward_horizon_notes"]["exact_source_labels"] == ["m5", "m15"]
    assert packet["trade_outcome"]["final_action"] == "legacy_exit"


def test_build_prompt_payload_is_structured():
    payload = build_prompt_payload(make_case(), mode="runner")
    assert payload["system_prompt"].startswith("You are a runner-management assistant")
    assert payload["user_packet"]["mode"] == "runner"
    assert payload["expected_schema"]["decision"] == "hold_runner|trim_runner|exit_runner"


def test_build_prompt_payload_uses_exit_schema_in_exit_mode():
    payload = build_prompt_payload(make_case(), mode="exit")
    assert payload["expected_schema"]["decision"] == "hold|soft_trim|hard_trim|exit"


def test_render_prompt_json_contains_case_fields():
    text = render_prompt_json(make_case())
    assert '"signal_id":"sig-1"' in text
    assert '"gecko_429_recent":true' in text.lower()
