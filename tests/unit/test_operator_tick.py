"""Tests for operator_tick monitoring summary helpers."""

from datetime import datetime, timezone
from unittest.mock import patch

from scripts.operator_tick import Verdict, build_message, classify


def _status() -> dict:
    return {
        "systemd": {
            "ActiveState": "active",
            "SubState": "running",
            "NRestarts": "0",
            "ExecMainPID": "1234",
        },
        "snapshot": {
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "any_down": [],
            "any_degraded": [],
            "features": {
                "pumpportal_enabled": False,
            },
            "providers": {
                "pumpswap": {
                    "status": "healthy",
                    "consecutive_failures": 0,
                    "error_rate_5m_pct": 0.0,
                    "error_rate_15m_pct": 0.0,
                    "last_success_ago_s": 0.3,
                },
            },
            "feed_freshness": {
                "pumpswap": {
                    "last_message_ago_s": 0.2,
                },
                "raydium": {
                    "last_message_ago_s": 0.4,
                },
            },
            "counts": {
                "signals_fired_5m": 1,
                "signals_fired_1h": 3,
                "signals_fired_6h": 5,
                "signals_fired_24h": 8,
                "signaled_total": 42,
                "signaled_tracking_active": 2,
                "hotlist_active": 4,
                "pumpswap_direct_pools_5m": 7,
                "pumpswap_direct_pools_15m": 19,
                "graduations_seen_15m": 6,
                "raydium_direct_pools_5m": 1,
                "raydium_direct_pools_15m": 2,
                "raydium_graduations_15m": 1,
            },
            "last_signal_at": "2026-03-26T11:45:00Z",
        },
    }


def test_classify_healthy_status():
    with patch("scripts.operator_tick._live_engine_process_count", return_value=0):
        verdict = classify(_status(), 600.0)
    assert verdict == Verdict(
        name="healthy",
        primary_cause="engine and datasource health are normal",
        action="none",
    )


def test_classify_stale_pumpportal_requests_restart():
    status = _status()
    status["snapshot"]["features"]["pumpportal_enabled"] = True
    status["snapshot"]["providers"]["pumpportal"] = {
        "status": "healthy",
        "consecutive_failures": 0,
        "error_rate_5m_pct": 0.0,
        "error_rate_15m_pct": 0.0,
        "last_success_ago_s": 3.2,
    }
    status["snapshot"]["feed_freshness"]["pumpportal"] = {
        "last_message_ago_s": 12.0,
        "stale_feed_seconds": 600.0,
        "is_stale": False,
    }
    status["snapshot"]["feed_freshness"]["pumpportal"]["is_stale"] = True
    status["snapshot"]["feed_freshness"]["pumpportal"]["last_message_ago_s"] = 1200.0

    with patch("scripts.operator_tick._live_engine_process_count", return_value=0):
        verdict = classify(status, 600.0)

    assert verdict.name == "coverage_impaired"
    assert verdict.action == "restart_service"
    assert "PumpPortal feed is stale" in verdict.primary_cause


def test_classify_healthy_when_running_outside_systemd():
    status = _status()
    status["systemd"]["ActiveState"] = "inactive"
    status["systemd"]["SubState"] = "dead"

    with patch("scripts.operator_tick._live_engine_process_count", return_value=1):
        verdict = classify(status, 600.0)

    assert verdict == Verdict(
        name="healthy",
        primary_cause="engine is healthy and running outside systemd",
        action="none",
    )


def test_build_message_contains_html_sections():
    message = build_message(
        Verdict(name="healthy", primary_cause="engine and datasource health are normal"),
        _status(),
        "",
        600.0,
    )

    assert "<b>meme-hunter</b>" in message
    assert "<b>Feeds</b>" in message
    assert "<b>Providers</b>" in message
    assert "<b>Signals</b>" in message
    assert "<code>5m 1 | 1h 3 | 6h 5 | 24h 8</code>" in message
    assert "PumpPortal grads" not in message
    assert "pumpportal" not in message
