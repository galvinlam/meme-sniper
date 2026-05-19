#!/usr/bin/env python3
"""Autonomous operator tick for meme-hunter monitoring and safe remediation."""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = Path.home() / ".config" / "meme-hunter" / "operator_state.json"
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 1800
DEFAULT_RESTART_COOLDOWN_SECONDS = 1800
DEFAULT_POST_RESTART_WAIT_SECONDS = 20
DEFAULT_FEED_STALE_SECONDS = 600.0


@dataclass
class Verdict:
    name: str
    primary_cause: str
    action: str = "none"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def run_json_command(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        args,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def load_engine_status() -> dict[str, Any]:
    return run_json_command([sys.executable, "scripts/engine_status.py", "--json"])


def snapshot_age_seconds(snapshot: dict[str, Any]) -> float | None:
    updated_at = snapshot.get("updated_at")
    if not updated_at:
        return None
    try:
        dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, time.time() - dt.timestamp())


def _feed_age(feed: dict[str, Any], name: str) -> float | None:
    value = feed.get(name, {}).get("last_message_ago_s")
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _live_engine_process_count() -> int:
    proc = subprocess.run(
        ["pgrep", "-f", r"python.*-m src\.main"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return 0
    return len([line for line in proc.stdout.splitlines() if line.strip()])


def _engine_running_outside_systemd(status: dict[str, Any], feed_stale_seconds: float) -> bool:
    snapshot = status.get("snapshot", {})
    age_seconds = snapshot_age_seconds(snapshot)
    if age_seconds is None or age_seconds > 120:
        return False
    feed = snapshot.get("feed_freshness", {})
    for name in ("pumpswap", "raydium"):
        age = _feed_age(feed, name)
        if age is not None and age > feed_stale_seconds:
            return False
    return _live_engine_process_count() > 0


def classify(status: dict[str, Any], feed_stale_seconds: float) -> Verdict:
    systemd = status.get("systemd", {})
    snapshot = status.get("snapshot", {})
    features = snapshot.get("features", {})
    any_down = snapshot.get("any_down", [])
    any_degraded = snapshot.get("any_degraded", [])
    feed = snapshot.get("feed_freshness", {})

    if systemd.get("ActiveState") != "active" or systemd.get("SubState") != "running":
        if _engine_running_outside_systemd(status, feed_stale_seconds):
            return Verdict(
                name="healthy",
                primary_cause="engine is healthy and running outside systemd",
            )
        return Verdict(
            name="engine_down",
            primary_cause="meme-hunter service is not active/running",
        )

    age_seconds = snapshot_age_seconds(snapshot)
    if age_seconds is None or age_seconds > 120:
        return Verdict(
            name="coverage_impaired",
            primary_cause="engine status snapshot is stale",
            action="restart_service",
        )

    pumpportal = feed.get("pumpportal", {})
    if features.get("pumpportal_enabled", True) and pumpportal.get("is_stale"):
        stale_for = round(float(pumpportal.get("last_message_ago_s", 0.0) or 0.0), 1)
        return Verdict(
            name="coverage_impaired",
            primary_cause=f"PumpPortal feed is stale (~{stale_for}s)",
            action="restart_service",
        )

    stale_feeds = []
    for name in ("pumpswap", "raydium"):
        age = _feed_age(feed, name)
        if age is not None and age > feed_stale_seconds:
            stale_feeds.append(f"{name} (~{round(age, 1)}s)")
    if stale_feeds:
        return Verdict(
            name="coverage_impaired",
            primary_cause=f"stale feeds: {', '.join(stale_feeds)}",
            action="restart_service",
        )

    if any_down:
        return Verdict(
            name="provider_degraded",
            primary_cause=f"providers down: {', '.join(any_down)}",
        )

    if any_degraded:
        return Verdict(
            name="provider_degraded",
            primary_cause=f"providers degraded: {', '.join(any_degraded)}",
        )

    return Verdict(
        name="healthy",
        primary_cause="engine and datasource health are normal",
    )


def maybe_restart_service(state: dict[str, Any], cooldown_seconds: int, post_restart_wait_seconds: int) -> tuple[bool, str]:
    now = time.time()
    last_action_at = float(state.get("last_action_at", 0.0) or 0.0)
    last_action = state.get("last_action")
    if last_action == "restart_service" and now - last_action_at < cooldown_seconds:
        remaining = int(cooldown_seconds - (now - last_action_at))
        return False, f"restart cooldown active ({remaining}s remaining)"

    subprocess.run(
        ["systemctl", "--user", "restart", "meme-hunter"],
        cwd=REPO_ROOT,
        check=True,
    )
    state["last_action"] = "restart_service"
    state["last_action_at"] = now
    time.sleep(post_restart_wait_seconds)
    return True, "restart issued"


def should_notify(
    state: dict[str, Any],
    verdict: Verdict,
    action_taken: bool,
    heartbeat_interval_seconds: int,
) -> bool:
    now = time.time()
    last_verdict = state.get("last_notified_verdict")
    last_notified_at = float(state.get("last_notified_at", 0.0) or 0.0)
    if action_taken:
        return True
    if verdict.name != last_verdict:
        return True
    return now - last_notified_at >= heartbeat_interval_seconds


def send_telegram(message: str) -> tuple[bool, str]:
    token = os.getenv("SE_TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("SE_TELEGRAM_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    topic_id = (
        os.getenv("SE_TELEGRAM_TOPIC_ID")
        or os.getenv("SE_TELEGRAM_MESSAGE_THREAD_ID")
        or os.getenv("TELEGRAM_TOPIC_ID")
        or os.getenv("TELEGRAM_MESSAGE_THREAD_ID")
    )
    if not token or not chat_id:
        return False, "telegram credentials missing"

    request_payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }
    if topic_id:
        request_payload["message_thread_id"] = topic_id

    payload = urllib.parse.urlencode(request_payload).encode()
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as response:
        body = json.loads(response.read().decode("utf-8"))
    if not body.get("ok"):
        raise RuntimeError(f"telegram send failed: {body}")
    return True, "sent"


def _h(value: Any) -> str:
    return html.escape(str(value))


def _fmt_age(value: Any) -> str:
    try:
        if value is None:
            return "n/a"
        return f"{float(value):.1f}s"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_feed(name: str, feed: dict[str, Any], stale_after: float | None = None) -> str:
    info = feed.get(name, {})
    age = _fmt_age(info.get("last_message_ago_s"))
    label = "stale" if info.get("is_stale") else "fresh"
    if label == "fresh" and stale_after is not None:
        feed_age = _feed_age(feed, name)
        if feed_age is not None and feed_age > stale_after:
            label = "stale"
    return f"\u2022 {_h(name)}: <code>{label}</code> {_h(age)}"


def _fmt_provider_line(name: str, info: dict[str, Any]) -> str:
    err_5m = info.get("error_rate_5m_pct", 0.0)
    err_15m = info.get("error_rate_15m_pct", 0.0)
    return (
        f"\u2022 {_h(name)}: <code>{_h(info.get('status', 'unknown'))}</code> "
        f"fails={_h(info.get('consecutive_failures', 0))} "
        f"err5={_h(err_5m)}% "
        f"err15={_h(err_15m)}% "
        f"last_ok={_h(_fmt_age(info.get('last_success_ago_s')))}"
    )


def build_message(
    verdict: Verdict,
    status: dict[str, Any],
    action_result: str,
    feed_stale_seconds: float,
) -> str:
    systemd = status.get("systemd", {})
    snapshot = status.get("snapshot", {})
    counts = snapshot.get("counts", {})
    feed = snapshot.get("feed_freshness", {})
    providers = snapshot.get("providers", {})
    any_down = snapshot.get("any_down", [])
    any_degraded = snapshot.get("any_degraded", [])
    features = snapshot.get("features", {})
    pumpportal_enabled = bool(features.get("pumpportal_enabled", True))

    feed_lines = []
    if pumpportal_enabled and "pumpportal" in feed:
        feed_lines.append(_fmt_feed("pumpportal", feed))
    feed_lines.extend(
        [
            _fmt_feed("pumpswap", feed, stale_after=feed_stale_seconds),
            _fmt_feed("raydium", feed, stale_after=feed_stale_seconds),
        ]
    )

    source_lines = [
        f"\u2022 PumpSwap direct: <code>5m {counts.get('pumpswap_direct_pools_5m', 0)} | "
        f"15m {counts.get('pumpswap_direct_pools_15m', 0)}</code>",
        f"\u2022 Raydium direct: <code>5m {counts.get('raydium_direct_pools_5m', 0)} | "
        f"15m {counts.get('raydium_direct_pools_15m', 0)}</code>",
        f"\u2022 Raydium grads: <code>15m {counts.get('raydium_graduations_15m', 0)}</code>",
    ]
    if pumpportal_enabled:
        source_lines.insert(
            1,
            f"\u2022 PumpPortal grads: <code>15m {counts.get('graduations_seen_15m', 0)}</code>",
        )

    sections = [
        f"<b>meme-hunter</b> <code>{_h(verdict.name)}</code>",
        f"<b>Cause</b>: {_h(verdict.primary_cause)}",
        (
            "<b>Engine</b>\n"
            f"\u2022 service: <code>{_h(systemd.get('ActiveState'))}/{_h(systemd.get('SubState'))}</code>\n"
            f"\u2022 restarts: <code>{_h(systemd.get('NRestarts'))}</code>\n"
            f"\u2022 pid: <code>{_h(systemd.get('ExecMainPID'))}</code>\n"
            f"\u2022 snapshot_age: <code>{_h(_fmt_age(snapshot_age_seconds(snapshot)))}</code>"
        ),
        (
            "<b>Feeds</b>\n"
            + "\n".join(feed_lines)
        ),
        (
            "<b>Providers</b>\n"
            f"\u2022 degraded: <code>{_h(', '.join(any_degraded) if any_degraded else 'none')}</code>\n"
            f"\u2022 down: <code>{_h(', '.join(any_down) if any_down else 'none')}</code>\n"
            + "\n".join(
                _fmt_provider_line(name, providers[name]) for name in sorted(providers)
            )
        ),
        (
            "<b>Signals</b>\n"
            f"\u2022 fired: <code>5m {counts.get('signals_fired_5m', 0)} | "
            f"1h {counts.get('signals_fired_1h', 0)} | "
            f"6h {counts.get('signals_fired_6h', 0)} | "
            f"24h {counts.get('signals_fired_24h', 0)}</code>\n"
            f"\u2022 total: <code>{counts.get('signaled_total', 0)}</code>\n"
            f"\u2022 tracking: <code>{counts.get('signaled_tracking_active', 0)}</code>\n"
            f"\u2022 hotlist: <code>{counts.get('hotlist_active', 0)}</code>\n"
            f"\u2022 last: <code>{_h(snapshot.get('last_signal_at') or 'none')}</code>"
        ),
        (
            "<b>Source Activity</b>\n"
            + "\n".join(source_lines)
        ),
    ]
    if action_result:
        sections.append(f"<b>Action</b>: {_h(action_result)}")
    return "\n\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous meme-hunter operator tick")
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    parser.add_argument("--execute-actions", action="store_true", help="Allow safe automated actions")
    parser.add_argument("--send-telegram", action="store_true", help="Send Telegram summary when warranted")
    parser.add_argument("--heartbeat-interval-seconds", type=int, default=DEFAULT_HEARTBEAT_INTERVAL_SECONDS)
    parser.add_argument("--restart-cooldown-seconds", type=int, default=DEFAULT_RESTART_COOLDOWN_SECONDS)
    parser.add_argument("--post-restart-wait-seconds", type=int, default=DEFAULT_POST_RESTART_WAIT_SECONDS)
    parser.add_argument("--feed-stale-seconds", type=float, default=DEFAULT_FEED_STALE_SECONDS)
    args = parser.parse_args()

    state = load_json(STATE_PATH)
    summary: dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "action_taken": False,
        "action_result": "",
        "telegram_sent": False,
        "telegram_result": "",
    }

    status = load_engine_status()
    summary["status"] = status

    verdict = classify(status, args.feed_stale_seconds)
    summary["verdict"] = {
        "name": verdict.name,
        "primary_cause": verdict.primary_cause,
        "action": verdict.action,
    }

    action_result = ""
    if args.execute_actions and verdict.action == "restart_service":
        try:
            restarted, action_result = maybe_restart_service(
                state=state,
                cooldown_seconds=args.restart_cooldown_seconds,
                post_restart_wait_seconds=args.post_restart_wait_seconds,
            )
            summary["action_taken"] = restarted
            summary["action_result"] = action_result
            if restarted:
                status = load_engine_status()
                summary["status_after_action"] = status
                verdict = classify(status, args.feed_stale_seconds)
                summary["verdict_after_action"] = {
                    "name": verdict.name,
                    "primary_cause": verdict.primary_cause,
                    "action": verdict.action,
                }
        except Exception as exc:
            action_result = f"restart failed: {exc}"
            summary["action_result"] = action_result

    message = build_message(verdict, status, action_result, args.feed_stale_seconds)
    summary["message"] = message

    if args.send_telegram and should_notify(
        state=state,
        verdict=verdict,
        action_taken=bool(summary["action_taken"]),
        heartbeat_interval_seconds=args.heartbeat_interval_seconds,
    ):
        try:
            sent, result = send_telegram(message)
            summary["telegram_sent"] = sent
            summary["telegram_result"] = result
            if sent:
                state["last_notified_at"] = time.time()
                state["last_notified_verdict"] = verdict.name
        except Exception as exc:
            summary["telegram_result"] = str(exc)

    state["last_verdict"] = verdict.name
    state["last_run_at"] = time.time()
    save_json(STATE_PATH, state)

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
