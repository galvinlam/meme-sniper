#!/usr/bin/env python3
"""Read engine status from systemd + Valkey and print a concise report."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from valkey.asyncio import Valkey


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def get_systemd_status(unit: str) -> dict:
    proc = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            unit,
            "-p",
            "ActiveState,SubState,NRestarts,ExecMainPID",
            "--no-pager",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "error": proc.stderr.strip() or proc.stdout.strip() or f"systemctl exited {proc.returncode}",
        }
    result = {}
    for line in proc.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key] = value
    return result


async def load_status_snapshot() -> dict:
    client = Valkey(
        host=os.environ.get("SE_VALKEY_HOST", "localhost"),
        port=int(os.environ.get("SE_VALKEY_PORT", "6379")),
        password=os.environ.get("SE_VALKEY_PASS") or None,
        decode_responses=True,
    )
    try:
        bot_id = os.environ.get("BOT_ID", "SE")
        key = f"{bot_id}:status:engine"
        raw = await client.get(key)
        if not raw:
            return {"missing": True, "key": key}
        payload = json.loads(raw)
        payload["key"] = key
        return payload
    finally:
        await client.aclose(close_connection_pool=True)


def format_text(systemd_status: dict, snapshot: dict) -> str:
    lines = ["meme-hunter status"]
    if "error" in systemd_status:
        lines.append(f"systemd: error={systemd_status['error']}")
    else:
        lines.append(
            "systemd: "
            f"active={systemd_status.get('ActiveState')} "
            f"sub={systemd_status.get('SubState')} "
            f"restarts={systemd_status.get('NRestarts')} "
            f"pid={systemd_status.get('ExecMainPID')}"
        )

    if snapshot.get("missing"):
        lines.append(f"snapshot: missing key {snapshot.get('key')}")
        return "\n".join(lines)

    counts = snapshot.get("counts", {})
    features = snapshot.get("features", {})
    lines.append(f"snapshot: updated_at={snapshot.get('updated_at')}")
    if features:
        lines.append(
            "features: "
            + " ".join(f"{key}={value}" for key, value in sorted(features.items()))
        )
    lines.append(
        "counts: "
        f"hot={counts.get('hotlist_active', 0)} "
        f"tracked={counts.get('signaled_tracking_active', 0)} "
        f"signals_5m={counts.get('signals_fired_5m', 0)} "
        f"signals_1h={counts.get('signals_fired_1h', 0)} "
        f"signals_6h={counts.get('signals_fired_6h', 0)} "
        f"signals_24h={counts.get('signals_fired_24h', 0)} "
        f"signals_total={counts.get('signaled_total', 0)}"
    )
    lines.append(
        "source_activity: "
        f"pumpswap_direct_5m={counts.get('pumpswap_direct_pools_5m', 0)} "
        f"pumpswap_direct_15m={counts.get('pumpswap_direct_pools_15m', 0)} "
        f"raydium_direct_5m={counts.get('raydium_direct_pools_5m', 0)} "
        f"raydium_direct_15m={counts.get('raydium_direct_pools_15m', 0)} "
        f"raydium_grads_15m={counts.get('raydium_graduations_15m', 0)}"
        + (
            f" pumpportal_grads_15m={counts.get('graduations_seen_15m', 0)}"
            if features.get("pumpportal_enabled", True)
            else ""
        )
    )
    lines.append(f"last_signal_at: {snapshot.get('last_signal_at') or 'none'}")
    feed_freshness = snapshot.get("feed_freshness", {})
    for name in sorted(feed_freshness):
        freshness = feed_freshness[name]
        lines.append(
            f"{name}_feed: "
            f"last_msg={freshness.get('last_message_ago_s')}s "
            f"stale={freshness.get('is_stale')}"
            + (
                f" stale_after={freshness.get('stale_feed_seconds')}s"
                if freshness.get("stale_feed_seconds") is not None
                else ""
            )
        )
    lines.append(f"providers_down: {', '.join(snapshot.get('any_down', [])) or 'none'}")
    lines.append(f"providers_degraded: {', '.join(snapshot.get('any_degraded', [])) or 'none'}")

    for name in sorted(snapshot.get("providers", {})):
        status = snapshot["providers"][name]
        lines.append(
            f"{name}: status={status.get('status')} "
            f"fails={status.get('consecutive_failures')} "
            f"err_5m={status.get('error_rate_5m_pct', 0.0)}% "
            f"err_15m={status.get('error_rate_15m_pct', 0.0)}% "
            f"last_ok={status.get('last_success_ago_s')}s"
        )
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text")
    parser.add_argument("--unit", default="meme-hunter", help="systemd --user unit name")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    systemd_status = get_systemd_status(args.unit)
    snapshot = await load_status_snapshot()
    payload = {"systemd": systemd_status, "snapshot": snapshot}

    if args.json:
        print(json.dumps(payload))
    else:
        print(format_text(systemd_status, snapshot))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
