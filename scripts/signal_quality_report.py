#!/usr/bin/env python3
"""Summarize signal-quality horizon snapshots."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from valkey.asyncio import Valkey

from src.services.signal_quality_metrics import HORIZON_SPECS
from src.services.signal_quality_store import QUALITY_STATUS_KEY


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


async def load_summary() -> dict | None:
    client = Valkey(
        host=os.environ.get("SE_VALKEY_HOST", "localhost"),
        port=int(os.environ.get("SE_VALKEY_PORT", "6379")),
        password=os.environ.get("SE_VALKEY_PASS") or None,
        decode_responses=True,
    )
    try:
        raw = await client.get(QUALITY_STATUS_KEY)
        return json.loads(raw) if raw else None
    finally:
        await client.aclose(close_connection_pool=True)


def render_text(summary: dict) -> str:
    lines = ["signal quality report"]
    lines.append(f"updated_at: {summary.get('updated_at') or 'unknown'}")
    horizons = summary.get("horizons") or {}
    for label, _seconds in HORIZON_SPECS:
        item = horizons.get(label, {})
        states = item.get("states") or {}
        lines.append(
            f"{label}: total={item.get('total', 0)} "
            f"holding={states.get('holding', 0)} "
            f"fading={states.get('fading', 0)} "
            f"dead={states.get('dead', 0)}"
        )
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    summary = await load_summary()
    if not summary:
        print("No signal quality summary found.", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(render_text(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
