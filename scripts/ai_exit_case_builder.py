#!/usr/bin/env python3
"""Build offline replay cases from historical ledger + signal-quality data."""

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

from src.infrastructure.valkey_client import ValkeyClient
from src.replay.case_builder import HistoricalReplayCaseBuilder, format_summary
from src.services.ledger import Ledger
from src.services.signal_quality_store import SignalQualityStore


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


async def run(args: argparse.Namespace) -> dict[str, object]:
    client = ValkeyClient()
    await client.connect()
    try:
        ledger = Ledger(valkey=client)
        quality_store = SignalQualityStore(client)
        builder = HistoricalReplayCaseBuilder(ledger, quality_store)
        cases, summary = await builder.build_recent_cases(
            limit=args.limit,
            include_missing_quality=args.include_missing_quality,
        )
        written = builder.write_jsonl(args.output, cases)
        result: dict[str, object] = {
            "cases": len(cases),
            "written": written,
            "output": str(args.output),
            "limit": args.limit,
            "include_missing_quality": args.include_missing_quality,
        }
        result.update(summary)
        if args.summary:
            print(format_summary(result))
        else:
            print(json.dumps(result, sort_keys=True))
        return result
    finally:
        await client.disconnect()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL path for replay cases")
    parser.add_argument("--limit", type=int, default=50, help="How many recent ledger signals to scan")
    parser.add_argument(
        "--include-missing-quality",
        action="store_true",
        help="Build cases even when no signal_quality record is present",
    )
    parser.add_argument("--summary", action="store_true", help="Print a compact JSON summary")
    args = parser.parse_args()

    load_env_file(REPO_ROOT / ".env")
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
