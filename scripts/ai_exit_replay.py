#!/usr/bin/env python3
"""Offline replay harness for AI-assisted exit / runner evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.replay.client import OpenAICompatibleReplayClient
from src.replay.reporting import format_report, summarize_results
from src.replay.runner import evaluate_cases, load_cases_jsonl, write_results_jsonl


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path, help="Input JSONL file of replay cases")
    parser.add_argument("--results", required=True, type=Path, help="Output JSONL file for replay results")
    parser.add_argument("--mode", choices=("exit", "runner"), default="exit")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts and comparisons without network calls")
    parser.add_argument("--model", default=None, help="Override AI model name")
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default=None, help="Override API key (otherwise use env vars)")
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print a compact human-readable summary report instead of JSON",
    )
    args = parser.parse_args()

    load_env_file(REPO_ROOT / ".env")
    cases = load_cases_jsonl(args.cases)
    client = None if args.dry_run else OpenAICompatibleReplayClient.from_env(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        timeout_seconds=args.timeout_seconds,
    )
    results = evaluate_cases(cases, client=client, mode=args.mode, dry_run=args.dry_run)
    write_results_jsonl(args.results, results)

    summary = {
        "cases": len(cases),
        "results": len(results),
        "mode": args.mode,
        "dry_run": args.dry_run,
        "output": str(args.results),
    }
    summary.update(summarize_results(results))

    if args.report:
        print(format_report(summary))
    else:
        print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
