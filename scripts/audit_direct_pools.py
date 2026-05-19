#!/usr/bin/env python3
"""Summarize current PumpSwap direct-pool candidate, hotlist, and audit state."""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from valkey.asyncio import Valkey

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.services.pumpswap_direct_scalp_policy import (
    PUMPSWAP_DIRECT_SCALP_ACCEPTED_SOURCE_DETAILS,
    PUMPSWAP_DIRECT_SCALP_POLICY,
    direct_pool_buy_volume_share,
    direct_pool_effective_activity as shared_direct_pool_effective_activity,
    direct_pool_requires_identity_gate as shared_direct_pool_requires_identity_gate,
    direct_pool_source_detail_block_reason as shared_direct_pool_source_detail_block_reason,
    passes_direct_pool_market_gate as shared_passes_direct_pool_market_gate,
    source_detail_allows_direct_pool_scalp as shared_source_detail_allows_direct_pool_scalp,
)

DIRECT_AUDIT_INDEX_KEY = "pumpswap:direct_audit:index"
DIRECT_AUDIT_KEY_PREFIX = "pumpswap:direct_audit"
DIRECT_AUDIT_WINDOWS_SECONDS = (12 * 60, 15 * 60)
DIRECT_POOL_AUDIT_POLICY = dict(PUMPSWAP_DIRECT_SCALP_POLICY)
DIRECT_POOL_SCALP_STRATEGY = {
    "min_confirm_seconds": 25.0,
    "max_confirm_seconds": 60.0,
    "target_return_pct": 20.0,
    "meaningful_rise_pct": 5.0,
    "no_rise_exit_seconds": 60.0,
    "round_trip_cost_pct": 5.0,
    "rug_loss_pct": -90.0,
    "max_hold_from_launch_seconds": 10 * 60.0,
}
POLICY_PRESETS = {
    "current_live_safe": DIRECT_POOL_AUDIT_POLICY,
    "previous_broad": {
        **DIRECT_POOL_AUDIT_POLICY,
        "min_age": 20.0,
        "min_liq_usd": 40_000.0,
        "min_total_trades": 10,
        "min_m5_buys": 6,
        "min_m5_buyers": 8,
        "min_unique_traders": 8,
        "min_buy_pressure_ratio": 0.75,
        "min_buy_volume_share": 0.65,
    },
}

DIRECT_POOL_SCALP_ACCEPTED_SOURCE_DETAILS = PUMPSWAP_DIRECT_SCALP_ACCEPTED_SOURCE_DETAILS


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def floatish(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def intish(value) -> int:
    return int(floatish(value))


def pct(value: float) -> float:
    return round(value * 100.0, 2)


def row_ts(row: dict) -> float:
    return max(
        floatish(row.get("ts")),
        floatish(row.get("timestamp")),
        floatish(row.get("observed_at")),
        floatish(row.get("updated_at")),
        floatish(row.get("created_at")),
    )


def launch_ts(row: dict) -> float:
    return max(0.0, row_ts(row) - floatish(row.get("launch_age_seconds")))


def is_valid_market_row(row: dict) -> bool:
    return floatish(row.get("price_usd")) > 0.0 and floatish(row.get("liq_usd")) > 0.0


def buy_volume_share(row: dict) -> float:
    return direct_pool_buy_volume_share(row)


def direct_pool_effective_activity(row: dict) -> dict[str, float | int]:
    return shared_direct_pool_effective_activity(row)


def direct_pool_requires_identity_gate(row: dict) -> bool:
    return shared_direct_pool_requires_identity_gate(row)


def source_detail_allows_direct_pool_scalp(row: dict) -> bool:
    return shared_source_detail_allows_direct_pool_scalp(row)


def direct_pool_source_detail_risk_reason(row: dict) -> str | None:
    source_detail = str(row.get("source_detail") or "").strip()
    if source_detail == "direct_pool_creator_controls_lp":
        return "creator_controls_lp"
    if source_detail == "direct_pool_lp_control_pending":
        return "lp_control_pending"
    return None


def direct_pool_source_detail_block_reason(row: dict) -> str | None:
    return shared_direct_pool_source_detail_block_reason(row)


def passes_direct_pool_market_gate(row: dict, policy: dict | None = None) -> bool:
    return shared_passes_direct_pool_market_gate(row, policy or DIRECT_POOL_AUDIT_POLICY)


def passes_direct_pool_audit_gate(row: dict, policy: dict | None = None) -> bool:
    return source_detail_allows_direct_pool_scalp(row) and passes_direct_pool_market_gate(
        row,
        policy,
    )


def passes_current_direct_pool_audit_gate(row: dict) -> bool:
    return passes_direct_pool_audit_gate(row, DIRECT_POOL_AUDIT_POLICY)


def direct_pool_window_outcome(rows: list[dict], pass_row: dict, window_seconds: int) -> dict:
    """Measure performance only from the first pass row up to launch+window_seconds."""
    start_ts = row_ts(pass_row)
    launch = launch_ts(pass_row)
    end_ts = launch + window_seconds
    entry_price = floatish(pass_row.get("price_usd"))
    window_rows = [
        row for row in rows if start_ts <= row_ts(row) <= end_ts and is_valid_market_row(row)
    ]
    if not window_rows or entry_price <= 0.0:
        return {
            "rows": 0,
            "max_return_pct": 0.0,
            "last_return_pct": 0.0,
            "min_liq_usd": round(floatish(pass_row.get("liq_usd")), 2),
            "rug_like": False,
        }

    prices = [floatish(row.get("price_usd")) for row in window_rows]
    liqs = [floatish(row.get("liq_usd")) for row in window_rows]
    max_price = max(prices)
    last_price = prices[-1]
    min_liq = min(liqs)
    last_return_pct = pct((last_price / entry_price) - 1.0)
    max_return_pct = pct((max_price / entry_price) - 1.0)
    return {
        "rows": len(window_rows),
        "max_return_pct": max_return_pct,
        "last_return_pct": last_return_pct,
        "min_liq_usd": round(min_liq, 2),
        "rug_like": min_liq < 5_000.0 or last_return_pct <= -80.0,
        "artifact_like": max_return_pct > 1_000.0,
    }


def direct_pool_return_pct(row: dict, entry_price: float) -> float | None:
    price = floatish(row.get("price_usd"))
    if price <= 0.0 or entry_price <= 0.0:
        return None
    return pct((price / entry_price) - 1.0)


def direct_pool_artifact_like(row: dict, entry_price: float) -> bool:
    row_return = direct_pool_return_pct(row, entry_price)
    return row_return is not None and row_return > 1_000.0


def direct_pool_rug_like(row: dict, entry_price: float) -> bool:
    row_return = direct_pool_return_pct(row, entry_price)
    return floatish(row.get("liq_usd")) < 5_000.0 or (
        row_return is not None and row_return <= -80.0
    )


def find_direct_pool_scalp_confirmation(
    rows: list[dict],
    first_pass: dict,
    *,
    policy: dict | None = None,
    strategy: dict | None = None,
) -> tuple[dict | None, str]:
    policy = policy or DIRECT_POOL_AUDIT_POLICY
    strategy = strategy or DIRECT_POOL_SCALP_STRATEGY
    start_ts = row_ts(first_pass)
    first_entry_price = floatish(first_pass.get("price_usd"))
    min_confirm_seconds = floatish(strategy["min_confirm_seconds"])
    max_confirm_seconds = floatish(strategy["max_confirm_seconds"])
    for row in sorted(rows, key=row_ts):
        confirm_delay_seconds = row_ts(row) - start_ts
        if confirm_delay_seconds < min_confirm_seconds:
            continue
        if confirm_delay_seconds > max_confirm_seconds:
            break
        if direct_pool_rug_like(row, first_entry_price) or direct_pool_artifact_like(
            row,
            first_entry_price,
        ):
            return None, "pre_entry_rug_or_artifact"
        if is_valid_market_row(row) and passes_direct_pool_market_gate(row, policy):
            return row, "confirmed"
    return None, "no_confirm"


def simulate_direct_pool_scalp_strategy(
    rows: list[dict],
    first_pass: dict,
    *,
    policy: dict | None = None,
    strategy: dict | None = None,
) -> dict:
    policy = policy or DIRECT_POOL_AUDIT_POLICY
    strategy = strategy or DIRECT_POOL_SCALP_STRATEGY
    sorted_rows = sorted(rows, key=row_ts)
    confirmation_row, skip_reason = find_direct_pool_scalp_confirmation(
        sorted_rows,
        first_pass,
        policy=policy,
        strategy=strategy,
    )
    if confirmation_row is None:
        return {
            "trade": False,
            "skip_reason": skip_reason,
        }

    entry_ts = row_ts(confirmation_row)
    launch = launch_ts(first_pass)
    entry_price = floatish(confirmation_row.get("price_usd"))
    if entry_price <= 0.0:
        return {
            "trade": False,
            "skip_reason": "invalid_entry_price",
        }

    max_hold_end_ts = launch + floatish(strategy["max_hold_from_launch_seconds"])
    post_entry_rows = [
        row
        for row in sorted_rows
        if entry_ts <= row_ts(row) <= max_hold_end_ts
        and floatish(row.get("price_usd")) > 0.0
    ]
    if not post_entry_rows:
        return {
            "trade": False,
            "skip_reason": "no_post_entry_rows",
        }

    no_rise_exit_ts = entry_ts + floatish(strategy["no_rise_exit_seconds"])
    first_window_rows = [
        row for row in post_entry_rows if row_ts(row) <= no_rise_exit_ts
    ]
    clean_first_window_returns = [
        row_return
        for row in first_window_rows
        if (row_return := direct_pool_return_pct(row, entry_price)) is not None
        and not direct_pool_artifact_like(row, entry_price)
    ]
    max_first_window_return_pct = (
        max(clean_first_window_returns) if clean_first_window_returns else -999.0
    )
    no_rise_exit_enabled = (
        max_first_window_return_pct < floatish(strategy["meaningful_rise_pct"])
    )

    for row in post_entry_rows:
        row_return = direct_pool_return_pct(row, entry_price)
        if row_return is None:
            continue
        if direct_pool_rug_like(row, entry_price):
            return {
                "trade": True,
                "exit_reason": "rug",
                "pnl_pct": round(floatish(strategy["rug_loss_pct"]), 2),
                "raw_return_pct": round(row_return, 2),
                "entry_delay_seconds": round(entry_ts - row_ts(first_pass), 1),
                "entry_age_seconds": round(entry_ts - launch, 1),
                "exit_after_entry_seconds": round(row_ts(row) - entry_ts, 1),
                "max_first_window_return_pct": round(max_first_window_return_pct, 2),
            }
        if (
            not direct_pool_artifact_like(row, entry_price)
            and row_return >= floatish(strategy["target_return_pct"])
        ):
            return {
                "trade": True,
                "exit_reason": "target",
                "pnl_pct": round(
                    floatish(strategy["target_return_pct"])
                    - floatish(strategy["round_trip_cost_pct"]),
                    2,
                ),
                "raw_return_pct": round(row_return, 2),
                "entry_delay_seconds": round(entry_ts - row_ts(first_pass), 1),
                "entry_age_seconds": round(entry_ts - launch, 1),
                "exit_after_entry_seconds": round(row_ts(row) - entry_ts, 1),
                "max_first_window_return_pct": round(max_first_window_return_pct, 2),
            }
        if no_rise_exit_enabled and row_ts(row) >= no_rise_exit_ts:
            clean_return = (
                0.0
                if direct_pool_artifact_like(row, entry_price)
                else row_return
            )
            return {
                "trade": True,
                "exit_reason": "no_rise_60s",
                "pnl_pct": round(
                    clean_return - floatish(strategy["round_trip_cost_pct"]),
                    2,
                ),
                "raw_return_pct": round(clean_return, 2),
                "entry_delay_seconds": round(entry_ts - row_ts(first_pass), 1),
                "entry_age_seconds": round(entry_ts - launch, 1),
                "exit_after_entry_seconds": round(row_ts(row) - entry_ts, 1),
                "max_first_window_return_pct": round(max_first_window_return_pct, 2),
            }

    last_row = post_entry_rows[-1]
    last_return = direct_pool_return_pct(last_row, entry_price) or 0.0
    if direct_pool_artifact_like(last_row, entry_price):
        last_return = 0.0
    return {
        "trade": True,
        "exit_reason": "max_hold",
        "pnl_pct": round(last_return - floatish(strategy["round_trip_cost_pct"]), 2),
        "raw_return_pct": round(last_return, 2),
        "entry_delay_seconds": round(entry_ts - row_ts(first_pass), 1),
        "entry_age_seconds": round(entry_ts - launch, 1),
        "exit_after_entry_seconds": round(row_ts(last_row) - entry_ts, 1),
        "max_first_window_return_pct": round(max_first_window_return_pct, 2),
    }


def summarize_scalp_results(results: list[dict]) -> dict:
    trades = [row for row in results if row.get("trade")]
    skips = [row for row in results if not row.get("trade")]
    pnl_values = [floatish(row.get("pnl_pct")) for row in trades]
    exits: dict[str, int] = {}
    skip_reasons: dict[str, int] = {}
    by_block_reason: dict[str, dict] = {}

    for row in trades:
        exit_reason = str(row.get("exit_reason") or "unknown")
        exits[exit_reason] = exits.get(exit_reason, 0) + 1
    for row in skips:
        skip_reason = str(row.get("skip_reason") or "unknown")
        skip_reasons[skip_reason] = skip_reasons.get(skip_reason, 0) + 1
    for row in results:
        block_reason = str(row.get("safety_block_reason") or "unknown")
        bucket = by_block_reason.setdefault(
            block_reason,
            {
                "candidates": 0,
                "trades": 0,
                "skips": 0,
                "wins": 0,
                "losses": 0,
                "rugs": 0,
                "targets": 0,
                "total_pnl_units": 0.0,
            },
        )
        bucket["candidates"] += 1
        if row.get("trade"):
            pnl_pct = floatish(row.get("pnl_pct"))
            bucket["trades"] += 1
            bucket["wins"] += int(pnl_pct > 0.0)
            bucket["losses"] += int(pnl_pct <= 0.0)
            bucket["rugs"] += int(str(row.get("exit_reason") or "") == "rug")
            bucket["targets"] += int(str(row.get("exit_reason") or "") == "target")
            bucket["total_pnl_units"] = round(
                bucket["total_pnl_units"] + pnl_pct / 100.0,
                4,
            )
        else:
            bucket["skips"] += 1

    return {
        "candidate_mints": len(results),
        "trades": len(trades),
        "skips": len(skips),
        "wins": sum(1 for value in pnl_values if value > 0.0),
        "losses": sum(1 for value in pnl_values if value <= 0.0),
        "total_pnl_units": round(sum(pnl_values) / 100.0, 4) if pnl_values else 0.0,
        "avg_pnl_pct": (
            round(sum(pnl_values) / len(pnl_values), 2) if pnl_values else None
        ),
        "median_pnl_pct": median(pnl_values),
        "min_pnl_pct": round(min(pnl_values), 2) if pnl_values else None,
        "max_pnl_pct": round(max(pnl_values), 2) if pnl_values else None,
        "exits": exits,
        "skip_reasons": skip_reasons,
        "by_block_reason": by_block_reason,
    }


def summarize_direct_pool_scalp_strategy(
    rows_by_mint: dict[str, list[dict]],
    *,
    policy: dict | None = None,
    strategy: dict | None = None,
) -> dict:
    policy = policy or DIRECT_POOL_AUDIT_POLICY
    strategy = strategy or DIRECT_POOL_SCALP_STRATEGY
    results = []
    for mint, raw_rows in rows_by_mint.items():
        rows = sorted(raw_rows, key=row_ts)
        first_market_pass = next(
            (
                row
                for row in rows
                if is_valid_market_row(row)
                and passes_direct_pool_audit_gate(row, policy)
            ),
            None,
        )
        if first_market_pass is None:
            continue
        result = simulate_direct_pool_scalp_strategy(
            rows,
            first_market_pass,
            policy=policy,
            strategy=strategy,
        )
        result["mint"] = mint
        result["safety_block_reason"] = direct_pool_source_detail_risk_reason(
            first_market_pass
        ) or "accepted_source_detail"
        result["source_detail"] = str(
            first_market_pass.get("source_detail") or ""
        )
        result["first_pass_age_seconds"] = round(
            floatish(first_market_pass.get("launch_age_seconds")),
            1,
        )
        result["liq_usd"] = round(
            floatish(first_market_pass.get("liq_usd")),
            2,
        )
        result["m5_buys"] = intish(first_market_pass.get("m5_buys"))
        result["m5_sells"] = intish(first_market_pass.get("m5_sells"))
        results.append(result)

    summary = summarize_scalp_results(results)
    summary["policy"] = policy
    summary["strategy"] = strategy
    summary["results"] = sorted(
        results,
        key=lambda row: (row.get("trade") is not True, str(row.get("mint") or "")),
    )
    return summary


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[mid], 2)
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 2)


def summarize_outcome_window(passers: list[dict], window_minutes: int) -> dict:
    key = f"outcome_{window_minutes}m"
    outcomes = [row[key] for row in passers]
    clean = [outcome for outcome in outcomes if not outcome.get("artifact_like")]
    survivors = [
        outcome
        for outcome in clean
        if not outcome.get("rug_like") and outcome.get("rows", 0) > 0
    ]
    return {
        "n": len(outcomes),
        "clean_n": len(clean),
        "artifact_like_n": len(outcomes) - len(clean),
        "artifact_rug_like_n": sum(
            1
            for outcome in outcomes
            if outcome.get("artifact_like") and outcome.get("rug_like")
        ),
        "rug_like_n": sum(1 for outcome in clean if outcome.get("rug_like")),
        "survivor_n": len(survivors),
        "clean_median_max_return_pct": median(
            [float(outcome["max_return_pct"]) for outcome in clean]
        ),
        "clean_median_last_return_pct": median(
            [float(outcome["last_return_pct"]) for outcome in clean]
        ),
        "survivor_median_max_return_pct": median(
            [float(outcome["max_return_pct"]) for outcome in survivors]
        ),
        "survivor_median_last_return_pct": median(
            [float(outcome["last_return_pct"]) for outcome in survivors]
        ),
    }


def direct_pool_pass_record(
    *,
    mint: str,
    first_pass: dict,
    rows: list[dict],
    safety_block_reason: str | None = None,
) -> dict:
    pass_record = {
        "mint": mint,
        "first_pass_ts": row_ts(first_pass),
        "first_pass_age_seconds": round(floatish(first_pass.get("launch_age_seconds")), 1),
        "liq_usd": round(floatish(first_pass.get("liq_usd")), 2),
        "m5_buys": intish(first_pass.get("m5_buys")),
        "m5_sells": intish(first_pass.get("m5_sells")),
        "m5_buyers": intish(first_pass.get("m5_buyers")),
        "unique_traders_m5": intish(first_pass.get("unique_traders_m5")),
        "effective_total_trades": intish(direct_pool_effective_activity(first_pass)["total_count"]),
        "log_event_count_m5": intish(first_pass.get("log_event_count_m5")),
        "decoded_trade_count_m5": intish(first_pass.get("decoded_trade_count_m5")),
        "tape_decode_coverage_ratio": round(
            floatish(first_pass.get("tape_decode_coverage_ratio")),
            3,
        ),
        "tape_coverage_quality": str(first_pass.get("tape_coverage_quality") or ""),
        "buy_pressure_ratio": round(floatish(first_pass.get("buy_pressure_ratio")), 3),
        "buy_volume_share": round(buy_volume_share(first_pass), 3),
        "price_change_m1": round(floatish(first_pass.get("price_change_m1")), 2),
        "price_change_m5": round(floatish(first_pass.get("price_change_m5")), 2),
        "source_detail": str(first_pass.get("source_detail") or ""),
    }
    if safety_block_reason is not None:
        pass_record["safety_block_reason"] = safety_block_reason
    for window in DIRECT_AUDIT_WINDOWS_SECONDS:
        pass_record[f"outcome_{window // 60}m"] = direct_pool_window_outcome(
            rows, first_pass, window
        )
    return pass_record


def summarize_direct_pool_audit_history(
    rows_by_mint: dict[str, list[dict]],
    *,
    policy: dict | None = None,
) -> dict:
    passers = []
    safety_blocked_market_qualified = []
    policy = policy or DIRECT_POOL_AUDIT_POLICY
    for mint, raw_rows in rows_by_mint.items():
        rows = sorted(raw_rows, key=row_ts)
        first_pass = next(
            (
                row
                for row in rows
                if is_valid_market_row(row) and passes_direct_pool_audit_gate(row, policy)
            ),
            None,
        )
        if first_pass:
            passers.append(
                direct_pool_pass_record(
                    mint=mint,
                    first_pass=first_pass,
                    rows=rows,
                )
            )
            continue

        first_safety_blocked_market_pass = next(
            (
                row
                for row in rows
                if is_valid_market_row(row)
                and passes_direct_pool_market_gate(row, policy)
                and direct_pool_source_detail_block_reason(row) is not None
            ),
            None,
        )
        if first_safety_blocked_market_pass:
            safety_blocked_market_qualified.append(
                direct_pool_pass_record(
                    mint=mint,
                    first_pass=first_safety_blocked_market_pass,
                    rows=rows,
                    safety_block_reason=direct_pool_source_detail_block_reason(
                        first_safety_blocked_market_pass
                    ),
                )
            )

    summary = {
        "mints_with_audit_rows": len(rows_by_mint),
        "pass_mints": len(passers),
        "safety_blocked_market_qualified_mints": len(safety_blocked_market_qualified),
        "policy": policy,
        "passers": sorted(passers, key=lambda row: row["first_pass_ts"]),
        "safety_blocked_market_qualified": sorted(
            safety_blocked_market_qualified,
            key=lambda row: row["first_pass_ts"],
        ),
    }
    summary["outcome_summary"] = {
        f"{window // 60}m": summarize_outcome_window(passers, window // 60)
        for window in DIRECT_AUDIT_WINDOWS_SECONDS
    }
    summary["safety_blocked_outcome_summary"] = {
        f"{window // 60}m": summarize_outcome_window(
            safety_blocked_market_qualified,
            window // 60,
        )
        for window in DIRECT_AUDIT_WINDOWS_SECONDS
    }
    return summary


async def get_valkey() -> Valkey:
    return Valkey(
        host=os.environ.get("SE_VALKEY_HOST", "localhost"),
        port=int(os.environ.get("SE_VALKEY_PORT", "6379")),
        password=os.environ.get("SE_VALKEY_PASS") or None,
        decode_responses=True,
    )


async def get_json_key(r: Valkey, key: str) -> dict | None:
    raw = await r.get(key)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}


def parse_notes(notes: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for part in notes.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


async def get_direct_pool_audit_rows(r: Valkey, *, since_seconds: float) -> dict[str, list[dict]]:
    indexed = await r.zrangebyscore(DIRECT_AUDIT_INDEX_KEY, since_seconds, "+inf")
    rows_by_mint: dict[str, list[dict]] = {}
    for mint in indexed:
        values = await r.lrange(f"{DIRECT_AUDIT_KEY_PREFIX}:{mint}", 0, -1)
        rows: list[dict] = []
        for raw in values:
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            if row_ts(row) >= since_seconds:
                rows.append(row)
        if rows:
            rows_by_mint[mint] = rows
    return rows_by_mint


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=12, help="Max rows to print")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    parser.add_argument(
        "--performance",
        action="store_true",
        help="Summarize direct-pool audit passers using launch-relative 12m/15m windows",
    )
    parser.add_argument(
        "--policy-report",
        action="store_true",
        help="Compare the current safe scalp policy with the previous broad policy",
    )
    parser.add_argument(
        "--scalp-report",
        action="store_true",
        help="Simulate the audit-only unsafe direct-pool scalp policy",
    )
    parser.add_argument(
        "--since-seconds",
        type=float,
        default=8 * 3600,
        help="Lookback for --performance audit rows",
    )
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    r = await get_valkey()
    try:
        if args.performance or args.policy_report or args.scalp_report:
            since_seconds = max(0.0, time.time() - max(60.0, args.since_seconds))
            rows_by_mint = await get_direct_pool_audit_rows(r, since_seconds=since_seconds)
            if args.scalp_report:
                summary = summarize_direct_pool_scalp_strategy(rows_by_mint)
                summary["since_seconds"] = args.since_seconds
                if args.json:
                    print(json.dumps(summary))
                else:
                    print(
                        "pumpswap direct-pool scalp audit "
                        f"mints={summary['candidate_mints']} "
                        f"trades={summary['trades']} skips={summary['skips']} "
                        f"wins={summary['wins']} losses={summary['losses']} "
                        f"total_units={summary['total_pnl_units']} "
                        f"avg_pnl_pct={summary['avg_pnl_pct']} "
                        f"median_pnl_pct={summary['median_pnl_pct']}"
                    )
                    print(
                        "strategy "
                        f"confirm={summary['strategy']['min_confirm_seconds']}-"
                        f"{summary['strategy']['max_confirm_seconds']}s "
                        f"target={summary['strategy']['target_return_pct']} "
                        f"meaningful={summary['strategy']['meaningful_rise_pct']} "
                        f"cost={summary['strategy']['round_trip_cost_pct']}"
                    )
                    print(f"exits={summary['exits']} skips={summary['skip_reasons']}")
                    for reason, bucket in summary["by_block_reason"].items():
                        print(
                            f"{reason}: candidates={bucket['candidates']} "
                            f"trades={bucket['trades']} skips={bucket['skips']} "
                            f"wins={bucket['wins']} losses={bucket['losses']} "
                            f"rugs={bucket['rugs']} targets={bucket['targets']} "
                            f"units={bucket['total_pnl_units']}"
                        )
                    for row in summary["results"][: max(0, args.limit)]:
                        if row.get("trade"):
                            print(
                                f"{row['mint']} trade exit={row['exit_reason']} "
                                f"pnl={row['pnl_pct']} delay={row['entry_delay_seconds']}s "
                                f"block={row['safety_block_reason']} "
                                f"liq={row['liq_usd']} tx={row['m5_buys'] + row['m5_sells']}"
                            )
                        else:
                            print(
                                f"{row['mint']} skip={row['skip_reason']} "
                                f"block={row['safety_block_reason']} "
                                f"liq={row['liq_usd']} tx={row['m5_buys'] + row['m5_sells']}"
                            )
                return 0
            if args.policy_report:
                summaries = {
                    name: summarize_direct_pool_audit_history(rows_by_mint, policy=policy)
                    for name, policy in POLICY_PRESETS.items()
                }
                if args.json:
                    print(json.dumps({"since_seconds": args.since_seconds, "policies": summaries}))
                else:
                    print(
                        "pumpswap direct-pool policy audit "
                        f"mints={len(rows_by_mint)} since_seconds={args.since_seconds}"
                    )
                    for name, summary in summaries.items():
                        out12 = summary["outcome_summary"]["12m"]
                        out15 = summary["outcome_summary"]["15m"]
                        blocked12 = summary["safety_blocked_outcome_summary"]["12m"]
                        blocked15 = summary["safety_blocked_outcome_summary"]["15m"]
                        print(
                            f"{name}: pass_mints={summary['pass_mints']} "
                            f"safety_blocked_market={summary['safety_blocked_market_qualified_mints']} "
                            f"12m_clean={out12['clean_n']} 12m_rug={out12['rug_like_n']} "
                            f"12m_artifact_rug={out12['artifact_rug_like_n']} "
                            f"12m_artifacts={out12['artifact_like_n']} "
                            f"12m_median_max={out12['clean_median_max_return_pct']} "
                            f"12m_blocked_clean={blocked12['clean_n']} "
                            f"12m_blocked_artifact_rug={blocked12['artifact_rug_like_n']} "
                            f"12m_blocked_median_max={blocked12['clean_median_max_return_pct']} "
                            f"15m_clean={out15['clean_n']} 15m_rug={out15['rug_like_n']} "
                            f"15m_artifact_rug={out15['artifact_rug_like_n']} "
                            f"15m_artifacts={out15['artifact_like_n']} "
                            f"15m_median_max={out15['clean_median_max_return_pct']} "
                            f"15m_blocked_clean={blocked15['clean_n']} "
                            f"15m_blocked_artifact_rug={blocked15['artifact_rug_like_n']} "
                            f"15m_blocked_median_max={blocked15['clean_median_max_return_pct']}"
                        )
                return 0

            summary = summarize_direct_pool_audit_history(rows_by_mint)
            summary["since_seconds"] = args.since_seconds
            if args.json:
                print(json.dumps(summary))
            else:
                print(
                    "pumpswap direct-pool performance audit "
                    f"mints={summary['mints_with_audit_rows']} "
                    f"pass_mints={summary['pass_mints']} "
                    f"safety_blocked_market={summary['safety_blocked_market_qualified_mints']}"
                )
                for window, outcome in summary["outcome_summary"].items():
                    blocked = summary["safety_blocked_outcome_summary"][window]
                    print(
                        f"{window}: clean={outcome['clean_n']} "
                        f"artifacts={outcome['artifact_like_n']} "
                        f"rug_like={outcome['rug_like_n']} "
                        f"clean_median_max={outcome['clean_median_max_return_pct']} "
                        f"clean_median_last={outcome['clean_median_last_return_pct']} "
                        f"blocked_clean={blocked['clean_n']} "
                        f"blocked_artifacts={blocked['artifact_like_n']} "
                        f"blocked_artifact_rug={blocked['artifact_rug_like_n']} "
                        f"blocked_median_max={blocked['clean_median_max_return_pct']}"
                    )
                for row in summary["passers"][: max(0, args.limit)]:
                    out12 = row["outcome_12m"]
                    out15 = row["outcome_15m"]
                    print(
                        f"{row['mint']} age={row['first_pass_age_seconds']} "
                        f"liq={row['liq_usd']} tx={row['m5_buys'] + row['m5_sells']} "
                        f"bp={row['buy_pressure_ratio']} "
                        f"12m_max={out12['max_return_pct']} 12m_last={out12['last_return_pct']} "
                        f"12m_rug={out12['rug_like']} "
                        f"15m_max={out15['max_return_pct']} 15m_last={out15['last_return_pct']} "
                        f"15m_rug={out15['rug_like']}"
                    )
                if summary["safety_blocked_market_qualified"]:
                    print("safety-blocked market-qualified:")
                for row in summary["safety_blocked_market_qualified"][: max(0, args.limit)]:
                    out12 = row["outcome_12m"]
                    out15 = row["outcome_15m"]
                    print(
                        f"{row['mint']} blocked={row['safety_block_reason']} "
                        f"source_detail={row['source_detail']} "
                        f"age={row['first_pass_age_seconds']} "
                        f"liq={row['liq_usd']} tx={row['m5_buys'] + row['m5_sells']} "
                        f"bp={row['buy_pressure_ratio']} "
                        f"12m_max={out12['max_return_pct']} 12m_last={out12['last_return_pct']} "
                        f"12m_rug={out12['rug_like']} "
                        f"15m_max={out15['max_return_pct']} 15m_last={out15['last_return_pct']} "
                        f"15m_rug={out15['rug_like']}"
                    )
            return 0

        keys = await r.keys("candidate:*")
        rows = []
        for key in keys:
            if key == "candidate:index":
                continue
            record = await get_json_key(r, key)
            if not record:
                continue
            candidate = record.get("candidate") or {}
            if candidate.get("trade_venue") != "pumpswap":
                continue
            if candidate.get("detection_mode") != "direct_pool":
                continue
            mint = candidate.get("mint")
            hotlist = await get_json_key(r, f"hotlist:{mint}")
            notes = parse_notes(record.get("notes") or "")
            rows.append(
                {
                    "mint": mint,
                    "status": record.get("status"),
                    "source_detail": (hotlist or {}).get("source_detail"),
                    "final_score": round(floatish(candidate.get("final_score")), 2),
                    "signal_profile": candidate.get("signal_profile"),
                    "liq_usd": round(floatish(candidate.get("initial_liquidity_usd")), 2),
                    "price_change_m5": round(floatish(candidate.get("price_change_m5")), 2),
                    "m5_buys": candidate.get("m5_buys"),
                    "m5_buyers": candidate.get("m5_buyers"),
                    "observation_trades": candidate.get("migration_observation_trade_count"),
                    "observation_classification": candidate.get("migration_observation_classification"),
                    "total_trades": notes.get("total_trades"),
                    "lane": notes.get("lane"),
                    "classification": notes.get("classification"),
                    "hotlist_stage": (hotlist or {}).get("signal_stage"),
                    "hotlist_conviction": round(floatish((hotlist or {}).get("latest_conviction")), 2),
                }
            )
    finally:
        await r.aclose(close_connection_pool=True)

    rows.sort(key=lambda row: row["final_score"], reverse=True)
    rows = rows[: max(0, args.limit)]

    if args.json:
        print(json.dumps(rows))
        return 0

    print("pumpswap direct-pool audit")
    if not rows:
        print("none")
        return 0
    for row in rows:
        print(
            f"{row['mint']} status={row['status']} score={row['final_score']} "
            f"liq={row['liq_usd']} m5={row['price_change_m5']} "
            f"obs={row['observation_classification']}({row['observation_trades']}) "
            f"total_trades={row['total_trades']} "
            f"tradeable_window_pass={row['tradeable_window_pass']} "
            f"lane={row['lane']} hotlist_stage={row['hotlist_stage']} "
            f"hotlist_conviction={row['hotlist_conviction']} "
            f"source_detail={row['source_detail']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
