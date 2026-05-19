"""Shared helpers for signal-quality tracking and reporting."""

from __future__ import annotations

from typing import Any


HORIZON_SPECS = [
    ("m5", 300),
    ("m15", 900),
    ("h1", 3600),
    ("h3", 3 * 3600),
    ("h6", 6 * 3600),
    ("h12", 12 * 3600),
    ("h24", 24 * 3600),
]


def floatish(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def intish(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def classify_market(signal_liq: float | None, dex: dict, gecko: dict) -> str:
    liq = max(floatish(dex.get("liq_usd")), floatish(gecko.get("liq_usd")))
    vol_m5 = max(floatish(dex.get("volume_m5")), floatish(gecko.get("volume_m5")))
    price_m5 = gecko.get("price_change_m5")
    if price_m5 in (None, 0.0):
        price_m5 = dex.get("price_change_m5")
    price_m5 = floatish(price_m5)
    ref_liq = max(floatish(signal_liq), 1.0) if signal_liq is not None else liq

    if liq < 5000 and vol_m5 <= 10:
        return "dead"
    if liq < max(10000.0, ref_liq * 0.40):
        return "dead"
    if vol_m5 <= 10:
        return "fading"
    if price_m5 < -15 or liq < ref_liq * 0.60:
        return "fading"
    return "holding"


def score_bucket(score: float) -> str:
    if score >= 90.0:
        return "90+"
    if score >= 85.0:
        return "85-89"
    if score >= 80.0:
        return "80-84"
    if score >= 75.0:
        return "75-79"
    if score >= 70.0:
        return "70-74"
    return "<70"


def subtype_key(record: dict) -> str:
    venue = record.get("trade_venue") or "unknown"
    source_detail = record.get("source_detail") or "none"
    signal_profile = record.get("signal_profile") or "none"
    continuation_style = record.get("continuation_style") or "none"
    return f"{venue}:{source_detail}:{signal_profile}:{continuation_style}"


def summarize_quality(records: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    for horizon_key, _seconds in HORIZON_SPECS:
        counts = {"holding": 0, "fading": 0, "dead": 0}
        bucket_counts: dict[str, dict[str, int]] = {}
        subtype_counts: dict[str, dict[str, int]] = {}
        total = 0

        for record in records:
            snapshot = (record.get("horizons") or {}).get(horizon_key)
            if not snapshot:
                continue

            total += 1
            state = snapshot.get("market_state") or "unknown"
            counts[state] = counts.get(state, 0) + 1

            bucket = score_bucket(floatish(record.get("score")))
            bucket_counts.setdefault(bucket, {"holding": 0, "fading": 0, "dead": 0, "total": 0})
            bucket_counts[bucket][state] = bucket_counts[bucket].get(state, 0) + 1
            bucket_counts[bucket]["total"] += 1

            subtype = subtype_key(record)
            subtype_counts.setdefault(subtype, {"holding": 0, "fading": 0, "dead": 0, "total": 0})
            subtype_counts[subtype][state] = subtype_counts[subtype].get(state, 0) + 1
            subtype_counts[subtype]["total"] += 1

        summary[horizon_key] = {
            "total": total,
            "states": counts,
            "score_buckets": bucket_counts,
            "subtypes": subtype_counts,
        }

    return summary
