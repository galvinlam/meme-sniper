"""Helpers for normalizing buyer-identity market fields."""

from __future__ import annotations


def normalize_buyer_identity_payload(payload: dict | None) -> dict:
    if not isinstance(payload, dict):
        return {} if payload is None else dict(payload)

    normalized = dict(payload)
    buyer_identity_available = bool(normalized.get("buyer_identity_available", False))
    m5_buyers = normalized.get("m5_buyers")
    m5_sellers = normalized.get("m5_sellers")
    unique_traders_m5 = int(normalized.get("unique_traders_m5", 0) or 0)
    volume_m5 = float(normalized.get("volume_m5", 0.0) or 0.0)
    volume_m15 = float(normalized.get("volume_m15", 0.0) or 0.0)
    m5_buys = int(normalized.get("m5_buys", 0) or 0)
    m5_sells = int(normalized.get("m5_sells", 0) or 0)

    has_trade_activity = volume_m5 > 0.0 or volume_m15 > 0.0 or m5_buys > 0 or m5_sells > 0
    zero_identity_counts = (m5_buyers in (0, 0.0, "0")) and (m5_sellers in (0, 0.0, "0"))

    if buyer_identity_available and zero_identity_counts and unique_traders_m5 <= 0 and has_trade_activity:
        normalized["buyer_identity_available"] = False
        normalized["m5_buyers"] = None
        normalized["m5_sellers"] = None
        normalized["buyer_breadth_ratio"] = None

    return normalized
