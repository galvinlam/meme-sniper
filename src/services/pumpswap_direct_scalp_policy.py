"""Shared PumpSwap direct-pool scalp policy.

This lane is intentionally simple and timing-sensitive: it accepts known LP
control risk but keeps unresolved token+LP safety out of the signal path.
"""

from __future__ import annotations

from typing import Any

PUMPSWAP_DIRECT_SCALP_CONFIRMATION_SECONDS = 25.0
PUMPSWAP_DIRECT_SCALP_SIGNAL_WINDOW_SECONDS = 60.0
PUMPSWAP_DIRECT_SCALP_SIGNAL_THRESHOLD = 74.0

PUMPSWAP_DIRECT_SCALP_POLICY = {
    "min_age": PUMPSWAP_DIRECT_SCALP_CONFIRMATION_SECONDS,
    "max_age": PUMPSWAP_DIRECT_SCALP_SIGNAL_WINDOW_SECONDS,
    "min_liq_usd": 70_000.0,
    "min_total_trades": 18,
    "min_m5_buys": 6,
    "min_m5_buyers": 6,
    "min_unique_traders": 6,
    "min_buy_pressure_ratio": 0.80,
    "min_buy_volume_share": 0.72,
    "min_buy_sell_volume_ratio": 2.0,
    "min_tape_volume_m5_usd": 25.0,
    "min_price_change_m1": 5.0,
    "min_price_change_m5": 0.0,
    "max_same_signer_flip_ratio": 0.18,
    "max_two_sided_signer_ratio": 0.35,
    "max_top_wallet_share_estimate": 0.30,
}

PUMPSWAP_DIRECT_SCALP_ACCEPTED_SOURCE_DETAILS = {
    "direct_pool",
    "direct_pool_creator_controls_lp",
    "direct_pool_lp_control_pending",
}


def _get(source: Any, key: str, default: Any = 0) -> Any:
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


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
    return int(floatish(value))


def direct_pool_effective_activity(source: Any) -> dict[str, float | int]:
    """Return effective 5m activity using decoded tape when available, WSS logs otherwise."""

    log_buys = intish(_get(source, "log_buy_count_m5", _get(source, "wss_log_buys_m5", 0)))
    log_sells = intish(_get(source, "log_sell_count_m5", _get(source, "wss_log_sells_m5", 0)))
    log_total = max(
        intish(_get(source, "log_event_count_m5", _get(source, "wss_log_events_m5", 0))),
        log_buys + log_sells,
    )
    decoded_buys = intish(_get(source, "m5_buys", 0))
    decoded_sells = intish(_get(source, "m5_sells", 0))
    decoded_total = decoded_buys + decoded_sells
    buy_count = max(decoded_buys, log_buys)
    sell_count = max(decoded_sells, log_sells)
    total_count = max(decoded_total, log_total, buy_count + sell_count)
    directional_total = max(buy_count + sell_count, 1)
    log_directional_total = log_buys + log_sells
    log_buy_pressure = (
        log_buys / log_directional_total if log_directional_total > 0 else 0.0
    )
    buy_pressure_ratio = max(floatish(_get(source, "buy_pressure_ratio", 0.0)), log_buy_pressure)
    return {
        "buy_count": buy_count,
        "sell_count": sell_count,
        "total_count": total_count,
        "buy_pressure_ratio": (
            buy_pressure_ratio if buy_pressure_ratio > 0.0 else buy_count / directional_total
        ),
    }


def direct_pool_requires_identity_gate(source: Any) -> bool:
    coverage_ratio = floatish(_get(source, "tape_decode_coverage_ratio", 0.0))
    coverage_quality = str(_get(source, "tape_coverage_quality", "") or "")
    if coverage_quality == "dense" or coverage_ratio >= 0.8:
        return True
    log_total = intish(_get(source, "log_event_count_m5", _get(source, "wss_log_events_m5", 0)))
    decoded_total = intish(_get(source, "decoded_trade_count_m5", 0))
    return log_total <= 0 and decoded_total <= 0


def direct_pool_buy_volume_share(source: Any) -> float:
    buy = floatish(_get(source, "buy_volume_m5_usd", 0.0))
    sell = floatish(_get(source, "sell_volume_m5_usd", 0.0))
    total = buy + sell
    if total > 0.0:
        return buy / total
    return floatish(_get(source, "buy_pressure_ratio", 0.0))


def source_detail_allows_direct_pool_scalp(source: Any) -> bool:
    if isinstance(source, dict) and "source_detail" not in source:
        return True
    source_detail = str(_get(source, "source_detail", "") or "").strip()
    return source_detail in PUMPSWAP_DIRECT_SCALP_ACCEPTED_SOURCE_DETAILS


def direct_pool_source_detail_block_reason(source: Any) -> str | None:
    if source_detail_allows_direct_pool_scalp(source):
        return None
    source_detail = str(_get(source, "source_detail", "") or "").strip()
    if source_detail == "direct_pool_safety_pending":
        return "token_and_lp_safety_pending"
    if source_detail == "direct_pool_token_safety_pending":
        return "token_safety_pending"
    if not source_detail:
        return "unknown_source_detail"
    return "unsafe_source_detail"


def passes_direct_pool_market_gate(source: Any, policy: dict | None = None) -> bool:
    policy = policy or PUMPSWAP_DIRECT_SCALP_POLICY
    age = floatish(_get(source, "launch_age_seconds", 0.0))
    activity = direct_pool_effective_activity(source)
    m5_buys = intish(activity["buy_count"])
    buy_volume = floatish(_get(source, "buy_volume_m5_usd", 0.0))
    sell_volume = floatish(_get(source, "sell_volume_m5_usd", 0.0))
    buy_sell_ratio = buy_volume / max(sell_volume, 1.0)
    if buy_sell_ratio <= 0.0:
        buy_sell_ratio = floatish(_get(source, "buy_sell_volume_ratio", 0.0))

    return (
        floatish(policy["min_age"]) <= age <= floatish(policy["max_age"])
        and floatish(_get(source, "liq_usd", _get(source, "current_liquidity_usd", 0.0)))
        >= floatish(policy["min_liq_usd"])
        and intish(activity["total_count"]) >= intish(policy["min_total_trades"])
        and m5_buys >= intish(policy["min_m5_buys"])
        and (
            not direct_pool_requires_identity_gate(source)
            or (
                intish(_get(source, "m5_buyers", 0)) >= intish(policy["min_m5_buyers"])
                and intish(_get(source, "unique_traders_m5", 0))
                >= intish(policy["min_unique_traders"])
            )
        )
        and floatish(activity["buy_pressure_ratio"]) >= floatish(policy["min_buy_pressure_ratio"])
        and floatish(_get(source, "volume_m5", 0.0))
        >= floatish(policy["min_tape_volume_m5_usd"])
        and (
            direct_pool_buy_volume_share(source) >= floatish(policy["min_buy_volume_share"])
            or buy_sell_ratio >= floatish(policy["min_buy_sell_volume_ratio"])
        )
        and floatish(_get(source, "price_change_m1", 0.0))
        >= floatish(policy["min_price_change_m1"])
        and floatish(_get(source, "price_change_m5", 0.0))
        >= floatish(policy["min_price_change_m5"])
    )


def passes_direct_pool_scalp_gate(source: Any, policy: dict | None = None) -> bool:
    return source_detail_allows_direct_pool_scalp(source) and passes_direct_pool_market_gate(
        source,
        policy,
    )
