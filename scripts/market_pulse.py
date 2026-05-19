#!/usr/bin/env python3
"""Summarize recent market behavior for PumpSwap / Raydium meme grads."""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
from valkey.asyncio import Valkey

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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


def canonical_pool_address(value: str | None) -> str:
    return str(value or "").strip().lower()


def best_pair(pairs: list[dict]) -> dict:
    return max(pairs, key=lambda p: floatish(((p.get("liquidity") or {}).get("usd"))), default={})


def select_pair_for_context(
    pairs: list[dict],
    *,
    venue: str | None = None,
    pool_address: str | None = None,
) -> dict:
    if not pairs:
        return {}

    canonical_pool = canonical_pool_address(pool_address)
    if canonical_pool:
        for pair in pairs:
            if canonical_pool_address(pair.get("pairAddress")) == canonical_pool:
                return pair

    venue_name = str(venue or "").lower()
    if venue_name == "raydium":
        return best_pair([
            pair
            for pair in pairs
            if str(pair.get("dexId", "") or "").lower().startswith("raydium")
        ])
    if venue_name == "pumpswap":
        return best_pair([
            pair
            for pair in pairs
            if str(pair.get("dexId", "") or "").lower() in {"pumpswap", "pumpfun"}
        ])
    return best_pair(pairs)


def format_ts(ts: str | None) -> str:
    if not ts:
        return "n/a"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return ts
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def age_seconds_from_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (datetime.now(timezone.utc) - dt).total_seconds()


def age_seconds_from_epoch(value) -> float | None:
    if value in (None, "", 0, "0"):
        return None
    try:
        epoch = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, time.time() - epoch)


async def get_valkey() -> Valkey:
    return Valkey(
        host=os.environ.get("SE_VALKEY_HOST", "localhost"),
        port=int(os.environ.get("SE_VALKEY_PORT", "6379")),
        password=os.environ.get("SE_VALKEY_PASS") or None,
        decode_responses=True,
    )


async def fetch_recent_signals(r: Valkey, hours: float, venue: str, limit: int) -> list[dict]:
    cutoff = time.time() - (hours * 3600)
    signal_ids = await r.zrevrangebyscore("ledger:index", "+inf", cutoff, start=0, num=max(limit * 4, 50))
    results = []
    for signal_id in signal_ids:
        raw = await r.get(f"ledger:{signal_id}")
        if not raw:
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if (record.get("trade_venue") or "") != venue:
            continue
        results.append(record)
        if len(results) >= limit:
            break
    return results


async def fetch_recent_hotlist_unsignaled(r: Valkey, hours: float, venue: str, limit: int) -> list[dict]:
    results = []
    async for key in r.scan_iter(match="hotlist:*"):
        if key == "hotlist:index":
            continue
        if await r.type(key) != "string":
            continue
        raw = await r.get(key)
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        source = entry.get("source")
        if venue == "pumpswap" and source != "pump_grad":
            continue
        if venue == "raydium" and source != "organic_raydium":
            continue
        if (entry.get("trade_venue") or "") != venue:
            continue
        if entry.get("status") == "signaled":
            continue
        age_s = age_seconds_from_epoch(entry.get("t_added"))
        if age_s is None or age_s > hours * 3600:
            continue
        results.append(entry)
    results.sort(key=lambda item: float(item.get("t_added") or 0), reverse=True)
    return results[:limit]


async def fetch_dexscreener(
    session: aiohttp.ClientSession,
    mint: str,
    *,
    venue: str | None = None,
    pool_address: str | None = None,
) -> dict:
    base_url = os.environ.get("SE_DEXSCREENER_BASE_URL", "https://api.dexscreener.com").rstrip("/")
    url = f"{base_url}/latest/dex/tokens/{mint}"
    async with session.get(url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
        body = await resp.json()
    pairs = body.get("pairs") or []
    selected = select_pair_for_context(pairs, venue=venue, pool_address=pool_address)
    txns_m5 = (selected.get("txns") or {}).get("m5", {})
    return {
        "pair_count": len(pairs),
        "dex_id": selected.get("dexId"),
        "pair_address": selected.get("pairAddress"),
        "liq_usd": floatish(((selected.get("liquidity") or {}).get("usd"))),
        "price_change_m5": floatish(((selected.get("priceChange") or {}).get("m5"))),
        "volume_m5": floatish(((selected.get("volume") or {}).get("m5"))),
        "m5_buys": intish(txns_m5.get("buys")),
        "m5_sells": intish(txns_m5.get("sells")),
    }


async def fetch_geckoterminal(
    session: aiohttp.ClientSession,
    mint: str,
    *,
    pool_address: str | None = None,
) -> dict:
    base_url = os.environ.get("SE_GECKOTERMINAL_BASE_URL", "https://api.geckoterminal.com/api/v2").rstrip("/")
    network = os.environ.get("SE_GECKOTERMINAL_NETWORK", "solana")
    url = f"{base_url}/networks/{network}/tokens/multi/{mint}"
    async with session.get(
        url,
        params={"include": "top_pools"},
        headers={"Accept": "application/json", "Accept-Encoding": "gzip, deflate", "User-Agent": "meme-hunter/0.1.0"},
        timeout=aiohttp.ClientTimeout(total=20),
    ) as resp:
        body = await resp.json()

    data = (body.get("data") or [{}])[0]
    attrs = data.get("attributes") or {}
    relationships = data.get("relationships") or {}
    included = {item.get("id"): item for item in (body.get("included") or []) if item.get("type") == "pool"}
    pool = None
    canonical_pool = canonical_pool_address(pool_address)
    if canonical_pool:
        for candidate in included.values():
            attrs = candidate.get("attributes") or {}
            if canonical_pool_address(attrs.get("address")) == canonical_pool:
                pool = candidate
                break
    if pool is None:
        top_pool_ref = (((relationships.get("top_pools") or {}).get("data")) or [None])[0]
        pool = included.get(top_pool_ref.get("id")) if top_pool_ref else None
    pool_attrs = (pool or {}).get("attributes") or {}
    txns_m5 = (pool_attrs.get("transactions") or {}).get("m5", {})
    return {
        "liq_usd": floatish(pool_attrs.get("reserve_in_usd") or attrs.get("total_reserve_in_usd")),
        "price_change_m5": floatish(((pool_attrs.get("price_change_percentage") or {}).get("m5"))),
        "volume_m5": floatish(((pool_attrs.get("volume_usd") or {}).get("m5"))),
        "volume_m15": floatish(((pool_attrs.get("volume_usd") or {}).get("m15"))),
        "m5_buys": intish(txns_m5.get("buys")),
        "m5_sells": intish(txns_m5.get("sells")),
        "m5_buyers": intish(txns_m5.get("buyers")),
        "m5_sellers": intish(txns_m5.get("sellers")),
        "pool_address": pool_attrs.get("address"),
    }


def primary_market_snapshot(dex: dict, gecko: dict, venue: str | None) -> dict:
    venue_name = str(venue or "").lower()
    if venue_name in {"raydium", "pumpswap"} and dex.get("pair_address"):
        return dex
    if gecko.get("pool_address"):
        return gecko
    return dex


def classify_market(signal_liq: float | None, dex: dict, gecko: dict, venue: str | None = None) -> str:
    primary = primary_market_snapshot(dex, gecko, venue)
    liq = floatish(primary.get("liq_usd"))
    vol_m5 = floatish(primary.get("volume_m5"))
    price_m5 = primary.get("price_change_m5")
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


async def fetch_market_state(session: aiohttp.ClientSession, item: dict, signal_liq: float | None) -> dict:
    mint = item["mint"]
    venue = item.get("trade_venue")
    pool_address = item.get("pool_address")
    dex, gecko = await asyncio.gather(
        fetch_dexscreener(session, mint, venue=venue, pool_address=pool_address),
        fetch_geckoterminal(session, mint, pool_address=pool_address),
    )
    primary = primary_market_snapshot(dex, gecko, venue)
    return {
        "dexscreener": dex,
        "geckoterminal": gecko,
        "market": primary,
        "market_state": classify_market(signal_liq, dex, gecko, venue),
    }


async def enrich_signals(signals: list[dict]) -> list[dict]:
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_market_state(session, signal, signal.get("liq_usd")) for signal in signals]
        states = await asyncio.gather(*tasks)
    enriched = []
    for signal, state in zip(signals, states, strict=False):
        enriched.append(
            {
                "mint": signal["mint"],
                "timestamp": signal.get("timestamp"),
                "age_seconds": age_seconds_from_iso(signal.get("timestamp")),
                "conviction": floatish(signal.get("conviction")),
                "cycle_count": intish(signal.get("cycle_count")),
                "trade_venue": signal.get("trade_venue"),
                "source_detail": signal.get("source_detail"),
                "liq_usd_at_signal": floatish(signal.get("liq_usd")),
                "price_change_m5_at_signal": floatish(signal.get("price_change_m5")),
                "volume_m5_at_signal": floatish(signal.get("volume_m5")),
                "buy_pressure_ratio": floatish(signal.get("buy_pressure_ratio")),
                "buyer_breadth_ratio": floatish(signal.get("buyer_breadth_ratio")),
                **state,
            }
        )
    return enriched


async def enrich_hotlist(entries: list[dict]) -> list[dict]:
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_market_state(session, entry, None) for entry in entries]
        states = await asyncio.gather(*tasks)
    enriched = []
    for entry, state in zip(entries, states, strict=False):
        enriched.append(
            {
                "mint": entry["mint"],
                "status": entry.get("status"),
                "source_detail": entry.get("source_detail"),
                "t_added": floatish(entry.get("t_added")),
                "age_seconds": age_seconds_from_epoch(entry.get("t_added")),
                "cycle_count": intish(entry.get("cycle_count")),
                "peak_conviction": floatish(entry.get("peak_conviction")),
                "latest_conviction": floatish(entry.get("latest_conviction")),
                "pre_boost": floatish(entry.get("pre_boost")),
                **state,
            }
        )
    return enriched


def summarize_counts(items: list[dict]) -> dict[str, int]:
    counts = {"holding": 0, "fading": 0, "dead": 0}
    for item in items:
        state = item.get("market_state") or "unknown"
        counts[state] = counts.get(state, 0) + 1
    return counts


def render_text(venue: str, hours: float, signals: list[dict], unsignaled: list[dict]) -> str:
    lines = [f"market pulse: venue={venue} hours={hours:g}"]
    signal_counts = summarize_counts(signals)
    unsignaled_counts = summarize_counts(unsignaled)
    lines.append(
        "signaled_summary: "
        f"count={len(signals)} holding={signal_counts.get('holding', 0)} "
        f"fading={signal_counts.get('fading', 0)} dead={signal_counts.get('dead', 0)}"
    )
    for item in signals:
        market = item["market"]
        lines.append(
            "  signal "
            f"{item['mint']} state={item['market_state']} conviction={item['conviction']:.2f} "
            f"cycles={item['cycle_count']} liq_fire={item['liq_usd_at_signal']:.1f} "
            f"liq_now={floatish(market.get('liq_usd')):.1f} "
            f"m5_now={floatish(market.get('price_change_m5')):.2f} "
            f"vol_now={floatish(market.get('volume_m5')):.1f}"
        )
    lines.append(
        "unsignaled_hotlist_summary: "
        f"count={len(unsignaled)} holding={unsignaled_counts.get('holding', 0)} "
        f"fading={unsignaled_counts.get('fading', 0)} dead={unsignaled_counts.get('dead', 0)}"
    )
    for item in unsignaled:
        market = item["market"]
        lines.append(
            "  hotlist "
            f"{item['mint']} status={item['status']} state={item['market_state']} "
            f"peak={item['peak_conviction']:.2f} latest={item['latest_conviction']:.2f} "
            f"cycles={item['cycle_count']} liq_now={floatish(market.get('liq_usd')):.1f} "
            f"m5_now={floatish(market.get('price_change_m5')):.2f} "
            f"vol_now={floatish(market.get('volume_m5')):.1f}"
        )
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=6.0, help="Lookback window in hours")
    parser.add_argument("--venue", default="pumpswap", help="Venue to analyze: pumpswap or raydium")
    parser.add_argument("--limit", type=int, default=10, help="Max items per bucket")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    r = await get_valkey()
    try:
        recent_signals, recent_unsignaled = await asyncio.gather(
            fetch_recent_signals(r, args.hours, args.venue, args.limit),
            fetch_recent_hotlist_unsignaled(r, args.hours, args.venue, args.limit),
        )
    finally:
        await r.aclose(close_connection_pool=True)

    signals, unsignaled = await asyncio.gather(
        enrich_signals(recent_signals),
        enrich_hotlist(recent_unsignaled),
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "hours": args.hours,
        "venue": args.venue,
        "signaled": signals,
        "unsignaled_hotlist": unsignaled,
        "signaled_summary": summarize_counts(signals),
        "unsignaled_hotlist_summary": summarize_counts(unsignaled),
    }

    if args.json:
        print(json.dumps(payload))
    else:
        print(render_text(args.venue, args.hours, signals, unsignaled))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
