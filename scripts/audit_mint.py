#!/usr/bin/env python3
"""Audit a mint across candidate, legacy funnel, and signal history."""

import argparse
import asyncio
import json
import os
import sys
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


def format_epoch(value) -> str:
    if value in (None, "", 0, "0"):
        return "n/a"
    try:
        epoch = float(value)
    except (TypeError, ValueError):
        return str(value)
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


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


async def get_signal_records(r: Valkey, mint: str) -> list[dict]:
    signal_ids = await r.lrange(f"ledger:mint:{mint}", 0, -1)
    records = []
    for signal_id in signal_ids:
        raw = await r.get(f"ledger:{signal_id}")
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return records


async def fetch_dexscreener(session: aiohttp.ClientSession, mint: str) -> dict:
    base_url = os.environ.get("SE_DEXSCREENER_BASE_URL", "https://api.dexscreener.com").rstrip("/")
    url = f"{base_url}/latest/dex/tokens/{mint}"
    async with session.get(url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
        body = await resp.json()
    pairs = body.get("pairs") or []
    best = max(pairs, key=lambda p: floatish(((p.get("liquidity") or {}).get("usd"))), default={})
    txns_m5 = (best.get("txns") or {}).get("m5", {})
    return {
        "pair_count": len(pairs),
        "dex_id": best.get("dexId"),
        "pair_address": best.get("pairAddress"),
        "liq_usd": floatish(((best.get("liquidity") or {}).get("usd"))),
        "price_change_m5": floatish(((best.get("priceChange") or {}).get("m5"))),
        "volume_m5": floatish(((best.get("volume") or {}).get("m5"))),
        "m5_buys": intish(txns_m5.get("buys")),
        "m5_sells": intish(txns_m5.get("sells")),
        "raw": body,
    }


async def fetch_geckoterminal(session: aiohttp.ClientSession, mint: str) -> dict:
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
    top_pool_ref = (((relationships.get("top_pools") or {}).get("data")) or [None])[0]
    pool = included.get(top_pool_ref.get("id")) if top_pool_ref else None
    pool_attrs = (pool or {}).get("attributes") or {}
    txns_m5 = (pool_attrs.get("transactions") or {}).get("m5", {})
    return {
        "liq_usd": floatish(pool_attrs.get("reserve_in_usd") or attrs.get("total_reserve_in_usd")),
        "price_change_m5": floatish(((pool_attrs.get("price_change_percentage") or {}).get("m5"))),
        "price_change_m15": floatish(((pool_attrs.get("price_change_percentage") or {}).get("m15"))),
        "volume_m5": floatish(((pool_attrs.get("volume_usd") or {}).get("m5"))),
        "volume_m15": floatish(((pool_attrs.get("volume_usd") or {}).get("m15"))),
        "volume_m30": floatish(((pool_attrs.get("volume_usd") or {}).get("m30"))),
        "m5_buys": intish(txns_m5.get("buys")),
        "m5_sells": intish(txns_m5.get("sells")),
        "m5_buyers": intish(txns_m5.get("buyers")),
        "m5_sellers": intish(txns_m5.get("sellers")),
        "pool_address": pool_attrs.get("address"),
        "raw": body,
    }


def render_section(name: str, data: dict | None) -> list[str]:
    lines = [name]
    if not data:
        lines.append("  none")
        return lines
    for key, value in data.items():
        if key.startswith("_"):
            continue
        if key.startswith("t_"):
            value = format_epoch(value)
        lines.append(f"  {key}: {value}")
    return lines


def render_signals(signals: list[dict]) -> list[str]:
    lines = ["signals"]
    if not signals:
        lines.append("  none")
        return lines
    for signal in signals:
        lines.append(
            "  "
            f"{signal.get('timestamp')} conviction={signal.get('conviction')} "
            f"level={signal.get('conviction_level')} liq={signal.get('liq_usd')} "
            f"source={signal.get('source')} signal_id={signal.get('signal_id')}"
        )
    return lines


def render_market(name: str, data: dict) -> list[str]:
    lines = [name]
    for key, value in data.items():
        if key == "raw":
            continue
        lines.append(f"  {key}: {value}")
    return lines


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mint", help="Mint address to audit")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")

    r = await get_valkey()
    try:
        candidate, pre_watchlist, watchlist, hotlist, signals = await asyncio.gather(
            get_json_key(r, f"candidate:{args.mint}"),
            get_json_key(r, f"pre_watchlist:{args.mint}"),
            get_json_key(r, f"watchlist:{args.mint}"),
            get_json_key(r, f"hotlist:{args.mint}"),
            get_signal_records(r, args.mint),
        )
    finally:
        await r.aclose(close_connection_pool=True)

    async with aiohttp.ClientSession() as session:
        dex, gecko = await asyncio.gather(
            fetch_dexscreener(session, args.mint),
            fetch_geckoterminal(session, args.mint),
        )

    payload = {
        "mint": args.mint,
        "candidate": candidate,
        "pre_watchlist": pre_watchlist,
        "watchlist": watchlist,
        "hotlist": hotlist,
        "signals": signals,
        "dexscreener": dex,
        "geckoterminal": gecko,
    }

    if args.json:
        print(json.dumps(payload))
        return 0

    lines = [f"mint audit: {args.mint}"]
    lines.extend(render_section("candidate", candidate))
    lines.extend(render_section("pre_watchlist", pre_watchlist))
    lines.extend(render_section("watchlist", watchlist))
    lines.extend(render_section("hotlist", hotlist))
    lines.extend(render_signals(signals))
    lines.extend(render_market("current_dexscreener", dex))
    lines.extend(render_market("current_geckoterminal", gecko))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
