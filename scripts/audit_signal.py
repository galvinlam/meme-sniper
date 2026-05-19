#!/usr/bin/env python3
"""Audit a signaled token against current market data."""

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


async def get_valkey() -> Valkey:
    return Valkey(
        host=os.environ.get("SE_VALKEY_HOST", "localhost"),
        port=int(os.environ.get("SE_VALKEY_PORT", "6379")),
        password=os.environ.get("SE_VALKEY_PASS") or None,
        decode_responses=True,
    )


async def get_signal_record(signal_id: str | None, mint: str | None) -> dict | None:
    r = await get_valkey()
    try:
        if signal_id:
            raw = await r.get(f"ledger:{signal_id}")
            return json.loads(raw) if raw else None

        if mint:
            ids = await r.lrange(f"ledger:mint:{mint}", 0, 0)
            if not ids:
                return None
            raw = await r.get(f"ledger:{ids[0]}")
            return json.loads(raw) if raw else None

        ids = await r.zrevrange("ledger:index", 0, 0)
        if not ids:
            return None
        raw = await r.get(f"ledger:{ids[0]}")
        return json.loads(raw) if raw else None
    finally:
        await r.aclose(close_connection_pool=True)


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
        "volume_m5": floatish(((pool_attrs.get("volume_usd") or {}).get("m5"))),
        "volume_m15": floatish(((pool_attrs.get("volume_usd") or {}).get("m15"))),
        "m5_buys": intish(txns_m5.get("buys")),
        "m5_sells": intish(txns_m5.get("sells")),
        "m5_buyers": intish(txns_m5.get("buyers")),
        "m5_sellers": intish(txns_m5.get("sellers")),
        "pool_address": pool_attrs.get("address"),
        "raw": body,
    }


def format_age(timestamp: str | None) -> str:
    if not timestamp:
        return "unknown"
    dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    age = datetime.now(timezone.utc) - dt
    return f"{int(age.total_seconds())}s"


def render_text(signal: dict, dex: dict, gecko: dict) -> str:
    lines = []
    lines.append("signal audit")
    lines.append(
        f"mint: {signal['mint']} source={signal['source']} conviction={signal['conviction']:.2f} "
        f"level={signal['conviction_level']} age={format_age(signal.get('timestamp'))}"
    )
    lines.append(f"signal_id: {signal['signal_id']}")
    lines.append(f"conviction_model: {signal.get('conviction_model') or 'legacy'}")
    lines.append(
        "routing: "
        f"source_platform={signal.get('source_platform') or 'n/a'} "
        f"trade_venue={signal.get('trade_venue') or 'n/a'} "
        f"detection_mode={signal.get('detection_mode') or 'n/a'} "
        f"source_detail={signal.get('source_detail') or 'n/a'}"
    )
    lines.append(
        "at_fire: "
        f"liq={signal.get('liq_usd', 0.0)} "
        f"price_m5={signal.get('price_change_m5', 0.0)} "
        f"vol_m5={signal.get('volume_m5', 0.0)} "
        f"vol_accel={signal.get('volume_acceleration', 0.0)} "
        f"bp={signal.get('buy_pressure_ratio', 0.0)} "
        f"breadth={signal.get('buyer_breadth_ratio', 0.0)} "
        f"buys={signal.get('m5_buys', 0)} sells={signal.get('m5_sells', 0)} "
        f"buyers={signal.get('m5_buyers', 0)} sellers={signal.get('m5_sellers', 0)}"
    )
    lines.append(
        "phase: "
        f"momentum={signal.get('momentum_score', 0.0)} "
        f"maturity={signal.get('maturity_score', 0.0)} "
        f"delta={signal.get('maturity_delta', 0.0)} "
        f"phase={signal.get('maturity_phase') or 'n/a'} "
        f"profile={signal.get('signal_profile') or 'n/a'} "
        f"new_buyers_ratio={signal.get('new_buyers_ratio', 0.0)} "
        f"top_wallet_share_estimate={signal.get('top_wallet_share_estimate', 0.0)}"
    )
    lines.append(
        "current_dex: "
        f"pairs={dex.get('pair_count', 0)} dex={dex.get('dex_id')} "
        f"liq={dex.get('liq_usd', 0.0)} price_m5={dex.get('price_change_m5', 0.0)} "
        f"vol_m5={dex.get('volume_m5', 0.0)} buys={dex.get('m5_buys', 0)} sells={dex.get('m5_sells', 0)}"
    )
    lines.append(
        "current_gecko: "
        f"liq={gecko.get('liq_usd', 0.0)} price_m5={gecko.get('price_change_m5', 0.0)} "
        f"vol_m5={gecko.get('volume_m5', 0.0)} vol_m15={gecko.get('volume_m15', 0.0)} "
        f"buys={gecko.get('m5_buys', 0)} sells={gecko.get('m5_sells', 0)} "
        f"buyers={gecko.get('m5_buyers', 0)} sellers={gecko.get('m5_sellers', 0)}"
    )
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mint", help="Audit by mint")
    parser.add_argument("--signal-id", help="Audit by signal id")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    signal = await get_signal_record(args.signal_id, args.mint)
    if not signal:
        print("No matching signal found.", file=sys.stderr)
        return 1

    mint = signal["mint"]
    async with aiohttp.ClientSession() as session:
        dex, gecko = await asyncio.gather(
            fetch_dexscreener(session, mint),
            fetch_geckoterminal(session, mint),
        )

    payload = {"signal": signal, "dexscreener": dex, "geckoterminal": gecko}
    if args.json:
        print(json.dumps(payload))
    else:
        print(render_text(signal, dex, gecko))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
