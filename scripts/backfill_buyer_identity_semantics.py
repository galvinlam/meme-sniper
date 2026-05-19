#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json

from src.infrastructure.valkey_client import ValkeyClient
from src.utils.market_identity import normalize_buyer_identity_payload


async def main() -> None:
    valkey = ValkeyClient()
    await valkey.connect()
    try:
        candidate_updated = 0
        hotlist_updated = 0

        async for key in valkey.client.scan_iter(match="candidate:*"):
            if key == "candidate:index":
                continue
            raw = await valkey.client.get(key)
            if not raw:
                continue
            parsed = json.loads(raw)
            candidate = parsed.get("candidate")
            if not isinstance(candidate, dict):
                continue
            normalized = normalize_buyer_identity_payload(candidate)
            if normalized != candidate:
                parsed["candidate"] = normalized
                await valkey.client.set(key, json.dumps(parsed, default=str))
                candidate_updated += 1

        async for key in valkey.client.scan_iter(match="hotlist:*"):
            if key in {"hotlist:index", "hotlist:cold", "hotlist:tracking"} or key.startswith("hotlist:tombstone:"):
                continue
            raw = await valkey.client.get(key)
            if not raw:
                continue
            parsed = json.loads(raw)
            snapshot = parsed.get("cached_gecko_snapshot")
            if not isinstance(snapshot, dict):
                continue
            normalized = normalize_buyer_identity_payload(snapshot)
            if normalized != snapshot:
                parsed["cached_gecko_snapshot"] = normalized
                await valkey.client.set(key, json.dumps(parsed, default=str))
                hotlist_updated += 1

        print(json.dumps({"candidate_updated": candidate_updated, "hotlist_updated": hotlist_updated}))
    finally:
        await valkey.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
