import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.pumpswap_tape_store import (
    DIRECT_AUDIT_INDEX_KEY,
    PumpSwapTapeStore,
)


def make_valkey():
    valkey = MagicMock()
    client = MagicMock()
    pipe = MagicMock()
    pipe.execute = AsyncMock()
    client.pipeline.return_value = pipe
    valkey.client = client
    return valkey, pipe


@pytest.mark.asyncio
async def test_append_direct_pool_audit_snapshot_stores_compact_history():
    valkey, pipe = make_valkey()
    store = PumpSwapTapeStore(valkey)

    await store.append_direct_pool_audit_snapshot(
        "mint1",
        {
            "updated_at": 1_000.0,
            "launch_age_seconds": 45.0,
            "pool_address": "pool1",
            "liq_usd": 25_000.0,
            "price_change_m5": 120.0,
            "buy_volume_m5_usd": 12_000.0,
            "sell_volume_m5_usd": 4_000.0,
            "m5_buys": 58,
            "m5_sells": 16,
            "m5_buyers": 22,
            "buy_pressure_ratio": 0.78,
            "log_event_count_m5": 72,
            "log_buy_count_m5": 58,
            "log_sell_count_m5": 14,
            "decoded_trade_count_m5": 24,
            "tape_decode_coverage_ratio": 0.3333,
            "tape_coverage_quality": "sampled",
        },
        max_samples=12,
        ttl_seconds=600,
    )

    key = "pumpswap:direct_audit:mint1"
    pipe.rpush.assert_called_once()
    assert pipe.rpush.call_args.args[0] == key
    payload = json.loads(pipe.rpush.call_args.args[1])
    assert payload["launch_age_seconds"] == 45.0
    assert payload["buy_volume_m5_usd"] == 12_000.0
    assert payload["log_event_count_m5"] == 72
    assert payload["decoded_trade_count_m5"] == 24
    assert payload["tape_coverage_quality"] == "sampled"
    pipe.ltrim.assert_called_once_with(key, -12, -1)
    pipe.zadd.assert_called_once_with(DIRECT_AUDIT_INDEX_KEY, {"mint1": 1_000.0})
    pipe.execute.assert_awaited_once()
