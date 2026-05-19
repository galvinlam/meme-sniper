"""Unit tests for SignalQualityStore."""

import json
from unittest.mock import AsyncMock, MagicMock

from src.services.ledger import SignalRecord
from src.services.signal_quality_store import (
    QUALITY_INDEX_KEY,
    QUALITY_STATUS_KEY,
    SignalQualityStore,
)


def make_valkey():
    valkey = MagicMock()
    client = MagicMock()
    valkey.client = client

    pipe = MagicMock()
    pipe.execute = AsyncMock(return_value=[True, True, True, True])
    client.pipeline.return_value = pipe
    client.get = AsyncMock(return_value=None)
    client.zrevrangebyscore = AsyncMock(return_value=[])
    client.set = AsyncMock(return_value=True)
    return valkey


def make_signal() -> SignalRecord:
    return SignalRecord(
        signal_id="sig-1",
        mint="mint-1",
        source="pump_grad",
        conviction=82.0,
        conviction_level="MEDIUM",
        peak_prescore=0.0,
        pre_boost=0.0,
        liq_usd=22000.0,
        price_change_m5=50.0,
        volume_m5=5000.0,
        volume_m15=9000.0,
        volume_acceleration=2.0,
        m5_buys=20,
        m5_sells=5,
        m5_buyers=18,
        m5_sellers=5,
        buy_pressure_ratio=0.8,
        buyer_breadth_ratio=0.7,
        momentum_score=81.0,
        structure_score=68.0,
        maturity_score=57.0,
        maturity_delta=8.5,
        new_buyers_ratio=0.9,
        top_wallet_share_estimate=0.1,
        cycle_count=4,
        bot_id="SE",
        timestamp="2026-03-26T12:00:00Z",
        source_detail="no_watchlist_context",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        maturity_phase="ignition",
        signal_profile="early_sniper",
        continuation_style="broad_continuation",
        is_mature=False,
        tradeable_signal_lane="runner_continuation",
        signal_stage_at_fire="arming",
        buyer_identity_available=True,
        market_data_source="dexscreener",
        shadow_archetype="developing_continuation",
        shadow_archetype_score=76.5,
        shadow_archetype_scores={
            "breakout": 59.0,
            "developing_continuation": 76.5,
            "mature_pullback": 43.0,
        },
        shadow_archetype_would_fire=True,
        shadow_archetype_trigger="persistence",
    )


class TestSignalQualityStore:
    async def test_ensure_from_signal_creates_record(self):
        valkey = make_valkey()
        store = SignalQualityStore(valkey)
        signal = make_signal()

        record = await store.ensure_from_signal(signal)

        assert record["signal_id"] == "sig-1"
        assert record["continuation_style"] == "broad_continuation"
        assert record["tradeable_signal_lane"] == "runner_continuation"
        assert record["signal_stage_at_fire"] == "arming"
        assert record["buyer_identity_available"] is True
        assert record["market_data_source"] == "dexscreener"
        assert record["shadow_archetype"] == "developing_continuation"
        assert record["shadow_archetype_scores"]["breakout"] == 59.0
        pipe = valkey.client.pipeline.return_value
        pipe.zadd.assert_called_once()
        assert pipe.zadd.call_args.args[0] == QUALITY_INDEX_KEY
        assert "sig-1" in pipe.zadd.call_args.args[1]

    async def test_write_summary_stores_status_key(self):
        valkey = make_valkey()
        store = SignalQualityStore(valkey)

        await store.write_summary({"horizons": {"m5": {"total": 1}}})

        valkey.client.set.assert_awaited_once()
        args, _kwargs = valkey.client.set.await_args
        assert args[0] == QUALITY_STATUS_KEY

    async def test_read_summary_returns_payload(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({"updated_at": "x"}))
        store = SignalQualityStore(valkey)

        payload = await store.read_summary()

        assert payload == {"updated_at": "x"}

    async def test_update_latest_snapshot_reuses_existing_record(self):
        valkey = make_valkey()
        existing = {
            "signal_id": "sig-1",
            "mint": "mint-1",
            "horizons": {},
            "latest": None,
        }
        valkey.client.get = AsyncMock(return_value=json.dumps(existing))
        store = SignalQualityStore(valkey)

        await store.update_latest_snapshot("sig-1", {"captured_at": "x"})

        pipe = valkey.client.pipeline.return_value
        stored = json.loads(pipe.set.call_args.args[1])
        assert stored["latest"] == {"captured_at": "x"}
