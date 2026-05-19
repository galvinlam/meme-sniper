"""Unit tests for Ledger — immutable signal log."""

import json
import uuid
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
import fakeredis.aioredis

from src.services.ledger import Ledger, SignalRecord


class MockValkeyClient:
    def __init__(self, fake_redis):
        self.client = fake_redis


@pytest.fixture
async def fake_redis():
    r = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield r
    await r.flushall()
    await r.aclose()


@pytest.fixture
def mock_valkey(fake_redis):
    return MockValkeyClient(fake_redis)


@pytest.fixture
def ledger(mock_valkey):
    return Ledger(valkey=mock_valkey)


def _record(mint: str = "MINT_A", ts: str = "2026-03-21T07:00:00Z") -> SignalRecord:
    return SignalRecord(
        signal_id=str(uuid.uuid4()),
        mint=mint,
        source="pump_grad",
        conviction=88.0,
        conviction_level="HIGH",
        peak_prescore=0.72,
        pre_boost=0.18,
        liq_usd=120_000.0,
        price_change_m5=14.5,
        volume_m5=42_000.0,
        volume_m15=80_000.0,
        volume_acceleration=1.8,
        m5_buys=80,
        m5_sells=20,
        m5_buyers=32,
        m5_sellers=8,
        buy_pressure_ratio=0.78,
        buyer_breadth_ratio=0.32,
        momentum_score=82.5,
        structure_score=76.0,
        maturity_score=61.5,
        maturity_delta=9.0,
        new_buyers_ratio=0.6,
        top_wallet_share_estimate=0.4,
        cycle_count=5,
        bot_id="SE",
        timestamp=ts,
        shadow_archetype="breakout",
        shadow_archetype_score=84.2,
        shadow_archetype_scores={
            "breakout": 84.2,
            "developing_continuation": 63.0,
            "mature_pullback": 41.5,
        },
        shadow_archetype_would_fire=True,
        shadow_archetype_trigger="direct",
        maturity_phase="developing",
        signal_profile="early_sniper",
        continuation_style="broad_continuation",
        is_mature=True,
    )


class TestRecord:

    async def test_roundtrip_all_fields(self, ledger, fake_redis):
        rec = _record()
        await ledger.record(rec)

        data = await fake_redis.get(f"ledger:{rec.signal_id}")
        assert data is not None
        stored = json.loads(data)
        assert stored["signal_id"] == rec.signal_id
        assert stored["mint"] == rec.mint
        assert stored["source"] == rec.source
        assert stored["conviction"] == rec.conviction
        assert stored["conviction_level"] == rec.conviction_level
        assert stored["peak_prescore"] == rec.peak_prescore
        assert stored["pre_boost"] == rec.pre_boost
        assert stored["liq_usd"] == rec.liq_usd
        assert stored["price_change_m5"] == rec.price_change_m5
        assert stored["volume_m5"] == rec.volume_m5
        assert stored["volume_m15"] == rec.volume_m15
        assert stored["volume_acceleration"] == rec.volume_acceleration
        assert stored["m5_buys"] == rec.m5_buys
        assert stored["m5_sells"] == rec.m5_sells
        assert stored["m5_buyers"] == rec.m5_buyers
        assert stored["m5_sellers"] == rec.m5_sellers
        assert stored["buy_pressure_ratio"] == rec.buy_pressure_ratio
        assert stored["buyer_breadth_ratio"] == rec.buyer_breadth_ratio
        assert stored["momentum_score"] == rec.momentum_score
        assert stored["structure_score"] == rec.structure_score
        assert stored["maturity_score"] == rec.maturity_score
        assert stored["maturity_delta"] == rec.maturity_delta
        assert stored["new_buyers_ratio"] == rec.new_buyers_ratio
        assert stored["top_wallet_share_estimate"] == rec.top_wallet_share_estimate
        assert stored["pre_floor_conviction"] == rec.pre_floor_conviction
        assert stored["trigger_path"] == rec.trigger_path
        assert stored["current_tape_failures"] == rec.current_tape_failures
        assert stored["shadow_archetype"] == rec.shadow_archetype
        assert stored["shadow_archetype_score"] == rec.shadow_archetype_score
        assert stored["shadow_archetype_scores"] == rec.shadow_archetype_scores
        assert stored["cycle_count"] == rec.cycle_count
        assert stored["bot_id"] == rec.bot_id
        assert stored["timestamp"] == rec.timestamp
        assert stored["continuation_style"] == "broad_continuation"

    async def test_adds_to_sorted_index(self, ledger, fake_redis):
        rec = _record()
        await ledger.record(rec)

        score = await fake_redis.zscore("ledger:index", rec.signal_id)
        expected = datetime.fromisoformat(rec.timestamp.replace("Z", "+00:00")).timestamp()
        assert abs(score - expected) < 1e-3

    async def test_pushes_to_mint_list(self, ledger, fake_redis):
        rec = _record("MINT_X")
        await ledger.record(rec)

        ids = await fake_redis.lrange("ledger:mint:MINT_X", 0, -1)
        assert rec.signal_id in ids

    async def test_swallows_exception(self, mock_valkey):
        broken = MagicMock()
        broken.client.pipeline = MagicMock(side_effect=Exception("broken"))
        bad_ledger = Ledger(valkey=broken)
        await bad_ledger.record(_record())  # must not raise


class TestGet:

    async def test_get_returns_record(self, ledger):
        rec = _record()
        await ledger.record(rec)
        result = await ledger.get(rec.signal_id)
        assert result is not None
        assert result.signal_id == rec.signal_id
        assert result.mint == rec.mint
        assert result.conviction == rec.conviction
        assert result.structure_score == rec.structure_score
        assert result.pre_floor_conviction == rec.pre_floor_conviction
        assert result.shadow_archetype == rec.shadow_archetype
        assert result.shadow_archetype_scores == rec.shadow_archetype_scores
        assert result.continuation_style == "broad_continuation"

    async def test_get_defaults_missing_structure_score(self, ledger, fake_redis):
        rec = _record()
        payload = {
            "signal_id": rec.signal_id,
            "mint": rec.mint,
            "source": rec.source,
            "conviction": rec.conviction,
            "conviction_level": rec.conviction_level,
            "peak_prescore": rec.peak_prescore,
            "pre_boost": rec.pre_boost,
            "liq_usd": rec.liq_usd,
            "price_change_m5": rec.price_change_m5,
            "volume_m5": rec.volume_m5,
            "volume_m15": rec.volume_m15,
            "volume_acceleration": rec.volume_acceleration,
            "m5_buys": rec.m5_buys,
            "m5_sells": rec.m5_sells,
            "m5_buyers": rec.m5_buyers,
            "m5_sellers": rec.m5_sellers,
            "buy_pressure_ratio": rec.buy_pressure_ratio,
            "buyer_breadth_ratio": rec.buyer_breadth_ratio,
            "momentum_score": rec.momentum_score,
            "maturity_score": rec.maturity_score,
            "maturity_delta": rec.maturity_delta,
            "new_buyers_ratio": rec.new_buyers_ratio,
            "top_wallet_share_estimate": rec.top_wallet_share_estimate,
            "cycle_count": rec.cycle_count,
            "bot_id": rec.bot_id,
            "timestamp": rec.timestamp,
        }
        await fake_redis.set(f"ledger:{rec.signal_id}", json.dumps(payload))
        result = await ledger.get(rec.signal_id)
        assert result is not None
        assert result.structure_score == 0.0

    async def test_get_missing_returns_none(self, ledger):
        assert await ledger.get(str(uuid.uuid4())) is None

    async def test_get_swallows_exception(self):
        broken = MagicMock()
        broken.client.get = AsyncMock(side_effect=Exception("broken"))
        bad_ledger = Ledger(valkey=broken)
        assert await bad_ledger.get("any") is None


class TestListRecent:

    async def test_returns_descending_by_timestamp(self, ledger):
        recs = [
            _record("M0", "2026-03-21T00:00:00Z"),
            _record("M1", "2026-03-21T01:00:00Z"),
            _record("M2", "2026-03-21T02:00:00Z"),
        ]
        for r in recs:
            await ledger.record(r)

        result = await ledger.list_recent(limit=10)
        assert len(result) == 3
        assert result[0].timestamp == "2026-03-21T02:00:00Z"
        assert result[2].timestamp == "2026-03-21T00:00:00Z"

    async def test_respects_limit(self, ledger):
        for i in range(6):
            await ledger.record(_record(f"M{i}", f"2026-03-21T0{i}:00:00Z"))

        result = await ledger.list_recent(limit=3)
        assert len(result) == 3
        # Should be the 3 most recent
        hours = [int(r.timestamp[11:13]) for r in result]
        assert hours == [5, 4, 3]

    async def test_returns_empty_on_error(self):
        broken = MagicMock()
        broken.client.zrevrange = AsyncMock(side_effect=Exception("broken"))
        assert await Ledger(valkey=broken).list_recent() == []


class TestListByMint:

    async def test_returns_only_records_for_mint(self, ledger):
        await ledger.record(_record("MINT_A"))
        await ledger.record(_record("MINT_A"))
        await ledger.record(_record("MINT_B"))

        result_a = await ledger.list_by_mint("MINT_A")
        result_b = await ledger.list_by_mint("MINT_B")

        assert len(result_a) == 2
        assert all(r.mint == "MINT_A" for r in result_a)
        assert len(result_b) == 1

    async def test_returns_empty_for_unknown_mint(self, ledger):
        assert await ledger.list_by_mint("NOPE") == []

    async def test_returns_empty_on_error(self):
        broken = MagicMock()
        broken.client.lrange = AsyncMock(side_effect=Exception("broken"))
        assert await Ledger(valkey=broken).list_by_mint("any") == []
