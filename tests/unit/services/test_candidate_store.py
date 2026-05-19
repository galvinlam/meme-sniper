"""Unit tests for CandidateStore."""

import json
from unittest.mock import AsyncMock, MagicMock

from src.domain.models import TokenCandidate, SourcePlatform, TradeVenue, DetectionMode
from src.services.candidate_store import (
    CandidateStore,
    CandidateRecord,
    CandidateStatus,
    VALKEY_INDEX_KEY,
)


def make_valkey(size=0):
    valkey = MagicMock()
    client = MagicMock()
    valkey.client = client

    pipe = MagicMock()
    pipe.execute = AsyncMock(return_value=[True, True, True])
    client.pipeline.return_value = pipe

    client.zcard = AsyncMock(return_value=size)
    client.zrange = AsyncMock(return_value=[])
    client.get = AsyncMock(return_value=None)
    client.set = AsyncMock(return_value=True)
    return valkey


def make_record(mint="mint1", status=CandidateStatus.DETECTED):
    return CandidateRecord(
        candidate=TokenCandidate(
            mint=mint,
            name="Test",
            symbol="TEST",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.BONDING,
            detected_at=1000.0,
        ),
        status=status,
        t_detected=1000.0,
        t_updated=1000.0,
    )


class TestCandidateStore:
    async def test_add_stores_record_and_indexes(self):
        valkey = make_valkey()
        store = CandidateStore(valkey)
        record = make_record()

        await store.add(record)

        pipe = valkey.client.pipeline.return_value
        pipe.zadd.assert_called_once_with(VALKEY_INDEX_KEY, {"mint1": 1000.0})

    async def test_get_rehydrates_record(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "candidate": {
                "mint": "mint1",
                "name": "Test",
                "symbol": "TEST",
                "source_platform": "pumpfun",
                "trade_venue": "pumpswap",
                "detection_mode": "bonding",
                "detected_at": 1000.0,
                "pool_address": "",
                "initial_liquidity_sol": 0.0,
                "initial_liquidity_usd": 0.0,
                "bonding_duration_secs": None,
                "unique_buyers_during_bonding": None,
                "bonding_score": None,
                "bundler_score": None,
                "holder_score": None,
                "momentum_score": None,
                "final_score": None,
            },
            "status": "detected",
            "t_detected": 1000.0,
            "t_updated": 1000.0,
            "t_signaled": None,
            "t_expired": None,
            "t_discarded": None,
            "discard_reason": None,
            "notes": None,
        }))
        store = CandidateStore(valkey)

        result = await store.get("mint1")

        assert result is not None
        assert result.candidate.mint == "mint1"
        assert result.candidate.source_platform == SourcePlatform.PUMPFUN
        assert result.candidate.trade_venue == TradeVenue.PUMPSWAP
        assert result.candidate.detection_mode == DetectionMode.BONDING
        assert result.status == CandidateStatus.DETECTED

    async def test_update_status_sets_timestamps(self):
        valkey = make_valkey()
        store = CandidateStore(valkey)
        stored = {}

        async def fake_get(_mint):
            return make_record()

        async def fake_execute():
            return [True, True]

        def fake_set(key, data):
            stored["data"] = json.loads(data)

        store.get = fake_get
        pipe = valkey.client.pipeline.return_value
        pipe.set.side_effect = fake_set
        pipe.execute = AsyncMock(side_effect=fake_execute)

        await store.update_status("mint1", CandidateStatus.SIGNALED)

        assert stored["data"]["status"] == "signaled"
        assert stored["data"]["t_signaled"] is not None

    async def test_get_by_status_filters(self):
        valkey = make_valkey()
        valkey.client.zrange = AsyncMock(return_value=["mint1", "mint2"])
        store = CandidateStore(valkey)

        async def fake_get(mint):
            if mint == "mint1":
                return make_record(mint="mint1", status=CandidateStatus.DETECTED)
            return make_record(mint="mint2", status=CandidateStatus.SIGNALED)

        store.get = fake_get

        detected = await store.get_by_status(CandidateStatus.DETECTED)

        assert len(detected) == 1
        assert detected[0].candidate.mint == "mint1"

    async def test_update_pool_address_persists_resolved_pool(self):
        valkey = make_valkey()
        store = CandidateStore(valkey)
        stored = {}

        async def fake_get(_mint):
            return make_record()

        async def fake_execute():
            return [True, True]

        def fake_set(key, data):
            stored["data"] = json.loads(data)

        store.get = fake_get
        pipe = valkey.client.pipeline.return_value
        pipe.set.side_effect = fake_set
        pipe.execute = AsyncMock(side_effect=fake_execute)

        updated = await store.update_pool_address("mint1", "Pool111111111111111111111111111111111111111")

        assert updated is True
        assert stored["data"]["candidate"]["pool_address"] == "Pool111111111111111111111111111111111111111"
