"""Unit tests for AggressiveSpikeSignalPublisher."""

from datetime import datetime
from uuid import UUID
from unittest.mock import patch
import os

import fakeredis.aioredis
import pytest

from src.domain.events import AggressiveSpikeSignalEvent
from src.services.pubsub import EventBus
from src.workers.aggressive_spike_signal_publisher import (
    AggressiveSpikeSignalPublisher,
    SPIKE_SIGNAL_CHANNEL,
)


class MockValkeyClient:
    def __init__(self, fake_redis):
        self._client = fake_redis

    @property
    def client(self):
        return self._client


@pytest.fixture
async def fake_valkey():
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield fake_redis
    await fake_redis.flushall()
    await fake_redis.aclose()


@pytest.fixture
def mock_valkey_client(fake_valkey):
    return MockValkeyClient(fake_valkey)


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def spike_publisher(mock_valkey_client, event_bus):
    with patch.dict(os.environ, {"SE_BOT_ID": "TEST_BOT"}):
        return AggressiveSpikeSignalPublisher(
            valkey=mock_valkey_client,
            event_bus=event_bus,
            channel=SPIKE_SIGNAL_CHANNEL,
            signaled_key="test_aggressive_spike_signaled_tokens",
        )


def assert_valid_uuid(uuid_string):
    try:
        UUID(uuid_string)
        return True
    except ValueError:
        return False


class TestAggressiveSpikeSignalPublisher:
    @pytest.mark.asyncio
    async def test_build_payload_includes_spike_controls(self, spike_publisher):
        event = AggressiveSpikeSignalEvent(
            mint="mint_spike",
            conviction=72.0,
            source="pump_grad",
            peak_prescore=0.2,
            pre_boost=0.0,
            liq_usd=15_000.0,
            price_change_m5=14.0,
            volume_m5=18_000.0,
            m5_buys=70,
            m5_sells=20,
            m5_buyers=45,
            m5_sellers=12,
            buy_pressure_ratio=0.78,
            buyer_breadth_ratio=0.50,
            momentum_score=84.0,
            source_detail="aggressive_spike_stream",
            source_platform="pumpfun",
            trade_venue="pumpswap",
            detection_mode="graduation",
        )

        payload = spike_publisher._build_payload(event)

        assert payload["conviction_level"] == "MEDIUM"
        assert payload["signal_profile"] == "aggressive_spike_stream"
        assert payload["source_detail"] == "aggressive_spike_stream"
        assert payload["signal_lane"] == "aggressive_spike_stream"
        assert payload["execution_policy"] == "spike_scalp"
        assert payload["se_signal_type"] == "aggressive_spike_stream"
        assert payload["position_size_pct"] == 0.25
        assert payload["stop_loss_pct"] == 0.25
        assert payload["tp1_pct"] == 0.10
        assert payload["trailing_stop_pct"] == 0.08
        assert payload["max_hold_seconds"] == 900
        assert payload["maturity_score"] == 0.0
        assert payload["maturity_delta"] == 0.0
        assert assert_valid_uuid(payload["signal_id"])
        datetime.fromisoformat(payload["timestamp"].rstrip("Z"))

    @pytest.mark.asyncio
    async def test_on_signal_publishes_to_spike_channel(self, spike_publisher):
        event = AggressiveSpikeSignalEvent(
            mint="mint_spike",
            conviction=72.0,
            source="pump_grad",
            peak_prescore=0.2,
            pre_boost=0.0,
            liq_usd=15_000.0,
            price_change_m5=14.0,
            volume_m5=18_000.0,
            m5_buys=70,
            m5_sells=20,
            m5_buyers=45,
            m5_sellers=12,
            buy_pressure_ratio=0.78,
            buyer_breadth_ratio=0.50,
            momentum_score=84.0,
            source_detail="aggressive_spike_stream",
            source_platform="pumpfun",
            trade_venue="pumpswap",
            detection_mode="graduation",
        )

        await spike_publisher._on_signal(event)

        stored = await spike_publisher.valkey.client.smembers("test_aggressive_spike_signaled_tokens")
        assert "mint_spike" in stored
