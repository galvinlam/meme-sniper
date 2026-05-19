"""Tests for SignalUpdatePublisher."""

import json

import fakeredis.aioredis
import pytest

from src.domain.events import SignalUpdateEvent
from src.services.pubsub import EventBus
from src.workers.signal_update_publisher import (
    SIGNAL_UPDATE_CHANNEL,
    SIGNAL_UPDATE_AUDIT_INDEX_KEY,
    SignalUpdatePublisher,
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


@pytest.mark.asyncio
async def test_signal_update_publisher_publishes_payload(fake_valkey):
    event_bus = EventBus()
    publisher = SignalUpdatePublisher(
        valkey=MockValkeyClient(fake_valkey),
        event_bus=event_bus,
        channel=SIGNAL_UPDATE_CHANNEL,
    )
    await publisher.start()

    pubsub = fake_valkey.pubsub()
    await pubsub.subscribe(SIGNAL_UPDATE_CHANNEL)
    await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.01)

    await event_bus.publish(
        "signal_update",
        SignalUpdateEvent(
            signal_id="sig-123",
            mint="mint-123",
            source="pump_grad",
            conviction=82.5,
            trade_venue="pumpswap",
            detection_mode="graduation",
            pool_base_reserve_raw=1000,
            pool_quote_reserve_raw=2000,
            pool_base_reserve_delta_pct=-0.1,
            pool_quote_reserve_delta_pct=-0.3,
            exit_liquidity_status="deteriorating",
            exit_liquidity_reason="quote_reserve_deteriorating",
            market_posture="weakening",
            posture_reasons=["liquidity_deteriorating", "volume_fading"],
            participation="broad",
            data_confidence="degraded",
            extension_state="moderate",
            se_degraded=True,
            provider_health="fallback",
            provider_health_components={"geckoterminal": "degraded", "dexscreener": "healthy"},
            provider_rate_limited=False,
            provider_fallback=True,
            market_data_source="dexscreener",
            realtime_structure_confidence="stale",
            realtime_structure_reason="cached_gecko_snapshot",
            price_extension_pct_from_signal=12.5,
            continuation_style="broad_continuation",
            tradeable_signal_lane="raydium_direct_runner",
            signal_time_horizon="slow_runner",
            expected_development_window_seconds=10800.0,
            post_signal_peak_conviction=90.0,
            post_signal_peak_volume_m5=25000.0,
            post_signal_peak_liq_usd=50000.0,
            post_signal_peak_price_change_m5=18.0,
            conviction_from_peak_pct=0.9167,
            volume_from_peak_pct=0.72,
            liq_from_peak_pct=0.84,
            price_from_peak_pct=0.61,
            tracking_status="active",
        ),
    )

    message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.1)
    assert message is not None
    payload = json.loads(message["data"])
    assert payload["signal_id"] == "sig-123"
    assert payload["mint"] == "mint-123"
    assert payload["conviction"] == 82.5
    assert "venue" not in payload
    assert "pair_or_pool_id" not in payload
    assert "signal_source" not in payload
    assert "liquidity_usd" not in payload
    assert payload["pool_base_reserve_raw"] == 1000
    assert payload["pool_quote_reserve_raw"] == 2000
    assert payload["exit_liquidity_status"] == "deteriorating"
    assert payload["market_posture"] == "weakening"
    assert payload["posture_reasons"] == ["liquidity_deteriorating", "volume_fading"]
    assert payload["participation"] == "broad"
    assert payload["data_confidence"] == "degraded"
    assert payload["extension_state"] == "moderate"
    assert payload["se_degraded"] is True
    assert payload["provider_health"] == "fallback"
    assert payload["provider_health_components"] == {"geckoterminal": "degraded", "dexscreener": "healthy"}
    assert payload["provider_rate_limited"] is False
    assert payload["provider_fallback"] is True
    assert payload["market_data_source"] == "dexscreener"
    assert payload["realtime_structure_confidence"] == "stale"
    assert payload["realtime_structure_reason"] == "cached_gecko_snapshot"
    assert payload["price_extension_pct_from_signal"] == 12.5
    assert payload["continuation_style"] == "broad_continuation"
    assert payload["tradeable_signal_lane"] == "raydium_direct_runner"
    assert payload["signal_time_horizon"] == "slow_runner"
    assert payload["expected_development_window_seconds"] == 10800.0
    assert payload["post_signal_peak_conviction"] == 90.0
    assert payload["post_signal_peak_volume_m5"] == 25000.0
    assert payload["post_signal_peak_liq_usd"] == 50000.0
    assert payload["post_signal_peak_price_change_m5"] == 18.0
    assert payload["conviction_from_peak_pct"] == 0.9167
    assert payload["volume_from_peak_pct"] == 0.72
    assert payload["liq_from_peak_pct"] == 0.84
    assert payload["price_from_peak_pct"] == 0.61
    assert payload["tracking_status"] == "active"
    assert "tracking_reason" not in payload

    audit_ids = await fake_valkey.zrange(SIGNAL_UPDATE_AUDIT_INDEX_KEY, 0, -1)
    assert len(audit_ids) == 1
    audit_raw = await fake_valkey.get(f"signal_update_audit:{audit_ids[0]}")
    assert audit_raw is not None
    audit_payload = json.loads(audit_raw)
    assert audit_payload["update_id"] == payload["update_id"]
    assert audit_payload["signal_id"] == "sig-123"
    assert audit_payload["market_posture"] == "weakening"

    await pubsub.unsubscribe(SIGNAL_UPDATE_CHANNEL)
    await pubsub.close()
    await publisher.stop()
