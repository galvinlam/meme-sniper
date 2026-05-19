"""Unit tests for SignalPublisher."""

import asyncio
import json
import os
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from uuid import UUID

import pytest
import fakeredis.aioredis

from src.workers.signal_publisher import SignalPublisher
from src.workers.signal_publisher import (
    PUMPSWAP_AMM_PROGRAM_ID,
    PUMPSWAP_NATIVE_EXECUTION_ROUTE,
    SIGNAL_CHANNEL,
    WSOL_MINT,
)
from src.services.pubsub import EventBus
from src.domain.events import TradeSignalEvent
from src.services.ledger import Ledger


class MockValkeyClient:
    """Mock ValkeyClient that wraps fakeredis."""

    def __init__(self, fake_redis):
        self._client = fake_redis
        self._connected = True

    @property
    def client(self):
        return self._client

    async def connect(self):
        pass

    async def disconnect(self):
        pass


@pytest.fixture
async def fake_valkey():
    """Create a fake Valkey client for testing."""
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield fake_redis
    await fake_redis.flushall()
    await fake_redis.aclose()


@pytest.fixture
def mock_valkey_client(fake_valkey):
    """Mock ValkeyClient wrapping fakeredis."""
    return MockValkeyClient(fake_valkey)


@pytest.fixture
def event_bus():
    """Create a real EventBus for testing."""
    return EventBus()


@pytest.fixture
def signal_publisher(mock_valkey_client, event_bus):
    """Create a SignalPublisher with mocked dependencies."""
    with patch.dict(os.environ, {"SE_BOT_ID": "TEST_BOT"}):
        publisher = SignalPublisher(
            valkey=mock_valkey_client,
            event_bus=event_bus,
            channel=SIGNAL_CHANNEL,
            signaled_key="test_signaled_tokens",
        )
    return publisher


def assert_valid_uuid(uuid_string):
    """Assert that a string is a valid UUID."""
    try:
        UUID(uuid_string)
        return True
    except ValueError:
        return False


class TestSignalPublisherStartStop:
    """Tests for start() and stop() methods."""

    @pytest.mark.asyncio
    async def test_start_subscribes_to_trade_signal(
        self, signal_publisher, event_bus
    ):
        """start() subscribes to 'trade_signal' topic."""
        await signal_publisher.start()
        # Verify subscription by publishing a dummy event and checking handler is called
        # We'll capture calls using a mock handler
        mock_handler = AsyncMock()
        event_bus.subscribe("trade_signal", mock_handler)
        # Now there should be two subscribers (our mock and signal_publisher's)
        assert event_bus.subscriber_count("trade_signal") == 2

    @pytest.mark.asyncio
    async def test_stop_unsubscribes_from_trade_signal(
        self, signal_publisher, event_bus
    ):
        """stop() unsubscribes from 'trade_signal' topic."""
        await signal_publisher.start()
        await signal_publisher.stop()
        # Should have zero subscribers after stop (only our mock)
        mock_handler = AsyncMock()
        event_bus.subscribe("trade_signal", mock_handler)
        assert event_bus.subscriber_count("trade_signal") == 1


class TestSignalPublisherPayload:
    """Tests for signal payload building."""

    @pytest.mark.asyncio
    async def test_build_payload_high_conviction(self, signal_publisher):
        """Payload conviction_level is HIGH when conviction >= 85."""
        event = TradeSignalEvent(
            mint="mint_high",
            conviction=90.0,
            source="pump_grad",
            peak_prescore=0.75,
            pre_boost=0.18,
            liq_usd=100_000.0,
            price_change_m5=15.0,
            volume_m5=20_000.0,
            m5_buys=50,
            m5_sells=10,
            cycle_count=4,
            gate_first_true_at=1_777_777_700.0,
            gate_to_signal_seconds=6.25,
        )
        payload = signal_publisher._build_payload(event)
        assert payload["conviction_level"] == "HIGH"
        assert payload["score"] == 90.0
        assert payload["conviction"] == 90.0
        assert payload["mint"] == "mint_high"
        assert payload["source"] == "pump_grad"
        assert payload["peak_prescore"] == 0.75
        assert payload["pre_boost"] == 0.18
        assert payload["price_change_m5"] == 15.0
        assert payload["liq_usd"] == 100_000.0
        assert payload["volume_m5"] == 20_000.0
        assert payload["m5_buys"] == 50
        assert payload["m5_sells"] == 10
        assert payload["m5_buyers"] == 0
        assert payload["m5_sellers"] == 0
        assert payload["volume_acceleration"] == 0.0
        assert payload["buy_pressure_ratio"] == 0.0
        assert payload["buyer_breadth_ratio"] == 0.0
        assert payload["momentum_score"] == 0.0
        assert payload["maturity_score"] == 0.0
        assert payload["maturity_delta"] == 0.0
        assert payload["signal_profile"] is None
        assert payload["cycle_count"] == 4
        assert payload["gate_first_true_at"] == 1_777_777_700.0
        assert payload["gate_to_signal_seconds"] == 6.25
        assert payload["bot_id"] == "TEST_BOT"
        assert assert_valid_uuid(payload["signal_id"])
        # timestamp format check (ends with Z)
        assert payload["timestamp"].endswith("Z")
        # parse datetime to ensure it's valid ISO
        datetime.fromisoformat(payload["timestamp"].rstrip("Z"))

    @pytest.mark.asyncio
    async def test_build_payload_medium_conviction(self, signal_publisher):
        """Payload conviction_level is MEDIUM when conviction < 85."""
        event = TradeSignalEvent(
            mint="mint_medium",
            conviction=70.0,
            source="organic_raydium",
            peak_prescore=0.6,
            pre_boost=0.0,
            liq_usd=50_000.0,
            price_change_m5=-5.0,
        )
        payload = signal_publisher._build_payload(event)
        assert payload["conviction_level"] == "MEDIUM"
        assert payload["conviction"] == 70.0

    @pytest.mark.asyncio
    async def test_build_payload_includes_market_phase_fields(self, signal_publisher):
        event = TradeSignalEvent(
            mint="mint_phase",
            conviction=81.0,
            source="pump_grad",
            peak_prescore=0.2,
            pre_boost=0.0,
            liq_usd=30_000.0,
            price_change_m5=12.0,
            momentum_score=84.5,
            maturity_score=58.0,
            maturity_delta=10.0,
            maturity_phase="ignition",
            signal_profile="early_sniper",
            is_mature=False,
            new_buyers_ratio=0.7,
            top_wallet_share_estimate=0.3,
        )
        payload = signal_publisher._build_payload(event)
        assert payload["momentum_score"] == 84.5
        assert payload["maturity_score"] == 58.0
        assert payload["maturity_delta"] == 10.0
        assert payload["maturity_phase"] == "ignition"
        assert payload["signal_profile"] == "early_sniper"
        assert payload["continuation_style"] is None
        assert payload["is_mature"] is False
        assert payload["new_buyers_ratio"] == 0.7
        assert payload["top_wallet_share_estimate"] == 0.3

    @pytest.mark.asyncio
    async def test_build_payload_includes_continuation_style(self, signal_publisher):
        event = TradeSignalEvent(
            mint="mint_style",
            conviction=82.0,
            source="pump_grad",
            peak_prescore=0.3,
            pre_boost=0.0,
            liq_usd=60_000.0,
            price_change_m5=9.0,
            signal_profile="mature_continuation",
            continuation_style="broad_continuation",
        )
        payload = signal_publisher._build_payload(event)
        assert payload["continuation_style"] == "broad_continuation"

    @pytest.mark.asyncio
    async def test_build_payload_normalizes_stage_like_profile_for_user_facing_signal(
        self, signal_publisher
    ):
        event = TradeSignalEvent(
            mint="mint_stage_like",
            conviction=77.31,
            source="pump_grad",
            peak_prescore=0.4,
            pre_boost=0.0,
            liq_usd=22_000.0,
            price_change_m5=21.0,
            signal_profile="arming",
            signal_stage_at_fire="arming",
            tradeable_signal_lane="developing_continuation",
            trigger_path="early_grad_momentum",
        )

        payload = signal_publisher._build_payload(event)

        assert payload["signal_profile"] == "early_sniper"
        assert payload["model_signal_profile"] == "arming"
        assert payload["signal_stage_at_fire"] == "ready_to_fire"
        assert payload["model_signal_stage_at_fire"] == "arming"

    @pytest.mark.asyncio
    async def test_build_payload_includes_slow_runner_horizon_for_raydium_direct_runner(
        self, signal_publisher
    ):
        event = TradeSignalEvent(
            mint="mint_runner",
            conviction=83.0,
            source="organic_raydium",
            peak_prescore=0.3,
            pre_boost=0.0,
            liq_usd=85_000.0,
            price_change_m5=6.0,
            tradeable_signal_lane="raydium_direct_runner",
            trade_venue="raydium",
            detection_mode="direct_pool",
        )
        payload = signal_publisher._build_payload(event)
        assert payload["tradeable_signal_lane"] == "raydium_direct_runner"
        assert payload["signal_time_horizon"] == "slow_runner"
        assert payload["expected_development_window_seconds"] == 10_800.0
        assert payload["execution_route"] is None

    @pytest.mark.asyncio
    async def test_build_payload_includes_native_pumpswap_execution_route_for_direct_pool(
        self, signal_publisher
    ):
        event = TradeSignalEvent(
            mint="mint_direct",
            conviction=83.0,
            source="candidate_pipeline",
            peak_prescore=0.0,
            pre_boost=0.0,
            liq_usd=82_000.0,
            price_change_m5=18.0,
            pool_address="pump_pool_native",
            lp_mint="lp_mint_native",
            base_mint="mint_direct",
            quote_mint=WSOL_MINT,
            pool_base_token_account="base_vault_native",
            pool_quote_token_account="quote_vault_native",
            token_decimals=6,
            quote_decimals=9,
            source_detail="direct_pool_lp_control_pending",
            source_platform="pumpswap_direct",
            trade_venue="pumpswap",
            detection_mode="direct_pool",
            signal_profile="early_sniper",
            risk_flags=["direct_pool_scalp_audit_entry"],
        )

        payload = signal_publisher._build_payload(event)

        assert payload["execution_route"] == PUMPSWAP_NATIVE_EXECUTION_ROUTE
        assert payload["execution_venue"] == "pumpswap"
        assert payload["execution_pool_account"] == "pump_pool_native"
        assert payload["amm_program_id"] == PUMPSWAP_AMM_PROGRAM_ID
        assert payload["amm_pool_account"] == "pump_pool_native"
        assert payload["amm_base_mint"] == "mint_direct"
        assert payload["amm_quote_mint"] == WSOL_MINT
        assert payload["amm_pool_base_token_account"] == "base_vault_native"
        assert payload["amm_pool_quote_token_account"] == "quote_vault_native"
        assert payload["amm_lp_mint"] == "lp_mint_native"
        assert payload["base_mint"] == "mint_direct"
        assert payload["quote_mint"] == WSOL_MINT
        assert payload["pool_base_token_account"] == "base_vault_native"
        assert payload["pool_quote_token_account"] == "quote_vault_native"
        assert payload["token_decimals"] == 6
        assert payload["quote_decimals"] == 9

    @pytest.mark.asyncio
    async def test_build_payload_does_not_native_route_pumpswap_graduation(
        self, signal_publisher
    ):
        event = TradeSignalEvent(
            mint="mint_grad",
            conviction=84.0,
            source="hotlist",
            peak_prescore=0.0,
            pre_boost=0.0,
            liq_usd=44_000.0,
            price_change_m5=22.0,
            pool_address="pump_grad_pool",
            trade_venue="pumpswap",
            detection_mode="graduation",
        )

        payload = signal_publisher._build_payload(event)

        assert payload["execution_route"] is None
        assert payload["amm_pool_account"] is None
        assert payload["base_mint"] == "mint_grad"
        assert payload["quote_mint"] is None

    @pytest.mark.asyncio
    async def test_build_payload_includes_trigger_attribution(self, signal_publisher):
        event = TradeSignalEvent(
            mint="mint_attr",
            conviction=80.0,
            source="pump_grad",
            peak_prescore=0.0,
            pre_boost=0.0,
            liq_usd=25_000.0,
            price_change_m5=8.0,
            pre_floor_conviction=63.5,
            trigger_path="no_context_persistence",
            current_tape_gate="supportive",
            current_tape_failures=[],
            late_continuation_uplift=6.5,
            tradeability_uplift=10.0,
            mature_tradeability_uplift=0.0,
            shadow_archetype="developing_continuation",
            shadow_archetype_score=78.4,
            shadow_archetype_scores={
                "breakout": 61.0,
                "developing_continuation": 78.4,
                "mature_pullback": 55.0,
            },
            shadow_archetype_would_fire=True,
            shadow_archetype_trigger="persistence",
        )
        payload = signal_publisher._build_payload(event)
        assert payload["pre_floor_conviction"] == 63.5
        assert payload["trigger_path"] == "no_context_persistence"
        assert payload["current_tape_gate"] == "supportive"
        assert payload["current_tape_failures"] == []
        assert payload["late_continuation_uplift"] == 6.5
        assert payload["tradeability_uplift"] == 10.0
        assert payload["mature_tradeability_uplift"] == 0.0
        assert payload["shadow_archetype"] == "developing_continuation"
        assert payload["shadow_archetype_score"] == 78.4
        assert payload["shadow_archetype_scores"]["breakout"] == 61.0
        assert payload["shadow_archetype_would_fire"] is True
        assert payload["shadow_archetype_trigger"] == "persistence"

    @pytest.mark.asyncio
    async def test_build_payload_default_bot_id_from_env(self, mock_valkey_client, event_bus):
        """bot_id defaults to 'SE' when SE_BOT_ID not set."""
        with patch.dict(os.environ, {}, clear=True):
            publisher = SignalPublisher(
                valkey=mock_valkey_client,
                event_bus=event_bus,
            )
            event = TradeSignalEvent(
                mint="mint_default",
                conviction=80.0,
                source="pump_grad",
                peak_prescore=0.0,
                pre_boost=0.0,
                liq_usd=0.0,
                price_change_m5=0.0,
            )
            payload = publisher._build_payload(event)
            assert payload["bot_id"] == "SE"


class TestSignalPublisherDedup:
    """Tests for deduplication logic."""

    @pytest.mark.asyncio
    async def test_skips_if_mint_already_signaled(
        self, signal_publisher, mock_valkey_client, event_bus
    ):
        """When mint is already in signaled set, publish is skipped."""
        # Add mint to signaled set
        await mock_valkey_client.client.sadd(
            signal_publisher.signaled_key, "mint_duplicate"
        )
        # Mock publish to ensure it's not called
        with patch.object(signal_publisher, "_publish") as mock_publish:
            event = TradeSignalEvent(
                mint="mint_duplicate",
                conviction=90.0,
                source="pump_grad",
                peak_prescore=0.8,
                pre_boost=0.2,
                liq_usd=200_000.0,
                price_change_m5=20.0,
            )
            await signal_publisher._on_trade_signal(event)
            mock_publish.assert_not_called()

    @pytest.mark.asyncio
    async def test_dedup_check_failure_allows_publish(
        self, signal_publisher, mock_valkey_client, event_bus
    ):
        """If dedup check fails (exception), publish still proceeds."""
        # Simulate an error in sismember
        with patch.object(
            mock_valkey_client.client,
            "sismember",
            side_effect=Exception("Redis error"),
        ):
            with patch.object(signal_publisher, "_publish") as mock_publish:
                event = TradeSignalEvent(
                    mint="mint_error",
                    conviction=80.0,
                    source="pump_grad",
                    peak_prescore=0.7,
                    pre_boost=0.1,
                    liq_usd=100_000.0,
                    price_change_m5=10.0,
                )
                await signal_publisher._on_trade_signal(event)
                mock_publish.assert_called_once()

    @pytest.mark.asyncio
    async def test_mint_added_to_signaled_set_after_publish(
        self, signal_publisher, mock_valkey_client, event_bus
    ):
        """After successful publish, mint is added to signaled set."""
        event = TradeSignalEvent(
            mint="mint_new",
            conviction=80.0,
            source="pump_grad",
            peak_prescore=0.7,
            pre_boost=0.1,
            liq_usd=100_000.0,
            price_change_m5=10.0,
        )
        await signal_publisher._on_trade_signal(event)
        # Check mint in set
        assert await mock_valkey_client.client.sismember(
            signal_publisher.signaled_key, "mint_new"
        )

    @pytest.mark.asyncio
    async def test_rebreakout_runner_uses_separate_one_shot_dedup_slot(
        self, signal_publisher, mock_valkey_client
    ):
        await mock_valkey_client.client.sadd(
            signal_publisher.signaled_key, "mint_reentry"
        )
        event = TradeSignalEvent(
            mint="mint_reentry",
            conviction=89.0,
            source="signaled_tracking_reentry",
            peak_prescore=0.0,
            pre_boost=0.0,
            liq_usd=95_000.0,
            price_change_m5=18.0,
            tradeable_signal_lane="rebreakout_runner",
            signal_stage_at_fire="reentry_arming",
        )

        await signal_publisher._on_trade_signal(event)

        assert await mock_valkey_client.client.sismember(
            signal_publisher.signaled_key, "reentry:mint_reentry"
        )

        with patch.object(signal_publisher, "_publish") as mock_publish:
            await signal_publisher._on_trade_signal(event)
            mock_publish.assert_not_called()


class TestSignalPublisherPublish:
    """Tests for publish and logging."""

    @pytest.mark.asyncio
    @pytest.mark.asyncio
    async def test_publish_payload_to_channel(
        self, signal_publisher, mock_valkey_client
    ):
        """Signal payload is JSON-serialized and published to correct channel."""
        event = TradeSignalEvent(
            mint="mint_publish",
            conviction=90.0,
            source="organic_raydium",
            peak_prescore=0.8,
            pre_boost=0.0,
            liq_usd=150_000.0,
            price_change_m5=25.0,
        )
        # Subscribe to channel to capture messages
        pubsub = mock_valkey_client.client.pubsub()
        await pubsub.subscribe(signal_publisher.channel)
        # Consume subscription confirmation message
        sub_msg = await pubsub.get_message(timeout=0.1)
        assert sub_msg["type"] == "subscribe"
        # Trigger publish
        await signal_publisher._on_trade_signal(event)
        # Wait a tiny bit for async publish
        await asyncio.sleep(0.01)
        # Check message
        message = await pubsub.get_message(ignore_subscribe_messages=True)
        assert message is not None
        data = json.loads(message["data"])
        assert data["mint"] == "mint_publish"
        assert data["conviction"] == 90.0
        assert data["source"] == "organic_raydium"
        assert data["conviction_level"] == "HIGH"
        await pubsub.unsubscribe(signal_publisher.channel)
        await pubsub.close()
    async def test_publish_exception_logged_not_propagated(
        self, signal_publisher, mock_valkey_client
    ):
        """If publish raises an exception, it's logged and does not propagate."""
        event = TradeSignalEvent(
            mint="mint_exception",
            conviction=50.0,
            source="pump_grad",
            peak_prescore=0.0,
            pre_boost=0.0,
            liq_usd=0.0,
            price_change_m5=0.0,
        )
        # Simulate publish failure
        with patch.object(
            mock_valkey_client.client,
            "publish",
            side_effect=Exception("Redis publish error"),
        ):
            # Should not raise
            await signal_publisher._on_trade_signal(event)
            # Mint should NOT be added to signaled set (since publish failed)
            assert not await mock_valkey_client.client.sismember(
                signal_publisher.signaled_key, "mint_exception"
            )

    @pytest.mark.asyncio
    async def test_publish_exception_does_not_stop_handler(
        self, signal_publisher, mock_valkey_client, event_bus
    ):
        """Even if publish fails, handler does not raise."""
        event = TradeSignalEvent(
            mint="mint_exception2",
            conviction=50.0,
            source="pump_grad",
            peak_prescore=0.0,
            pre_boost=0.0,
            liq_usd=0.0,
            price_change_m5=0.0,
        )
        with patch.object(
            mock_valkey_client.client,
            "publish",
            side_effect=Exception("Redis publish error"),
        ):
            # Should not raise
            await signal_publisher._on_trade_signal(event)
            # Should not affect subsequent signals
            # Reset mock and test another signal
            mock_valkey_client.client.publish.reset_mock()
        # Now publish should succeed
        await signal_publisher._on_trade_signal(event)
        # Mint should be added now
        assert await mock_valkey_client.client.sismember(
            signal_publisher.signaled_key, "mint_exception2"
        )


class TestSignalPublisherIntegration:
    """Integration-style tests with EventBus."""

    @pytest.mark.asyncio
    @pytest.mark.asyncio
    async def test_signal_published_when_event_bus_publishes(
        self, signal_publisher, mock_valkey_client, event_bus
    ):
        """EventBus publishing triggers signal publish."""
        await signal_publisher.start()
        # Subscribe to channel to capture messages
        pubsub = mock_valkey_client.client.pubsub()
        await pubsub.subscribe(signal_publisher.channel)
        # Consume subscription confirmation
        sub_msg = await pubsub.get_message(timeout=0.1)
        assert sub_msg["type"] == "subscribe"
        # Publish a TradeSignalEvent via EventBus
        event = TradeSignalEvent(
            mint="mint_integration",
            conviction=95.0,
            source="pump_grad",
            peak_prescore=0.9,
            pre_boost=0.2,
            liq_usd=300_000.0,
            price_change_m5=30.0,
        )
        await event_bus.publish("trade_signal", event)
        # Wait for async handling
        await asyncio.sleep(0.01)
        # Check message
        message = await pubsub.get_message(ignore_subscribe_messages=True)
        assert message is not None
        data = json.loads(message["data"])
        assert data["mint"] == "mint_integration"
        await pubsub.unsubscribe(signal_publisher.channel)
        await pubsub.close()
        await signal_publisher.stop()
    async def test_duplicate_mint_not_published_again(
        self, signal_publisher, mock_valkey_client, event_bus
    ):
        """Duplicate mint (already in signaled set) is not published again."""
        await signal_publisher.start()
        # First publish
        event = TradeSignalEvent(
            mint="mint_dup",
            conviction=80.0,
            source="pump_grad",
            peak_prescore=0.7,
            pre_boost=0.1,
            liq_usd=100_000.0,
            price_change_m5=10.0,
        )
        await event_bus.publish("trade_signal", event)
        await asyncio.sleep(0.01)
        # Clear any pending messages
        pubsub = mock_valkey_client.client.pubsub()
        await pubsub.subscribe(signal_publisher.channel)
        await asyncio.sleep(0.01)
        await pubsub.get_message(ignore_subscribe_messages=True)
        # Publish same mint again
        await event_bus.publish("trade_signal", event)
        await asyncio.sleep(0.01)
        # Should be no new message
        message = await pubsub.get_message(ignore_subscribe_messages=True)
        assert message is None  # No new message
        await pubsub.unsubscribe(signal_publisher.channel)
        await pubsub.close()
        await signal_publisher.stop()

    @pytest.mark.asyncio
    async def test_marks_hotlist_signaled_only_after_publish_succeeds(
        self, mock_valkey_client, event_bus
    ):
        hotlist_store = MagicMock()
        hotlist_store.mark_signaled = AsyncMock()
        publisher = SignalPublisher(
            valkey=mock_valkey_client,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )
        event = TradeSignalEvent(
            mint="mint_hotlist",
            conviction=91.0,
            source="pump_grad",
            peak_prescore=0.8,
            pre_boost=0.2,
            liq_usd=200_000.0,
            price_change_m5=22.0,
        )
        await publisher._on_trade_signal(event)
        args, kwargs = hotlist_store.mark_signaled.await_args
        assert args == ("mint_hotlist",)
        assert isinstance(kwargs["signal_id"], str)
        assert kwargs["signal_ts"].endswith("Z")

    @pytest.mark.asyncio
    async def test_publish_failure_does_not_mark_hotlist_signaled(
        self, mock_valkey_client, event_bus
    ):
        hotlist_store = MagicMock()
        hotlist_store.mark_signaled = AsyncMock()
        publisher = SignalPublisher(
            valkey=mock_valkey_client,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )
        event = TradeSignalEvent(
            mint="mint_hotlist_fail",
            conviction=91.0,
            source="pump_grad",
            peak_prescore=0.8,
            pre_boost=0.2,
            liq_usd=200_000.0,
            price_change_m5=22.0,
        )
        with patch.object(mock_valkey_client.client, "publish", side_effect=Exception("Redis publish error")):
            await publisher._on_trade_signal(event)
        hotlist_store.mark_signaled.assert_not_called()

    @pytest.mark.asyncio
    async def test_ledger_receives_full_signal_context(
        self, mock_valkey_client, event_bus
    ):
        ledger = MagicMock(spec=Ledger)
        ledger.record = AsyncMock()
        publisher = SignalPublisher(
            valkey=mock_valkey_client,
            event_bus=event_bus,
            ledger=ledger,
        )
        event = TradeSignalEvent(
            mint="mint_ledger",
            conviction=93.0,
            source="pump_grad",
            peak_prescore=0.88,
            pre_boost=0.2,
            liq_usd=210_000.0,
            price_change_m5=28.0,
            volume_m5=55_000.0,
            m5_buys=70,
            m5_sells=20,
            cycle_count=6,
        )
        await publisher._on_trade_signal(event)
        record = ledger.record.call_args[0][0]
        assert record.pre_boost == 0.2
        assert record.volume_m5 == 55_000.0
        assert record.m5_buys == 70
        assert record.m5_sells == 20
        assert record.cycle_count == 6
