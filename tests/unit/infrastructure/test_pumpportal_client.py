"""Unit tests for PumpPortal client."""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.infrastructure.pumpportal_client import (
    PumpPortalClient,
    PumpPortalConnectionError,
    RawNewMintMessage,
    RawTradeMessage,
    RawMigrationMessage,
)


@pytest.fixture
def mock_config():
    """Mock ConfigManager with required settings."""
    config = AsyncMock()
    config.get.return_value = "wss://pumpportal.fun/api/data"
    return config


@pytest.fixture
def pumpportal_client(mock_config):
    """Create a PumpPortal client with mocked config."""
    return PumpPortalClient(config_manager=mock_config)


class TestParseMessage:
    """Tests for _parse_message method."""
    
    def test_parse_message_create_returns_raw_new_mint_message(self, pumpportal_client):
        """Test that _parse_message with txType='create' returns RawNewMintMessage."""
        data = {
            "signature": "sig123",
            "mint": "mint123",
            "name": "Test Token",
            "symbol": "TEST",
            "uri": "https://test.com/metadata.json",
            "bondingCurveKey": "bc123",
            "traderPublicKey": "trader123",
            "initialBuy": 100.0,
            "solAmount": 50.0,
            "vTokensInBondingCurve": 1000.0,
            "vSolInBondingCurve": 25.0,
            "marketCapSol": 100.0,
            "pool": "pool123",
            "txType": "create",
        }
        
        result = pumpportal_client._parse_message(data)
        
        assert isinstance(result, RawNewMintMessage)
        assert result.signature == "sig123"
        assert result.mint == "mint123"
        assert result.name == "Test Token"
        assert result.symbol == "TEST"
        assert result.initial_buy == 100.0
        assert result.sol_amount == 50.0
    
    def test_parse_message_buy_returns_raw_trade_message(self, pumpportal_client):
        """Test that _parse_message with txType='buy' returns RawTradeMessage."""
        data = {
            "signature": "sig456",
            "mint": "mint456",
            "traderPublicKey": "trader456",
            "txType": "buy",
            "tokenAmount": 500.0,
            "solAmount": 10.0,
            "vTokensInBondingCurve": 2000.0,
            "vSolInBondingCurve": 50.0,
            "marketCapSol": 200.0,
            "pool": "pool456",
        }
        
        result = pumpportal_client._parse_message(data)
        
        assert isinstance(result, RawTradeMessage)
        assert result.signature == "sig456"
        assert result.mint == "mint456"
        assert result.tx_type == "buy"
        assert result.token_amount == 500.0
        assert result.sol_amount == 10.0
    
    def test_parse_message_sell_returns_raw_trade_message(self, pumpportal_client):
        """Test that _parse_message with txType='sell' returns RawTradeMessage."""
        data = {
            "signature": "sig789",
            "mint": "mint789",
            "traderPublicKey": "trader789",
            "txType": "sell",
            "tokenAmount": 250.0,
            "solAmount": 5.0,
            "vTokensInBondingCurve": 1750.0,
            "vSolInBondingCurve": 45.0,
            "marketCapSol": 180.0,
            "pool": "pool789",
        }
        
        result = pumpportal_client._parse_message(data)
        
        assert isinstance(result, RawTradeMessage)
        assert result.signature == "sig789"
        assert result.tx_type == "sell"
        assert result.token_amount == 250.0
    
    def test_parse_message_migrate_returns_raw_migration_message(self, pumpportal_client):
        """Test that _parse_message with migration payload returns RawMigrationMessage."""
        data = {
            "signature": "mig123",
            "mint": "mint_mig",
            "pool": "raydium_pool_123",
            "txType": "migrate",
        }
        
        result = pumpportal_client._parse_message(data)
        
        assert isinstance(result, RawMigrationMessage)
        assert result.signature == "mig123"
        assert result.mint == "mint_mig"
        assert result.pool == "raydium_pool_123"
    
    def test_parse_message_migrate_no_txtype_with_pool(self, pumpportal_client):
        """Test migration detection without txType but with pool field."""
        data = {
            "signature": "mig456",
            "mint": "mint_mig2",
            "pool": "raydium_pool_456",
            # No txType field
        }
        
        result = pumpportal_client._parse_message(data)
        
        assert isinstance(result, RawMigrationMessage)
        assert result.mint == "mint_mig2"
        assert result.pool == "raydium_pool_456"
    
    def test_parse_message_unknown_returns_none_and_logs_warning(self, pumpportal_client):
        """Test that unknown/malformed message returns None and logs warning."""
        
        data = {
            "signature": "unknown",
            "mint": "mint_unknown",
            "txType": "unknown_type",
        }
        
        result = pumpportal_client._parse_message(data)
        
        assert result is None
    
    def test_parse_message_malformed_returns_none(self, pumpportal_client):
        """Test that malformed data returns None without raising."""
        # Test with non-dict data
        assert pumpportal_client._parse_message("not a dict") is None
        assert pumpportal_client._parse_message(None) is None
        assert pumpportal_client._parse_message([1, 2, 3]) is None


class TestSubscriptionMethods:
    """Tests for subscription methods."""
    
    @pytest.mark.asyncio
    async def test_subscribe_new_tokens_sends_correct_payload(self, pumpportal_client):
        """Test that subscribe_new_tokens sends correct JSON payload."""
        mock_ws = AsyncMock()
        mock_ws.send = AsyncMock()
        pumpportal_client._ws = mock_ws
        pumpportal_client._is_connected = True
        
        await pumpportal_client.subscribe_new_tokens()
        
        mock_ws.send.assert_called_once()
        call_args = mock_ws.send.call_args[0][0]
        payload = json.loads(call_args)
        assert payload == {"method": "subscribeNewToken"}
    
    @pytest.mark.asyncio
    async def test_subscribe_token_trades_sends_correct_json_with_keys(self, pumpportal_client):
        """Test that subscribe_token_trades sends correct JSON with keys list."""
        mock_ws = AsyncMock()
        mock_ws.send = AsyncMock()
        pumpportal_client._ws = mock_ws
        pumpportal_client._is_connected = True
        
        mints = ["mint1", "mint2", "mint3"]
        await pumpportal_client.subscribe_token_trades(mints)
        
        mock_ws.send.assert_called_once()
        call_args = mock_ws.send.call_args[0][0]
        payload = json.loads(call_args)
        assert payload == {"method": "subscribeTokenTrade", "keys": mints}
    
    @pytest.mark.asyncio
    async def test_subscribe_migrations_sends_correct_payload(self, pumpportal_client):
        """Test that subscribe_migrations sends correct JSON payload."""
        mock_ws = AsyncMock()
        mock_ws.send = AsyncMock()
        pumpportal_client._ws = mock_ws
        pumpportal_client._is_connected = True
        
        await pumpportal_client.subscribe_migrations()
        
        mock_ws.send.assert_called_once()
        call_args = mock_ws.send.call_args[0][0]
        payload = json.loads(call_args)
        assert payload == {"method": "subscribeMigration"}
    
    @pytest.mark.asyncio
    async def test_unsubscribe_token_trades_sends_correct_json(self, pumpportal_client):
        """Test that unsubscribe_token_trades sends correct JSON with keys list."""
        mock_ws = AsyncMock()
        mock_ws.send = AsyncMock()
        pumpportal_client._ws = mock_ws
        pumpportal_client._is_connected = True
        
        mints = ["mint1", "mint2"]
        await pumpportal_client.unsubscribe_token_trades(mints)
        
        mock_ws.send.assert_called_once()
        call_args = mock_ws.send.call_args[0][0]
        payload = json.loads(call_args)
        assert payload == {"method": "unsubscribeTokenTrade", "keys": mints}
    
    @pytest.mark.asyncio
    async def test_subscribe_new_tokens_not_connected_raises(self, pumpportal_client):
        """Test that subscribe_new_tokens raises when not connected."""
        pumpportal_client._ws = None
        pumpportal_client._is_connected = False
        
        with pytest.raises(PumpPortalConnectionError):
            await pumpportal_client.subscribe_new_tokens()


class TestSubscribeUnsubscribe:
    """Tests for subscribe/unsubscribe pattern."""
    
    def test_subscribe_adds_callback(self, pumpportal_client):
        """Test that subscribe adds callback to subscribers list."""
        callback = MagicMock()
        
        pumpportal_client.subscribe(callback)
        
        assert callback in pumpportal_client._subscribers
        assert pumpportal_client.subscriber_count == 1
    
    def test_unsubscribe_removes_callback(self, pumpportal_client):
        """Test that unsubscribe removes callback from subscribers list."""
        callback = MagicMock()
        pumpportal_client.subscribe(callback)
        
        pumpportal_client.unsubscribe(callback)
        
        assert callback not in pumpportal_client._subscribers
        assert pumpportal_client.subscriber_count == 0
    
    def test_subscribe_does_not_duplicate(self, pumpportal_client):
        """Test that subscribing the same callback twice only adds once."""
        callback = MagicMock()
        
        pumpportal_client.subscribe(callback)
        pumpportal_client.subscribe(callback)
        
        assert pumpportal_client.subscriber_count == 1


class TestFreshness:
    @pytest.mark.asyncio
    async def test_handle_message_records_message_freshness_and_health(self, mock_config):
        monitor = MagicMock()
        client = PumpPortalClient(config_manager=mock_config, health_monitor=monitor)
        callback = AsyncMock()
        client.subscribe(callback)

        payload = json.dumps(
            {
                "signature": "mig123",
                "mint": "mint123",
                "pool": "pool123",
                "txType": "migrate",
            }
        )

        await client._handle_message(payload)

        assert client._last_message_time is not None
        monitor.record_success.assert_called_with("pumpportal")
        callback.assert_awaited()

    def test_feed_is_stale_false_when_recent_message(self, pumpportal_client):
        pumpportal_client._last_message_time = 100.0
        pumpportal_client._stale_feed_seconds = 10.0
        with patch("src.infrastructure.pumpportal_client.time.monotonic", return_value=105.0):
            assert pumpportal_client._feed_is_stale() is False

    def test_feed_is_stale_true_when_no_messages_for_too_long(self, pumpportal_client):
        pumpportal_client._last_message_time = 100.0
        pumpportal_client._stale_feed_seconds = 10.0
        with patch("src.infrastructure.pumpportal_client.time.monotonic", return_value=111.0):
            assert pumpportal_client._feed_is_stale() is True

    @pytest.mark.asyncio
    async def test_stale_watchdog_records_failure_and_closes_ws(self, mock_config):
        monitor = MagicMock()
        client = PumpPortalClient(
            config_manager=mock_config,
            stale_feed_seconds=1.0,
            stale_check_interval_seconds=0.01,
            health_monitor=monitor,
        )
        client._is_running = True
        client._is_connected = True
        client._last_message_time = 100.0
        client._ws = AsyncMock()
        client._health_tracker.record_error = AsyncMock()
        client._circuit_breaker.record_error = AsyncMock()
        client._handle_stale_reconnect = AsyncMock()

        async def fake_sleep(_seconds):
            return None

        with patch("src.infrastructure.pumpportal_client.time.monotonic", return_value=102.0), \
             patch("src.infrastructure.pumpportal_client.asyncio.sleep", AsyncMock(side_effect=fake_sleep)):
            await client._stale_watchdog()

        client._health_tracker.record_error.assert_awaited()
        client._circuit_breaker.record_error.assert_awaited()
        monitor.record_failure.assert_called()
        client._ws.close.assert_awaited()
        client._handle_stale_reconnect.assert_called_once()

    @pytest.mark.asyncio
    async def test_heartbeat_sends_ping_when_feed_is_idle(self, mock_config):
        client = PumpPortalClient(config_manager=mock_config, stale_check_interval_seconds=0.01)
        client._is_running = True
        client._is_connected = True
        client._last_message_time = 100.0
        client._idle_ping_threshold_seconds = 30.0
        client._heartbeat_interval_seconds = 0.01
        mock_ws = AsyncMock()
        client._ws = mock_ws

        async def fake_sleep(_seconds):
            client._is_running = False

        with patch("src.infrastructure.pumpportal_client.time.monotonic", return_value=131.0),             patch("src.infrastructure.pumpportal_client.asyncio.sleep", AsyncMock(side_effect=fake_sleep)):
            await client._run_heartbeat()

        mock_ws.send.assert_awaited_once()
        assert json.loads(mock_ws.send.await_args.args[0]) == {"jsonrpc": "2.0", "method": "ping"}

    def test_should_send_heartbeat_false_when_feed_is_recent(self, pumpportal_client):
        pumpportal_client._last_message_time = 100.0
        pumpportal_client._idle_ping_threshold_seconds = 30.0
        with patch("src.infrastructure.pumpportal_client.time.monotonic", return_value=120.0):
            assert pumpportal_client._should_send_heartbeat() is False

    def test_should_send_heartbeat_true_when_feed_is_idle(self, pumpportal_client):
        pumpportal_client._last_message_time = 100.0
        pumpportal_client._idle_ping_threshold_seconds = 30.0
        with patch("src.infrastructure.pumpportal_client.time.monotonic", return_value=131.0):
            assert pumpportal_client._should_send_heartbeat() is True


class _EmptyAsyncWS:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class TestReconnectBehavior:
    @pytest.mark.asyncio
    async def test_process_messages_reconnects_when_stream_ends_cleanly(self, mock_config):
        client = PumpPortalClient(config_manager=mock_config)
        client._ws = _EmptyAsyncWS()
        client._is_running = True
        client._is_connected = True
        client._connect_with_retry = AsyncMock()

        await client._process_messages()

        assert client._is_connected is False
        client._connect_with_retry.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_do_connect_replays_subscriptions_after_reconnect(self, mock_config):
        client = PumpPortalClient(config_manager=mock_config)
        client._want_new_tokens = True
        client._want_migrations = True
        client._token_trade_keys = {"mint2", "mint1"}
        client._health_tracker.record_success = AsyncMock()
        client._circuit_breaker.record_success = AsyncMock()

        mock_ws = AsyncMock()
        with patch("src.infrastructure.pumpportal_client.websockets.connect", AsyncMock(return_value=mock_ws)):
            await client._do_connect()

        sent_payloads = [json.loads(call.args[0]) for call in mock_ws.send.await_args_list]
        assert {"method": "subscribeNewToken"} in sent_payloads
        assert {"method": "subscribeMigration"} in sent_payloads
        assert {
            "method": "subscribeTokenTrade",
            "keys": ["mint1", "mint2"],
        } in sent_payloads

        await client.disconnect()
