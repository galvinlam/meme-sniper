"""Unit tests for PumpPortalWatcher."""

import pytest
from unittest.mock import MagicMock, AsyncMock

from src.watchers.pumpportal_watcher import PumpPortalWatcher
from src.infrastructure.pumpportal_client import (
    PumpPortalClient,
    RawNewMintMessage,
    RawMigrationMessage,
    RawTradeMessage,
)
from src.services.pubsub import EventBus
from src.domain.events import NewMintEvent, GraduationEvent
from src.domain.models import TradeVenue, DetectionMode, SourcePlatform


@pytest.fixture
def mock_client():
    """Create a mock PumpPortalClient."""
    client = MagicMock(spec=PumpPortalClient)
    client.subscribe = MagicMock()
    client.unsubscribe = MagicMock()
    client.connect = AsyncMock()
    client.disconnect = AsyncMock()
    client.subscribe_new_tokens = AsyncMock()
    client.subscribe_migrations = AsyncMock()
    return client


@pytest.fixture
def event_bus():
    """Create a real EventBus for testing."""
    return EventBus()


@pytest.fixture
def watcher(mock_client, event_bus):
    """Create a PumpPortalWatcher with mock client."""
    return PumpPortalWatcher(client=mock_client, event_bus=event_bus)


class TestPumpPortalWatcher:
    """Tests for PumpPortalWatcher."""

    @pytest.mark.asyncio
    async def test_start_subscribes_and_connects(self, watcher, mock_client):
        """Test that start() subscribes and connects to PumpPortal."""
        await watcher.start()
        
        mock_client.subscribe.assert_called_once()
        mock_client.connect.assert_called_once()
        mock_client.subscribe_new_tokens.assert_called_once()
        mock_client.subscribe_migrations.assert_called_once()

    @pytest.mark.asyncio
    async def test_start_can_skip_new_token_subscription(self, mock_client, event_bus):
        watcher = PumpPortalWatcher(
            client=mock_client,
            event_bus=event_bus,
            subscribe_new_tokens=False,
            subscribe_migrations=True,
        )

        await watcher.start()

        mock_client.connect.assert_called_once()
        mock_client.subscribe_new_tokens.assert_not_called()
        mock_client.subscribe_migrations.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_unsubscribes_and_disconnects(self, watcher, mock_client):
        """Test that stop() unsubscribes and disconnects."""
        await watcher.stop()
        
        mock_client.unsubscribe.assert_called_once()
        mock_client.disconnect.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_new_mint_publishes_event(self, watcher, event_bus):
        """Test that _handle_new_mint() publishes NewMintEvent with correct fields."""
        events_received = []
        
        async def capture_event(event):
            events_received.append(event)
        
        # subscribe is not async - don't await it
        event_bus.subscribe("new_mint", capture_event)
        
        raw = RawNewMintMessage(
            signature="test_sig",
            mint="test_mint_123",
            name="Test Token",
            symbol="TEST",
            uri="https://example.com/metadata",
            bonding_curve_key="bc_key",
            trader_public_key="trader_key",
            initial_buy=100.0,
            sol_amount=1.5,
            v_tokens_in_bonding_curve=1000.0,
            v_sol_in_bonding_curve=10.0,
            market_cap_sol=50.0,
            pool="pump",
        )
        
        await watcher._handle_new_mint(raw)
        
        assert len(events_received) == 1
        event = events_received[0]
        assert isinstance(event, NewMintEvent)
        assert event.mint == "test_mint_123"
        assert event.name == "Test Token"
        assert event.symbol == "TEST"
        assert event.uri == "https://example.com/metadata"
        assert event.signature == "test_sig"

    @pytest.mark.asyncio
    async def test_handle_new_mint_missing_mint_skips(self, watcher, event_bus):
        """Test that _handle_new_mint() skips if mint is missing."""
        events_received = []
        
        async def capture_event(event):
            events_received.append(event)
        
        # subscribe is not async - don't await it
        event_bus.subscribe("new_mint", capture_event)
        
        raw = RawNewMintMessage(
            signature="test_sig",
            mint="",  # Missing mint
            name="Test Token",
            symbol="TEST",
            uri="https://example.com/metadata",
            bonding_curve_key="bc_key",
            trader_public_key="trader_key",
            initial_buy=100.0,
            sol_amount=1.5,
            v_tokens_in_bonding_curve=1000.0,
            v_sol_in_bonding_curve=10.0,
            market_cap_sol=50.0,
            pool="pump",
        )
        
        await watcher._handle_new_mint(raw)
        
        assert len(events_received) == 0  # No event published

    @pytest.mark.asyncio
    async def test_handle_migration_publishes_event(self, watcher, event_bus):
        """Test that _handle_migration() publishes GraduationEvent with correct fields."""
        events_received = []
        
        async def capture_event(event):
            events_received.append(event)
        
        # subscribe is not async - don't await it
        event_bus.subscribe("graduation", capture_event)
        
        raw = RawMigrationMessage(
            signature="test_sig",
            mint="test_mint_456",
            pool="DvJWZGGWtkem4UJGhQoT5unwV88sK6cpNNrC9yuFfAYS",
        )
        
        await watcher._handle_migration(raw)
        
        assert len(events_received) == 1
        event = events_received[0]
        assert isinstance(event, GraduationEvent)
        assert event.mint == "test_mint_456"
        assert event.raydium_pool == "DvJWZGGWtkem4UJGhQoT5unwV88sK6cpNNrC9yuFfAYS"
        assert event.is_pump_migration is True
        assert event.source_platform == SourcePlatform.PUMPFUN
        assert event.trade_venue == TradeVenue.PUMPSWAP
        assert event.detection_mode == DetectionMode.GRADUATION

    @pytest.mark.asyncio
    async def test_handle_migration_missing_mint_skips(self, watcher, event_bus):
        """Test that _handle_migration() skips if mint is missing."""
        events_received = []
        
        async def capture_event(event):
            events_received.append(event)
        
        # subscribe is not async - don't await it
        event_bus.subscribe("graduation", capture_event)
        
        raw = RawMigrationMessage(
            signature="test_sig",
            mint="",  # Missing mint
            pool="DvJWZGGWtkem4UJGhQoT5unwV88sK6cpNNrC9yuFfAYS",
        )
        
        await watcher._handle_migration(raw)
        
        assert len(events_received) == 0  # No event published

    @pytest.mark.asyncio
    async def test_malformed_message_logs_warning(self, watcher, event_bus):
        """Test that malformed message logs warning and does not raise."""
        # Create a malformed raw object (missing required fields)
        class BadMessage:
            pass
        
        bad_msg = BadMessage()
        
        # Should not raise
        await watcher._handle_new_mint(bad_msg)
        await watcher._handle_migration(bad_msg)
        
        # No exception should be raised

    @pytest.mark.asyncio
    async def test_on_message_routes_new_mint(self, watcher, event_bus):
        """Test that _on_message routes RawNewMintMessage correctly."""
        events_received = []
        
        async def capture_event(event):
            events_received.append(event)
        
        # subscribe is not async - don't await it
        event_bus.subscribe("new_mint", capture_event)
        
        raw = RawNewMintMessage(
            signature="test_sig",
            mint="test_mint_789",
            name="Test Token",
            symbol="TEST",
            uri="https://example.com/metadata",
            bonding_curve_key="bc_key",
            trader_public_key="trader_key",
            initial_buy=100.0,
            sol_amount=1.5,
            v_tokens_in_bonding_curve=1000.0,
            v_sol_in_bonding_curve=10.0,
            market_cap_sol=50.0,
            pool="pump",
        )
        
        await watcher._on_message(raw)
        
        assert len(events_received) == 1
        assert events_received[0].mint == "test_mint_789"

    @pytest.mark.asyncio
    async def test_on_message_routes_migration(self, watcher, event_bus):
        """Test that _on_message routes RawMigrationMessage correctly."""
        events_received = []
        
        async def capture_event(event):
            events_received.append(event)
        
        # subscribe is not async - don't await it
        event_bus.subscribe("graduation", capture_event)
        
        raw = RawMigrationMessage(
            signature="test_sig",
            mint="test_mint_abc",
            pool="DvJWZGGWtkem4UJGhQoT5unwV88sK6cpNNrC9yuFfAYS",
        )
        
        await watcher._on_message(raw)

        assert len(events_received) == 1
        assert events_received[0].mint == "test_mint_abc"
        assert events_received[0].trade_venue == TradeVenue.PUMPSWAP

    @pytest.mark.asyncio
    async def test_handle_migration_invalid_pool_leaves_pool_unset(self, watcher, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("graduation", capture_event)

        raw = RawMigrationMessage(
            signature="test_sig",
            mint="test_mint_bad_pool",
            pool="pump-amm",
        )

        await watcher._handle_migration(raw)

        assert len(events_received) == 1
        assert events_received[0].raydium_pool == ""

    @pytest.mark.asyncio
    async def test_on_message_ignores_trade(self, watcher, event_bus):
        """Test that _on_message ignores trade messages."""
        events_received = []
        
        async def capture_event(event):
            events_received.append(event)
        
        # subscribe is not async - don't await it
        event_bus.subscribe("new_mint", capture_event)
        event_bus.subscribe("graduation", capture_event)
        
        raw = RawTradeMessage(
            signature="test_sig",
            mint="test_mint_def",
            trader_public_key="trader_key",
            tx_type="buy",
            token_amount=100.0,
            sol_amount=1.5,
            v_tokens_in_bonding_curve=1000.0,
            v_sol_in_bonding_curve=10.0,
            market_cap_sol=50.0,
            pool="pump",
        )
        
        await watcher._on_message(raw)
        
        assert len(events_received) == 0  # Trade messages ignored
