"""Unit tests for StateStore.

Tests all StateStore methods with fakeredis for Valkey mocking.
Tests watchlist, hotlist, signal tracking, and SOL price operations.
"""

import json

import pytest
import fakeredis.aioredis

from src.state.store import StateStore
from src.state.schema import (
    HOTLIST_SET,
    SIGNALED_SET,
    SOL_PRICE_CHANGE_24H,
    SOL_PRICE_CHANGE_60M,
    SOL_PRICE_USD,
    SOL_PRICE_UPDATED_AT,
    WATCHLIST_SET,
)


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
def state_store(fake_valkey) -> StateStore:
    """Create a StateStore instance with fake Valkey."""
    mock_client = MockValkeyClient(fake_valkey)
    return StateStore(valkey_client=mock_client)


class TestWatchlistOperations:
    """Tests for watchlist CRUD operations."""
    
    async def test_add_to_watchlist(self, state_store: StateStore, fake_valkey):
        """Test adding a token to the watchlist."""
        data = {"status": "monitoring", "prescore": "0.75"}
        
        await state_store.add_to_watchlist("mint123", data, ttl_seconds=1800)
        
        # Check hash was created
        stored = await fake_valkey.hgetall("watchlist:mint123")
        assert stored["status"] == "monitoring"
        assert stored["prescore"] == "0.75"
        # Check set membership
        assert await fake_valkey.sismember(WATCHLIST_SET, "mint123")
    
    async def test_add_to_watchlist_sets_ttl(self, state_store: StateStore, fake_valkey):
        """Test that TTL is set on watchlist entry."""
        data = {"status": "monitoring"}
        
        await state_store.add_to_watchlist("mint123", data, ttl_seconds=1800)
        
        ttl = await fake_valkey.ttl("watchlist:mint123")
        assert ttl > 0
        assert ttl <= 1800
    
    async def test_get_watchlist_entry_exists(self, state_store: StateStore, fake_valkey):
        """Test retrieving an existing watchlist entry."""
        await fake_valkey.hset("watchlist:mint123", mapping={
            "status": "monitoring",
            "prescore": "0.75",
            "count": "42",
        })
        
        result = await state_store.get_watchlist_entry("mint123")
        
        assert result is not None
        assert result["status"] == "monitoring"
        assert result["prescore"] == 0.75  # Converted to float
        assert result["count"] == 42  # Converted to int
    
    async def test_get_watchlist_entry_not_found(self, state_store: StateStore):
        """Test retrieving non-existent watchlist entry."""
        result = await state_store.get_watchlist_entry("nonexistent")
        
        assert result is None
    
    async def test_remove_from_watchlist(self, state_store: StateStore, fake_valkey):
        """Test removing a token from the watchlist."""
        # Setup
        await fake_valkey.hset("watchlist:mint123", mapping={"status": "monitoring"})
        await fake_valkey.sadd(WATCHLIST_SET, "mint123")
        
        await state_store.remove_from_watchlist("mint123")
        
        # Verify removal
        assert not await fake_valkey.exists("watchlist:mint123")
        assert not await fake_valkey.sismember(WATCHLIST_SET, "mint123")
    
    async def test_get_all_watchlist_mints_empty(self, state_store: StateStore):
        """Test getting all mints when watchlist is empty."""
        result = await state_store.get_all_watchlist_mints()
        
        assert result == []
    
    async def test_get_all_watchlist_mints_with_entries(self, state_store: StateStore, fake_valkey):
        """Test getting all mints from watchlist."""
        await fake_valkey.sadd(WATCHLIST_SET, "mint1", "mint2", "mint3")
        
        result = await state_store.get_all_watchlist_mints()
        
        assert set(result) == {"mint1", "mint2", "mint3"}


class TestHotlistOperations:
    """Tests for hotlist CRUD operations."""
    
    async def test_add_to_hotlist(self, state_store: StateStore, fake_valkey):
        """Test adding a token to the hotlist."""
        data = {
            "source": "pump_grad",
            "pre_boost": "0.15",
            "cycles": "0",
        }
        
        await state_store.add_to_hotlist("mint123", data)
        
        # Check hash was created
        stored = await fake_valkey.hgetall("hotlist:mint123")
        assert stored["source"] == "pump_grad"
        assert stored["pre_boost"] == "0.15"
        # Check set membership
        assert await fake_valkey.sismember(HOTLIST_SET, "mint123")
    
    async def test_add_to_hotlist_with_history(self, state_store: StateStore, fake_valkey):
        """Test adding hotlist entry with score history."""
        data = {
            "source": "direct_raydium",
            "pre_boost": "0.0",
            "history": [0.5, 0.6, 0.7],  # List should be JSON encoded
        }
        
        await state_store.add_to_hotlist("mint123", data)
        
        stored = await fake_valkey.hget("hotlist:mint123", "history")
        assert json.loads(stored) == [0.5, 0.6, 0.7]
    
    async def test_get_hotlist_entry_exists(self, state_store: StateStore, fake_valkey):
        """Test retrieving an existing hotlist entry."""
        await fake_valkey.hset("hotlist:mint123", mapping={
            "source": "pump_grad",
            "pre_boost": "0.15",
            "cycles": "5",
            "score": "0.85",
            "history": json.dumps([0.7, 0.75, 0.8, 0.85]),
        })
        
        result = await state_store.get_hotlist_entry("mint123")
        
        assert result is not None
        assert result["source"] == "pump_grad"
        assert result["pre_boost"] == 0.15  # Converted to float
        assert result["cycles"] == 5  # Converted to int
        assert result["score"] == 0.85  # Converted to float
        assert result["history"] == [0.7, 0.75, 0.8, 0.85]  # JSON decoded
    
    async def test_get_hotlist_entry_not_found(self, state_store: StateStore):
        """Test retrieving non-existent hotlist entry."""
        result = await state_store.get_hotlist_entry("nonexistent")
        
        assert result is None
    
    async def test_get_hotlist_entry_invalid_json_history(
        self, state_store: StateStore, fake_valkey
    ):
        """Test handling of invalid JSON in history field."""
        await fake_valkey.hset("hotlist:mint123", mapping={
            "source": "pump_grad",
            "history": "invalid_json",
        })
        
        result = await state_store.get_hotlist_entry("mint123")
        
        assert result is not None
        assert result["history"] == []  # Returns empty list on parse error
    
    async def test_remove_from_hotlist(self, state_store: StateStore, fake_valkey):
        """Test removing a token from the hotlist."""
        # Setup
        await fake_valkey.hset("hotlist:mint123", mapping={"source": "pump_grad"})
        await fake_valkey.sadd(HOTLIST_SET, "mint123")
        
        await state_store.remove_from_hotlist("mint123")
        
        # Verify removal
        assert not await fake_valkey.exists("hotlist:mint123")
        assert not await fake_valkey.sismember(HOTLIST_SET, "mint123")
    
    async def test_get_all_hotlist_mints_empty(self, state_store: StateStore):
        """Test getting all mints when hotlist is empty."""
        result = await state_store.get_all_hotlist_mints()
        
        assert result == []
    
    async def test_get_all_hotlist_mints_with_entries(self, state_store: StateStore, fake_valkey):
        """Test getting all mints from hotlist."""
        await fake_valkey.sadd(HOTLIST_SET, "mint1", "mint2", "mint3")
        
        result = await state_store.get_all_hotlist_mints()
        
        assert set(result) == {"mint1", "mint2", "mint3"}


class TestHotlistScoreUpdates:
    """Tests for hotlist score update operations."""
    
    async def test_update_hotlist_score_new_entry(self, state_store: StateStore, fake_valkey):
        """Test updating score for new entry."""
        # Setup entry
        await fake_valkey.hset("hotlist:mint123", mapping={
            "source": "pump_grad",
            "cycles": "0",
        })
        
        await state_store.update_hotlist_score("mint123", 0.85, [0.7, 0.8, 0.85])
        
        stored = await fake_valkey.hgetall("hotlist:mint123")
        assert stored["score"] == "0.85"
        assert stored["cycles"] == "1"  # Incremented
        assert json.loads(stored["history"]) == [0.7, 0.8, 0.85]
    
    async def test_update_hotlist_score_increments_cycles(self, state_store: StateStore, fake_valkey):
        """Test that update increments cycles counter."""
        # Setup entry with existing cycles
        await fake_valkey.hset("hotlist:mint123", mapping={
            "source": "pump_grad",
            "cycles": "5",
        })
        
        await state_store.update_hotlist_score("mint123", 0.90, [0.85, 0.90])
        
        cycles = await fake_valkey.hget("hotlist:mint123", "cycles")
        assert cycles == "6"  # Incremented from 5
    
    async def test_update_hotlist_score_handles_invalid_cycles(
        self, state_store: StateStore, fake_valkey
    ):
        """Test handling of invalid cycles value."""
        await fake_valkey.hset("hotlist:mint123", mapping={
            "source": "pump_grad",
            "cycles": "invalid",
        })
        
        await state_store.update_hotlist_score("mint123", 0.85, [0.8, 0.85])
        
        cycles = await fake_valkey.hget("hotlist:mint123", "cycles")
        assert cycles == "1"  # Started from 0 due to parse error


class TestSignalTracking:
    """Tests for signal deduplication operations."""
    
    async def test_mark_signaled(self, state_store: StateStore, fake_valkey):
        """Test marking a mint as signaled."""
        await state_store.mark_signaled("mint123")
        
        assert await fake_valkey.sismember(SIGNALED_SET, "mint123")
    
    async def test_is_signaled_true(self, state_store: StateStore, fake_valkey):
        """Test checking signaled status for signaled mint."""
        await fake_valkey.sadd(SIGNALED_SET, "mint123")
        
        result = await state_store.is_signaled("mint123")
        
        assert result is True
    
    async def test_is_signaled_false(self, state_store: StateStore):
        """Test checking signaled status for non-signaled mint."""
        result = await state_store.is_signaled("mint123")
        
        assert result is False


class TestSolPriceOperations:
    """Tests for SOL price storage operations."""
    
    async def test_set_sol_price(self, state_store: StateStore, fake_valkey):
        """Test storing SOL price data."""
        await state_store.set_sol_price(
            usd=170.50,
            change_60m=-1.23,
            change_24h=4.56,
        )
        
        assert await fake_valkey.get(SOL_PRICE_USD) == "170.5"
        assert await fake_valkey.get(SOL_PRICE_CHANGE_60M) == "-1.23"
        assert await fake_valkey.get(SOL_PRICE_CHANGE_24H) == "4.56"
        assert await fake_valkey.get(SOL_PRICE_UPDATED_AT) is not None
    
    async def test_get_sol_price_exists(self, state_store: StateStore, fake_valkey):
        """Test retrieving existing SOL price data."""
        await fake_valkey.set(SOL_PRICE_USD, "170.50")
        await fake_valkey.set(SOL_PRICE_CHANGE_60M, "-1.23")
        await fake_valkey.set(SOL_PRICE_CHANGE_24H, "4.56")
        await fake_valkey.set(SOL_PRICE_UPDATED_AT, "1234567890.5")
        
        result = await state_store.get_sol_price()
        
        assert result is not None
        assert result["usd"] == 170.50
        assert result["change_60m"] == -1.23
        assert result["change_24h"] == 4.56
        assert result["updated_at"] == 1234567890.5
    
    async def test_get_sol_price_not_found(self, state_store: StateStore):
        """Test retrieving SOL price when not set."""
        result = await state_store.get_sol_price()
        
        assert result is None
    
    async def test_get_sol_price_handles_invalid_values(
        self, state_store: StateStore, fake_valkey
    ):
        """Test handling of invalid price values."""
        await fake_valkey.set(SOL_PRICE_USD, "invalid")
        await fake_valkey.set(SOL_PRICE_CHANGE_60M, "-1.23")
        await fake_valkey.set(SOL_PRICE_CHANGE_24H, "4.56")
        await fake_valkey.set(SOL_PRICE_UPDATED_AT, "1234567890")
        
        result = await state_store.get_sol_price()
        
        assert result is None  # Returns None on parse error