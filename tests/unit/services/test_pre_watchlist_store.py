"""Unit tests for PreWatchlistStore.

Tests all PreWatchlistStore methods with mocked ValkeyClient.
Tests add, get, update, mark_promoted, mark_discarded, get_all_monitoring, size, and eviction.
"""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock

from src.services.pre_watchlist_store import (
    PreWatchlistStore,
    PreWatchlistEntry,
    PreWatchlistStatus,
)


class MockValkeyClient:
    """Mock ValkeyClient for testing."""
    
    def __init__(self):
        self.client = AsyncMock()


@pytest.fixture
def mock_valkey():
    """Create a mock Valkey client."""
    return MockValkeyClient()


@pytest.fixture
def store(mock_valkey):
    """Create a PreWatchlistStore with mock Valkey."""
    return PreWatchlistStore(valkey=mock_valkey, max_size=5, ttl_seconds=900)


@pytest.fixture
def sample_entry():
    """Create a sample PreWatchlistEntry."""
    return PreWatchlistEntry(
        mint="mint123",
        metadata_uri="https://example.com/meta.json",
        t_admitted=1234567890.0,
        status=PreWatchlistStatus.MONITORING,
        social_meta_score=0.75,
        liq_usd_snapshot=50000.0,
        has_social=True,
        twitter="https://twitter.com/test",
        telegram="https://t.me/test",
        website="https://test.com",
        check_count=0,
    )


class TestAdd:
    """Tests for add() method."""
    
    async def test_add_stores_entry(self, store, mock_valkey, sample_entry):
        """Test that add() stores the entry as JSON."""
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.zcard = AsyncMock(return_value=1)
        
        await store.add(sample_entry)
        
        # Check that set was called with JSON data
        call_args = mock_valkey.client.set.call_args
        assert call_args[0][0] == "pre_watchlist:mint123"
        stored_data = json.loads(call_args[0][1])
        assert stored_data["mint"] == "mint123"
        assert stored_data["metadata_uri"] == "https://example.com/meta.json"
    
    async def test_add_sets_ttl(self, store, mock_valkey, sample_entry):
        """Test that add() sets TTL on the entry."""
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.zcard = AsyncMock(return_value=1)
        
        await store.add(sample_entry)
        
        mock_valkey.client.expire.assert_called_once_with("pre_watchlist:mint123", 900)
    
    async def test_add_adds_to_index(self, store, mock_valkey, sample_entry):
        """Test that add() adds mint to sorted set index."""
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.zcard = AsyncMock(return_value=1)
        
        await store.add(sample_entry)
        
        mock_valkey.client.zadd.assert_called_once_with(
            "pre_watchlist:index", {"mint123": 1234567890.0}
        )
    
    async def test_add_evicts_oldest_when_over_max_size(self, store, mock_valkey, sample_entry):
        """Test that add() evicts oldest entry when over max_size."""
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.zcard = AsyncMock(side_effect=[6, 5])
        mock_valkey.client.zrange = AsyncMock(return_value=["old_mint"])
        
        await store.add(sample_entry)
        
        mock_valkey.client.delete.assert_called_with("pre_watchlist:old_mint")
        mock_valkey.client.zrem.assert_called_with("pre_watchlist:index", "old_mint")
    
    async def test_add_logs_error_but_does_not_raise(self, store, mock_valkey, sample_entry):
        """Test that add() logs errors and does not raise."""
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.execute = AsyncMock(side_effect=Exception("valkey error"))
        
        await store.add(sample_entry)


class TestGet:
    """Tests for get() method."""
    
    async def test_get_returns_entry_when_exists(self, store, mock_valkey):
        """Test that get() returns PreWatchlistEntry when found."""
        entry_data = {
            "mint": "mint123",
            "metadata_uri": "https://example.com/meta.json",
            "t_admitted": 1234567890.0,
            "status": "monitoring",
            "social_meta_score": 0.75,
            "liq_usd_snapshot": 50000.0,
            "has_social": True,
            "twitter": "https://twitter.com/test",
            "telegram": None,
            "website": None,
            "discard_reason": None,
            "t_promoted": None,
            "t_discarded": None,
            "check_count": 0,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        
        result = await store.get("mint123")
        
        assert result is not None
        assert result.mint == "mint123"
        assert result.status == PreWatchlistStatus.MONITORING
        assert result.social_meta_score == 0.75
    
    async def test_get_returns_none_when_missing(self, store, mock_valkey):
        """Test that get() returns None when entry not found."""
        mock_valkey.client.get = AsyncMock(return_value=None)
        
        result = await store.get("nonexistent")
        
        assert result is None
    
    async def test_get_returns_none_on_error(self, store, mock_valkey):
        """Test that get() returns None on Valkey error."""
        mock_valkey.client.get = AsyncMock(side_effect=Exception("valkey error"))
        
        result = await store.get("mint123")
        
        assert result is None

    async def test_get_backfills_legacy_uri_and_discovered_at_fields(self, store, mock_valkey):
        """Legacy snapshots may have uri/discovered_at and extra domain fields."""
        entry_data = {
            "mint": "mint123",
            "uri": "ipfs://legacy",
            "discovered_at": 1234567890.0,
            "status": "monitoring",
            "name": "Legacy Token",
            "symbol": "LEGACY",
            "liq_usd": 10.0,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))

        result = await store.get("mint123")

        assert result is not None
        assert result.metadata_uri == "ipfs://legacy"
        assert result.t_admitted == 1234567890.0


class TestUpdate:
    """Tests for update() method."""
    
    async def test_update_updates_fields(self, store, mock_valkey, sample_entry):
        """Test that update() stores updated entry."""
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        sample_entry.social_meta_score = 0.90
        sample_entry.check_count = 5
        
        await store.update(sample_entry)
        
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["social_meta_score"] == 0.90
        assert stored_data["check_count"] == 5
    
    async def test_update_refreshes_ttl(self, store, mock_valkey, sample_entry):
        """Test that update() refreshes TTL."""
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        
        await store.update(sample_entry)
        
        mock_valkey.client.expire.assert_called_once_with("pre_watchlist:mint123", 900)


class TestMarkPromoted:
    """Tests for mark_promoted() method."""
    
    async def test_mark_promoted_sets_status_and_timestamp(self, store, mock_valkey):
        """Test that mark_promoted() sets status=PROMOTED and t_promoted."""
        entry_data = {
            "mint": "mint123",
            "metadata_uri": "https://example.com/meta.json",
            "t_admitted": 1234567890.0,
            "status": "monitoring",
            "social_meta_score": 0.75,
            "liq_usd_snapshot": 50000.0,
            "has_social": True,
            "twitter": None,
            "telegram": None,
            "website": None,
            "discard_reason": None,
            "t_promoted": None,
            "t_discarded": None,
            "check_count": 0,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        
        await store.mark_promoted("mint123", t_promoted=1234568000.0)
        
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["status"] == "promoted"
        assert stored_data["t_promoted"] == 1234568000.0
    
    async def test_mark_promoted_uses_current_time_when_not_specified(self, store, mock_valkey):
        """Test that mark_promoted() uses current time when t_promoted not specified."""
        entry_data = {
            "mint": "mint123",
            "metadata_uri": "uri",
            "t_admitted": 1234567890.0,
            "status": "monitoring",
            "social_meta_score": 0.0,
            "liq_usd_snapshot": 0.0,
            "has_social": False,
            "twitter": None,
            "telegram": None,
            "website": None,
            "discard_reason": None,
            "t_promoted": None,
            "t_discarded": None,
            "check_count": 0,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        
        await store.mark_promoted("mint123")
        
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["status"] == "promoted"
        assert stored_data["t_promoted"] is not None
    
    async def test_mark_promoted_handles_missing_entry(self, store, mock_valkey):
        """Test that mark_promoted() handles missing entry gracefully."""
        mock_valkey.client.get = AsyncMock(return_value=None)
        
        await store.mark_promoted("nonexistent")


class TestMarkDiscarded:
    """Tests for mark_discarded() method."""
    
    async def test_mark_discarded_sets_status_reason_and_timestamp(self, store, mock_valkey):
        """Test that mark_discarded() sets status=DISCARDED, reason, and t_discarded."""
        entry_data = {
            "mint": "mint123",
            "metadata_uri": "https://example.com/meta.json",
            "t_admitted": 1234567890.0,
            "status": "monitoring",
            "social_meta_score": 0.75,
            "liq_usd_snapshot": 50000.0,
            "has_social": True,
            "twitter": None,
            "telegram": None,
            "website": None,
            "discard_reason": None,
            "t_promoted": None,
            "t_discarded": None,
            "check_count": 0,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        
        await store.mark_discarded("mint123", reason="no_social", t_discarded=1234568000.0)
        
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["status"] == "discarded"
        assert stored_data["discard_reason"] == "no_social"
        assert stored_data["t_discarded"] == 1234568000.0
    
    async def test_mark_discarded_uses_current_time_when_not_specified(self, store, mock_valkey):
        """Test that mark_discarded() uses current time when t_discarded not specified."""
        entry_data = {
            "mint": "mint123",
            "metadata_uri": "uri",
            "t_admitted": 1234567890.0,
            "status": "monitoring",
            "social_meta_score": 0.0,
            "liq_usd_snapshot": 0.0,
            "has_social": False,
            "twitter": None,
            "telegram": None,
            "website": None,
            "discard_reason": None,
            "t_promoted": None,
            "t_discarded": None,
            "check_count": 0,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        
        await store.mark_discarded("mint123", reason="low_liquidity")
        
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["status"] == "discarded"
        assert stored_data["discard_reason"] == "low_liquidity"
        assert stored_data["t_discarded"] is not None
    
    async def test_mark_discarded_handles_missing_entry(self, store, mock_valkey):
        """Test that mark_discarded() handles missing entry gracefully."""
        mock_valkey.client.get = AsyncMock(return_value=None)
        
        await store.mark_discarded("nonexistent", reason="expired")


class TestGetAllMonitoring:
    """Tests for get_all_monitoring() method."""
    
    async def test_get_all_monitoring_returns_only_monitoring_entries(self, store, mock_valkey):
        """Test that get_all_monitoring() returns only entries with status=MONITORING."""
        monitoring_entry = {
            "mint": "mint1",
            "metadata_uri": "uri",
            "t_admitted": 1234567890.0,
            "status": "monitoring",
            "social_meta_score": 0.0,
            "liq_usd_snapshot": 0.0,
            "has_social": False,
            "twitter": None,
            "telegram": None,
            "website": None,
            "discard_reason": None,
            "t_promoted": None,
            "t_discarded": None,
            "check_count": 0,
        }
        discarded_entry = {
            "mint": "mint2",
            "metadata_uri": "uri",
            "t_admitted": 1234567891.0,
            "status": "discarded",
            "social_meta_score": 0.0,
            "liq_usd_snapshot": 0.0,
            "has_social": False,
            "twitter": None,
            "telegram": None,
            "website": None,
            "discard_reason": "expired",
            "t_promoted": None,
            "t_discarded": 1234568000.0,
            "check_count": 0,
        }
        
        mock_valkey.client.zrange = AsyncMock(return_value=["mint1", "mint2"])
        mock_valkey.client.get = AsyncMock(side_effect=[
            json.dumps(monitoring_entry),
            json.dumps(discarded_entry),
        ])
        
        result = await store.get_all_monitoring()
        
        assert len(result) == 1
        assert result[0].mint == "mint1"
        assert result[0].status == PreWatchlistStatus.MONITORING
    
    async def test_get_all_monitoring_returns_empty_list_on_error(self, store, mock_valkey):
        """Test that get_all_monitoring() returns empty list on error."""
        mock_valkey.client.zrange = AsyncMock(side_effect=Exception("valkey error"))
        
        result = await store.get_all_monitoring()
        
        assert result == []


class TestSize:
    """Tests for size() method."""
    
    async def test_size_returns_correct_count(self, store, mock_valkey):
        """Test that size() returns correct count from sorted set."""
        mock_valkey.client.zcard = AsyncMock(return_value=42)
        
        result = await store.size()
        
        assert result == 42
        mock_valkey.client.zcard.assert_called_once_with("pre_watchlist:index")
    
    async def test_size_returns_zero_on_error(self, store, mock_valkey):
        """Test that size() returns 0 on error."""
        mock_valkey.client.zcard = AsyncMock(side_effect=Exception("valkey error"))
        
        result = await store.size()
        
        assert result == 0
