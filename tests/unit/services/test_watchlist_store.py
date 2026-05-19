"""Unit tests for WatchlistStore."""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock

from src.services.watchlist_store import (
    WatchlistStore,
    WatchlistEntry,
    WatchlistStatus,
)


class MockValkeyClient:
    def __init__(self):
        self.client = AsyncMock()


@pytest.fixture
def mock_valkey():
    return MockValkeyClient()


@pytest.fixture
def store(mock_valkey):
    return WatchlistStore(valkey=mock_valkey, max_size=800, ttl_seconds=21600)


@pytest.fixture
def sample_entry():
    return WatchlistEntry(
        mint="mint123",
        metadata_uri="https://example.com/meta.json",
        t_admitted=1234567890.0,
        status=WatchlistStatus.ACTIVE,
        social_meta_score=0.75,
        has_social=True,
        twitter="https://twitter.com/test",
        telegram="https://t.me/test",
        website="https://test.com",
        liq_usd_at_admission=50000.0,
        latest_prescore=0.65,
        peak_prescore=0.65,
    )


class TestAdd:
    async def test_add_stores_entry(self, store, mock_valkey, sample_entry):
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.zcard = AsyncMock(return_value=1)
        await store.add(sample_entry)
        call_args = mock_valkey.client.set.call_args
        assert call_args[0][0] == "watchlist:mint123"
        stored_data = json.loads(call_args[0][1])
        assert stored_data["mint"] == "mint123"
    
    async def test_add_sets_ttl(self, store, mock_valkey, sample_entry):
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.zcard = AsyncMock(return_value=1)
        await store.add(sample_entry)
        mock_valkey.client.expire.assert_called_once_with("watchlist:mint123", 21600)
    
    async def test_add_adds_to_index(self, store, mock_valkey, sample_entry):
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.zcard = AsyncMock(return_value=1)
        await store.add(sample_entry)
        mock_valkey.client.zadd.assert_called_once_with(
            "watchlist:index", {"mint123": 1234567890.0}
        )
    
    async def test_add_fifo_eviction_at_800(self, store, mock_valkey, sample_entry):
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        mock_valkey.client.zcard = AsyncMock(side_effect=[801, 800])
        mock_valkey.client.zrange = AsyncMock(return_value=["oldest_mint"])
        await store.add(sample_entry)
        mock_valkey.client.delete.assert_called_with("watchlist:oldest_mint")
        mock_valkey.client.zrem.assert_called_with("watchlist:index", "oldest_mint")


class TestGet:
    async def test_get_returns_entry_when_exists(self, store, mock_valkey):
        entry_data = {
            "mint": "mint123",
            "metadata_uri": "uri",
            "t_admitted": 1234567890.0,
            "status": "active",
            "social_meta_score": 0.75,
            "has_social": True,
            "twitter": "url",
            "telegram": None,
            "website": None,
            "liq_usd_at_admission": 50000.0,
            "latest_prescore": 0.65,
            "peak_prescore": 0.65,
            "latest_prescore_at": None,
            "prescore_history_count": 0,
            "t_graduated": None,
            "t_expired": None,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        result = await store.get("mint123")
        assert result is not None
        assert result.mint == "mint123"
        assert result.status == WatchlistStatus.ACTIVE
    
    async def test_get_returns_none_when_missing(self, store, mock_valkey):
        mock_valkey.client.get = AsyncMock(return_value=None)
        result = await store.get("nonexistent")
        assert result is None
    
    async def test_get_returns_none_on_error(self, store, mock_valkey):
        mock_valkey.client.get = AsyncMock(side_effect=Exception("valkey error"))
        result = await store.get("mint123")
        assert result is None


class TestUpdatePrescore:
    async def test_update_prescore_updates_latest(self, store, mock_valkey):
        entry_data = {
            "mint": "mint123", "metadata_uri": "uri", "t_admitted": 1234567890.0,
            "status": "active", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.65, "peak_prescore": 0.65,
            "latest_prescore_at": None, "prescore_history_count": 0,
            "t_graduated": None, "t_expired": None,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        await store.update_prescore("mint123", prescore=0.75, at=1234568000.0)
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["latest_prescore"] == 0.75
        assert stored_data["latest_prescore_at"] == 1234568000.0
    
    async def test_update_prescore_updates_peak_when_higher(self, store, mock_valkey):
        entry_data = {
            "mint": "mint123", "metadata_uri": "uri", "t_admitted": 1234567890.0,
            "status": "active", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.65, "peak_prescore": 0.65,
            "latest_prescore_at": None, "prescore_history_count": 0,
            "t_graduated": None, "t_expired": None,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        await store.update_prescore("mint123", prescore=0.80)
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["peak_prescore"] == 0.80
    
    async def test_update_prescore_does_not_decrease_peak(self, store, mock_valkey):
        entry_data = {
            "mint": "mint123", "metadata_uri": "uri", "t_admitted": 1234567890.0,
            "status": "active", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.80, "peak_prescore": 0.85,
            "latest_prescore_at": None, "prescore_history_count": 5,
            "t_graduated": None, "t_expired": None,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        await store.update_prescore("mint123", prescore=0.75)
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["peak_prescore"] == 0.85
        assert stored_data["latest_prescore"] == 0.75
    
    async def test_update_prescore_increments_history_count(self, store, mock_valkey):
        entry_data = {
            "mint": "mint123", "metadata_uri": "uri", "t_admitted": 1234567890.0,
            "status": "active", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.65, "peak_prescore": 0.65,
            "latest_prescore_at": None, "prescore_history_count": 3,
            "t_graduated": None, "t_expired": None,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        await store.update_prescore("mint123", prescore=0.70)
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["prescore_history_count"] == 4
    
    async def test_update_prescore_handles_missing_entry(self, store, mock_valkey):
        mock_valkey.client.get = AsyncMock(return_value=None)
        await store.update_prescore("nonexistent", prescore=0.70)


class TestMarkGraduated:
    async def test_mark_graduated_sets_status_and_timestamp(self, store, mock_valkey):
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        entry_data = {
            "mint": "mint123", "metadata_uri": "uri", "t_admitted": 1234567890.0,
            "status": "active", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.65, "peak_prescore": 0.65,
            "latest_prescore_at": None, "prescore_history_count": 0,
            "t_graduated": None, "t_expired": None,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        await store.mark_graduated("mint123")
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["status"] == "graduated"
        assert stored_data["t_graduated"] is not None
    
    async def test_mark_graduated_handles_missing_entry(self, store, mock_valkey):
        mock_valkey.client.get = AsyncMock(return_value=None)
        await store.mark_graduated("nonexistent")


class TestMarkExpired:
    async def test_mark_expired_sets_status_and_timestamp(self, store, mock_valkey):
        mock_valkey.client.pipeline = MagicMock(return_value=mock_valkey.client)
        entry_data = {
            "mint": "mint123", "metadata_uri": "uri", "t_admitted": 1234567890.0,
            "status": "active", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.65, "peak_prescore": 0.65,
            "latest_prescore_at": None, "prescore_history_count": 0,
            "t_graduated": None, "t_expired": None,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        await store.mark_expired("mint123")
        call_args = mock_valkey.client.set.call_args
        stored_data = json.loads(call_args[0][1])
        assert stored_data["status"] == "expired"
        assert stored_data["t_expired"] is not None
    
    async def test_mark_expired_handles_missing_entry(self, store, mock_valkey):
        mock_valkey.client.get = AsyncMock(return_value=None)
        await store.mark_expired("nonexistent")


class TestGetAllActive:
    async def test_get_all_active_filters_correctly(self, store, mock_valkey):
        active_entry = {
            "mint": "mint1", "metadata_uri": "uri", "t_admitted": 1234567890.0,
            "status": "active", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.65, "peak_prescore": 0.65,
            "latest_prescore_at": None, "prescore_history_count": 0,
            "t_graduated": None, "t_expired": None,
        }
        graduated_entry = {
            "mint": "mint2", "metadata_uri": "uri", "t_admitted": 1234567891.0,
            "status": "graduated", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.70, "peak_prescore": 0.80,
            "latest_prescore_at": None, "prescore_history_count": 0,
            "t_graduated": 1234568000.0, "t_expired": None,
        }
        mock_valkey.client.zrange = AsyncMock(return_value=["mint1", "mint2"])
        mock_valkey.client.get = AsyncMock(side_effect=[
            json.dumps(active_entry),
            json.dumps(graduated_entry),
        ])
        result = await store.get_all_active()
        assert len(result) == 1
        assert result[0].mint == "mint1"
        assert result[0].status == WatchlistStatus.ACTIVE
    
    async def test_get_all_active_returns_empty_list_on_error(self, store, mock_valkey):
        mock_valkey.client.zrange = AsyncMock(side_effect=Exception("valkey error"))
        result = await store.get_all_active()
        assert result == []


class TestContains:
    async def test_contains_returns_true_when_present(self, store, mock_valkey):
        mock_valkey.client.exists = AsyncMock(return_value=1)
        result = await store.contains("mint123")
        assert result is True
    
    async def test_contains_returns_false_when_missing(self, store, mock_valkey):
        mock_valkey.client.exists = AsyncMock(return_value=0)
        result = await store.contains("nonexistent")
        assert result is False
    
    async def test_contains_returns_false_on_error(self, store, mock_valkey):
        mock_valkey.client.exists = AsyncMock(side_effect=Exception("valkey error"))
        result = await store.contains("mint123")
        assert result is False


class TestGetPeakPrescore:
    async def test_get_peak_prescore_returns_value(self, store, mock_valkey):
        entry_data = {
            "mint": "mint123", "metadata_uri": "uri", "t_admitted": 1234567890.0,
            "status": "active", "social_meta_score": 0.0, "has_social": False,
            "twitter": None, "telegram": None, "website": None,
            "liq_usd_at_admission": 0.0, "latest_prescore": 0.65, "peak_prescore": 0.85,
            "latest_prescore_at": None, "prescore_history_count": 0,
            "t_graduated": None, "t_expired": None,
        }
        mock_valkey.client.get = AsyncMock(return_value=json.dumps(entry_data))
        result = await store.get_peak_prescore("mint123")
        assert result == 0.85
    
    async def test_get_peak_prescore_returns_zero_when_not_found(self, store, mock_valkey):
        mock_valkey.client.get = AsyncMock(return_value=None)
        result = await store.get_peak_prescore("nonexistent")
        assert result == 0.0


class TestSize:
    async def test_size_returns_correct_count(self, store, mock_valkey):
        mock_valkey.client.zcard = AsyncMock(return_value=42)
        result = await store.size()
        assert result == 42
    
    async def test_size_returns_zero_on_error(self, store, mock_valkey):
        mock_valkey.client.zcard = AsyncMock(side_effect=Exception("valkey error"))
        result = await store.size()
        assert result == 0
