"""Tests for SolPriceWorker."""
import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.workers.sol_price_worker import SolPriceWorker
from src.infrastructure.yahoo_client import YahooClient, YahooClientError


class TestSolPriceWorker:
    """Tests for SolPriceWorker class."""

    @pytest.fixture
    def mock_yahoo_client(self):
        """Create a mock YahooClient."""
        mock = MagicMock(spec=YahooClient)
        mock.fetch_price = AsyncMock(return_value={
            "usd": 150.0,
            "change_60m": 1.5,
            "change_24h": 2.5,
            "fetched_at": "2024-01-01T12:00:00Z"
        })
        return mock

    @pytest.fixture
    def mock_state_store(self):
        """Create a mock StateStore."""
        mock = MagicMock()
        mock.set_sol_price = AsyncMock(return_value=None)
        return mock

    async def test_fetch_and_store_calls_fetch_price_and_set_sol_price(self, mock_yahoo_client, mock_state_store):
        """_fetch_and_store should call yahoo.fetch_price() then store.set_sol_price() with correct args."""
        worker = SolPriceWorker(mock_yahoo_client, mock_state_store, poll_seconds=60)
        await worker._fetch_and_store()
        
        mock_yahoo_client.fetch_price.assert_called_once()
        mock_state_store.set_sol_price.assert_called_once_with(
            usd=150.0,
            change_60m=1.5,
            change_24h=2.5
        )

    async def test_yahoo_client_error_caught_and_logged(self, mock_yahoo_client, mock_state_store):
        """YahooClientError should be caught and logged - loop continues."""
        mock_yahoo_client.fetch_price = AsyncMock(side_effect=YahooClientError("Network error"))
        
        worker = SolPriceWorker(mock_yahoo_client, mock_state_store, poll_seconds=60)
        
        # Should not raise
        await worker._fetch_and_store()
        
        mock_yahoo_client.fetch_price.assert_called_once()
        mock_state_store.set_sol_price.assert_not_called()

    async def test_run_calls_fetch_and_store_then_sleeps(self, mock_yahoo_client, mock_state_store):
        """run() should call _fetch_and_store() and then sleep poll_seconds."""
        worker = SolPriceWorker(mock_yahoo_client, mock_state_store, poll_seconds=60)
        
        # Mock _fetch_and_store to only run once then cancel
        call_count = 0
        async def mock_fetch_and_store():
            nonlocal call_count
            call_count += 1
            if call_count >= 1:
                # Cancel the worker after first iteration
                raise asyncio.CancelledError()
        
        worker._fetch_and_store = mock_fetch_and_store
        
        with pytest.raises(asyncio.CancelledError):
            await worker.run()
        
        assert call_count == 1

    async def test_run_with_sleep_verification(self, mock_yahoo_client, mock_state_store):
        """run() should sleep for poll_seconds between iterations."""
        worker = SolPriceWorker(mock_yahoo_client, mock_state_store, poll_seconds=5)
        
        sleep_calls = []
        
        async def mock_sleep(duration):
            sleep_calls.append(duration)
            if len(sleep_calls) >= 1:
                raise asyncio.CancelledError()
        
        with patch("src.workers.sol_price_worker.asyncio.sleep", mock_sleep):
            with pytest.raises(asyncio.CancelledError):
                await worker.run()
        
        assert sleep_calls == [5]

    async def test_cancelled_error_stops_loop_cleanly(self, mock_yahoo_client, mock_state_store):
        """CancelledError should stop the loop cleanly."""
        worker = SolPriceWorker(mock_yahoo_client, mock_state_store, poll_seconds=60)
        
        # Make fetch_price raise CancelledError immediately
        mock_yahoo_client.fetch_price = AsyncMock(side_effect=asyncio.CancelledError())
        
        with pytest.raises(asyncio.CancelledError):
            await worker.run()
