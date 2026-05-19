"""Tests for YahooClient."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.infrastructure.yahoo_client import YahooClient, YahooClientError
from src.utils.health import Throttler


class TestYahooClient:
    """Tests for YahooClient class."""

    @pytest.fixture
    def mock_ticker(self):
        """Create a mock yfinance Ticker."""
        with patch("src.infrastructure.yahoo_client.yf.Ticker") as MockTicker:
            mock_instance = MagicMock()
            mock_instance.fast_info.last_price = 150.0
            mock_instance.fast_info.previous_close = 145.0
            
            # Mock history DataFrame
            mock_close_series = MagicMock()
            mock_close_series.iloc.__getitem__ = MagicMock(return_value=148.0)
            
            mock_hist = MagicMock()
            mock_hist.__len__ = MagicMock(return_value=60)
            mock_hist.__getitem__ = MagicMock(return_value=mock_close_series)
            mock_instance.history.return_value = mock_hist
            
            MockTicker.return_value = mock_instance
            yield MockTicker, mock_instance

    async def test_successful_fetch_returns_correct_dict_shape(self, mock_ticker):
        """Successful fetch should return correct dict shape with all keys."""
        MockTicker, mock_instance = mock_ticker
        
        client = YahooClient("SOL-USD")
        result = await client.fetch_price()
        
        assert isinstance(result, dict)
        assert "usd" in result
        assert "change_60m" in result
        assert "change_24h" in result
        assert "fetched_at" in result
        assert isinstance(result["usd"], float)
        assert isinstance(result["change_60m"], float)
        assert isinstance(result["change_24h"], float)
        assert isinstance(result["fetched_at"], str)

    async def test_error_raised_when_yfinance_raises(self):
        """YahooClientError should be raised when yfinance raises."""
        with patch("src.infrastructure.yahoo_client.yf.Ticker") as MockTicker:
            MockTicker.side_effect = Exception("Network error")
            
            client = YahooClient("SOL-USD")
            with pytest.raises(YahooClientError) as exc_info:
                await client.fetch_price()
            
            assert "Network error" in str(exc_info.value)

    async def test_throttler_record_success_called_on_success(self, mock_ticker):
        """Throttler record_success should be called on successful fetch."""
        MockTicker, mock_instance = mock_ticker
        
        mock_throttler = MagicMock(spec=Throttler)
        mock_throttler.record_success = AsyncMock(return_value=None)
        
        client = YahooClient("SOL-USD", throttler=mock_throttler)
        await client.fetch_price()
        
        mock_throttler.record_success.assert_called_once()
        # Check that latency_ms was passed
        call_args = mock_throttler.record_success.call_args
        assert isinstance(call_args[0][0], float)  # latency_ms

    async def test_throttler_record_error_called_on_failure(self):
        """Throttler record_error should be called on fetch failure."""
        with patch("src.infrastructure.yahoo_client.yf.Ticker") as MockTicker:
            MockTicker.side_effect = Exception("Network error")
            
            mock_throttler = MagicMock(spec=Throttler)
            mock_throttler.record_error = AsyncMock(return_value=None)
            
            client = YahooClient("SOL-USD", throttler=mock_throttler)
            
            with pytest.raises(YahooClientError):
                await client.fetch_price()
            
            mock_throttler.record_error.assert_called_once()
            # Check that error string and latency_ms were passed
            call_args = mock_throttler.record_error.call_args
            assert "Network error" in call_args[0][0]  # error message
            assert isinstance(call_args[0][1], float)  # latency_ms
