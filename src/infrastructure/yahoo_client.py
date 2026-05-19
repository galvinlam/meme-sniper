"""Yahoo Finance client for SOL/USD price data."""
import asyncio
from datetime import datetime, timezone
from typing import Optional
import structlog
import yfinance as yf
from src.utils.health import Throttler

logger = structlog.get_logger(__name__)

class YahooClientError(Exception):
    pass

class YahooClient:
    def __init__(self, symbol: str, throttler: Optional[Throttler] = None):
        self._symbol = symbol
        self._throttler = throttler

    async def fetch_price(self) -> dict:
        """
        Returns: {"usd": float, "change_60m": float, "change_24h": float, "fetched_at": str}
        Raises: YahooClientError on failure.
        """
        start = asyncio.get_event_loop().time()
        try:
            data = await asyncio.to_thread(self._sync_fetch)
            latency_ms = (asyncio.get_event_loop().time() - start) * 1000
            if self._throttler:
                await self._throttler.record_success(latency_ms)
            logger.info("yahoo_price_fetched", symbol=self._symbol, usd=data["usd"], latency_ms=round(latency_ms, 2))
            return data
        except Exception as e:
            latency_ms = (asyncio.get_event_loop().time() - start) * 1000
            if self._throttler:
                await self._throttler.record_error(str(e), latency_ms)
            logger.error("yahoo_fetch_failed", symbol=self._symbol, error=str(e))
            raise YahooClientError(f"Failed to fetch price for {self._symbol}: {e}") from e

    def _sync_fetch(self) -> dict:
        ticker = yf.Ticker(self._symbol)
        fi = ticker.fast_info
        usd = float(fi.last_price)
        prev_close = float(fi.previous_close)
        change_24h = ((usd - prev_close) / prev_close) * 100 if prev_close else 0.0
        # 60m change: fetch 1d 1m history, compare current to 60 candles back
        hist = ticker.history(period="1d", interval="1m")
        if len(hist) >= 60:
            price_60m_ago = float(hist["Close"].iloc[-60])
            change_60m = ((usd - price_60m_ago) / price_60m_ago) * 100 if price_60m_ago else 0.0
        else:
            change_60m = 0.0
        return {
            "usd": usd,
            "change_60m": change_60m,
            "change_24h": change_24h,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
