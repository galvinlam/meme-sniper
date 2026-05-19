"""DexScreener API client for meme-hunter.

This module provides a robust HTTP client for the DexScreener API with:
- Circuit breaker pattern for resilience
- Exponential backoff retry logic
- Rate limiting via token bucket
- Comprehensive request/response logging
- Batch endpoint support for up to 30 tokens per call
"""

import time
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin
import logging
import asyncio

import aiohttp
import structlog
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from src.config.manager import ConfigManager
from src.utils.health import CircuitBreaker, TokenBucket, HealthMonitor

logger = structlog.get_logger(__name__)


class DexScreenerError(Exception):
    """Raised when DexScreener API request fails."""
    pass


class DexScreenerRateLimitError(DexScreenerError):
    """Raised when rate limit is exceeded."""
    pass


class DexScreenerTransientError(DexScreenerError):
    """Raised when a retryable DexScreener failure occurs."""
    pass


class DexScreenerCircuitOpenError(DexScreenerError):
    """Raised when circuit breaker is open."""
    pass


class DexScreenerClient:
    """HTTP client for DexScreener API.
    
    Features:
    - Configurable base URL via ConfigManager
    - Circuit breaker for resilience
    - Exponential backoff retry
    - Rate limiting (default: 30 RPM for batch endpoint)
    - Batch token lookup (max 30 per call)
    - Social link extraction
    
    Args:
        config: ConfigManager for endpoint configuration
        session: Optional aiohttp session (created if not provided)
        rpm: Requests per minute rate limit (default: 30)
        failure_threshold: Circuit breaker failure threshold (default: 5)
        recovery_timeout: Circuit breaker recovery timeout in seconds (default: 30)
    """
    
    # Max addresses per batch call
    BATCH_SIZE = 30
    
    def __init__(
        self,
        config: ConfigManager,
        session: Optional[aiohttp.ClientSession] = None,
        rpm: int = 30,
        min_interval_seconds: float = 1.0,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        health_monitor: Optional[HealthMonitor] = None,
    ):
        self._config = config
        self._session = session
        self._own_session = session is None
        self._health_monitor = health_monitor
        self._min_interval_seconds = min_interval_seconds
        self._request_lock = asyncio.Lock()
        self._last_request_started_at = 0.0
        
        # Circuit breaker for resilience
        self._circuit_breaker = CircuitBreaker(
            name="dexscreener",
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
        
        # Rate limiter (default 30 RPM for DexScreener batch endpoint)
        self._rate_limiter = TokenBucket(
            name="dexscreener",
            rpm=rpm,
            burst=rpm,
        )
        
        logger.info(
            "dexscreener_client_initialized",
            rpm=rpm,
            min_interval_seconds=min_interval_seconds,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "Accept": "application/json",
                    "User-Agent": "meme-hunter/0.1.0",
                }
            )
            self._own_session = True
        return self._session
    
    async def _get_base_url(self) -> str:
        """Get DexScreener base URL from config."""
        base_url = await self._config.get("dexscreener_base_url")
        if base_url:
            return base_url.rstrip("/")
        return "https://api.dexscreener.com"
    
    def _extract_socials(self, pairs: List[dict]) -> dict[str, Optional[str]]:
        """Extract social links from DexScreener pair data."""
        twitter: Optional[str] = None
        telegram: Optional[str] = None
        website: Optional[str] = None
        
        for pair in pairs:
            info = pair.get("info", {})
            socials = info.get("socials", [])
            
            for social in socials:
                social_type = social.get("type", "").lower()
                url = social.get("url", "")
                
                if social_type == "twitter" and not twitter:
                    twitter = url
                elif social_type == "telegram" and not telegram:
                    telegram = url
                elif social_type == "website" and not website:
                    website = url
            
            websites = info.get("websites", [])
            for site in websites:
                if isinstance(site, dict):
                    url = site.get("url", "")
                    label = site.get("label", "").lower()
                    if url and not website and label != "dexscreener":
                        website = url
        
        return {
            "twitter": twitter,
            "telegram": telegram,
            "website": website,
        }
    
    def _extract_liquidity(self, pairs: List[dict]) -> float:
        """Extract total USD liquidity from pairs."""
        total_liq = 0.0
        for pair in pairs:
            liquidity = pair.get("liquidity") or {}
            usd = self._coerce_float(liquidity.get("usd", 0.0))
            total_liq += usd
        return total_liq

    def _has_known_liquidity(self, pairs: List[dict]) -> bool:
        """Return True when at least one pair exposes a concrete liquidity.usd value."""
        for pair in pairs:
            liquidity = pair.get("liquidity")
            if not isinstance(liquidity, dict):
                continue
            usd = liquidity.get("usd")
            if usd is None:
                continue
            if isinstance(usd, str) and not usd.strip():
                continue
            return True
        return False

    def _coerce_float(self, value: Any) -> float:
        """Best-effort float coercion for DexScreener fields, which may be strings."""
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return 0.0
        return 0.0

    def _coerce_int(self, value: Any) -> int:
        """Best-effort int coercion for DexScreener counters."""
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str):
            try:
                return int(float(value))
            except ValueError:
                return 0
        return 0

    def _best_pair(self, pairs: List[dict]) -> dict:
        """Return the highest-liquidity pair for derived market metrics."""
        if not pairs:
            return {}
        return max(
            pairs,
            key=lambda pair: self._coerce_float((pair.get("liquidity") or {}).get("usd", 0.0)),
        )

    def _extract_market_snapshot(self, pairs: List[dict]) -> dict[str, float | int]:
        """Extract normalized 5m metrics from the most liquid pair."""
        best = self._best_pair(pairs)
        if not best:
            return {
                "price_usd": 0.0,
                "price_change_m5": 0.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "volume_m5": 0.0,
            }

        txns_m5 = best.get("txns", {}).get("m5", {})
        price_change = best.get("priceChange", {}).get("m5", 0.0)
        volume_m5 = best.get("volume", {}).get("m5", 0.0)
        return {
            "price_usd": self._coerce_float(best.get("priceUsd", 0.0)),
            "price_change_m5": self._coerce_float(price_change),
            "m5_buys": self._coerce_int(txns_m5.get("buys", 0)),
            "m5_sells": self._coerce_int(txns_m5.get("sells", 0)),
            "volume_m5": self._coerce_float(volume_m5),
        }

    def _extract_token_identity(self, pairs: List[dict], mint: str) -> dict[str, str]:
        """Extract requested token name/symbol from the best matching pair."""
        best = self._best_pair(
            [
                pair
                for pair in pairs
                if str((pair.get("baseToken") or {}).get("address") or "") == mint
                or str((pair.get("quoteToken") or {}).get("address") or "") == mint
            ]
        )
        if not best:
            return {}

        for token_key in ("baseToken", "quoteToken"):
            token = best.get(token_key) or {}
            if not isinstance(token, dict):
                continue
            if str(token.get("address") or "") != mint:
                continue
            identity = {}
            name = str(token.get("name") or "").strip()
            symbol = str(token.get("symbol") or "").strip()
            if name:
                identity["token_name"] = name
            if symbol:
                identity["token_symbol"] = symbol
            return identity
        return {}

    def _normalize_pairs(self, payload: Any) -> List[dict]:
        """Normalize DexScreener pair payloads to a concrete list."""
        if isinstance(payload, list):
            return [pair for pair in payload if isinstance(pair, dict)]
        return []
    
    def _has_raydium_pair(self, pairs: List[dict]) -> bool:
        """Check if any pair is on Raydium."""
        for pair in pairs:
            dex_id = pair.get("dexId", "").lower()
            if dex_id == "raydium":
                return True
        return False
    
    def _sanitize_headers(self, headers: Dict[str, str]) -> Dict[str, str]:
        """Sanitize headers for logging (remove sensitive info)."""
        sanitized = dict(headers)
        for key in list(sanitized.keys()):
            if any(sensitive in key.lower() for sensitive in ["auth", "token", "key", "secret"]):
                sanitized[key] = "***REDACTED***"
        return sanitized
    
    def _truncate_body(self, body: str, max_length: int = 500) -> str:
        """Truncate body for logging."""
        if len(body) <= max_length:
            return body
        return body[:max_length] + f"... [truncated, total: {len(body)} chars]"

    async def _wait_for_request_slot(self) -> None:
        """Serialize outbound requests to at most one DexScreener call per interval."""
        async with self._request_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_started_at
            if self._last_request_started_at and elapsed < self._min_interval_seconds:
                sleep_for = self._min_interval_seconds - elapsed
                logger.debug(
                    "dexscreener_throttled",
                    sleep_seconds=round(sleep_for, 3),
                )
                await asyncio.sleep(sleep_for)
            self._last_request_started_at = time.monotonic()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((
            aiohttp.ClientError,
            asyncio.TimeoutError,
            DexScreenerRateLimitError,
            DexScreenerTransientError,
        )),
        reraise=True,
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    async def _make_request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Make HTTP request with retry, circuit breaker, and rate limiting."""
        if not await self._circuit_breaker.can_execute():
            logger.warning("dexscreener_circuit_breaker_open")
            raise DexScreenerCircuitOpenError("Circuit breaker is open")
        
        if not await self._rate_limiter.acquire():
            logger.warning("dexscreener_rate_limit_exceeded")
            raise DexScreenerRateLimitError("Rate limit exceeded")

        await self._wait_for_request_slot()

        base_url = await self._get_base_url()
        url = urljoin(base_url + "/", path.lstrip("/"))
        
        request_headers = {
            "Accept": "application/json",
            "User-Agent": "meme-hunter/0.1.0",
        }
        if headers:
            request_headers.update(headers)
        
        start_time = time.monotonic()
        session = await self._get_session()
        
        logger.info(
            "dexscreener_request",
            method=method,
            url=url,
            headers=self._sanitize_headers(request_headers),
            params=params,
        )
        logger.debug("dex_request", url=url, params=params)
        
        try:
            async with session.request(
                method=method,
                url=url,
                params=params,
                headers=request_headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                latency_ms = (time.monotonic() - start_time) * 1000
                body = await response.text()
                
                logger.info(
                    "dexscreener_response",
                    method=method,
                    url=url,
                    status=response.status,
                    latency_ms=round(latency_ms, 2),
                    content_length=len(body),
                    body_summary=self._truncate_body(body),
                )
                
                if response.status == 429:
                    retry_after = response.headers.get("Retry-After", "unknown")
                    logger.warning("dexscreener_rate_limited", retry_after=retry_after)
                    await self._circuit_breaker.record_error("Rate limited (429)")
                    raise DexScreenerRateLimitError(f"Rate limited: {body}")
                
                if response.status >= 500:
                    error_msg = f"Server error {response.status}: {body}"
                    logger.error(
                        "dex_request_failed",
                        url=url,
                        status=response.status,
                        error=error_msg,
                        elapsed_ms=round(latency_ms, 2),
                    )
                    await self._circuit_breaker.record_error(f"Server error {response.status}")
                    raise DexScreenerTransientError(f"Server error {response.status}: {body}")
                
                if response.status >= 400:
                    error_msg = f"Client error {response.status}: {body}"
                    logger.error(
                        "dex_request_failed",
                        url=url,
                        status=response.status,
                        error=error_msg,
                        elapsed_ms=round(latency_ms, 2),
                    )
                    await self._circuit_breaker.record_error(f"Client error {response.status}")
                    raise DexScreenerError(f"Client error {response.status}: {body}")
                
                try:
                    data = await response.json()
                except Exception as e:
                    await self._circuit_breaker.record_error(f"JSON parse error: {e}")
                    raise DexScreenerError(f"Failed to parse JSON: {e}")
                
                # Compute tokens returned for batch endpoints
                tokens_returned = None
                if isinstance(data, dict) and "pairs" in data:
                    tokens_returned = len(self._normalize_pairs(data.get("pairs")))
                elif isinstance(data, list):
                    tokens_returned = len(self._normalize_pairs(data))
                
                logger.debug(
                    "dex_response",
                    url=url,
                    status=response.status,
                    elapsed_ms=round(latency_ms, 2),
                    tokens_returned=tokens_returned,
                )
                
                await self._circuit_breaker.record_success()
                if self._health_monitor:
                    self._health_monitor.record_success("dexscreener")

                logger.info(
                    "dexscreener_request_success",
                    method=method,
                    url=url,
                    latency_ms=round(latency_ms, 2),
                )
                
                return data
                
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            latency_ms = (time.monotonic() - start_time) * 1000
            await self._circuit_breaker.record_error(str(e))
            if self._health_monitor:
                self._health_monitor.record_failure("dexscreener", str(e))
            logger.error(
                "dexscreener_request_failed",
                method=method,
                url=url,
                error=str(e),
                error_type=type(e).__name__,
                latency_ms=round(latency_ms, 2),
            )
            raise
        except Exception as e:
            latency_ms = (time.monotonic() - start_time) * 1000
            await self._circuit_breaker.record_error(str(e))
            if self._health_monitor:
                self._health_monitor.record_failure("dexscreener", str(e))
            logger.error(
                "dexscreener_unexpected_error",
                method=method,
                url=url,
                error=str(e),
                error_type=type(e).__name__,
                latency_ms=round(latency_ms, 2),
            )
            raise
    async def get_token_data(self, mint: str) -> dict:
        """Get DexScreener data for a single token."""
        logger.info("dexscreener_get_token_data", mint=mint)
        
        path = f"/latest/dex/tokens/{mint}"
        data = await self._make_request("GET", path)
        
        pairs = self._normalize_pairs(data.get("pairs")) if isinstance(data, dict) else []
        if not pairs and isinstance(data, list):
            pairs = self._normalize_pairs(data)
        
        socials = self._extract_socials(pairs)
        snapshot = self._extract_market_snapshot(pairs)
        identity = self._extract_token_identity(pairs, mint)
        
        return {
            "has_raydium_pair": self._has_raydium_pair(pairs),
            "liq_usd": self._extract_liquidity(pairs),
            "liq_known": self._has_known_liquidity(pairs),
            "twitter": socials["twitter"],
            "telegram": socials["telegram"],
            "website": socials["website"],
            "pairs": pairs,
            **identity,
            **snapshot,
        }
    
    async def batch_get_token_data(self, mints: List[str]) -> Dict[str, dict]:
        """Get DexScreener data for multiple tokens (batched)."""
        if not mints:
            return {}
        
        logger.info("dexscreener_batch_get_token_data", mint_count=len(mints))
        
        results: Dict[str, dict] = {
            mint: {
                "has_raydium_pair": False,
                "liq_usd": 0.0,
                "liq_known": False,
                "twitter": None,
                "telegram": None,
                "website": None,
                "pairs": [],
            }
            for mint in mints
        }
        
        chunks = [
            mints[i:i + self.BATCH_SIZE]
            for i in range(0, len(mints), self.BATCH_SIZE)
        ]
        
        for chunk in chunks:
            addresses = ",".join(chunk)
            path = f"/latest/dex/tokens/{addresses}"
            
            try:
                data = await self._make_request("GET", path)
                pairs = self._normalize_pairs(data.get("pairs")) if isinstance(data, dict) else []

                pairs_by_mint: Dict[str, List[dict]] = {mint: [] for mint in chunk}
                
                for pair in pairs:
                    base_token = pair.get("baseToken", {})
                    base_address = base_token.get("address", "")
                    
                    if base_address in pairs_by_mint:
                        pairs_by_mint[base_address].append(pair)
                    else:
                        quote_token = pair.get("quoteToken", {})
                        quote_address = quote_token.get("address", "")
                        if quote_address in pairs_by_mint:
                            pairs_by_mint[quote_address].append(pair)
                
                for mint in chunk:
                    mint_pairs = pairs_by_mint.get(mint, [])
                    socials = self._extract_socials(mint_pairs)
                    snapshot = self._extract_market_snapshot(mint_pairs)
                    identity = self._extract_token_identity(mint_pairs, mint)
                    liq_usd = self._extract_liquidity(mint_pairs)
                    best_pair = self._best_pair(mint_pairs)

                    if mint_pairs and liq_usd <= 0.0:
                        logger.info(
                            "dexscreener_zero_liq_mapping",
                            mint=mint,
                            pair_count=len(mint_pairs),
                            dex_id=best_pair.get("dexId"),
                            pair_address=best_pair.get("pairAddress"),
                            raw_liquidity=best_pair.get("liquidity"),
                            raw_price_change_m5=best_pair.get("priceChange", {}).get("m5"),
                            raw_txns_m5=best_pair.get("txns", {}).get("m5"),
                            raw_volume_m5=best_pair.get("volume", {}).get("m5"),
                        )
                    
                    results[mint] = {
                        "has_raydium_pair": self._has_raydium_pair(mint_pairs),
                        "liq_usd": liq_usd,
                        "liq_known": self._has_known_liquidity(mint_pairs),
                        "twitter": socials["twitter"],
                        "telegram": socials["telegram"],
                        "website": socials["website"],
                        "pairs": mint_pairs,
                        **identity,
                        **snapshot,
                    }
                    
            except DexScreenerError:
                # Keep default values for this chunk on error
                logger.warning("dexscreener_batch_chunk_failed", chunk_size=len(chunk))
                raise
        
        return results
    
    async def get_pair_data(self, pair_address: str) -> dict:
        """Get DexScreener data for a specific pair."""
        logger.info("dexscreener_get_pair_data", pair_address=pair_address)
        
        path = f"/latest/dex/pairs/solana/{pair_address}"
        data = await self._make_request("GET", path)
        
        return data
    
    async def close(self) -> None:
        """Close the HTTP session."""
        if self._own_session and self._session and not self._session.closed:
            await self._session.close()
            logger.info("dexscreener_session_closed")
    
    async def health(self) -> Dict[str, Any]:
        """Get client health status."""
        return {
            "circuit_breaker": self._circuit_breaker.get_status(),
            "rate_limiter": self._rate_limiter.get_status(),
        }
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, _exc_type, _exc_val, _exc_tb):
        """Async context manager exit."""
        await self.close()
