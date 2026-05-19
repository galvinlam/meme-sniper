"""GeckoTerminal V2 client dedicated to hotlist market data."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

import aiohttp
import structlog
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config.manager import ConfigManager
from src.utils.health import CircuitBreaker, TokenBucket, HealthMonitor

logger = structlog.get_logger(__name__)


class GeckoTerminalError(Exception):
    """Raised when GeckoTerminal requests fail."""


class GeckoTerminalRateLimitError(GeckoTerminalError):
    """Raised when GeckoTerminal rate limits a request."""


class GeckoTerminalTransientError(GeckoTerminalError):
    """Raised for retryable GeckoTerminal failures."""


class GeckoTerminalClient:
    """Market-data client for GeckoTerminal V2."""

    BATCH_SIZE = 30
    _SHARED_RATE_LIMITERS: dict[str, TokenBucket] = {}
    _SHARED_REQUEST_LOCKS: dict[str, asyncio.Lock] = {}
    _SHARED_LAST_REQUEST_STARTED_AT: dict[str, float] = {}
    _SHARED_RATE_LIMIT_UNTIL: dict[str, float] = {}

    def __init__(
        self,
        config: ConfigManager,
        session: Optional[aiohttp.ClientSession] = None,
        proxy_url: Optional[str] = None,
        client_name: str = "geckoterminal",
        rpm: int = 12,
        min_interval_seconds: float = 6.0,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        rate_limit_cooldown_seconds: float = 15.0,
        health_monitor: Optional[HealthMonitor] = None,
    ):
        self._config = config
        self._session = session
        self._own_session = session is None
        self._health_monitor = health_monitor
        self._proxy_url = str(proxy_url or "").strip() or None
        self._client_name = client_name
        self._min_interval_seconds = min_interval_seconds
        self._shared_budget_key = self._build_shared_budget_key()
        self._circuit_breaker = CircuitBreaker(
            name=self._client_name,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
        self._rate_limit_cooldown_seconds = max(0.0, float(rate_limit_cooldown_seconds))
        if self._shared_budget_key not in self._SHARED_RATE_LIMITERS:
            self._SHARED_RATE_LIMITERS[self._shared_budget_key] = TokenBucket(
                name=self._shared_budget_key,
                rpm=rpm,
                burst=rpm,
            )
        if self._shared_budget_key not in self._SHARED_REQUEST_LOCKS:
            self._SHARED_REQUEST_LOCKS[self._shared_budget_key] = asyncio.Lock()
        self._rate_limiter = self._SHARED_RATE_LIMITERS[self._shared_budget_key]

    def _build_shared_budget_key(self) -> str:
        route = self._proxy_url or "direct"
        return f"geckoterminal:{route}"

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = None
            if self._proxy_url:
                try:
                    from aiohttp_socks import ProxyConnector
                except ImportError as exc:
                    raise GeckoTerminalError(
                        "aiohttp-socks is required for proxied GeckoTerminal access"
                    ) from exc
                connector = ProxyConnector.from_url(self._proxy_url)
            self._session = aiohttp.ClientSession(
                connector=connector,
                headers={
                    "Accept": "application/json",
                    # The runtime does not reliably decode Brotli; do not advertise br.
                    "Accept-Encoding": "gzip, deflate",
                    "User-Agent": "meme-hunter/0.1.0",
                },
                skip_auto_headers={"Accept-Encoding"},
            )
            self._own_session = True
        return self._session

    async def _get_base_url(self) -> str:
        base_url = await self._config.get("geckoterminal_base_url")
        if base_url:
            return base_url.rstrip("/")
        return "https://api.geckoterminal.com/api/v2"

    async def _get_network(self) -> str:
        return await self._config.get("geckoterminal_network", default="solana") or "solana"

    async def _wait_for_request_slot(self) -> None:
        lock = self._SHARED_REQUEST_LOCKS[self._shared_budget_key]
        async with lock:
            now = time.monotonic()
            last_started = self._SHARED_LAST_REQUEST_STARTED_AT.get(self._shared_budget_key, 0.0)
            elapsed = now - last_started
            if last_started and elapsed < self._min_interval_seconds:
                await asyncio.sleep(self._min_interval_seconds - elapsed)
            self._SHARED_LAST_REQUEST_STARTED_AT[self._shared_budget_key] = time.monotonic()

    async def _wait_for_rate_limit_cooldown(self) -> None:
        cooldown_until = self._SHARED_RATE_LIMIT_UNTIL.get(self._shared_budget_key, 0.0)
        now = time.monotonic()
        if cooldown_until > now:
            await asyncio.sleep(cooldown_until - now)

    def _mark_rate_limited(self) -> None:
        if self._rate_limit_cooldown_seconds <= 0.0:
            return
        until = time.monotonic() + self._rate_limit_cooldown_seconds
        self._SHARED_RATE_LIMIT_UNTIL[self._shared_budget_key] = max(
            until,
            self._SHARED_RATE_LIMIT_UNTIL.get(self._shared_budget_key, 0.0),
        )

    def _coerce_float(self, value: Any) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return 0.0
        return 0.0

    def _coerce_int(self, value: Any) -> int:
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

    def _id_suffix(self, raw_id: str) -> str:
        if not raw_id:
            return ""
        return raw_id.split("_", 1)[-1]

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((
            aiohttp.ClientError,
            asyncio.TimeoutError,
            GeckoTerminalTransientError,
        )),
        reraise=True,
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    async def _make_request(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not await self._circuit_breaker.can_execute():
            raise GeckoTerminalError("Circuit breaker is open")
        await self._wait_for_rate_limit_cooldown()
        if not await self._rate_limiter.wait_and_acquire(timeout=max(self._min_interval_seconds * 4.0, 12.0)):
            raise GeckoTerminalRateLimitError("Rate limit exceeded")

        await self._wait_for_request_slot()

        base_url = await self._get_base_url()
        url = urljoin(base_url + "/", path.lstrip("/"))
        session = await self._get_session()
        start_time = time.monotonic()
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as response:
                body = await response.text()
                latency_ms = (time.monotonic() - start_time) * 1000
                logger.info(
                    "geckoterminal_response",
                    url=url,
                    status=response.status,
                    latency_ms=round(latency_ms, 2),
                    shared_budget_key=self._shared_budget_key,
                )
                if response.status == 429:
                    await self._circuit_breaker.record_error("Rate limited (429)")
                    self._mark_rate_limited()
                    if self._health_monitor:
                        self._health_monitor.record_failure(self._client_name, "Rate limited (429)")
                    raise GeckoTerminalRateLimitError(body)
                if response.status >= 500:
                    await self._circuit_breaker.record_error(f"Server error {response.status}")
                    raise GeckoTerminalTransientError(body)
                if response.status >= 400:
                    await self._circuit_breaker.record_error(f"Client error {response.status}")
                    raise GeckoTerminalError(body)
                data = await response.json()
                await self._circuit_breaker.record_success()
                if self._health_monitor:
                    self._health_monitor.record_success(self._client_name)
                return data
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            await self._circuit_breaker.record_error(str(e))
            if self._health_monitor:
                self._health_monitor.record_failure(self._client_name, str(e))
            raise

    async def batch_get_token_data(self, mints: List[str]) -> Dict[str, dict]:
        results = {
            mint: {
                "liq_usd": 0.0,
                "liq_known": False,
                "token_name": "",
                "token_symbol": "",
                "price_usd": 0.0,
                "pairs": [],
                "price_change_m5": 0.0,
                "price_change_m15": 0.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "m5_buyers": None,
                "m5_sellers": None,
                "volume_m5": 0.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
            }
            for mint in mints
        }
        if not mints:
            return results

        network = await self._get_network()
        chunks = [mints[i:i + self.BATCH_SIZE] for i in range(0, len(mints), self.BATCH_SIZE)]
        for chunk in chunks:
            payload = await self._make_request(
                f"/networks/{network}/tokens/multi/{','.join(chunk)}",
                params={"include": "top_pools"},
            )
            included_pools = {
                item.get("id"): item
                for item in payload.get("included", []) or []
                if item.get("type") == "pool"
            }
            for item in payload.get("data", []) or []:
                attrs = item.get("attributes") or {}
                relationships = item.get("relationships") or {}
                mint = attrs.get("address") or self._id_suffix(item.get("id", ""))
                if mint not in results:
                    continue
                results[mint]["token_name"] = str(attrs.get("name") or "").strip()
                results[mint]["token_symbol"] = str(attrs.get("symbol") or "").strip()

                liq_usd = attrs.get("total_reserve_in_usd")
                if liq_usd is not None:
                    results[mint]["liq_usd"] = self._coerce_float(liq_usd)
                    results[mint]["liq_known"] = True

                top_pools = ((relationships.get("top_pools") or {}).get("data") or [])
                if not top_pools:
                    continue
                pool_ref = top_pools[0]
                pool_item = included_pools.get(pool_ref.get("id"))
                if not pool_item:
                    continue
                pool_attrs = pool_item.get("attributes") or {}
                txns_m5 = (pool_attrs.get("transactions") or {}).get("m5", {})
                pool_address = pool_attrs.get("address") or self._id_suffix(pool_item.get("id", ""))

                results[mint]["pairs"] = [{
                    "pairAddress": pool_address,
                    "dexId": "geckoterminal",
                    "liquidity": {"usd": pool_attrs.get("reserve_in_usd")},
                }]
                results[mint]["price_usd"] = self._coerce_float(
                    pool_attrs.get("base_token_price_usd")
                )
                results[mint]["price_change_m5"] = self._coerce_float(
                    (pool_attrs.get("price_change_percentage") or {}).get("m5")
                )
                results[mint]["price_change_m15"] = self._coerce_float(
                    (pool_attrs.get("price_change_percentage") or {}).get("m15")
                )
                results[mint]["volume_m5"] = self._coerce_float(
                    (pool_attrs.get("volume_usd") or {}).get("m5")
                )
                results[mint]["volume_m15"] = self._coerce_float(
                    (pool_attrs.get("volume_usd") or {}).get("m15")
                )
                results[mint]["volume_m30"] = self._coerce_float(
                    (pool_attrs.get("volume_usd") or {}).get("m30")
                )
                results[mint]["m5_buys"] = self._coerce_int(txns_m5.get("buys"))
                results[mint]["m5_sells"] = self._coerce_int(txns_m5.get("sells"))
                raw_m5_buyers = txns_m5.get("buyers")
                raw_m5_sellers = txns_m5.get("sellers")
                results[mint]["m5_buyers"] = (
                    self._coerce_int(raw_m5_buyers) if raw_m5_buyers is not None else None
                )
                results[mint]["m5_sellers"] = (
                    self._coerce_int(raw_m5_sellers) if raw_m5_sellers is not None else None
                )
                reserve_in_usd = pool_attrs.get("reserve_in_usd")
                if reserve_in_usd is not None:
                    results[mint]["liq_usd"] = self._coerce_float(reserve_in_usd)
                    results[mint]["liq_known"] = True

        return results

    async def close(self) -> None:
        if self._own_session and self._session and not self._session.closed:
            await self._session.close()
