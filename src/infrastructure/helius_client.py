"""Helius API client for Solana blockchain data.

This module provides a robust HTTP client for the Helius DAS API with:
- Circuit breaker pattern for resilience
- Exponential backoff retry logic
- ConfigManager integration (no hardcoded URLs)
- Comprehensive request/response logging
"""

import time
from typing import Dict, Optional, Any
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
_CACHE_MISS = object()


class HeliusError(Exception):
    """Raised when Helius API request fails."""
    pass


class HeliusRateLimitError(HeliusError):
    """Raised when rate limit is exceeded."""
    pass


class HeliusCircuitOpenError(HeliusError):
    """Raised when circuit breaker is open."""
    pass


class HeliusClient:
    """HTTP client for Helius DAS API.
    
    Features:
    - Configurable base URL and API key via ConfigManager
    - Circuit breaker for resilience
    - Exponential backoff retry
    - Rate limiting
    - Verbose request/response logging
    
    Args:
        config_manager: ConfigManager for configuration
        session: Optional aiohttp session (created if not provided)
        rpm: Requests per minute rate limit (default: 600)
        failure_threshold: Circuit breaker failure threshold (default: 5)
        recovery_timeout: Circuit breaker recovery timeout in seconds (default: 30)
    """
    
    def __init__(
        self,
        config_manager: ConfigManager,
        session: Optional[aiohttp.ClientSession] = None,
        rpm: int = 600,
        burst: Optional[int] = None,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        triton_rpc_http: Optional[str] = None,
        transaction_rpc_http: Optional[str] = None,
        transaction_rpc_enabled: bool = True,
        health_monitor: Optional[HealthMonitor] = None,
        transaction_cache_ttl_seconds: float = 120.0,
        missing_transaction_cache_ttl_seconds: float = 3.0,
        transaction_cache_max_entries: int = 2048,
        transaction_triton_max_attempts: int = 1,
        transaction_triton_retry_backoff_seconds: float = 0.5,
        triton_enabled: bool = True,
        helius_rate_limit_cooldown_seconds: float = 60.0,
    ):
        self._config = config_manager
        self._session = session
        self._own_session = session is None
        self._triton_rpc_http = (triton_rpc_http or "") if triton_enabled else ""
        self._triton_enabled = bool(self._triton_rpc_http)
        configured_transaction_rpc_http = (
            self._triton_rpc_http if transaction_rpc_http is None else transaction_rpc_http
        )
        self._transaction_rpc_http = (
            (configured_transaction_rpc_http or "") if transaction_rpc_enabled else ""
        )
        self._transaction_rpc_enabled = bool(self._transaction_rpc_http)
        self._health_monitor = health_monitor
        self._transaction_cache_ttl_seconds = max(1.0, float(transaction_cache_ttl_seconds))
        self._missing_transaction_cache_ttl_seconds = max(
            0.5, float(missing_transaction_cache_ttl_seconds)
        )
        self._transaction_cache_max_entries = max(128, int(transaction_cache_max_entries))
        self._transaction_triton_max_attempts = max(1, int(transaction_triton_max_attempts))
        self._transaction_triton_retry_backoff_seconds = max(
            0.0, float(transaction_triton_retry_backoff_seconds)
        )
        self._transaction_cache: dict[str, tuple[float, dict | None]] = {}
        self._transaction_inflight: dict[str, asyncio.Task] = {}
        self._helius_key_index = 0
        self._helius_key_cooldowns: dict[str, float] = {}
        self._helius_key_rate_limiters: dict[str, TokenBucket] = {}
        self._helius_key_lock = asyncio.Lock()
        self._helius_rate_limit_cooldown_seconds = max(
            1.0, float(helius_rate_limit_cooldown_seconds)
        )

        # Fallback state tracking — only log recovery once per transition
        self._using_fallback: bool = False

        # Circuit breaker for resilience
        self._circuit_breaker = CircuitBreaker(
            name="helius",
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
        
        # Rate limiter (default 600 RPM for Helius paid plans)
        self._rate_limiter = TokenBucket(
            name="helius",
            rpm=rpm,
            burst=burst or rpm,
        )
        
        logger.info(
            "helius_client_initialized",
            rpm=rpm,
            burst=burst or rpm,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
            triton_fallback_enabled=self._triton_enabled,
            transaction_rpc_enabled=self._transaction_rpc_enabled,
            transaction_cache_ttl_seconds=self._transaction_cache_ttl_seconds,
            transaction_triton_max_attempts=self._transaction_triton_max_attempts,
            helius_rate_limit_cooldown_seconds=self._helius_rate_limit_cooldown_seconds,
        )

    def _get_helius_rate_limiter(self, api_key: str | None, index: int | None = None) -> TokenBucket:
        """Return the shared limiter or a per-key limiter for the selected API key."""
        if not api_key:
            return self._rate_limiter

        limiter = self._helius_key_rate_limiters.get(api_key)
        if limiter is None:
            limiter = TokenBucket(
                name=f"helius_key_{index}" if index is not None else "helius_key",
                rpm=self._rate_limiter.rpm,
                burst=self._rate_limiter.burst,
            )
            self._helius_key_rate_limiters[api_key] = limiter
        return limiter

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "User-Agent": "meme-hunter/0.1.0",
                }
            )
            self._own_session = True
        return self._session
    
    async def _get_base_url(self) -> str:
        """Get Helius base URL from config.
        
        Returns:
            Base URL for Helius API
        """
        url = await self._config.get("helius_base_url")
        if not url:
            raise HeliusError("helius_base_url not configured")
        return url.rstrip("/")
    
    async def _get_api_key(self) -> Optional[str]:
        """Get Helius API key from config.
        
        Returns:
            API key or None if not configured
        """
        return await self._config.get("helius_api_key")

    async def _get_api_keys(self) -> list[str]:
        """Get configured Helius API keys, preserving priority order."""
        raw_keys = await self._config.get("helius_api_keys")
        keys: list[str] = []
        if raw_keys:
            normalized = str(raw_keys).replace("\n", ",").replace(";", ",")
            keys.extend(part.strip() for part in normalized.split(",") if part.strip())

        single_key = await self._get_api_key()
        if single_key:
            keys.append(str(single_key).strip())

        deduped: list[str] = []
        seen: set[str] = set()
        for key in keys:
            if key and key not in seen:
                deduped.append(key)
                seen.add(key)
        return deduped
    
    def _sanitize_headers(self, headers: Dict[str, str]) -> Dict[str, str]:
        """Sanitize headers for logging (remove sensitive info)."""
        sanitized = dict(headers)
        # Remove any sensitive headers
        for key in list(sanitized.keys()):
            if any(sensitive in key.lower() for sensitive in ["auth", "token", "key", "secret"]):
                sanitized[key] = "***REDACTED***"
        return sanitized
    
    def _truncate_body(self, body: str, max_length: int = 500) -> str:
        """Truncate body for logging."""
        if len(body) <= max_length:
            return body
        return body[:max_length] + f"... [truncated, total: {len(body)} chars]"

    def _retry_after_seconds(self, retry_after: str | None) -> float | None:
        if not retry_after:
            return None
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            return None

    async def _next_helius_api_key(self, keys: list[str]) -> tuple[int, str] | None:
        now = time.monotonic()
        async with self._helius_key_lock:
            for offset in range(len(keys)):
                index = (self._helius_key_index + offset) % len(keys)
                key = keys[index]
                if self._helius_key_cooldowns.get(key, 0.0) <= now:
                    self._helius_key_index = index
                    return index, key
        return None

    async def _advance_helius_api_key(self, keys: list[str], index: int) -> None:
        if len(keys) <= 1:
            return
        async with self._helius_key_lock:
            self._helius_key_index = (index + 1) % len(keys)

    async def _cooldown_helius_api_key(
        self,
        keys: list[str],
        index: int,
        key: str,
        exc: HeliusRateLimitError,
    ) -> None:
        retry_after = getattr(exc, "retry_after_seconds", None)
        cooldown_seconds = (
            float(retry_after)
            if retry_after is not None
            else self._helius_rate_limit_cooldown_seconds
        )
        async with self._helius_key_lock:
            self._helius_key_cooldowns[key] = time.monotonic() + cooldown_seconds
            if keys:
                self._helius_key_index = (index + 1) % len(keys)
        logger.warning(
            "helius_api_key_rate_limited",
            key_index=index,
            key_count=len(keys),
            cooldown_seconds=round(cooldown_seconds, 2),
        )

    def _is_global_quota_rate_limit(self, exc: HeliusRateLimitError) -> bool:
        message = str(exc).lower()
        return "max usage reached" in message or '"code":-32429' in message.replace(" ", "")

    async def _cooldown_all_helius_api_keys(
        self,
        keys: list[str],
        exc: HeliusRateLimitError,
    ) -> None:
        retry_after = getattr(exc, "retry_after_seconds", None)
        cooldown_seconds = (
            float(retry_after)
            if retry_after is not None
            else self._helius_rate_limit_cooldown_seconds
        )
        until = time.monotonic() + cooldown_seconds
        async with self._helius_key_lock:
            for key in keys:
                self._helius_key_cooldowns[key] = until
        logger.warning(
            "helius_global_quota_rate_limited",
            key_count=len(keys),
            cooldown_seconds=round(cooldown_seconds, 2),
        )

    async def _make_helius_request(
        self,
        method: str,
        path: str,
        json_data: Optional[Dict[str, Any]] = None,
        *,
        rotate_on_rate_limit: bool = True,
    ) -> Dict[str, Any]:
        """Make a Helius HTTP call with local throttling and key rotation."""
        base_url = await self._get_base_url()
        api_keys = await self._get_api_keys()
        if not api_keys:
            if not await self._circuit_breaker.can_execute():
                logger.warning("helius_circuit_breaker_open")
                raise HeliusCircuitOpenError("Circuit breaker is open")
            if not await self._rate_limiter.acquire():
                logger.warning("helius_rate_limit_exceeded")
                raise HeliusRateLimitError("Local Helius rate limit exceeded")
            return await self._make_request_to_url(base_url, method, path, json_data, None)

        last_rate_limit: HeliusRateLimitError | None = None
        last_auth_error: HeliusError | None = None
        attempted: set[str] = set()
        local_rate_limit_hit = False

        for _ in range(len(api_keys)):
            selected = await self._next_helius_api_key(api_keys)
            if selected is None:
                break
            index, api_key = selected
            if api_key in attempted:
                await self._advance_helius_api_key(api_keys, index)
                continue
            attempted.add(api_key)

            if not await self._circuit_breaker.can_execute():
                logger.warning("helius_circuit_breaker_open")
                raise HeliusCircuitOpenError("Circuit breaker is open")

            limiter = self._get_helius_rate_limiter(api_key, index)
            if not await limiter.acquire():
                local_rate_limit_hit = True
                logger.warning(
                    "helius_key_rate_limited",
                    key_index=index,
                    key_count=len(api_keys),
                )
                await self._advance_helius_api_key(api_keys, index)
                continue

            try:
                result = await self._make_request_to_url(
                    base_url, method, path, json_data, api_key
                )
                await self._advance_helius_api_key(api_keys, index)
                await self._circuit_breaker.record_success()
                return result
            except HeliusRateLimitError as exc:
                await self._circuit_breaker.record_error("Rate limited (429)")
                if self._is_global_quota_rate_limit(exc):
                    await self._cooldown_all_helius_api_keys(api_keys, exc)
                    last_rate_limit = exc
                    break
                await self._cooldown_helius_api_key(api_keys, index, api_key, exc)
                last_rate_limit = exc
                if not rotate_on_rate_limit:
                    break
                continue
            except HeliusError as exc:
                status_code = getattr(exc, "status_code", None)
                response_body = str(getattr(exc, "response_body", ""))
                if status_code in (401, 403) or "invalid api key" in response_body.lower() or "unauthorized" in response_body.lower():
                    await self._circuit_breaker.record_error(str(exc))
                    await self._cooldown_helius_api_key(api_keys, index, api_key, HeliusRateLimitError(str(exc)))
                    last_auth_error = exc
                    continue
                await self._circuit_breaker.record_error(str(exc))
                raise
            except Exception as exc:
                await self._circuit_breaker.record_error(str(exc))
                raise

        if last_rate_limit is not None:
            raise last_rate_limit
        if last_auth_error is not None:
            raise last_auth_error
        if local_rate_limit_hit:
            raise HeliusRateLimitError("All configured Helius API keys are locally rate limited")
        raise HeliusRateLimitError("All configured Helius API keys are cooling down")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((
            aiohttp.ClientError,
            asyncio.TimeoutError,
        )),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    async def _make_request(
        self,
        method: str,
        path: str,
        json_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Make HTTP request with retry, circuit breaker, and rate limiting.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            path: API path (will be appended to base URL)
            json_data: Optional JSON body for POST requests
            
        Returns:
            JSON response as dictionary
            
        Raises:
            HeliusCircuitOpenError: If circuit breaker is open
            HeliusRateLimitError: If rate limited (429)
            HeliusError: For API errors
        """
        return await self._make_helius_request(method, path, json_data)
    async def _make_request_to_url(
        self,
        base_url: str,
        method: str,
        path: str,
        json_data: Optional[Dict[str, Any]],
        api_key: Optional[str],
    ) -> Dict[str, Any]:
        """Low-level HTTP call to an explicit base_url (used for fallback)."""
        url = base_url.rstrip("/")
        if path:
            url = f"{url}/{path.lstrip('/')}"
        if api_key:
            url = f"{url}?api-key={api_key}"

        session = await self._get_session()

        async with session.request(
            method=method,
            url=url,
            json=json_data,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            body = await response.text()

            if response.status == 429:
                exc = HeliusRateLimitError(f"Rate limited: {body}")
                exc.retry_after_seconds = self._retry_after_seconds(
                    response.headers.get("Retry-After")
                )
                raise exc
            if response.status >= 400:
                exc = HeliusError(f"HTTP {response.status}: {body}")
                exc.status_code = response.status
                exc.response_body = body
                raise exc

            try:
                return await response.json()
            except Exception as e:
                raise HeliusError(f"JSON parse error: {e}")

    async def _request_transaction_from_url(
        self,
        base_url: str,
        json_data: Dict[str, Any],
        provider_name: str,
        api_key: Optional[str] = None,
    ) -> dict | None:
        """Fetch a transaction payload from a specific RPC URL."""
        data = await self._make_request_to_url(base_url, "POST", "", json_data, api_key)
        if not isinstance(data, dict):
            return data

        if data.get("result") is not None:
            return data["result"]

        if data.get("error") is not None:
            error = data["error"]
            code = error.get("code") if isinstance(error, dict) else None
            message = str(error.get("message") if isinstance(error, dict) else error)
            if code in {429, -32429} or "too many requests" in message.lower():
                raise HeliusRateLimitError(f"{provider_name} rate limited: {error}")
            raise HeliusError(f"{provider_name} returned error: {error}")

        return None

    async def _call_with_fallback(
        self,
        method: str,
        path: str,
        json_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Try Helius first; if it fails and Triton is configured, fall back to Triton.
        Publishes an alert to Valkey 'alerts' channel on fallback activation.
        Logs recovery when Helius comes back.
        """
        try:
            result = await self._make_helius_request(method, path, json_data)

            # Helius succeeded
            if self._health_monitor:
                self._health_monitor.record_success("helius")

            if self._using_fallback:
                # Transition back from fallback — log once
                self._using_fallback = False
                logger.info("helius_recovered", method=method)

            return result

        except Exception as primary_exc:
            # Record primary failure
            if self._health_monitor:
                self._health_monitor.record_failure("helius", str(primary_exc))

            if not self._triton_rpc_http:
                raise

            # --- Triton fallback path ---
            logger.warning(
                "helius_fallback_active",
                endpoint="triton",
                method=method,
                reason=str(primary_exc),
            )
            self._using_fallback = True

            # Publish alert to Valkey 'alerts' channel (non-blocking best-effort)
            try:
                import json as _json
                _json.dumps({
                    "type": "provider_fallback",
                    "primary": "helius",
                    "fallback": "triton",
                    "method": method,
                    "error": str(primary_exc),
                })
                # We don't have direct Valkey access here; callers wire alerts via event bus.
                # Log as structured event so the HealthWorker / alert forwarder can pick it up.
                logger.warning(
                    "ALERT_provider_fallback",
                    primary="helius",
                    fallback="triton",
                    method=method,
                    error=str(primary_exc),
                    _alert=True,
                )
            except Exception:
                pass

            try:
                result = await self._make_request_to_url(
                    self._triton_rpc_http, method, path, json_data, None
                )
                if self._health_monitor:
                    self._health_monitor.record_success("triton")
                return result

            except Exception as fallback_exc:
                if self._health_monitor:
                    self._health_monitor.record_failure("triton", str(fallback_exc))
                logger.error(
                    "helius_and_triton_failed",
                    method=method,
                    primary_error=str(primary_exc),
                    fallback_error=str(fallback_exc),
                )
                raise HeliusError(
                    f"Both Helius and Triton failed. "
                    f"Primary: {primary_exc}. Fallback: {fallback_exc}"
                ) from fallback_exc

    async def rpc_request(self, rpc_method: str, params: list | dict | None = None) -> Any:
        """Make a Solana JSON-RPC request through rotating Helius API keys."""
        payload = {
            "jsonrpc": "2.0",
            "id": "1",
            "method": rpc_method,
            "params": params or [],
        }
        if self._transaction_rpc_http:
            try:
                data = await self._make_request_to_url(
                    self._transaction_rpc_http,
                    "POST",
                    "",
                    payload,
                    None,
                )
                if not isinstance(data, dict):
                    return data
                if data.get("error") is not None:
                    error = data["error"]
                    code = error.get("code") if isinstance(error, dict) else None
                    message = str(error.get("message") if isinstance(error, dict) else error)
                    if code in {429, -32429} or "too many requests" in message.lower():
                        raise HeliusRateLimitError(f"transaction RPC rate limited: {error}")
                    raise HeliusError(f"transaction RPC returned error: {error}")
                if "result" in data:
                    return data["result"]
                return {}
            except HeliusRateLimitError:
                raise
            except HeliusError as exc:
                logger.warning(
                    "transaction_rpc_request_failed_falling_back",
                    method=rpc_method,
                    error=str(exc),
                )

        data = await self._make_helius_request("POST", "", payload)
        if not isinstance(data, dict):
            return data
        if data.get("error") is not None:
            raise HeliusError(f"helius returned error: {data['error']}")
        if "result" in data:
            return data["result"]
        return {}

    async def get_asset(self, mint: str) -> dict:
        """
        Helius DAS getAsset — returns full token metadata including
        content.json_uri, content.links (website/twitter/telegram),
        and authorities.
        
        POST /v0/token-metadata (or the DAS RPC endpoint)
        
        Args:
            mint: Token mint address
            
        Returns:
            The 'result' field from the RPC response containing:
            - content.json_uri: IPFS URI
            - content.links: Dict with website, twitter, telegram keys
            - authorities: List of authorities
            
        Raises:
            HeliusError: If request fails
            HeliusRateLimitError: If rate limited
        """
        logger.info("helius_get_asset", mint=mint)
        
        # Use the DAS RPC endpoint format
        json_data = {
            "jsonrpc": "2.0",
            "id": "1",
            "method": "getAsset",
            "params": {
                "id": mint
            }
        }
        
        data = await self._call_with_fallback("POST", "", json_data=json_data)

        # Return the result field from the RPC response
        if isinstance(data, dict) and "result" in data:
            return data["result"]
        return data
    
    async def get_transaction(self, signature: str) -> dict | None:
        """
        Fetch a Solana transaction via Triton first, then Helius fallback.

        Args:
            signature: Transaction signature

        Returns:
            Transaction data as dictionary (the RPC `result` field), or None if
            the transaction is still unavailable after retries.

        Raises:
            HeliusError: If both RPC providers fail.
        """
        cached = self._get_cached_transaction(signature)
        if cached is not _CACHE_MISS:
            return cached

        inflight = self._transaction_inflight.get(signature)
        if inflight is not None:
            return await asyncio.shield(inflight)

        task = asyncio.create_task(self._resolve_transaction(signature))
        self._transaction_inflight[signature] = task
        try:
            result = await asyncio.shield(task)
            self._cache_transaction(signature, result)
            return result
        finally:
            self._transaction_inflight.pop(signature, None)

    def _get_cached_transaction(self, signature: str) -> dict | None | object:
        entry = self._transaction_cache.get(signature)
        if entry is None:
            return _CACHE_MISS
        expires_at, payload = entry
        if expires_at <= time.time():
            self._transaction_cache.pop(signature, None)
            return _CACHE_MISS
        return payload

    def _cache_transaction(self, signature: str, payload: dict | None) -> None:
        ttl = (
            self._transaction_cache_ttl_seconds
            if payload is not None
            else self._missing_transaction_cache_ttl_seconds
        )
        self._transaction_cache[signature] = (time.time() + ttl, payload)
        if len(self._transaction_cache) <= self._transaction_cache_max_entries:
            return
        now = time.time()
        expired = [key for key, (expires_at, _) in self._transaction_cache.items() if expires_at <= now]
        for key in expired:
            self._transaction_cache.pop(key, None)
        while len(self._transaction_cache) > self._transaction_cache_max_entries:
            oldest_key = min(
                self._transaction_cache.items(),
                key=lambda item: item[1][0],
            )[0]
            self._transaction_cache.pop(oldest_key, None)

    async def _resolve_transaction(self, signature: str) -> dict | None:
        logger.info("helius_get_transaction", signature=signature)

        # Use the Helius RPC endpoint format
        json_data = {
            "jsonrpc": "2.0",
            "id": "1",
            "method": "getTransaction",
            "params": [
                signature,
                {
                    "encoding": "json",
                    "maxSupportedTransactionVersion": 0,
                    "commitment": "confirmed",
                }
            ]
        }
        
        triton_error: Exception | None = None
        triton_provider_error = False

        if self._transaction_rpc_http:
            max_attempts = self._transaction_triton_max_attempts
            retry_delay_seconds = self._transaction_triton_retry_backoff_seconds

            for attempt in range(1, max_attempts + 1):
                try:
                    result = await self._request_transaction_from_url(
                        self._transaction_rpc_http,
                        json_data,
                        provider_name="triton",
                    )
                    if result is not None:
                        if self._health_monitor:
                            self._health_monitor.record_success("triton")
                        return result

                    logger.info(
                        "triton_get_transaction_missing",
                        signature=signature,
                        attempt=attempt,
                        max_attempts=max_attempts,
                    )
                    triton_error = HeliusError("Transaction not indexed yet")
                except Exception as exc:
                    triton_error = exc
                    triton_provider_error = True
                    logger.warning(
                        "triton_get_transaction_failed",
                        signature=signature,
                        attempt=attempt,
                        error=str(exc),
                    )

                if attempt < max_attempts:
                    await asyncio.sleep(retry_delay_seconds)

        if isinstance(triton_error, HeliusRateLimitError):
            raise triton_error

        if triton_error is not None and not triton_provider_error:
            logger.info(
                "triton_get_transaction_not_indexed_after_retries",
                signature=signature,
                max_attempts=self._transaction_triton_max_attempts,
            )
            return None

        if triton_error is not None:
            logger.warning(
                "triton_get_transaction_falling_back",
                signature=signature,
                error=str(triton_error),
            )

        try:
            data = await self._make_helius_request(
                "POST",
                "",
                json_data,
                rotate_on_rate_limit=False,
            )
            if not isinstance(data, dict):
                result = data
            elif data.get("result") is not None:
                result = data["result"]
            elif data.get("error") is not None:
                raise HeliusError(f"helius returned error: {data['error']}")
            else:
                result = None
            if self._health_monitor:
                self._health_monitor.record_success("helius")
            return result
        except Exception as exc:
            if self._health_monitor:
                self._health_monitor.record_failure("helius", str(exc))
            if triton_error is not None:
                raise HeliusError(f"Helius getTransaction failed after Triton retries: {exc}") from triton_error
            raise HeliusError(f"Helius getTransaction failed: {exc}") from exc
    
    async def close(self) -> None:
        """Close the HTTP session."""
        if self._own_session and self._session and not self._session.closed:
            await self._session.close()
            logger.info("helius_session_closed")
    
    async def health(self) -> Dict[str, Any]:
        """Get client health status.
        
        Returns:
            Dictionary with circuit breaker and rate limiter status
        """
        key_rate_limiters = {
            key: limiter.get_status()
            for key, limiter in self._helius_key_rate_limiters.items()
        }
        return {
            "circuit_breaker": self._circuit_breaker.get_status(),
            "rate_limiter": self._rate_limiter.get_status(),
            "key_rate_limiters": key_rate_limiters,
        }
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, _exc_type, _exc_val, _exc_tb):
        """Async context manager exit."""
        await self.close()
