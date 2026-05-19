"""meme-hunter: Health tracking, circuit breaker, and rate limiting."""

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, rejecting requests
    HALF_OPEN = "half_open"  # Testing if recovered


@dataclass
class HealthRecord:
    """Structured health record for a client."""
    latency_ms: float = 0.0
    success_count: int = 0
    error_count: int = 0
    last_error: str | None = None
    last_success_time: float | None = None
    last_error_time: float | None = None
    consecutive_errors: int = 0
    consecutive_successes: int = 0
    recent_events: deque[tuple[float, bool]] = field(default_factory=deque)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "latency_ms": round(self.latency_ms, 2),
            "success_count": self.success_count,
            "error_count": self.error_count,
            "last_error": self.last_error,
            "last_success_time": self.last_success_time,
            "last_error_time": self.last_error_time,
            "consecutive_errors": self.consecutive_errors,
            "consecutive_successes": self.consecutive_successes,
        }


class CircuitBreaker:
    """Circuit breaker pattern implementation."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 3,
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        
        self._state = CircuitState.CLOSED
        self._last_failure_time: float | None = None
        self._half_open_calls = 0
        self._lock = asyncio.Lock()
        
        logger.info(
            "circuit_breaker_initialized",
            name=name,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )

    @property
    def state(self) -> CircuitState:
        """Get current circuit state."""
        return self._state

    async def record_success(self) -> None:
        """Record a successful call."""
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_calls += 1
                if self._half_open_calls >= self.half_open_max_calls:
                    await self._close_circuit()
                    logger.info("circuit_breaker_closed", name=self.name)
            elif self._state == CircuitState.OPEN:
                # Check if we should transition to half-open
                if self._can_attempt_reset():
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_calls = 1
                    logger.info("circuit_breaker_half_open", name=self.name)

    async def record_error(self, error: str | Exception | None = None) -> None:
        """Record a failed call."""
        async with self._lock:
            error_msg = str(error) if error else None
            
            if self._state == CircuitState.HALF_OPEN:
                await self._open_circuit(error_msg)
            elif self._state == CircuitState.CLOSED:
                # In closed state, we don't track individual errors here
                # The health tracker handles that
                pass

    async def can_execute(self) -> bool:
        """Check if a call is allowed through the circuit breaker."""
        async with self._lock:
            if self._state == CircuitState.CLOSED:
                return True
            elif self._state == CircuitState.OPEN:
                if self._can_attempt_reset():
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_calls = 0
                    logger.info("circuit_breaker_half_open", name=self.name)
                    return True
                return False
            else:  # HALF_OPEN
                if self._half_open_calls < self.half_open_max_calls:
                    return True
                return False

    async def _open_circuit(self, error_msg: str | None = None) -> None:
        """Open the circuit (fail-fast mode)."""
        self._state = CircuitState.OPEN
        self._last_failure_time = time.monotonic()
        self._half_open_calls = 0
        logger.warning(
            "circuit_breaker_opened",
            name=self.name,
            error=error_msg,
            recovery_timeout=self.recovery_timeout,
        )

    async def _close_circuit(self) -> None:
        """Close the circuit (normal operation)."""
        self._state = CircuitState.CLOSED
        self._last_failure_time = None
        self._half_open_calls = 0

    def _can_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt recovery."""
        if self._last_failure_time is None:
            return True
        return (time.monotonic() - self._last_failure_time) >= self.recovery_timeout

    def get_status(self) -> dict[str, Any]:
        """Get circuit breaker status."""
        return {
            "name": self.name,
            "state": self._state.value,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout": self.recovery_timeout,
            "last_failure_time": self._last_failure_time,
            "time_until_retry": (
                max(0, self.recovery_timeout - (time.monotonic() - self._last_failure_time))
                if self._last_failure_time and self._state == CircuitState.OPEN
                else 0
            ),
        }


class HealthTracker:
    """Per-client health tracking with circuit breaker integration."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ):
        self.name = name
        self._record = HealthRecord()
        self._circuit_breaker = CircuitBreaker(
            name=name,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
        self._lock = asyncio.Lock()

    async def record_success(self, latency_ms: float = 0.0) -> None:
        """Record a successful operation."""
        async with self._lock:
            now = time.monotonic()
            self._record.success_count += 1
            self._record.consecutive_successes += 1
            self._record.consecutive_errors = 0
            self._record.latency_ms = latency_ms
            self._record.last_success_time = now
            self._record.recent_events.append((now, True))
            self._prune_recent_events(now)
        
        await self._circuit_breaker.record_success()
        
        logger.debug(
            "health_record_success",
            name=self.name,
            latency_ms=round(latency_ms, 2),
        )

    async def record_error(self, error: str | Exception, latency_ms: float = 0.0) -> None:
        """Record a failed operation."""
        error_msg = str(error)
        
        async with self._lock:
            now = time.monotonic()
            self._record.error_count += 1
            self._record.consecutive_errors += 1
            self._record.consecutive_successes = 0
            self._record.latency_ms = latency_ms
            self._record.last_error = error_msg
            self._record.last_error_time = now
            self._record.recent_events.append((now, False))
            self._prune_recent_events(now)
        
        await self._circuit_breaker.record_error(error)
        
        # Check if we should open the circuit
        if self._record.consecutive_errors >= self._circuit_breaker.failure_threshold:
            if self._circuit_breaker.state == CircuitState.CLOSED:
                await self._circuit_breaker._open_circuit(error_msg)
                logger.warning(
                    "health_threshold_exceeded",
                    name=self.name,
                    consecutive_errors=self._record.consecutive_errors,
                )

    def get_status(self) -> dict[str, Any]:
        """Get detailed health status."""
        return {
            "name": self.name,
            "health": self._record.to_dict(),
            "circuit_breaker": self._circuit_breaker.get_status(),
            "is_healthy": self.is_healthy(),
        }

    def is_healthy(self) -> bool:
        """Check if the client is healthy (circuit closed)."""
        return self._circuit_breaker.state == CircuitState.CLOSED

    async def can_execute(self) -> bool:
        """Check if operations are allowed (circuit not open)."""
        return await self._circuit_breaker.can_execute()

    def rolling_stats(self, window_seconds: float) -> dict[str, float | int]:
        now = time.monotonic()
        self._prune_recent_events(now)
        cutoff = now - window_seconds
        successes = 0
        failures = 0
        for ts, ok in self._record.recent_events:
            if ts < cutoff:
                continue
            if ok:
                successes += 1
            else:
                failures += 1
        total = successes + failures
        error_rate = round((failures / total * 100), 1) if total > 0 else 0.0
        return {
            "successes": successes,
            "failures": failures,
            "total": total,
            "error_rate_pct": error_rate,
        }

    def _prune_recent_events(self, now: float) -> None:
        cutoff = now - 900.0
        while self._record.recent_events and self._record.recent_events[0][0] < cutoff:
            self._record.recent_events.popleft()


class TokenBucket:
    """Token bucket rate limiter."""

    def __init__(
        self,
        name: str,
        rpm: int = 60,  # Requests per minute
        burst: int | None = None,  # Maximum burst size
    ):
        self.name = name
        self.rpm = rpm
        self.burst = burst or rpm
        
        self._tokens = float(self.burst)
        self._last_update = time.monotonic()
        self._lock = asyncio.Lock()
        
        # Calculate tokens per second
        self._tokens_per_second = rpm / 60.0
        
        logger.info(
            "token_bucket_initialized",
            name=name,
            rpm=rpm,
            burst=self.burst,
        )

    async def acquire(self, tokens: float = 1.0) -> bool:
        """Acquire tokens from the bucket. Returns True if acquired."""
        async with self._lock:
            self._refill()
            
            if self._tokens >= tokens:
                self._tokens -= tokens
                logger.debug(
                    "token_bucket_acquired",
                    name=self.name,
                    tokens=tokens,
                    remaining=self._tokens,
                )
                return True
            
            logger.debug(
                "token_bucket_denied",
                name=self.name,
                requested=tokens,
                available=self._tokens,
            )
            return False

    async def wait_and_acquire(self, tokens: float = 1.0, timeout: float | None = None) -> bool:
        """Wait until tokens are available and acquire them."""
        start_time = time.monotonic()
        
        while True:
            if await self.acquire(tokens):
                return True
            
            # Calculate wait time
            async with self._lock:
                tokens_needed = tokens - self._tokens
                wait_time = tokens_needed / self._tokens_per_second
            
            if timeout is not None:
                elapsed = time.monotonic() - start_time
                if elapsed + wait_time > timeout:
                    return False
            
            await asyncio.sleep(min(wait_time, 0.1))  # Short sleep to check again

    def is_rate_limited(self) -> bool:
        """Check if currently rate limited (no tokens available)."""
        self._refill()
        return self._tokens < 1.0

    def _refill(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.monotonic()
        elapsed = now - self._last_update
        self._last_update = now
        
        self._tokens = min(
            self.burst,
            self._tokens + elapsed * self._tokens_per_second
        )

    def get_status(self) -> dict[str, Any]:
        """Get rate limiter status."""
        self._refill()
        return {
            "name": self.name,
            "rpm": self.rpm,
            "burst": self.burst,
            "tokens_available": round(self._tokens, 2),
            "is_rate_limited": self._tokens < 1.0,
        }


class Throttler:
    """High-level throttler combining rate limiting and health tracking."""

    def __init__(
        self,
        name: str,
        rpm: int = 60,
        burst: int | None = None,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ):
        self.name = name
        self._rate_limiter = TokenBucket(name, rpm, burst)
        self._health = HealthTracker(name, failure_threshold, recovery_timeout)

    async def acquire(self) -> bool:
        """Acquire permission to execute (rate limit + health check)."""
        if not await self._health.can_execute():
            logger.warning("throttler_circuit_open", name=self.name)
            return False
        
        return await self._rate_limiter.acquire()

    async def record_success(self, latency_ms: float = 0.0) -> None:
        """Record a successful operation."""
        await self._health.record_success(latency_ms)

    async def record_error(self, error: str | Exception, latency_ms: float = 0.0) -> None:
        """Record a failed operation."""
        await self._health.record_error(error, latency_ms)

    def is_healthy(self) -> bool:
        """Check if the client is healthy."""
        return self._health.is_healthy()

    def is_rate_limited(self) -> bool:
        """Check if currently rate limited."""
        return self._rate_limiter.is_rate_limited()

    def get_status(self) -> dict[str, Any]:
        """Get combined status."""
        return {
            "name": self.name,
            "rate_limiter": self._rate_limiter.get_status(),
            "health": self._health.get_status(),
            "can_execute": self.is_healthy() and not self.is_rate_limited(),
        }


class HealthReporter:
    """Simple health reporter for components."""
    
    def __init__(self, name: str):
        self.name = name
        self._healthy = True
    
    def report_healthy(self) -> None:
        """Report component as healthy."""
        self._healthy = True
        logger.debug("health_reporter_healthy", name=self.name)
    
    def report_unhealthy(self) -> None:
        """Report component as unhealthy."""
        self._healthy = False
        logger.debug("health_reporter_unhealthy", name=self.name)
    
    @property
    def is_healthy(self) -> bool:
        """Check if component is healthy."""
        return self._healthy


class HealthMonitor:
    """
    Application-level health monitor.

    Wraps one HealthTracker per named provider and exposes a simple
    record_success / record_failure API that the infrastructure clients call.

    Status levels (based on consecutive failures):
      healthy   → 0 consecutive failures
      degraded  → 1–4 consecutive failures
      down      → 5+ consecutive failures
    """

    _DEGRADED_THRESHOLD = 1
    _DOWN_THRESHOLD = 5

    def __init__(self) -> None:
        self._trackers: dict[str, HealthTracker] = {}
        self._lock = asyncio.Lock()

    def _get_or_create(self, provider: str) -> HealthTracker:
        if provider not in self._trackers:
            self._trackers[provider] = HealthTracker(provider, failure_threshold=self._DOWN_THRESHOLD)
        return self._trackers[provider]

    def record_success(self, provider: str) -> None:
        """Sync record — schedules the async HealthTracker call via the running loop."""
        tracker = self._get_or_create(provider)
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(tracker.record_success())
        except RuntimeError:
            pass  # No running loop (test or sync context)

    def record_failure(self, provider: str, error: str = "") -> None:
        """Sync record — schedules the async HealthTracker call via the running loop."""
        tracker = self._get_or_create(provider)
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(tracker.record_error(error or "unknown"))
        except RuntimeError:
            pass

    async def record_success_async(self, provider: str) -> None:
        tracker = self._get_or_create(provider)
        await tracker.record_success()

    async def record_failure_async(self, provider: str, error: str = "") -> None:
        tracker = self._get_or_create(provider)
        await tracker.record_error(error or "unknown")

    def _status_str(self, tracker: HealthTracker) -> str:
        errs = tracker._record.consecutive_errors
        if errs == 0:
            return "healthy"
        if errs < self._DOWN_THRESHOLD:
            return "degraded"
        return "down"

    def get_status(self, provider: str) -> dict[str, Any]:
        """Return provider health dict."""
        if provider not in self._trackers:
            return {"name": provider, "status": "unknown", "consecutive_failures": 0}
        t = self._trackers[provider]
        rec = t._record
        now = time.monotonic()
        last_success_ago = (now - rec.last_success_time) if rec.last_success_time else None
        total = rec.success_count + rec.error_count
        error_rate = round((rec.error_count / total * 100), 1) if total > 0 else 0.0
        rolling_5m = t.rolling_stats(300.0)
        rolling_15m = t.rolling_stats(900.0)
        return {
            "name": provider,
            "status": self._status_str(t),
            "consecutive_failures": rec.consecutive_errors,
            "total_calls": total,
            "total_failures": rec.error_count,
            "error_rate_pct": error_rate,
            "successes_5m": rolling_5m["successes"],
            "failures_5m": rolling_5m["failures"],
            "error_rate_5m_pct": rolling_5m["error_rate_pct"],
            "successes_15m": rolling_15m["successes"],
            "failures_15m": rolling_15m["failures"],
            "error_rate_15m_pct": rolling_15m["error_rate_pct"],
            "last_success_ago_s": round(last_success_ago, 1) if last_success_ago is not None else None,
            "last_error": rec.last_error,
        }

    def get_all(self) -> dict[str, dict[str, Any]]:
        return {name: self.get_status(name) for name in self._trackers}

    def is_healthy(self, provider: str) -> bool:
        """True unless status is 'down'."""
        if provider not in self._trackers:
            return True  # unknown = assume healthy
        return self._status_str(self._trackers[provider]) != "down"


__all__ = [
    "CircuitBreaker", "TokenBucket", "HealthTracker", "Throttler",
    "CircuitState", "HealthReporter", "HealthMonitor",
]
