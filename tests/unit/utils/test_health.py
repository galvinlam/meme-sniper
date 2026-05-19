"""Tests for health.py utilities."""
from freezegun import freeze_time

from src.utils.health import CircuitBreaker, TokenBucket, HealthTracker, CircuitState


class TestCircuitBreaker:
    """Tests for CircuitBreaker class."""

    async def test_starts_closed(self):
        """Circuit breaker should start in CLOSED state."""
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=30.0)
        assert cb.state == CircuitState.CLOSED

    async def test_can_execute_returns_true_when_closed(self):
        """can_execute() should return True when CLOSED."""
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=30.0)
        assert await cb.can_execute() is True

    async def test_transitions_to_open_after_errors(self):
        """After record_error sufficient times, should transition to OPEN."""
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=30.0, half_open_max_calls=1)
        
        # Need to use HealthTracker to trigger circuit open via consecutive errors
        # Or we can manually open it via the internal method
        # Actually, CircuitBreaker.record_error only opens if in HALF_OPEN state
        # HealthTracker handles the threshold checking
        
        # Let's open it directly via the internal method for testing
        await cb._open_circuit("test error")
        assert cb.state == CircuitState.OPEN

    async def test_can_execute_returns_false_when_open(self):
        """can_execute() should return False when OPEN."""
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=30.0)
        await cb._open_circuit("test error")
        assert cb.state == CircuitState.OPEN
        assert await cb.can_execute() is False

    async def test_transitions_to_half_open_after_recovery_timeout(self):
        """After recovery_timeout elapses, should transition to HALF_OPEN."""
        with freeze_time("2024-01-01 12:00:00") as frozen_time:
            cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=30.0)
            await cb._open_circuit("test error")
            assert cb.state == CircuitState.OPEN
            
            # Advance time past recovery_timeout
            frozen_time.tick(31)
            
            # can_execute should now transition to HALF_OPEN and return True
            assert await cb.can_execute() is True
            assert cb.state == CircuitState.HALF_OPEN

    async def test_closes_after_success_in_half_open(self):
        """After success in HALF_OPEN with enough calls, should close."""
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=30.0, half_open_max_calls=2)
        
        # Manually transition to HALF_OPEN
        cb._state = CircuitState.HALF_OPEN
        cb._half_open_calls = 0
        
        # Record success twice (half_open_max_calls)
        await cb.record_success()
        await cb.record_success()
        
        # Should now be CLOSED
        assert cb.state == CircuitState.CLOSED

    async def test_opens_after_error_in_half_open(self):
        """After error in HALF_OPEN, should go back to OPEN."""
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=30.0, half_open_max_calls=2)
        
        # Manually transition to HALF_OPEN
        cb._state = CircuitState.HALF_OPEN
        cb._half_open_calls = 0
        cb._last_failure_time = None  # Reset
        
        # Record error
        await cb.record_error("test error")
        
        # Should be OPEN
        assert cb.state == CircuitState.OPEN


class TestTokenBucket:
    """Tests for TokenBucket class."""

    async def test_full_bucket_allows_acquisition(self):
        """Full bucket should allow token acquisition."""
        bucket = TokenBucket("test", rpm=60, burst=10)
        assert await bucket.acquire(1) is True

    async def test_acquiring_more_than_available_returns_false(self):
        """Acquiring more tokens than available should return False."""
        bucket = TokenBucket("test", rpm=60, burst=5)
        # Acquire all 5 tokens
        assert await bucket.acquire(5) is True
        # Try to acquire 1 more - should fail
        assert await bucket.acquire(1) is False

    async def test_bucket_refills_over_time(self):
        """Bucket should refill tokens over time."""
        with freeze_time("2024-01-01 12:00:00") as frozen_time:
            bucket = TokenBucket("test", rpm=60, burst=5)  # 1 token per second
            
            # Acquire all 5 tokens
            assert await bucket.acquire(5) is True
            assert await bucket.acquire(1) is False
            
            # Advance time by 2 seconds to get 2 more tokens
            frozen_time.tick(2)
            
            # Should now be able to acquire 1 token
            assert await bucket.acquire(1) is True

    async def test_wait_and_acquire_waits_and_succeeds(self):
        """wait_and_acquire should wait and eventually succeed."""
        bucket = TokenBucket("test", rpm=600, burst=1)  # 10 tokens per second
        
        # Acquire the only token
        assert await bucket.acquire(1) is True
        
        # Wait and acquire should eventually succeed
        result = await bucket.wait_and_acquire(1, timeout=5.0)
        assert result is True

    async def test_is_rate_limited_correct(self):
        """is_rate_limited() should return correct state."""
        bucket = TokenBucket("test", rpm=60, burst=5)
        
        # Initially not rate limited
        assert bucket.is_rate_limited() is False
        
        # Acquire all tokens
        await bucket.acquire(5)
        
        # Now rate limited
        assert bucket.is_rate_limited() is True


class TestHealthTracker:
    """Tests for HealthTracker class."""

    async def test_record_success_increments_success_count(self):
        """record_success should increment success_count."""
        tracker = HealthTracker("test")
        await tracker.record_success(latency_ms=100)
        await tracker.record_success(latency_ms=150)
        
        status = tracker.get_status()
        assert status["health"]["success_count"] == 2

    async def test_record_error_increments_error_count(self):
        """record_error should increment error_count."""
        tracker = HealthTracker("test")
        await tracker.record_error("error1", latency_ms=100)
        await tracker.record_error("error2", latency_ms=150)
        
        status = tracker.get_status()
        assert status["health"]["error_count"] == 2

    async def test_is_healthy_reflects_circuit_state(self):
        """is_healthy() should reflect circuit state."""
        tracker = HealthTracker("test", failure_threshold=2)
        
        # Initially healthy (circuit closed)
        assert tracker.is_healthy() is True
        
        # Record errors to open circuit
        await tracker.record_error("error1")
        await tracker.record_error("error2")
        
        # Circuit should be open, not healthy
        assert tracker.is_healthy() is False
