"""Tests for HealthMonitor façade."""
import asyncio
import pytest
from src.utils.health import HealthMonitor


@pytest.fixture
def monitor():
    return HealthMonitor()


class TestHealthMonitorStatus:

    async def test_unknown_provider_is_healthy(self, monitor):
        assert monitor.is_healthy("neverheardof") is True

    async def test_record_success_marks_healthy(self, monitor):
        monitor.record_success("dexscreener")
        await asyncio.sleep(0.05)  # let the task run
        s = monitor.get_status("dexscreener")
        assert s["status"] == "healthy"
        assert s["consecutive_failures"] == 0

    async def test_one_to_four_failures_degraded(self, monitor):
        for i in range(4):
            monitor.record_failure("helius", "timeout")
        await asyncio.sleep(0.05)
        s = monitor.get_status("helius")
        assert s["status"] == "degraded"
        assert s["consecutive_failures"] == 4

    async def test_five_failures_down(self, monitor):
        for i in range(5):
            monitor.record_failure("helius", "timeout")
        await asyncio.sleep(0.05)
        s = monitor.get_status("helius")
        assert s["status"] == "down"
        assert monitor.is_healthy("helius") is False

    async def test_success_after_failures_resets(self, monitor):
        for i in range(5):
            monitor.record_failure("helius", "timeout")
        await asyncio.sleep(0.05)
        monitor.record_success("helius")
        await asyncio.sleep(0.05)
        s = monitor.get_status("helius")
        assert s["status"] == "healthy"
        assert s["consecutive_failures"] == 0

    async def test_get_all_returns_all_providers(self, monitor):
        monitor.record_success("dexscreener")
        monitor.record_success("helius")
        monitor.record_failure("raydium", "refused")
        await asyncio.sleep(0.05)
        all_s = monitor.get_all()
        assert "dexscreener" in all_s
        assert "helius" in all_s
        assert "raydium" in all_s

    async def test_error_rate_pct(self, monitor):
        # Use async methods for precise control
        for _ in range(90):
            await monitor.record_success_async("test")
        for _ in range(10):
            await monitor.record_failure_async("test", "err")
        s = monitor.get_status("test")
        assert s["error_rate_pct"] == 10.0

    async def test_is_healthy_false_when_down(self, monitor):
        for _ in range(5):
            await monitor.record_failure_async("pumpportal", "conn refused")
        assert monitor.is_healthy("pumpportal") is False

    async def test_is_healthy_true_when_degraded(self, monitor):
        for _ in range(3):
            await monitor.record_failure_async("pumpportal", "conn refused")
        assert monitor.is_healthy("pumpportal") is True
