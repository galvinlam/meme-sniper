"""Tests for HealthWorker."""
import asyncio
import pytest
from unittest.mock import patch
from src.utils.health import HealthMonitor
from src.workers.health_worker import HealthWorker


@pytest.fixture
def monitor():
    m = HealthMonitor()
    return m


class TestHealthWorker:

    async def test_stop_exits_cleanly(self, monitor):
        worker = HealthWorker(monitor=monitor, interval_seconds=60.0)
        task = asyncio.create_task(worker.start())
        await asyncio.sleep(0.05)
        await worker.stop()
        await asyncio.wait_for(task, timeout=1.0)
        assert task.done()

    async def test_reports_at_interval(self, monitor):
        """Worker calls _report within each interval."""
        reports = []
        worker = HealthWorker(monitor=monitor, interval_seconds=0.05)

        original_report = worker._report

        def capture_report():
            reports.append(1)
            original_report()

        worker._report = capture_report

        task = asyncio.create_task(worker.start())
        await asyncio.sleep(0.18)  # ~3 intervals
        await worker.stop()
        await asyncio.wait_for(task, timeout=1.0)

        assert len(reports) >= 2

    async def test_logs_degraded_providers(self, monitor):
        """Degraded providers trigger a warning log."""
        for _ in range(3):
            await monitor.record_failure_async("helius", "timeout")

        worker = HealthWorker(monitor=monitor, interval_seconds=0.01)

        with patch("src.workers.health_worker.logger") as mock_logger:
            worker._report()
            warning_calls = [
                str(c) for c in mock_logger.warning.call_args_list
                if "provider_degraded" in str(c)
            ]
            assert len(warning_calls) >= 1

    async def test_logs_down_providers(self, monitor):
        """Down providers trigger an error log."""
        for _ in range(5):
            await monitor.record_failure_async("raydium", "refused")

        worker = HealthWorker(monitor=monitor, interval_seconds=0.01)

        with patch("src.workers.health_worker.logger") as mock_logger:
            worker._report()
            error_calls = [
                str(c) for c in mock_logger.error.call_args_list
                if "provider_down" in str(c)
            ]
            assert len(error_calls) >= 1
