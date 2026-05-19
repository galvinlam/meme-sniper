"""Health reporter worker — logs provider health snapshot every interval."""

import asyncio
import structlog

from src.utils.health import HealthMonitor

logger = structlog.get_logger(__name__)


class HealthWorker:
    """
    Periodic health reporter.

    Every `interval_seconds`, logs a structured health snapshot for all
    registered providers and raises log-level alerts for any that are
    degraded or down.
    """

    def __init__(self, monitor: HealthMonitor, interval_seconds: float = 60.0) -> None:
        self._monitor = monitor
        self._interval = interval_seconds
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        """Run reporting loop until stop() is called."""
        logger.info("health_worker_started", interval_seconds=self._interval)
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self._interval,
                )
            except asyncio.TimeoutError:
                pass  # Normal — interval elapsed

            if self._stop_event.is_set():
                break

            self._report()

        logger.info("health_worker_stopped")

    async def stop(self) -> None:
        """Signal the loop to exit."""
        self._stop_event.set()

    def _report(self) -> None:
        all_statuses = self._monitor.get_all()

        snapshot = {}
        for name, s in all_statuses.items():
            snapshot[name] = {
                "status": s["status"],
                "consecutive_failures": s["consecutive_failures"],
                "error_rate_pct": s["error_rate_pct"],
                "last_success_ago_s": s.get("last_success_ago_s"),
            }

        any_down = [n for n, s in all_statuses.items() if s["status"] == "down"]
        any_degraded = [n for n, s in all_statuses.items() if s["status"] == "degraded"]

        logger.info(
            "health_snapshot",
            providers=snapshot,
            any_down=any_down,
            any_degraded=any_degraded,
        )

        # Escalate to warning/error for attention
        for name in any_degraded:
            s = all_statuses[name]
            logger.warning(
                "provider_degraded",
                provider=name,
                consecutive_failures=s["consecutive_failures"],
                error_rate_pct=s["error_rate_pct"],
            )
        for name in any_down:
            s = all_statuses[name]
            logger.error(
                "provider_down",
                provider=name,
                consecutive_failures=s["consecutive_failures"],
                error_rate_pct=s["error_rate_pct"],
                last_error=s.get("last_error"),
            )
