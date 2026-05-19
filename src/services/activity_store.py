"""Rolling activity counters for engine monitoring."""

import time

import structlog

from src.infrastructure.valkey_client import ValkeyClient

logger = structlog.get_logger(__name__)

KEY_PREFIX = "activity"


class ActivityStore:
    """Valkey-backed rolling activity counters keyed by event type."""

    def __init__(self, valkey: ValkeyClient, retention_seconds: int = 86400):
        self.valkey = valkey
        self.retention_seconds = retention_seconds

    def _key(self, event_type: str) -> str:
        return f"{KEY_PREFIX}:{event_type}"

    async def record(self, event_type: str, mint: str = "") -> None:
        """Record a timestamped activity occurrence."""
        try:
            now = time.time()
            key = self._key(event_type)
            member = f"{now:.6f}:{mint}:{time.time_ns()}"
            pipe = self.valkey.client.pipeline()
            pipe.zadd(key, {member: now})
            pipe.zremrangebyscore(key, 0, now - self.retention_seconds)
            pipe.expire(key, self.retention_seconds * 2)
            await pipe.execute()
        except Exception as e:
            logger.warning("activity_record_failed", event_type=event_type, mint=mint, error=str(e))

    async def count_recent(self, event_type: str, window_seconds: float) -> int:
        """Count occurrences within a recent rolling window."""
        try:
            now = time.time()
            return int(
                await self.valkey.client.zcount(
                    self._key(event_type),
                    now - window_seconds,
                    now,
                )
            )
        except Exception as e:
            logger.warning("activity_count_recent_failed", event_type=event_type, error=str(e))
            return 0
