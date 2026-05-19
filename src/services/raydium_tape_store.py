"""Valkey-backed local Raydium market tape snapshots."""

from __future__ import annotations

import json
import time

import structlog

from src.infrastructure.valkey_client import ValkeyClient

logger = structlog.get_logger(__name__)

VALKEY_KEY_PREFIX = "raydium:tape"


class RaydiumTapeStore:
    """Stores rolling on-chain Raydium snapshots by mint."""

    def __init__(self, valkey: ValkeyClient, ttl_seconds: int = 4 * 3600):
        self.valkey = valkey
        self.ttl_seconds = max(60, ttl_seconds)

    def _key(self, mint: str) -> str:
        return f"{VALKEY_KEY_PREFIX}:{mint}"

    async def upsert_snapshot(self, mint: str, snapshot: dict) -> None:
        try:
            payload = dict(snapshot)
            payload["updated_at"] = float(payload.get("updated_at") or time.time())
            payload["_market_data_source"] = "raydium_tape"
            key = self._key(mint)
            pipe = self.valkey.client.pipeline()
            pipe.set(key, json.dumps(payload, default=str))
            pipe.expire(key, self.ttl_seconds)
            await pipe.execute()
        except Exception as exc:
            logger.warning("raydium_tape_store_upsert_failed", mint=mint, error=str(exc))

    async def get_snapshot(self, mint: str, *, max_age_seconds: float | None = None) -> dict | None:
        try:
            raw = await self.valkey.client.get(self._key(mint))
            if raw is None:
                return None
            snapshot = json.loads(raw)
            if not isinstance(snapshot, dict):
                return None
            updated_at = float(snapshot.get("updated_at") or 0.0)
            if max_age_seconds is not None and updated_at > 0.0:
                age = max(0.0, time.time() - updated_at)
                if age > max_age_seconds:
                    return None
            snapshot["_market_data_source"] = "raydium_tape"
            return snapshot
        except Exception as exc:
            logger.warning("raydium_tape_store_get_failed", mint=mint, error=str(exc))
            return None

    async def get_snapshots(
        self,
        mints: list[str],
        *,
        max_age_seconds: float | None = None,
    ) -> dict[str, dict]:
        snapshots: dict[str, dict] = {}
        for mint in mints:
            snapshot = await self.get_snapshot(mint, max_age_seconds=max_age_seconds)
            if snapshot is not None:
                snapshots[mint] = snapshot
        return snapshots

    async def delete_snapshot(self, mint: str) -> None:
        try:
            await self.valkey.client.delete(self._key(mint))
        except Exception as exc:
            logger.warning("raydium_tape_store_delete_failed", mint=mint, error=str(exc))
