"""Valkey-backed local PumpSwap market tape snapshots."""

from __future__ import annotations

import json
import time

import structlog

from src.infrastructure.valkey_client import ValkeyClient

logger = structlog.get_logger(__name__)

VALKEY_KEY_PREFIX = "pumpswap:tape"
DIRECT_AUDIT_KEY_PREFIX = "pumpswap:direct_audit"
DIRECT_AUDIT_INDEX_KEY = "pumpswap:direct_audit:index"


class PumpSwapTapeStore:
    """Stores rolling Triton-derived PumpSwap snapshots by mint."""

    def __init__(self, valkey: ValkeyClient, ttl_seconds: int = 4 * 3600):
        self.valkey = valkey
        self.ttl_seconds = max(60, ttl_seconds)

    def _key(self, mint: str) -> str:
        return f"{VALKEY_KEY_PREFIX}:{mint}"

    def _direct_audit_key(self, mint: str) -> str:
        return f"{DIRECT_AUDIT_KEY_PREFIX}:{mint}"

    async def upsert_snapshot(self, mint: str, snapshot: dict) -> None:
        try:
            payload = dict(snapshot)
            payload["updated_at"] = float(payload.get("updated_at") or time.time())
            key = self._key(mint)
            pipe = self.valkey.client.pipeline()
            pipe.set(key, json.dumps(payload, default=str))
            pipe.expire(key, self.ttl_seconds)
            await pipe.execute()
        except Exception as exc:
            logger.warning("pumpswap_tape_store_upsert_failed", mint=mint, error=str(exc))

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
            return snapshot
        except Exception as exc:
            logger.warning("pumpswap_tape_store_get_failed", mint=mint, error=str(exc))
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
            logger.warning("pumpswap_tape_store_delete_failed", mint=mint, error=str(exc))

    async def append_direct_pool_audit_snapshot(
        self,
        mint: str,
        snapshot: dict,
        *,
        max_samples: int = 180,
        ttl_seconds: int = 8 * 3600,
    ) -> None:
        """Append a compact first-window direct-pool sample for later audit reports."""
        try:
            observed_at = float(snapshot.get("updated_at") or time.time())
            payload = {
                "ts": observed_at,
                "launch_age_seconds": float(snapshot.get("launch_age_seconds") or 0.0),
                "mint": mint,
                "pool_address": snapshot.get("pool_address") or "",
                "source_detail": str(snapshot.get("source_detail") or ""),
                "liq_usd": float(snapshot.get("liq_usd") or 0.0),
                "price_usd": float(snapshot.get("price_usd") or 0.0),
                "price_change_m1": float(snapshot.get("price_change_m1") or 0.0),
                "price_change_m5": float(snapshot.get("price_change_m5") or 0.0),
                "volume_m1": float(snapshot.get("volume_m1") or 0.0),
                "volume_m5": float(snapshot.get("volume_m5") or 0.0),
                "buy_volume_m5_usd": float(snapshot.get("buy_volume_m5_usd") or 0.0),
                "sell_volume_m5_usd": float(snapshot.get("sell_volume_m5_usd") or 0.0),
                "buy_sell_volume_ratio": float(snapshot.get("buy_sell_volume_ratio") or 0.0),
                "m5_buys": int(snapshot.get("m5_buys") or 0),
                "m5_sells": int(snapshot.get("m5_sells") or 0),
                "m5_buyers": int(snapshot.get("m5_buyers") or 0),
                "m5_sellers": int(snapshot.get("m5_sellers") or 0),
                "unique_traders_m5": int(snapshot.get("unique_traders_m5") or 0),
                "buy_pressure_ratio": float(snapshot.get("buy_pressure_ratio") or 0.0),
                "buyer_breadth_ratio": float(snapshot.get("buyer_breadth_ratio") or 0.0),
                "two_sided_signer_ratio": float(snapshot.get("two_sided_signer_ratio") or 0.0),
                "same_signer_flip_ratio": float(snapshot.get("same_signer_flip_ratio") or 0.0),
                "top_signer_trade_share": float(snapshot.get("top_signer_trade_share") or 0.0),
                "log_event_count_m5": int(snapshot.get("log_event_count_m5") or 0),
                "log_buy_count_m5": int(snapshot.get("log_buy_count_m5") or 0),
                "log_sell_count_m5": int(snapshot.get("log_sell_count_m5") or 0),
                "decoded_trade_count_m5": int(snapshot.get("decoded_trade_count_m5") or 0),
                "tape_decode_coverage_ratio": float(
                    snapshot.get("tape_decode_coverage_ratio") or 0.0
                ),
                "tape_coverage_quality": str(snapshot.get("tape_coverage_quality") or ""),
            }
            key = self._direct_audit_key(mint)
            pipe = self.valkey.client.pipeline()
            pipe.rpush(key, json.dumps(payload, default=str))
            pipe.ltrim(key, -max(1, int(max_samples)), -1)
            pipe.expire(key, max(60, int(ttl_seconds)))
            pipe.zadd(DIRECT_AUDIT_INDEX_KEY, {mint: observed_at})
            pipe.expire(DIRECT_AUDIT_INDEX_KEY, max(60, int(ttl_seconds)))
            await pipe.execute()
        except Exception as exc:
            logger.warning(
                "pumpswap_direct_audit_snapshot_append_failed",
                mint=mint,
                error=str(exc),
            )
