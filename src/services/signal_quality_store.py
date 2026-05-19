"""Valkey-backed storage for signal-quality horizon snapshots."""

from __future__ import annotations

import json
import time
from typing import Optional

import structlog

from src.infrastructure.valkey_client import ValkeyClient
from src.services.ledger import SignalRecord

logger = structlog.get_logger(__name__)

QUALITY_KEY_PREFIX = "signal_quality"
QUALITY_INDEX_KEY = "signal_quality:index"
QUALITY_STATUS_KEY = "SE:status:signal_quality"


class SignalQualityStore:
    """Persistent horizon snapshots keyed by signal id."""

    def __init__(self, valkey: ValkeyClient, ttl_seconds: int = 7 * 86400):
        self.valkey = valkey
        self.ttl_seconds = ttl_seconds

    def _key(self, signal_id: str) -> str:
        return f"{QUALITY_KEY_PREFIX}:{signal_id}"

    async def get(self, signal_id: str) -> Optional[dict]:
        try:
            raw = await self.valkey.client.get(self._key(signal_id))
            return json.loads(raw) if raw else None
        except Exception as e:
            logger.warning("signal_quality_get_failed", signal_id=signal_id, error=str(e))
            return None

    async def ensure_from_signal(self, signal: SignalRecord) -> dict:
        existing = await self.get(signal.signal_id)
        if existing is not None:
            return existing

        record = {
            "signal_id": signal.signal_id,
            "mint": signal.mint,
            "score": signal.conviction,
            "conviction": signal.conviction,
            "source": signal.source,
            "source_detail": signal.source_detail,
            "source_platform": signal.source_platform,
            "trade_venue": signal.trade_venue,
            "detection_mode": signal.detection_mode,
            "signal_profile": signal.signal_profile,
            "continuation_style": signal.continuation_style,
            "tradeable_signal_lane": signal.tradeable_signal_lane,
            "signal_stage_at_fire": signal.signal_stage_at_fire,
            "buyer_identity_available": signal.buyer_identity_available,
            "market_data_source": signal.market_data_source,
            "trigger_path": signal.trigger_path,
            "pre_floor_conviction": signal.pre_floor_conviction,
            "current_tape_gate": signal.current_tape_gate,
            "current_tape_failures": signal.current_tape_failures,
            "late_continuation_uplift": signal.late_continuation_uplift,
            "tradeability_uplift": signal.tradeability_uplift,
            "mature_tradeability_uplift": signal.mature_tradeability_uplift,
            "ascending_m1_volume_persistence": signal.ascending_m1_volume_persistence,
            "ascending_m1_volume_fast_track": signal.ascending_m1_volume_fast_track,
            "shadow_archetype": signal.shadow_archetype,
            "shadow_archetype_score": signal.shadow_archetype_score,
            "shadow_archetype_scores": signal.shadow_archetype_scores,
            "shadow_archetype_would_fire": signal.shadow_archetype_would_fire,
            "shadow_archetype_trigger": signal.shadow_archetype_trigger,
            "signal_timestamp": signal.timestamp,
            "liq_usd_at_signal": signal.liq_usd,
            "price_usd_at_signal": signal.price_usd_at_signal,
            "created_at": time.time(),
            "last_checked_at": None,
            "latest": None,
            "horizons": {},
        }
        await self.upsert(record)
        return record

    async def upsert(self, record: dict) -> None:
        try:
            signal_id = record["signal_id"]
            pipe = self.valkey.client.pipeline()
            pipe.set(self._key(signal_id), json.dumps(record, default=str))
            pipe.expire(self._key(signal_id), self.ttl_seconds)
            score = self._signal_epoch(record)
            pipe.zadd(QUALITY_INDEX_KEY, {signal_id: score})
            pipe.expire(QUALITY_INDEX_KEY, self.ttl_seconds)
            await pipe.execute()
        except Exception as e:
            logger.warning(
                "signal_quality_upsert_failed",
                signal_id=record.get("signal_id"),
                error=str(e),
            )

    async def update_latest_snapshot(self, signal_id: str, snapshot: dict) -> None:
        """Persist the most recent post-signal market snapshot for a tracked signal."""
        try:
            record = await self.get(signal_id)
            if record is None:
                logger.debug("signal_quality_latest_skip_missing", signal_id=signal_id)
                return
            record["latest"] = snapshot
            record["last_checked_at"] = time.time()
            await self.upsert(record)
        except Exception as e:
            logger.warning(
                "signal_quality_latest_update_failed",
                signal_id=signal_id,
                error=str(e),
            )

    async def list_recent(self, max_age_seconds: float, limit: int = 500) -> list[dict]:
        try:
            cutoff = time.time() - max_age_seconds
            signal_ids = await self.valkey.client.zrevrangebyscore(
                QUALITY_INDEX_KEY,
                "+inf",
                cutoff,
                start=0,
                num=limit,
            )
            results = []
            for signal_id in signal_ids:
                record = await self.get(signal_id)
                if record is not None:
                    results.append(record)
            return results
        except Exception as e:
            logger.warning("signal_quality_list_recent_failed", error=str(e))
            return []

    async def write_summary(self, summary: dict) -> None:
        try:
            await self.valkey.client.set(
                QUALITY_STATUS_KEY,
                json.dumps(summary, default=str),
                ex=max(int(self.ttl_seconds / 2), 3600),
            )
        except Exception as e:
            logger.warning("signal_quality_summary_write_failed", error=str(e))

    async def read_summary(self) -> Optional[dict]:
        try:
            raw = await self.valkey.client.get(QUALITY_STATUS_KEY)
            return json.loads(raw) if raw else None
        except Exception as e:
            logger.warning("signal_quality_summary_read_failed", error=str(e))
            return None

    def _signal_epoch(self, record: dict) -> float:
        from datetime import datetime

        ts = record.get("signal_timestamp")
        if not ts:
            return time.time()
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
        except Exception:
            return time.time()
