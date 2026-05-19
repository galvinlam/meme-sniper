"""Valkey-backed store for unified token candidates."""

import json
import time
from dataclasses import dataclass, asdict, field
from enum import Enum
from typing import Optional

import structlog

from src.domain.models import TokenCandidate, SourcePlatform, TradeVenue, DetectionMode
from src.infrastructure.valkey_client import ValkeyClient
from src.utils.market_identity import normalize_buyer_identity_payload

logger = structlog.get_logger(__name__)

VALKEY_KEY_PREFIX = "candidate"
VALKEY_INDEX_KEY = "candidate:index"


class CandidateStatus(str, Enum):
    DETECTED = "detected"
    HARD_FILTER_GRACE = "hard_filter_grace"
    HARD_FILTERED = "hard_filtered"
    QUALITY_CHECKED = "quality_checked"
    MOMENTUM_TRACKING = "momentum_tracking"
    WATCH_LOW_CADENCE = "watch_low_cadence"
    SIGNALED = "signaled"
    EXPIRED = "expired"
    DISCARDED = "discarded"


@dataclass
class CandidateRecord:
    candidate: TokenCandidate
    status: CandidateStatus = CandidateStatus.DETECTED
    t_detected: float = field(default_factory=time.time)
    t_updated: float = field(default_factory=time.time)
    momentum_cycle_count: int = 0
    liq_usd_history: list[float] = field(default_factory=list)
    volume_m5_history: list[float] = field(default_factory=list)
    m5_buys_history: list[int] = field(default_factory=list)
    tracking_peak_liq_usd: float = 0.0
    tracking_prev_liq_usd: Optional[float] = None
    tracking_liq_build_streak: int = 0
    tracking_liq_hold_streak: int = 0
    tracking_liq_fade_streak: int = 0
    tracking_volume_build_streak: int = 0
    tracking_volume_hold_streak: int = 0
    tracking_buys_build_streak: int = 0
    tracking_buys_hold_streak: int = 0
    price_usd_history: list[dict] = field(default_factory=list)
    tracking_prev_price_usd: Optional[float] = None
    t_signaled: Optional[float] = None
    t_expired: Optional[float] = None
    t_discarded: Optional[float] = None
    discard_reason: Optional[str] = None
    notes: Optional[str] = None


class CandidateStore:
    """Persistent store for the redesigned unified candidate pipeline."""

    def __init__(self, valkey: ValkeyClient, max_size: int = 2000, ttl_seconds: int = 21600):
        self.valkey = valkey
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

    def _key(self, mint: str) -> str:
        return f"{VALKEY_KEY_PREFIX}:{mint}"

    def _coerce_enum(self, raw, enum_cls):
        if isinstance(raw, enum_cls):
            return raw
        if raw is None:
            return enum_cls(list(enum_cls)[0].value)
        text = str(raw)
        if "." in text:
            text = text.split(".", 1)[1]
        return enum_cls(text.lower())

    def _serialize_record(self, record: CandidateRecord) -> dict:
        data = asdict(record)
        data["status"] = record.status.value
        data["candidate"]["source_platform"] = record.candidate.source_platform.value
        data["candidate"]["trade_venue"] = record.candidate.trade_venue.value
        data["candidate"]["detection_mode"] = record.candidate.detection_mode.value
        return data

    async def add(self, record: CandidateRecord) -> None:
        """Store candidate record and index by detection time."""
        try:
            key = self._key(record.candidate.mint)
            data = json.dumps(self._serialize_record(record), default=str)
            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.zadd(VALKEY_INDEX_KEY, {record.candidate.mint: record.t_detected})
            await pipe.execute()

            current_size = await self.size()
            if current_size > self.max_size:
                await self._evict_oldest()
        except Exception as e:
            logger.warning("candidate_add_failed", mint=record.candidate.mint, error=str(e))

    async def get(self, mint: str) -> Optional[CandidateRecord]:
        """Return stored candidate record if present."""
        try:
            data = await self.valkey.client.get(self._key(mint))
            if data is None:
                return None
            parsed = json.loads(data)
            parsed["status"] = self._coerce_enum(
                parsed.get("status", CandidateStatus.DETECTED.value),
                CandidateStatus,
            )
            candidate = normalize_buyer_identity_payload(parsed["candidate"])
            candidate["source_platform"] = self._coerce_enum(
                candidate.get("source_platform", "unknown"),
                SourcePlatform,
            )
            candidate["trade_venue"] = self._coerce_enum(
                candidate.get("trade_venue", "unknown"),
                TradeVenue,
            )
            candidate["detection_mode"] = self._coerce_enum(
                candidate.get("detection_mode", "unknown"),
                DetectionMode,
            )
            parsed["candidate"] = TokenCandidate(**candidate)
            return CandidateRecord(**parsed)
        except Exception as e:
            logger.warning("candidate_get_failed", mint=mint, error=str(e))
            return None

    async def update(self, record: CandidateRecord) -> None:
        """Overwrite record and refresh TTL."""
        try:
            record.t_updated = time.time()
            key = self._key(record.candidate.mint)
            data = json.dumps(self._serialize_record(record), default=str)
            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            await pipe.execute()
        except Exception as e:
            logger.warning("candidate_update_failed", mint=record.candidate.mint, error=str(e))

    async def update_status(
        self,
        mint: str,
        status: CandidateStatus,
        *,
        discard_reason: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> None:
        """Update only the candidate status metadata."""
        try:
            record = await self.get(mint)
            if record is None:
                logger.warning("candidate_update_status_not_found", mint=mint, status=status.value)
                return

            record.status = status
            record.notes = notes
            if discard_reason is not None:
                record.discard_reason = discard_reason

            now = time.time()
            if status == CandidateStatus.SIGNALED:
                record.t_signaled = now
            elif status == CandidateStatus.EXPIRED:
                record.t_expired = now
            elif status == CandidateStatus.DISCARDED:
                record.t_discarded = now

            await self.update(record)
        except Exception as e:
            logger.warning("candidate_update_status_failed", mint=mint, status=status.value, error=str(e))

    async def update_pool_address(self, mint: str, pool_address: str) -> bool:
        """Persist a canonical pool address when later stages resolve it."""
        try:
            if not pool_address:
                return False

            record = await self.get(mint)
            if record is None:
                logger.debug("candidate_update_pool_not_found", mint=mint)
                return False

            if record.candidate.pool_address == pool_address:
                return False

            record.candidate.pool_address = pool_address
            await self.update(record)
            logger.info(
                "candidate_pool_address_backfilled",
                mint=mint,
                pool_address=pool_address,
                status=record.status.value,
            )
            return True
        except Exception as e:
            logger.warning("candidate_update_pool_failed", mint=mint, error=str(e))
            return False

    async def get_by_status(self, status: CandidateStatus) -> list[CandidateRecord]:
        """Return all records currently matching a given status."""
        try:
            mints = await self.valkey.client.zrange(VALKEY_INDEX_KEY, 0, -1)
            records: list[CandidateRecord] = []
            for mint in mints:
                record = await self.get(mint)
                if record is not None and record.status == status:
                    records.append(record)
            return records
        except Exception as e:
            logger.warning("candidate_get_by_status_failed", status=status.value, error=str(e))
            return []

    async def size(self) -> int:
        try:
            return await self.valkey.client.zcard(VALKEY_INDEX_KEY)
        except Exception as e:
            logger.warning("candidate_size_failed", error=str(e))
            return 0

    async def _evict_oldest(self) -> None:
        try:
            oldest = await self.valkey.client.zrange(VALKEY_INDEX_KEY, 0, 0)
            if not oldest:
                return
            mint = oldest[0]
            pipe = self.valkey.client.pipeline()
            pipe.delete(self._key(mint))
            pipe.zrem(VALKEY_INDEX_KEY, mint)
            await pipe.execute()
        except Exception as e:
            logger.warning("candidate_evict_oldest_failed", error=str(e))
