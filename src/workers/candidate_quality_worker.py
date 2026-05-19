"""Candidate quality-check stage for the unified pipeline."""

import asyncio

import structlog

from src.domain.models import DetectionMode, SourcePlatform, TradeVenue
from src.services.candidate_store import CandidateStore, CandidateStatus

logger = structlog.get_logger(__name__)


class CandidateQualityWorker:
    """Advance hard-filtered candidates into quality-checked or discarded state."""

    def __init__(self, candidate_store: CandidateStore, interval_seconds: float = 20.0) -> None:
        self.candidate_store = candidate_store
        self.interval_seconds = interval_seconds
        self._running = False

    async def start(self) -> None:
        self._running = True
        logger.info(
            "candidate_quality_worker_started",
            interval_seconds=self.interval_seconds,
        )
        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("candidate_quality_cycle_failed", error=str(e))
            await asyncio.sleep(self.interval_seconds)
        logger.info("candidate_quality_worker_stopped")

    async def stop(self) -> None:
        self._running = False

    async def _run_cycle(self) -> None:
        records = await self.candidate_store.get_by_status(CandidateStatus.HARD_FILTERED)
        if not records:
            return

        advanced = 0
        discarded = 0

        for record in records:
            reason = self._quality_reject_reason(record.candidate)
            if reason is not None:
                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason=reason,
                )
                discarded += 1
                logger.info(
                    "candidate_discarded_quality",
                    mint=record.candidate.mint,
                    reason=reason,
                )
                continue

            await self.candidate_store.update_status(
                record.candidate.mint,
                CandidateStatus.QUALITY_CHECKED,
                notes="quality_metadata_pass",
            )
            advanced += 1

        logger.info(
            "candidate_quality_cycle_complete",
            total=len(records),
            advanced=advanced,
            discarded=discarded,
        )

    def _quality_reject_reason(self, candidate) -> str | None:
        if candidate.source_platform == SourcePlatform.UNKNOWN:
            return "quality_unknown_source_platform"
        if candidate.trade_venue == TradeVenue.UNKNOWN:
            return "quality_unknown_trade_venue"
        if candidate.detection_mode == DetectionMode.UNKNOWN:
            return "quality_unknown_detection_mode"
        if (
            candidate.detection_mode == DetectionMode.DIRECT_POOL
            and not candidate.pool_address
        ):
            return "quality_missing_pool_address"
        if (
            candidate.detection_mode == DetectionMode.GRADUATION
            and candidate.trade_venue != TradeVenue.PUMPSWAP
            and not candidate.pool_address
        ):
            return "quality_missing_pool_address"
        return None
