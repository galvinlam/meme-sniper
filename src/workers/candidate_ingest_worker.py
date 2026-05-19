"""Persist normalized token candidates into CandidateStore."""

import time

import structlog

from src.domain.events import TokenCandidateDetectedEvent
from src.services.activity_store import ActivityStore
from src.services.candidate_store import CandidateStore, CandidateRecord
from src.services.pubsub import EventBus

logger = structlog.get_logger(__name__)


class CandidateIngestWorker:
    """Subscribes to normalized detection events and stores candidate records."""

    def __init__(
        self,
        event_bus: EventBus,
        candidate_store: CandidateStore,
        activity_store: ActivityStore | None = None,
    ):
        self.event_bus = event_bus
        self.candidate_store = candidate_store
        self.activity_store = activity_store

    async def start(self) -> None:
        self.event_bus.subscribe("token_candidate_detected", self._on_candidate_detected)
        logger.info("candidate_ingest_worker_started")

    async def stop(self) -> None:
        self.event_bus.unsubscribe("token_candidate_detected", self._on_candidate_detected)
        logger.info("candidate_ingest_worker_stopped")

    async def _on_candidate_detected(self, event: TokenCandidateDetectedEvent) -> None:
        try:
            existing = await self.candidate_store.get(event.candidate.mint)
            if existing is None:
                await self.candidate_store.add(
                    CandidateRecord(
                        candidate=event.candidate,
                        t_detected=event.detected_at,
                        t_updated=time.time(),
                    )
                )
                if self.activity_store is not None:
                    await self.activity_store.record("candidate_detected", event.candidate.mint)
                logger.info(
                    "candidate_recorded",
                    mint=event.candidate.mint,
                    source_platform=event.candidate.source_platform.value,
                    trade_venue=event.candidate.trade_venue.value,
                    detection_mode=event.candidate.detection_mode.value,
                )
                return

            existing.candidate.name = event.candidate.name or existing.candidate.name
            existing.candidate.symbol = event.candidate.symbol or existing.candidate.symbol
            existing.candidate.pool_address = event.candidate.pool_address or existing.candidate.pool_address
            existing.candidate.lp_mint = event.candidate.lp_mint or existing.candidate.lp_mint
            existing.candidate.base_mint = event.candidate.base_mint or existing.candidate.base_mint
            existing.candidate.quote_mint = event.candidate.quote_mint or existing.candidate.quote_mint
            existing.candidate.pool_base_token_account = (
                event.candidate.pool_base_token_account
                or existing.candidate.pool_base_token_account
            )
            existing.candidate.pool_quote_token_account = (
                event.candidate.pool_quote_token_account
                or existing.candidate.pool_quote_token_account
            )
            existing.candidate.token_decimals = (
                event.candidate.token_decimals
                if event.candidate.token_decimals is not None
                else existing.candidate.token_decimals
            )
            existing.candidate.quote_decimals = (
                event.candidate.quote_decimals
                if event.candidate.quote_decimals is not None
                else existing.candidate.quote_decimals
            )
            existing.candidate.creator = event.candidate.creator or existing.candidate.creator
            existing.candidate.initial_liquidity_sol = max(
                existing.candidate.initial_liquidity_sol,
                event.candidate.initial_liquidity_sol,
            )
            existing.candidate.initial_liquidity_usd = max(
                existing.candidate.initial_liquidity_usd,
                event.candidate.initial_liquidity_usd,
            )
            existing.candidate.initial_pool_sol_reserve = max(
                existing.candidate.initial_pool_sol_reserve,
                event.candidate.initial_pool_sol_reserve,
            )
            existing.candidate.bootstrap_pool_sol_reserve = max(
                existing.candidate.bootstrap_pool_sol_reserve,
                event.candidate.bootstrap_pool_sol_reserve,
            )
            existing.candidate.initial_token_reserve = max(
                existing.candidate.initial_token_reserve,
                event.candidate.initial_token_reserve,
            )
            existing.candidate.bootstrap_token_reserve = max(
                existing.candidate.bootstrap_token_reserve,
                event.candidate.bootstrap_token_reserve,
            )
            existing.candidate.initial_reserve_pending = bool(
                existing.candidate.initial_reserve_pending or event.candidate.initial_reserve_pending
            )
            if event.candidate.initial_pool_sol_reserve_exact:
                existing.candidate.initial_pool_sol_reserve_source = (
                    event.candidate.initial_pool_sol_reserve_source
                    or existing.candidate.initial_pool_sol_reserve_source
                )
                existing.candidate.initial_pool_sol_reserve_exact = True
            if event.candidate.bootstrap_pool_sol_reserve > 0.0:
                existing.candidate.bootstrap_pool_sol_reserve_source = (
                    event.candidate.bootstrap_pool_sol_reserve_source
                    or existing.candidate.bootstrap_pool_sol_reserve_source
                )
                existing.candidate.bootstrap_pool_sol_reserve_at = max(
                    float(existing.candidate.bootstrap_pool_sol_reserve_at or 0.0),
                    float(event.candidate.bootstrap_pool_sol_reserve_at or 0.0),
                )
            existing.candidate.migration_timestamp = (
                existing.candidate.migration_timestamp or event.candidate.migration_timestamp
            )
            existing.candidate.source_platform = event.candidate.source_platform
            existing.candidate.trade_venue = event.candidate.trade_venue
            existing.candidate.detection_mode = event.candidate.detection_mode
            existing.candidate.source_detail = (
                event.candidate.source_detail or existing.candidate.source_detail
            )
            await self.candidate_store.update(existing)
            logger.debug(
                "candidate_record_updated",
                mint=event.candidate.mint,
                detection_mode=event.candidate.detection_mode.value,
            )
        except Exception as e:
            logger.warning("candidate_record_failed", mint=event.candidate.mint, error=str(e))
