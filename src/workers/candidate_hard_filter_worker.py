"""Passive hard-filter stage for the unified candidate pipeline."""

import asyncio
import time

import structlog

from src.domain.models import DetectionMode
from src.services.candidate_store import CandidateStore, CandidateStatus
from src.domain.models import TradeVenue
from src.state.schema import SOL_PRICE_USD
from src.infrastructure.valkey_client import ValkeyClient
from src.services.token_identity_policy import denylisted_candidate_identity_match

logger = structlog.get_logger(__name__)


class CandidateHardFilterWorker:
    """Advance detected candidates into hard-filtered or discarded state."""

    def __init__(
        self,
        candidate_store: CandidateStore,
        valkey: ValkeyClient,
        interval_seconds: float = 15.0,
        min_liq_usd_pumpswap: float = 10_000.0,
        min_liq_usd_raydium: float = 12_000.0,
        grace_min_liq_usd_pumpswap: float = 2_000.0,
        grace_window_seconds_pumpswap: float = 120.0,
        grace_min_liq_usd_raydium: float = 4_000.0,
        grace_window_seconds_raydium: float = 120.0,
        min_initial_pool_sol_reserve_pumpswap: float = 60.0,
        migration_observation_max_wait_seconds_pumpswap: float = 12.0,
    ) -> None:
        self.candidate_store = candidate_store
        self.valkey = valkey
        self.interval_seconds = interval_seconds
        self.min_liq_usd_pumpswap = min_liq_usd_pumpswap
        self.min_liq_usd_raydium = min_liq_usd_raydium
        self.grace_min_liq_usd_pumpswap = grace_min_liq_usd_pumpswap
        self.grace_window_seconds_pumpswap = grace_window_seconds_pumpswap
        self.grace_min_liq_usd_raydium = grace_min_liq_usd_raydium
        self.grace_window_seconds_raydium = grace_window_seconds_raydium
        self.min_initial_pool_sol_reserve_pumpswap = min_initial_pool_sol_reserve_pumpswap
        self.migration_observation_max_wait_seconds_pumpswap = migration_observation_max_wait_seconds_pumpswap
        self._running = False

    async def start(self) -> None:
        self._running = True
        logger.info(
            "candidate_hard_filter_worker_started",
            interval_seconds=self.interval_seconds,
            min_liq_usd_pumpswap=self.min_liq_usd_pumpswap,
            min_liq_usd_raydium=self.min_liq_usd_raydium,
            grace_min_liq_usd_pumpswap=self.grace_min_liq_usd_pumpswap,
            grace_window_seconds_pumpswap=self.grace_window_seconds_pumpswap,
            grace_min_liq_usd_raydium=self.grace_min_liq_usd_raydium,
            grace_window_seconds_raydium=self.grace_window_seconds_raydium,
            min_initial_pool_sol_reserve_pumpswap=self.min_initial_pool_sol_reserve_pumpswap,
            migration_observation_max_wait_seconds_pumpswap=self.migration_observation_max_wait_seconds_pumpswap,
        )
        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("candidate_hard_filter_cycle_failed", error=str(e))
            await asyncio.sleep(self.interval_seconds)

        logger.info("candidate_hard_filter_worker_stopped")

    async def stop(self) -> None:
        self._running = False

    async def _run_cycle(self) -> None:
        records = await self.candidate_store.get_by_status(CandidateStatus.DETECTED)
        grace_records = await self.candidate_store.get_by_status(CandidateStatus.HARD_FILTER_GRACE)
        records.extend(grace_records)
        if not records:
            return

        sol_price = await self._get_sol_price_usd()
        advanced = 0
        discarded = 0
        deferred = 0

        for record in records:
            identity_match = self._denylisted_identity_match(record)
            if identity_match is not None:
                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason=identity_match.reason,
                    notes=identity_match.notes,
                )
                discarded += 1
                logger.info(
                    "candidate_discarded_denylisted_identity",
                    mint=record.candidate.mint,
                    trade_venue=record.candidate.trade_venue.value,
                    detection_mode=record.candidate.detection_mode.value,
                    matched_field=identity_match.field,
                    matched_value=identity_match.value,
                )
                continue

            reserve_reason = self._reserve_reject_reason(record)
            if (
                reserve_reason == "hard_filter_missing_initial_sol_reserve"
                and self._should_wait_for_migration_observation(record)
            ):
                deferred += 1
                logger.debug(
                    "candidate_hard_filter_waiting_for_initial_pool_reserve",
                    mint=record.candidate.mint,
                    age_seconds=round(time.time() - record.t_detected, 2),
                )
                continue
            if reserve_reason is not None:
                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason=reserve_reason,
                    notes=(
                        f"initial_pool_sol_reserve={record.candidate.initial_pool_sol_reserve:.2f};"
                        f"floor={self.min_initial_pool_sol_reserve_pumpswap:.2f}"
                    ),
                )
                discarded += 1
                logger.info(
                    "candidate_discarded_initial_pool_reserve",
                    mint=record.candidate.mint,
                    trade_venue=record.candidate.trade_venue.value,
                    initial_pool_sol_reserve=round(record.candidate.initial_pool_sol_reserve, 4),
                    floor=self.min_initial_pool_sol_reserve_pumpswap,
                )
                continue

            if self._should_wait_for_migration_observation(record):
                deferred += 1
                logger.debug(
                    "candidate_hard_filter_waiting_for_migration_observation",
                    mint=record.candidate.mint,
                    age_seconds=round(time.time() - record.t_detected, 2),
                )
                continue

            if record.candidate.migration_immediate_dump:
                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason="hard_filter_migration_immediate_dump",
                    notes="migration_observation_immediate_dump",
                )
                discarded += 1
                logger.info(
                    "candidate_discarded_migration_immediate_dump",
                    mint=record.candidate.mint,
                    trade_venue=record.candidate.trade_venue.value,
                )
                continue

            liq_usd = self._known_liquidity_usd(record.candidate, sol_price)
            if liq_usd is not None and liq_usd > 0.0:
                record.candidate.initial_liquidity_usd = max(
                    float(record.candidate.initial_liquidity_usd or 0.0),
                    liq_usd,
                )

            floor = self._liquidity_floor(record.candidate.trade_venue)
            if liq_usd is not None and liq_usd > 0 and liq_usd < floor:
                if self._should_grace(record, liq_usd):
                    grace_until = record.t_detected + self.grace_window_seconds_pumpswap
                    if record.status != CandidateStatus.HARD_FILTER_GRACE:
                        await self.candidate_store.update(record)
                        await self.candidate_store.update_status(
                            record.candidate.mint,
                            CandidateStatus.HARD_FILTER_GRACE,
                            notes=(
                                "hard_filter_liquidity_grace "
                                f"liq_usd={liq_usd:.2f} floor={floor:.2f} "
                                f"grace_until={grace_until:.2f}"
                            ),
                        )
                        logger.info(
                            "candidate_hard_filter_grace",
                            mint=record.candidate.mint,
                            trade_venue=record.candidate.trade_venue.value,
                            liq_usd=round(liq_usd, 2),
                            floor=floor,
                            grace_until=round(grace_until, 2),
                        )
                    else:
                        await self.candidate_store.update(record)
                    deferred += 1
                    continue

                await self.candidate_store.update_status(
                    record.candidate.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason="hard_filter_liquidity_floor",
                    notes=f"liq_usd={liq_usd:.2f} floor={floor:.2f}",
                )
                discarded += 1
                logger.info(
                    "candidate_discarded_hard_filter",
                    mint=record.candidate.mint,
                    trade_venue=record.candidate.trade_venue.value,
                    liq_usd=round(liq_usd, 2),
                    floor=floor,
                )
                continue

            await self.candidate_store.update(record)
            await self.candidate_store.update_status(
                record.candidate.mint,
                CandidateStatus.HARD_FILTERED,
                notes=(
                    "hard_filter_pass"
                    if liq_usd is not None and liq_usd > 0.0
                    else "hard_filter_liquidity_pending"
                ),
            )
            advanced += 1
            logger.debug(
                "candidate_hard_filtered",
                mint=record.candidate.mint,
                trade_venue=record.candidate.trade_venue.value,
                liq_usd=(round(liq_usd, 2) if liq_usd is not None else None),
            )

        logger.info(
            "candidate_hard_filter_cycle_complete",
            total=len(records),
            advanced=advanced,
            discarded=discarded,
            deferred=deferred,
        )

    async def _get_sol_price_usd(self) -> float:
        try:
            raw = await self.valkey.client.get(SOL_PRICE_USD)
            return float(raw) if raw is not None else 0.0
        except Exception:
            return 0.0

    def _known_liquidity_usd(self, candidate, sol_price_usd: float) -> float | None:
        if float(candidate.initial_liquidity_usd or 0.0) > 0.0:
            return float(candidate.initial_liquidity_usd or 0.0)
        effective_liq_sol = candidate.effective_initial_liquidity_sol_value()
        if effective_liq_sol is not None and sol_price_usd > 0.0:
            return float(effective_liq_sol) * sol_price_usd
        return None

    def _liquidity_floor(self, venue: TradeVenue) -> float:
        if venue == TradeVenue.PUMPSWAP:
            return self.min_liq_usd_pumpswap
        if venue == TradeVenue.RAYDIUM:
            return self.min_liq_usd_raydium
        return self.min_liq_usd_pumpswap

    def _should_grace(self, record, liq_usd: float) -> bool:
        candidate = record.candidate
        if candidate.trade_venue == TradeVenue.PUMPSWAP:
            if candidate.detection_mode != DetectionMode.GRADUATION:
                return False
            if liq_usd < self.grace_min_liq_usd_pumpswap:
                return False
            grace_until = record.t_detected + self.grace_window_seconds_pumpswap
            return time.time() < grace_until

        if candidate.trade_venue == TradeVenue.RAYDIUM:
            if liq_usd < self.grace_min_liq_usd_raydium:
                return False
            grace_until = record.t_detected + self.grace_window_seconds_raydium
            return time.time() < grace_until

        return False

    def _reserve_reject_reason(self, record) -> str | None:
        candidate = record.candidate
        if not self._is_pumpswap_pool_candidate(candidate):
            return None
        if candidate.detection_mode in {
            DetectionMode.GRADUATION,
            DetectionMode.DIRECT_POOL,
        }:
            # Pump.fun -> PumpSwap migrations often arrive with sparse or low initial
            # reserve data that normalizes only after the first observation window.
            # PumpSwap direct pools show the same behavior; treat reserve as
            # advisory and rely on observation + liquidity/flow instead of
            # hard-rejecting here.
            return None
        return None

    def _should_wait_for_migration_observation(self, record) -> bool:
        candidate = record.candidate
        if not self._is_pumpswap_pool_candidate(candidate):
            return False
        if candidate.migration_observation_complete:
            return False
        age_seconds = max(0.0, time.time() - record.t_detected)
        return age_seconds < self.migration_observation_max_wait_seconds_pumpswap

    def _is_pumpswap_pool_candidate(self, candidate) -> bool:
        return (
            candidate.trade_venue == TradeVenue.PUMPSWAP
            and candidate.detection_mode in {DetectionMode.GRADUATION, DetectionMode.DIRECT_POOL}
        )

    def _denylisted_identity_match(self, record):
        candidate = record.candidate
        if not self._is_denylisted_identity_scope(candidate):
            return None
        return denylisted_candidate_identity_match(candidate)

    def _is_denylisted_identity_scope(self, candidate) -> bool:
        if candidate.trade_venue == TradeVenue.RAYDIUM:
            return candidate.detection_mode == DetectionMode.DIRECT_POOL
        return (
            candidate.trade_venue == TradeVenue.PUMPSWAP
            and candidate.detection_mode == DetectionMode.GRADUATION
        )
