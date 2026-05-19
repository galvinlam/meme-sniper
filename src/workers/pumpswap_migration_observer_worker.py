"""Short-lived observer for fresh PumpSwap pools before normal momentum screening."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import structlog

from src.domain.events import (
    NewPumpSwapPoolEvent,
    PumpSwapObservationCompletedEvent,
    PumpSwapPoolRemovedEvent,
    PumpSwapTapeTradeEvent,
)
from src.domain.models import DetectionMode
from src.services.candidate_store import CandidateStatus, CandidateStore
from src.services.pubsub import EventBus
from src.watchers.pumpswap_watcher import WSOL_MINT
from src.utils.pumpswap_migration import extract_initial_pool_state_from_transaction

logger = structlog.get_logger(__name__)


@dataclass
class ObservedSwap:
    signer: str
    direction: str
    sol_amount: float
    timestamp: float


@dataclass
class PumpSwapObservationState:
    mint: str
    pool_address: str
    initial_sol_reserve: float
    initial_token_reserve: float
    migration_timestamp: float
    detection_mode: DetectionMode = DetectionMode.GRADUATION
    initial_reserve_below_floor: bool = False
    signature: str = ""
    initial_reserve_pending: bool = False
    initial_reserve_retry_attempts: int = 0
    last_initial_reserve_retry_at: float = 0.0
    initial_reserve_source: str = ""
    initial_reserve_exact: bool = False
    observed_at: float = field(default_factory=time.time)
    swaps: list[ObservedSwap] = field(default_factory=list)


class PumpSwapMigrationObserverWorker:
    """Observe the first seconds of PumpSwap pool flow before candidate promotion."""

    def __init__(
        self,
        wss_url: str,
        helius,
        event_bus: EventBus,
        candidate_store: CandidateStore,
        *,
        min_initial_sol_reserve: float = 60.0,
        min_observation_seconds: float = 3.0,
        max_observation_seconds: float = 8.0,
        direct_pool_min_observation_seconds: float | None = None,
        direct_pool_max_observation_seconds: float | None = None,
        min_swaps: int = 5,
        max_swaps: int = 20,
        immediate_dump_sell_ratio_first_10: float = 0.15,
        large_buy_ratio_first_3: float = 0.10,
        reconnect_delay_seconds: float = 5.0,
        heartbeat_interval_seconds: float = 1.0,
        idle_ping_threshold_seconds: float = 15.0,
        transaction_max_attempts: int = 24,
        transaction_retry_backoff_seconds: float = 5.0,
        pending_initial_reserve_max_wait_seconds: float = 180.0,
    ) -> None:
        self.wss_url = wss_url
        self.helius = helius
        self.event_bus = event_bus
        self.candidate_store = candidate_store
        self.min_initial_sol_reserve = max(0.0, min_initial_sol_reserve)
        self.min_observation_seconds = max(0.0, min_observation_seconds)
        self.max_observation_seconds = max(
            self.min_observation_seconds,
            max_observation_seconds,
        )
        self.direct_pool_min_observation_seconds = max(
            self.min_observation_seconds,
            float(direct_pool_min_observation_seconds)
            if direct_pool_min_observation_seconds is not None
            else 5.0,
        )
        self.direct_pool_max_observation_seconds = max(
            self.direct_pool_min_observation_seconds,
            float(direct_pool_max_observation_seconds)
            if direct_pool_max_observation_seconds is not None
            else 15.0,
        )
        self.min_swaps = max(1, min_swaps)
        self.max_swaps = max(self.min_swaps, max_swaps)
        self.immediate_dump_sell_ratio_first_10 = max(
            0.0, immediate_dump_sell_ratio_first_10
        )
        self.large_buy_ratio_first_3 = max(0.0, large_buy_ratio_first_3)
        self.reconnect_delay_seconds = max(0.0, reconnect_delay_seconds)
        self.heartbeat_interval_seconds = max(0.5, heartbeat_interval_seconds)
        self.idle_ping_threshold_seconds = max(1.0, idle_ping_threshold_seconds)
        self.transaction_max_attempts = max(1, transaction_max_attempts)
        self.transaction_retry_backoff_seconds = max(
            0.0, transaction_retry_backoff_seconds
        )
        self.pending_initial_reserve_max_wait_seconds = max(
            self.max_observation_seconds,
            float(pending_initial_reserve_max_wait_seconds),
        )
        self._running = False
        self._heartbeat_task: asyncio.Task | None = None
        self._monitors: dict[str, PumpSwapObservationState] = {}

    async def start(self) -> None:
        self._running = True
        self.event_bus.subscribe("new_pumpswap_pool", self._on_new_pool)
        self.event_bus.subscribe("pumpswap_pool_removed", self._on_pool_removed)
        self.event_bus.subscribe("pumpswap_tape_trade", self._on_tape_trade)
        self._heartbeat_task = asyncio.create_task(self._run_heartbeat())
        logger.info("pumpswap_migration_observer_worker_started")
        try:
            while self._running:
                await asyncio.sleep(self.heartbeat_interval_seconds)
        except asyncio.CancelledError:
            pass
        finally:
            if self._heartbeat_task is not None:
                self._heartbeat_task.cancel()
                self._heartbeat_task = None
        logger.info("pumpswap_migration_observer_worker_stopped")

    async def stop(self) -> None:
        self._running = False
        self.event_bus.unsubscribe("new_pumpswap_pool", self._on_new_pool)
        self.event_bus.unsubscribe("pumpswap_pool_removed", self._on_pool_removed)
        self.event_bus.unsubscribe("pumpswap_tape_trade", self._on_tape_trade)
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None

    async def _on_new_pool(self, event: NewPumpSwapPoolEvent) -> None:
        initial_sol_reserve = float(event.initial_sol_reserve or 0.0)
        initial_token_reserve = float(event.initial_token_reserve or 0.0)
        migration_timestamp = float(event.migration_timestamp or event.timestamp or time.time())

        if not event.pool_address:
            return

        initial_reserve_pending = False
        if initial_sol_reserve <= 0.0:
            if event.detection_mode == DetectionMode.GRADUATION:
                initial_reserve_pending = True
                logger.info(
                    "pumpswap_migration_observer_deferred_missing_initial_sol_reserve",
                    mint=event.mint,
                    pool_address=event.pool_address,
                    detection_mode=str(
                        event.detection_mode.value
                        if hasattr(event.detection_mode, "value")
                        else event.detection_mode
                    ),
                )
            else:
                logger.info(
                    "pumpswap_migration_observer_direct_pool_missing_initial_sol_reserve",
                    mint=event.mint,
                    pool_address=event.pool_address,
                    reason="missing_initial_sol_reserve_watch_only",
                )

        initial_reserve_below_floor = (
            0.0 < initial_sol_reserve < self.min_initial_sol_reserve
        )
        if initial_reserve_below_floor:
            if event.detection_mode == DetectionMode.GRADUATION:
                await self._update_candidate_status(
                    mint=event.mint,
                    status=CandidateStatus.DISCARDED,
                    discard_reason="hard_filter_initial_sol_reserve",
                    notes=(
                        f"initial_pool_sol_reserve={initial_sol_reserve:.4f};"
                        f"floor={self.min_initial_sol_reserve:.4f}"
                    ),
                )
                logger.info(
                    "pumpswap_migration_observer_rejected",
                    mint=event.mint,
                    pool_address=event.pool_address,
                    initial_sol_reserve=initial_sol_reserve,
                    min_initial_sol_reserve=self.min_initial_sol_reserve,
                    reason="initial_sol_reserve_too_low",
                )
                return
            logger.info(
                "pumpswap_migration_observer_direct_pool_low_initial_sol_reserve",
                mint=event.mint,
                pool_address=event.pool_address,
                initial_sol_reserve=initial_sol_reserve,
                min_initial_sol_reserve=self.min_initial_sol_reserve,
            )

        state = PumpSwapObservationState(
            mint=event.mint,
            pool_address=event.pool_address,
            initial_sol_reserve=initial_sol_reserve,
            initial_token_reserve=initial_token_reserve,
            migration_timestamp=migration_timestamp,
            detection_mode=event.detection_mode,
            initial_reserve_below_floor=initial_reserve_below_floor,
            signature=str(event.signature or ""),
            initial_reserve_pending=initial_reserve_pending,
            initial_reserve_source=("watcher_event" if initial_sol_reserve > 0.0 else ""),
            initial_reserve_exact=(initial_sol_reserve > 0.0),
        )
        self._monitors[event.pool_address] = state
        await self._upsert_candidate_metadata(state)
        logger.info(
            "pumpswap_migration_observer_started",
            mint=event.mint,
            pool_address=event.pool_address,
            initial_sol_reserve=initial_sol_reserve,
            detection_mode=str(
                event.detection_mode.value
                if hasattr(event.detection_mode, "value")
                else event.detection_mode
            ),
        )

    async def _on_tape_trade(self, event: PumpSwapTapeTradeEvent) -> None:
        state = self._monitors.get(event.pool_address)
        if state is None:
            return
        if event.quote_mint != WSOL_MINT:
            return

        if state.initial_sol_reserve <= 0.0 and float(event.current_quote_reserve or 0.0) > 0.0:
            state.initial_sol_reserve = float(event.current_quote_reserve or 0.0)
            if state.initial_token_reserve <= 0.0 and float(event.current_token_reserve or 0.0) > 0.0:
                state.initial_token_reserve = float(event.current_token_reserve or 0.0)
            state.initial_reserve_pending = False
            state.initial_reserve_source = "tape_trade_bootstrap"
            state.initial_reserve_exact = False
            await self._upsert_candidate_metadata(state)
            logger.info(
                "pumpswap_migration_observer_backfilled_initial_sol_reserve",
                mint=state.mint,
                pool_address=state.pool_address,
                source="tape_trade_bootstrap",
                initial_sol_reserve=state.initial_sol_reserve,
                initial_reserve_exact=False,
            )

        state.swaps.append(
            ObservedSwap(
                signer=str(event.signer or ""),
                direction=str(event.direction or ""),
                sol_amount=float(event.quote_amount or 0.0),
                timestamp=float(event.timestamp or time.time()),
            )
        )
        if self._should_finalize(state):
            await self._finalize_monitor(event.pool_address)

    async def _on_pool_removed(self, event: PumpSwapPoolRemovedEvent) -> None:
        removed = self._monitors.pop(event.pool_address, None)
        if removed is not None:
            logger.info(
                "pumpswap_migration_observer_stopped_pool_removed",
                mint=removed.mint,
                pool_address=event.pool_address,
                signature=event.signature,
            )

    async def _run_heartbeat(self) -> None:
        try:
            while self._running:
                await self._refresh_pending_initial_reserves()
                await self._finalize_expired_monitors()
                await asyncio.sleep(self.heartbeat_interval_seconds)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("pumpswap_migration_observer_heartbeat_failed", error=str(exc))

    async def _finalize_expired_monitors(self) -> None:
        now = time.time()
        for pool_address, state in list(self._monitors.items()):
            _, max_observation_seconds = self._observation_window_seconds(state)
            if state.initial_reserve_pending and (now - state.migration_timestamp) < self.pending_initial_reserve_max_wait_seconds:
                continue
            if (now - state.migration_timestamp) >= max_observation_seconds or (
                state.initial_reserve_pending and (now - state.migration_timestamp) >= self.pending_initial_reserve_max_wait_seconds
            ):
                await self._finalize_monitor(pool_address)

    async def _refresh_pending_initial_reserves(self) -> None:
        now = time.time()
        for state in list(self._monitors.values()):
            if state.initial_sol_reserve > 0.0 or not state.initial_reserve_pending:
                continue
            if state.detection_mode != DetectionMode.GRADUATION:
                continue
            if not state.signature:
                continue
            if state.initial_reserve_retry_attempts >= self.transaction_max_attempts:
                continue
            if state.last_initial_reserve_retry_at > 0.0 and (now - state.last_initial_reserve_retry_at) < self.transaction_retry_backoff_seconds:
                continue

            state.last_initial_reserve_retry_at = now
            state.initial_reserve_retry_attempts += 1
            try:
                tx = await self.helius.get_transaction(state.signature)
            except Exception as exc:
                logger.warning(
                    "pumpswap_migration_observer_initial_reserve_retry_failed",
                    mint=state.mint,
                    pool_address=state.pool_address,
                    signature=state.signature,
                    attempt=state.initial_reserve_retry_attempts,
                    error=str(exc),
                )
                continue

            recovered_state = extract_initial_pool_state_from_transaction(tx)
            recovered_sol = float(recovered_state.get("initial_sol_reserve") or 0.0)
            if recovered_sol <= 0.0:
                continue

            state.initial_sol_reserve = recovered_sol
            state.initial_token_reserve = max(
                state.initial_token_reserve,
                float(recovered_state.get("initial_token_reserve") or 0.0),
            )
            state.initial_reserve_pending = False
            state.initial_reserve_source = "transaction_retry"
            state.initial_reserve_exact = True
            await self._upsert_candidate_metadata(state)
            logger.info(
                "pumpswap_migration_observer_backfilled_initial_sol_reserve",
                mint=state.mint,
                pool_address=state.pool_address,
                signature=state.signature,
                source="transaction_retry",
                attempt=state.initial_reserve_retry_attempts,
                initial_sol_reserve=state.initial_sol_reserve,
                initial_reserve_exact=True,
            )

    def _should_finalize(self, state: PumpSwapObservationState) -> bool:
        elapsed = max(0.0, time.time() - state.migration_timestamp)
        if len(state.swaps) >= self.max_swaps:
            return True
        min_observation_seconds, _ = self._observation_window_seconds(state)
        if elapsed < min_observation_seconds:
            return False
        return len(state.swaps) >= self.min_swaps

    def _observation_window_seconds(
        self, state: PumpSwapObservationState
    ) -> tuple[float, float]:
        if state.detection_mode == DetectionMode.DIRECT_POOL:
            return (
                self.direct_pool_min_observation_seconds,
                self.direct_pool_max_observation_seconds,
            )
        return (self.min_observation_seconds, self.max_observation_seconds)

    async def _finalize_monitor(self, pool_address: str) -> None:
        state = self._monitors.pop(pool_address, None)
        if state is None:
            return

        if state.initial_reserve_pending:
            state.initial_reserve_pending = False
            if state.initial_sol_reserve <= 0.0 and not state.initial_reserve_source:
                state.initial_reserve_source = "unresolved"
                state.initial_reserve_exact = False

        result = self._evaluate_observation(state)
        await self._persist_observation(state, result)
        logger.info(
            "pumpswap_migration_observer_finalized",
            mint=state.mint,
            pool_address=pool_address,
            trade_count=result["trade_count"],
            score=round(result["score"], 4),
            buy_ratio=round(result["buy_ratio"], 4),
            immediate_dump=result["immediate_dump"],
            large_sniper=result["large_sniper"],
            classification=result["classification"],
        )
        await self.event_bus.publish(
            "pumpswap_migration_observation_completed",
            PumpSwapObservationCompletedEvent(
                mint=state.mint,
                pool_address=pool_address,
                trade_count=int(result["trade_count"]),
                classification=str(result["classification"]),
                timestamp=time.time(),
            ),
        )

    def _evaluate_observation(
        self, state: PumpSwapObservationState
    ) -> dict[str, float | bool | str | int]:
        trades = state.swaps[: self.max_swaps]
        if len(trades) < 3:
            classification = "thin_initial_activity"
            if state.detection_mode == DetectionMode.GRADUATION:
                classification = "launch_warmup"
            return {
                "score": 0.0,
                "buy_ratio": 0.0,
                "sell_ratio": 0.0,
                "trade_count": len(trades),
                "observed_unique_buyers": 0,
                "immediate_dump": False,
                "large_sniper": False,
                "classification": classification,
            }

        buy_count = sum(1 for trade in trades if trade.direction == "BUY")
        sell_count = sum(1 for trade in trades if trade.direction == "SELL")
        total = max(1, buy_count + sell_count)
        buy_ratio = buy_count / total
        sell_ratio = sell_count / total
        observed_unique_buyers = len(
            {
                trade.signer
                for trade in trades
                if trade.direction == "BUY" and trade.signer
            }
        )

        first_three = trades[:3]
        if state.initial_sol_reserve > 0.0:
            max_first_sol = max((trade.sol_amount for trade in first_three), default=0.0)
            first_three_large_buy_ratio = max_first_sol / max(state.initial_sol_reserve, 1e-12)
            large_sniper = first_three_large_buy_ratio >= self.large_buy_ratio_first_3
        else:
            large_sniper = False

        if state.initial_sol_reserve > 0.0:
            sell_sol_first_ten = sum(
                trade.sol_amount for trade in trades[:10] if trade.direction == "SELL"
            )
            sell_ratio_first_ten = sell_sol_first_ten / max(state.initial_sol_reserve, 1e-12)
            immediate_dump = sell_ratio_first_ten >= self.immediate_dump_sell_ratio_first_10
        else:
            immediate_dump = False

        score = buy_ratio
        classification = "developing_breakout"
        if immediate_dump:
            score = 0.0
            classification = "immediate_dump"
        elif large_sniper:
            score *= 0.7
            classification = "blowoff_watch"

        return {
            "score": score,
            "buy_ratio": buy_ratio,
            "sell_ratio": sell_ratio,
            "trade_count": len(trades),
            "observed_unique_buyers": observed_unique_buyers,
            "immediate_dump": immediate_dump,
            "large_sniper": large_sniper,
            "classification": classification,
        }

    async def _persist_observation(
        self,
        state: PumpSwapObservationState,
        result: dict[str, float | bool | str | int],
    ) -> None:
        record = await self._get_candidate_with_retry(state.mint)
        if record is None:
            return

        candidate = record.candidate
        candidate.initial_reserve_pending = bool(state.initial_reserve_pending)
        if state.initial_sol_reserve > 0.0:
            if state.initial_reserve_exact:
                candidate.initial_liquidity_sol = max(
                    candidate.initial_liquidity_sol,
                    state.initial_sol_reserve * 2.0,
                )
                candidate.initial_pool_sol_reserve = max(
                    candidate.initial_pool_sol_reserve,
                    state.initial_sol_reserve,
                )
                candidate.initial_token_reserve = max(
                    candidate.initial_token_reserve,
                    state.initial_token_reserve,
                )
                candidate.initial_pool_sol_reserve_source = str(
                    state.initial_reserve_source or candidate.initial_pool_sol_reserve_source or ""
                )
                candidate.initial_pool_sol_reserve_exact = True
            else:
                candidate.bootstrap_pool_sol_reserve = max(
                    candidate.bootstrap_pool_sol_reserve,
                    state.initial_sol_reserve,
                )
                candidate.bootstrap_token_reserve = max(
                    candidate.bootstrap_token_reserve,
                    state.initial_token_reserve,
                )
                candidate.bootstrap_pool_sol_reserve_source = str(
                    state.initial_reserve_source or candidate.bootstrap_pool_sol_reserve_source or ""
                )
                candidate.bootstrap_pool_sol_reserve_at = max(
                    float(candidate.bootstrap_pool_sol_reserve_at or 0.0),
                    time.time(),
                )
        elif not state.initial_reserve_pending and not candidate.exact_initial_pool_sol_reserve_value():
            candidate.initial_pool_sol_reserve_source = str(
                candidate.initial_pool_sol_reserve_source or state.initial_reserve_source or "unresolved"
            )
        candidate.migration_timestamp = candidate.migration_timestamp or state.migration_timestamp
        candidate.migration_observation_complete = True
        candidate.migration_observation_score = float(result["score"])
        candidate.migration_observation_trade_count = int(result["trade_count"])
        candidate.migration_observation_classification = str(result["classification"])
        candidate.migration_observed_unique_buyers = int(
            result.get("observed_unique_buyers", 0)
        )
        candidate.migration_buy_ratio = float(result["buy_ratio"])
        candidate.migration_sell_ratio = float(result["sell_ratio"])
        candidate.migration_immediate_dump = bool(result["immediate_dump"])
        candidate.migration_large_sniper = bool(result["large_sniper"])
        await self.candidate_store.update(record)

        notes = (
            f"migration_observation={result['classification']};"
            f"score={float(result['score']):.3f};"
            f"trades={int(result['trade_count'])};"
            f"buy_ratio={float(result['buy_ratio']):.3f};"
            f"large_sniper={bool(result['large_sniper'])}"
        )
        if state.initial_reserve_below_floor:
            notes += ";initial_reserve_below_floor=true"
        if state.initial_sol_reserve <= 0.0:
            notes += ";initial_reserve_missing=true"
        elif state.initial_reserve_source:
            notes += f";initial_reserve_source={state.initial_reserve_source};initial_reserve_exact={str(bool(state.initial_reserve_exact)).lower()}"
        if bool(result["immediate_dump"]):
            await self.candidate_store.update_status(
                state.mint,
                CandidateStatus.DISCARDED,
                discard_reason="hard_filter_migration_immediate_dump",
                notes=notes,
            )
            return

        if record.status in {CandidateStatus.DETECTED, CandidateStatus.HARD_FILTER_GRACE}:
            await self.candidate_store.update_status(
                state.mint,
                CandidateStatus.HARD_FILTERED,
                notes=notes,
            )

    async def _upsert_candidate_metadata(self, state: PumpSwapObservationState) -> None:
        record = await self._get_candidate_with_retry(state.mint)
        if record is None:
            return

        candidate = record.candidate
        candidate.initial_reserve_pending = bool(state.initial_reserve_pending)
        if state.initial_sol_reserve > 0.0:
            if state.initial_reserve_exact:
                candidate.initial_liquidity_sol = max(
                    candidate.initial_liquidity_sol,
                    state.initial_sol_reserve * 2.0,
                )
                candidate.initial_pool_sol_reserve = max(
                    candidate.initial_pool_sol_reserve,
                    state.initial_sol_reserve,
                )
                candidate.initial_token_reserve = max(
                    candidate.initial_token_reserve,
                    state.initial_token_reserve,
                )
                candidate.initial_pool_sol_reserve_source = str(
                    state.initial_reserve_source or candidate.initial_pool_sol_reserve_source or ""
                )
                candidate.initial_pool_sol_reserve_exact = True
            else:
                candidate.bootstrap_pool_sol_reserve = max(
                    candidate.bootstrap_pool_sol_reserve,
                    state.initial_sol_reserve,
                )
                candidate.bootstrap_token_reserve = max(
                    candidate.bootstrap_token_reserve,
                    state.initial_token_reserve,
                )
                candidate.bootstrap_pool_sol_reserve_source = str(
                    state.initial_reserve_source or candidate.bootstrap_pool_sol_reserve_source or ""
                )
                candidate.bootstrap_pool_sol_reserve_at = max(
                    float(candidate.bootstrap_pool_sol_reserve_at or 0.0),
                    time.time(),
                )
        elif not state.initial_reserve_pending and not candidate.exact_initial_pool_sol_reserve_value():
            candidate.initial_pool_sol_reserve_source = str(
                candidate.initial_pool_sol_reserve_source or state.initial_reserve_source or "unresolved"
            )
        candidate.migration_timestamp = candidate.migration_timestamp or state.migration_timestamp
        await self.candidate_store.update(record)

    async def _get_candidate_with_retry(self, mint: str, attempts: int = 6) -> object | None:
        for attempt in range(attempts):
            record = await self.candidate_store.get(mint)
            if record is not None:
                return record
            if attempt + 1 < attempts:
                await asyncio.sleep(0.25)
        return None

    async def _update_candidate_status(
        self,
        *,
        mint: str,
        status: CandidateStatus,
        discard_reason: str | None = None,
        notes: str | None = None,
    ) -> None:
        record = await self._get_candidate_with_retry(mint)
        if record is None:
            return
        await self.candidate_store.update_status(
            mint,
            status,
            discard_reason=discard_reason,
            notes=notes,
        )
