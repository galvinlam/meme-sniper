"""Unit tests for PumpSwapMigrationObserverWorker."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.events import NewPumpSwapPoolEvent, PumpSwapPoolRemovedEvent, PumpSwapTapeTradeEvent
from src.domain.models import DetectionMode, SourcePlatform, TokenCandidate, TradeVenue
from src.services.candidate_store import CandidateRecord, CandidateStatus
from src.services.pubsub import EventBus
from src.utils.pumpswap_migration import WSOL_MINT
from src.workers.pumpswap_migration_observer_worker import (
    ObservedSwap,
    PumpSwapMigrationObserverWorker,
    PumpSwapObservationState,
)


@pytest.fixture
def candidate_store():
    store = MagicMock()
    store.get = AsyncMock(return_value=None)
    store.update = AsyncMock()
    store.update_status = AsyncMock()
    return store


@pytest.fixture
def worker(candidate_store):
    return PumpSwapMigrationObserverWorker(
        wss_url="wss://example.test",
        helius=MagicMock(),
        event_bus=EventBus(),
        candidate_store=candidate_store,
        min_initial_sol_reserve=60.0,
        min_observation_seconds=3.0,
        max_observation_seconds=8.0,
        direct_pool_min_observation_seconds=5.0,
        direct_pool_max_observation_seconds=15.0,
        min_swaps=5,
        max_swaps=20,
        immediate_dump_sell_ratio_first_10=0.15,
        large_buy_ratio_first_3=0.10,
    )


class TestPumpSwapMigrationObserverWorker:
    @pytest.mark.asyncio
    async def test_keeps_monitor_running_for_missing_initial_reserve_graduation(self, worker, candidate_store):
        event = NewPumpSwapPoolEvent(
            mint="mint1",
            pool_address="pool1",
            creator="creator",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
        )
        candidate_store.get.return_value = CandidateRecord(
            candidate=TokenCandidate(
                mint="mint1",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.GRADUATION,
            ),
            status=CandidateStatus.DETECTED,
        )

        await worker._on_new_pool(event)

        candidate_store.update_status.assert_not_awaited()
        assert "pool1" in worker._monitors
        assert worker._monitors["pool1"].initial_reserve_pending is True

    @pytest.mark.asyncio
    async def test_starts_monitor_for_missing_initial_reserve_direct_pool(self, worker, candidate_store):
        event = NewPumpSwapPoolEvent(
            mint="mint1",
            pool_address="pool1",
            creator="creator",
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
        )
        candidate_store.get.return_value = CandidateRecord(
            candidate=TokenCandidate(
                mint="mint1",
                source_platform=SourcePlatform.PUMPSWAP_DIRECT,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.DIRECT_POOL,
            ),
            status=CandidateStatus.DETECTED,
        )

        await worker._on_new_pool(event)

        candidate_store.update_status.assert_not_awaited()
        assert "pool1" in worker._monitors
        assert worker._monitors["pool1"].initial_sol_reserve == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_starts_monitor_for_low_initial_reserve_direct_pool(self, worker, candidate_store):
        event = NewPumpSwapPoolEvent(
            mint="mint1",
            pool_address="pool1",
            creator="creator",
            initial_sol_reserve=25.0,
            initial_token_reserve=200_000_000.0,
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
        )
        candidate_store.get.return_value = CandidateRecord(
            candidate=TokenCandidate(
                mint="mint1",
                source_platform=SourcePlatform.PUMPSWAP_DIRECT,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.DIRECT_POOL,
            ),
            status=CandidateStatus.DETECTED,
        )

        await worker._on_new_pool(event)

        candidate_store.update_status.assert_not_awaited()
        assert "pool1" in worker._monitors
        assert worker._monitors["pool1"].initial_reserve_below_floor is True

    @pytest.mark.asyncio
    async def test_on_new_pool_starts_monitor_from_event_reserves(self, worker, candidate_store):
        event = NewPumpSwapPoolEvent(
            mint="mint1",
            pool_address="pool1",
            creator="creator",
            initial_sol_reserve=60.0,
            initial_token_reserve=200_000_000.0,
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
        )
        candidate_store.get.return_value = CandidateRecord(
            candidate=TokenCandidate(
                mint="mint1",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.GRADUATION,
            ),
            status=CandidateStatus.DETECTED,
        )

        await worker._on_new_pool(event)

        assert "pool1" in worker._monitors
        assert worker._monitors["pool1"].initial_sol_reserve == pytest.approx(60.0)
        candidate_store.update.assert_awaited()
        updated_record = candidate_store.update.await_args.args[0]
        assert updated_record.candidate.initial_pool_sol_reserve == pytest.approx(60.0)
        assert updated_record.candidate.initial_pool_sol_reserve_exact is True
        assert updated_record.candidate.initial_pool_sol_reserve_source == "watcher_event"

    @pytest.mark.asyncio
    async def test_tape_trade_backfills_missing_initial_reserve(self, worker, candidate_store):
        candidate_store.get.return_value = CandidateRecord(
            candidate=TokenCandidate(
                mint="mint1",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.GRADUATION,
            ),
            status=CandidateStatus.DETECTED,
        )
        worker._monitors["pool1"] = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=0.0,
            initial_token_reserve=0.0,
            migration_timestamp=1000.0,
            detection_mode=DetectionMode.GRADUATION,
            initial_reserve_pending=True,
        )

        await worker._on_tape_trade(
            PumpSwapTapeTradeEvent(
                mint="mint1",
                pool_address="pool1",
                signature="sig1",
                quote_mint=WSOL_MINT,
                signer="buyer1",
                direction="BUY",
                quote_amount=1.0,
                volume_usd=100.0,
                price_usd=0.001,
                current_quote_reserve=61.0,
                current_token_reserve=199_000_000.0,
                source_platform="pumpfun",
                trade_venue="pumpswap",
                detection_mode="graduation",
                timestamp=1001.0,
            )
        )

        state = worker._monitors["pool1"]
        assert state.initial_sol_reserve == pytest.approx(61.0)
        assert state.initial_token_reserve == pytest.approx(199_000_000.0)
        assert state.initial_reserve_pending is False
        assert state.initial_reserve_source == "tape_trade_bootstrap"
        assert state.initial_reserve_exact is False
        candidate_store.update.assert_awaited()
        updated_record = candidate_store.update.await_args.args[0]
        assert updated_record.candidate.bootstrap_pool_sol_reserve == pytest.approx(61.0)
        assert updated_record.candidate.bootstrap_pool_sol_reserve_source == "tape_trade_bootstrap"
        assert updated_record.candidate.initial_pool_sol_reserve == pytest.approx(0.0)
        assert updated_record.candidate.initial_pool_sol_reserve_exact is False

    @pytest.mark.asyncio
    async def test_heartbeat_retries_initial_reserve_from_transaction(self, worker, candidate_store):
        candidate_store.get.return_value = CandidateRecord(
            candidate=TokenCandidate(
                mint="mint1",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.GRADUATION,
            ),
            status=CandidateStatus.DETECTED,
        )
        worker.helius.get_transaction = AsyncMock(
            return_value={
                "meta": {
                    "logMessages": [],
                }
            }
        )
        worker._monitors["pool1"] = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=0.0,
            initial_token_reserve=0.0,
            migration_timestamp=1000.0,
            detection_mode=DetectionMode.GRADUATION,
            signature="sig1",
            initial_reserve_pending=True,
        )

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "src.workers.pumpswap_migration_observer_worker.extract_initial_pool_state_from_transaction",
                lambda tx: {"initial_sol_reserve": 72.0, "initial_token_reserve": 210_000_000.0},
            )
            mp.setattr("src.workers.pumpswap_migration_observer_worker.time.time", lambda: 1002.0)
            await worker._refresh_pending_initial_reserves()

        state = worker._monitors["pool1"]
        assert state.initial_sol_reserve == pytest.approx(72.0)
        assert state.initial_token_reserve == pytest.approx(210_000_000.0)
        assert state.initial_reserve_pending is False
        assert state.initial_reserve_retry_attempts == 1
        candidate_store.update.assert_awaited()
        updated_record = candidate_store.update.await_args.args[0]
        assert updated_record.candidate.initial_pool_sol_reserve == pytest.approx(72.0)
        assert updated_record.candidate.initial_pool_sol_reserve_exact is True
        assert updated_record.candidate.initial_pool_sol_reserve_source == "transaction_retry"

    @pytest.mark.asyncio
    async def test_pending_initial_reserve_monitor_is_not_finalized_too_early(self, worker, candidate_store):
        worker.pending_initial_reserve_max_wait_seconds = 180.0
        worker._monitors["pool1"] = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=0.0,
            initial_token_reserve=0.0,
            migration_timestamp=1000.0,
            detection_mode=DetectionMode.GRADUATION,
            signature="sig1",
            initial_reserve_pending=True,
        )
        worker._finalize_monitor = AsyncMock()

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("src.workers.pumpswap_migration_observer_worker.time.time", lambda: 1020.0)
            await worker._finalize_expired_monitors()

        worker._finalize_monitor.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_tape_trade_finalizes_monitor_after_min_swaps(self, worker, candidate_store):
        candidate_store.get.return_value = CandidateRecord(
            candidate=TokenCandidate(
                mint="mint1",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.GRADUATION,
            ),
            status=CandidateStatus.DETECTED,
        )
        worker._monitors["pool1"] = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=60.0,
            initial_token_reserve=200_000_000.0,
            migration_timestamp=1000.0,
            swaps=[
                ObservedSwap("a", "BUY", 1.0, 1001.0),
                ObservedSwap("b", "BUY", 1.0, 1002.0),
                ObservedSwap("c", "BUY", 1.0, 1003.0),
                ObservedSwap("d", "BUY", 1.0, 1004.0),
            ],
        )

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("src.workers.pumpswap_migration_observer_worker.time.time", lambda: 1005.0)
            await worker._on_tape_trade(
                PumpSwapTapeTradeEvent(
                    mint="mint1",
                    pool_address="pool1",
                    signature="sig1",
                    quote_mint=WSOL_MINT,
                    signer="buyer5",
                    direction="BUY",
                    quote_amount=1.0,
                    volume_usd=100.0,
                    price_usd=0.001,
                    current_quote_reserve=61.0,
                    current_token_reserve=199_000_000.0,
                    source_platform="pumpfun",
                    trade_venue="pumpswap",
                    detection_mode="graduation",
                    timestamp=1005.0,
                )
            )

        assert "pool1" not in worker._monitors
        candidate_store.update.assert_awaited()

    def test_evaluate_observation_flags_immediate_dump(self, worker):
        state = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=60.0,
            initial_token_reserve=200_000_000.0,
            migration_timestamp=1000.0,
            swaps=[
                ObservedSwap("a", "SELL", 4.0, 1001.0),
                ObservedSwap("b", "SELL", 3.0, 1001.1),
                ObservedSwap("c", "BUY", 1.0, 1001.2),
                ObservedSwap("d", "SELL", 3.0, 1001.3),
            ],
        )

        result = worker._evaluate_observation(state)

        assert result["immediate_dump"] is True
        assert result["classification"] == "immediate_dump"
        assert result["score"] == 0.0

    def test_evaluate_observation_penalizes_large_early_buy(self, worker):
        state = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=60.0,
            initial_token_reserve=200_000_000.0,
            migration_timestamp=1000.0,
            swaps=[
                ObservedSwap("a", "BUY", 7.0, 1001.0),
                ObservedSwap("b", "BUY", 1.0, 1001.1),
                ObservedSwap("c", "BUY", 1.0, 1001.2),
                ObservedSwap("d", "SELL", 1.0, 1001.3),
            ],
        )

        result = worker._evaluate_observation(state)

        assert result["large_sniper"] is True
        assert result["classification"] == "blowoff_watch"
        assert result["score"] < result["buy_ratio"]

    def test_evaluate_observation_marks_launch_warmup_as_zero_confidence_for_graduation(self, worker):
        state = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=60.0,
            initial_token_reserve=200_000_000.0,
            migration_timestamp=1000.0,
            swaps=[],
        )

        result = worker._evaluate_observation(state)

        assert result["classification"] == "launch_warmup"
        assert result["trade_count"] == 0
        assert result["score"] == 0.0
        assert result["observed_unique_buyers"] == 0

    def test_evaluate_observation_keeps_thin_initial_activity_for_direct_pool(self, worker):
        state = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=60.0,
            initial_token_reserve=200_000_000.0,
            migration_timestamp=1000.0,
            detection_mode=DetectionMode.DIRECT_POOL,
            swaps=[],
        )

        result = worker._evaluate_observation(state)

        assert result["classification"] == "thin_initial_activity"
        assert result["trade_count"] == 0

    def test_direct_pool_uses_longer_observation_window(self, worker):
        state = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=60.0,
            initial_token_reserve=200_000_000.0,
            migration_timestamp=1000.0,
            detection_mode=DetectionMode.DIRECT_POOL,
            swaps=[
                ObservedSwap("a", "BUY", 1.0, 1001.0),
                ObservedSwap("b", "BUY", 1.0, 1002.0),
                ObservedSwap("c", "BUY", 1.0, 1003.0),
                ObservedSwap("d", "BUY", 1.0, 1004.0),
                ObservedSwap("e", "BUY", 1.0, 1004.5),
            ],
        )

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("src.workers.pumpswap_migration_observer_worker.time.time", lambda: 1004.0)
            assert worker._should_finalize(state) is False
            mp.setattr("src.workers.pumpswap_migration_observer_worker.time.time", lambda: 1006.0)
            assert worker._should_finalize(state) is True

    @pytest.mark.asyncio
    async def test_pool_removed_stops_monitor(self, worker):
        worker._monitors["pool1"] = PumpSwapObservationState(
            mint="mint1",
            pool_address="pool1",
            initial_sol_reserve=60.0,
            initial_token_reserve=1000.0,
            migration_timestamp=1000.0,
        )

        await worker._on_pool_removed(
            PumpSwapPoolRemovedEvent(
                mint="mint1",
                pool_address="pool1",
                signature="sig-remove",
            )
        )

        assert "pool1" not in worker._monitors
