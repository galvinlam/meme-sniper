"""Unit tests for CandidateHardFilterWorker."""

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.models import TokenCandidate, SourcePlatform, TradeVenue, DetectionMode
from src.services.candidate_store import CandidateRecord, CandidateStatus
from src.workers.candidate_hard_filter_worker import CandidateHardFilterWorker


def make_record(
    mint="mint1",
    *,
    name="",
    symbol="",
    venue=TradeVenue.PUMPSWAP,
    detection_mode=DetectionMode.BONDING,
    liq_sol=0.0,
    liq_usd=0.0,
    initial_pool_sol_reserve=0.0,
    migration_observation_complete=True,
    migration_immediate_dump=False,
    status=CandidateStatus.DETECTED,
    t_detected=None,
):
    return CandidateRecord(
        candidate=TokenCandidate(
            mint=mint,
            name=name,
            symbol=symbol,
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=venue,
            detection_mode=detection_mode,
            initial_liquidity_sol=liq_sol,
            initial_liquidity_usd=liq_usd,
            initial_pool_sol_reserve=initial_pool_sol_reserve,
            migration_observation_complete=migration_observation_complete,
            migration_immediate_dump=migration_immediate_dump,
        ),
        status=status,
        t_detected=t_detected or time.time(),
    )


@pytest.fixture
def candidate_store():
    store = MagicMock()
    store.get_by_status = AsyncMock(return_value=[])
    store.update = AsyncMock()
    store.update_status = AsyncMock()
    return store


@pytest.fixture
def valkey():
    valkey = MagicMock()
    valkey.client = MagicMock()
    valkey.client.get = AsyncMock(return_value="100.0")
    return valkey


@pytest.fixture
def worker(candidate_store, valkey):
    return CandidateHardFilterWorker(
        candidate_store=candidate_store,
        valkey=valkey,
        interval_seconds=1.0,
        min_liq_usd_pumpswap=10_000.0,
        min_liq_usd_raydium=12_000.0,
        grace_min_liq_usd_pumpswap=2_000.0,
        grace_window_seconds_pumpswap=120.0,
        grace_min_liq_usd_raydium=4_000.0,
        grace_window_seconds_raydium=120.0,
        min_initial_pool_sol_reserve_pumpswap=60.0,
        migration_observation_max_wait_seconds_pumpswap=12.0,
    )


class TestCandidateHardFilterWorker:
    @pytest.mark.asyncio
    async def test_discards_denylisted_hrp_pumpswap_graduation_identity(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [
                make_record(
                    name="Hormuz Reserve Protocol",
                    symbol="HRP",
                    venue=TradeVenue.PUMPSWAP,
                    detection_mode=DetectionMode.GRADUATION,
                    liq_usd=80_000.0,
                )
            ],
            [],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "denylisted_token_identity"
        assert "symbol=HRP" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_advances_candidate_when_liquidity_unknown(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [make_record(liq_sol=0.0, liq_usd=0.0, initial_pool_sol_reserve=0.0, venue=TradeVenue.RAYDIUM)],
            [],
        ]

        await worker._run_cycle()

        candidate_store.update_status.assert_called_once()
        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.HARD_FILTERED
        assert kwargs["notes"] == "hard_filter_liquidity_pending"

    @pytest.mark.asyncio
    async def test_discards_candidate_below_pumpswap_floor(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [make_record(liq_sol=50.0, initial_pool_sol_reserve=60.0)],
            [],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "hard_filter_liquidity_floor"

    @pytest.mark.asyncio
    async def test_graces_pumpswap_graduation_between_grace_min_and_floor(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [make_record(liq_usd=3_000.0, detection_mode=DetectionMode.GRADUATION, initial_pool_sol_reserve=60.0)],
            [],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.HARD_FILTER_GRACE
        assert "hard_filter_liquidity_grace" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_discards_grace_candidate_after_window_expires(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [],
            [
                make_record(
                    liq_usd=3_000.0,
                    detection_mode=DetectionMode.GRADUATION,
                    initial_pool_sol_reserve=60.0,
                    status=CandidateStatus.HARD_FILTER_GRACE,
                    t_detected=time.time() - 180,
                )
            ],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "hard_filter_liquidity_floor"

    @pytest.mark.asyncio
    async def test_advances_grace_candidate_when_liquidity_grows_above_floor(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [],
            [
                make_record(
                    liq_usd=15_000.0,
                    detection_mode=DetectionMode.GRADUATION,
                    initial_pool_sol_reserve=60.0,
                    status=CandidateStatus.HARD_FILTER_GRACE,
                )
            ],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.HARD_FILTERED
        assert kwargs["notes"] == "hard_filter_pass"

    @pytest.mark.asyncio
    async def test_uses_raydium_floor(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [make_record(venue=TradeVenue.RAYDIUM, liq_usd=3_000.0)],
            [],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert "floor=12000.00" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_graces_raydium_candidate_between_grace_min_and_floor(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [make_record(venue=TradeVenue.RAYDIUM, liq_usd=5_000.0, detection_mode=DetectionMode.DIRECT_POOL)],
            [],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.HARD_FILTER_GRACE
        assert "hard_filter_liquidity_grace" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_discards_raydium_grace_candidate_after_window_expires(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [],
            [
                make_record(
                    venue=TradeVenue.RAYDIUM,
                    liq_usd=5_000.0,
                    detection_mode=DetectionMode.DIRECT_POOL,
                    status=CandidateStatus.HARD_FILTER_GRACE,
                    t_detected=time.time() - 180,
                )
            ],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "hard_filter_liquidity_floor"

    @pytest.mark.asyncio
    async def test_advances_candidate_above_floor(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [make_record(liq_usd=15_000.0, initial_pool_sol_reserve=60.0)],
            [],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.HARD_FILTERED
        assert kwargs["notes"] == "hard_filter_pass"

    @pytest.mark.asyncio
    async def test_does_not_discard_pumpswap_graduation_below_initial_pool_reserve_floor(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [
                make_record(
                    liq_usd=15_000.0,
                    venue=TradeVenue.PUMPSWAP,
                    detection_mode=DetectionMode.GRADUATION,
                    initial_pool_sol_reserve=45.0,
                )
            ],
            [],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.HARD_FILTERED
        assert kwargs["notes"] == "hard_filter_pass"

    @pytest.mark.asyncio
    async def test_does_not_discard_pumpswap_direct_pool_below_initial_pool_reserve_floor(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [
                make_record(
                    liq_usd=15_000.0,
                    venue=TradeVenue.PUMPSWAP,
                    detection_mode=DetectionMode.DIRECT_POOL,
                    initial_pool_sol_reserve=45.0,
                )
            ],
            [],
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.HARD_FILTERED
        assert kwargs["notes"] == "hard_filter_pass"

    @pytest.mark.asyncio
    async def test_waits_for_pumpswap_migration_observation(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [
                make_record(
                    liq_usd=15_000.0,
                    venue=TradeVenue.PUMPSWAP,
                    detection_mode=DetectionMode.GRADUATION,
                    initial_pool_sol_reserve=60.0,
                    migration_observation_complete=False,
                    t_detected=time.time(),
                )
            ],
            [],
        ]

        await worker._run_cycle()

        candidate_store.update_status.assert_not_called()

    @pytest.mark.asyncio
    async def test_waits_for_missing_initial_pool_reserve_within_observation_window(self, worker, candidate_store):
        candidate_store.get_by_status.side_effect = [
            [
                make_record(
                    liq_usd=15_000.0,
                    venue=TradeVenue.PUMPSWAP,
                    detection_mode=DetectionMode.GRADUATION,
                    initial_pool_sol_reserve=0.0,
                    migration_observation_complete=False,
                    t_detected=time.time(),
                )
            ],
            [],
        ]

        await worker._run_cycle()

        candidate_store.update_status.assert_not_called()
