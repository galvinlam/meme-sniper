"""Unit tests for CandidateQualityWorker."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.models import TokenCandidate, SourcePlatform, TradeVenue, DetectionMode
from src.services.candidate_store import CandidateRecord, CandidateStatus
from src.workers.candidate_quality_worker import CandidateQualityWorker


def make_record(
    mint="mint1",
    *,
    source=SourcePlatform.PUMPFUN,
    venue=TradeVenue.PUMPSWAP,
    mode=DetectionMode.BONDING,
    pool_address="",
):
    return CandidateRecord(
        candidate=TokenCandidate(
            mint=mint,
            source_platform=source,
            trade_venue=venue,
            detection_mode=mode,
            pool_address=pool_address,
        ),
        status=CandidateStatus.HARD_FILTERED,
    )


@pytest.fixture
def candidate_store():
    store = MagicMock()
    store.get_by_status = AsyncMock(return_value=[])
    store.update_status = AsyncMock()
    return store


@pytest.fixture
def worker(candidate_store):
    return CandidateQualityWorker(candidate_store=candidate_store, interval_seconds=1.0)


class TestCandidateQualityWorker:
    @pytest.mark.asyncio
    async def test_advances_valid_candidate(self, worker, candidate_store):
        candidate_store.get_by_status.return_value = [make_record()]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.QUALITY_CHECKED

    @pytest.mark.asyncio
    async def test_discards_unknown_source(self, worker, candidate_store):
        candidate_store.get_by_status.return_value = [make_record(source=SourcePlatform.UNKNOWN)]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "quality_unknown_source_platform"

    @pytest.mark.asyncio
    async def test_discards_missing_pool_for_graduation(self, worker, candidate_store):
        candidate_store.get_by_status.return_value = [
            make_record(
                venue=TradeVenue.RAYDIUM,
                mode=DetectionMode.GRADUATION,
                pool_address="",
            )
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "quality_missing_pool_address"

    @pytest.mark.asyncio
    async def test_allows_pumpswap_graduation_without_pool_address(self, worker, candidate_store):
        candidate_store.get_by_status.return_value = [
            make_record(
                venue=TradeVenue.PUMPSWAP,
                mode=DetectionMode.GRADUATION,
                pool_address="",
            )
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.QUALITY_CHECKED

    @pytest.mark.asyncio
    async def test_discards_missing_pool_for_direct_pool(self, worker, candidate_store):
        candidate_store.get_by_status.return_value = [
            make_record(
                venue=TradeVenue.PUMPSWAP,
                mode=DetectionMode.DIRECT_POOL,
                pool_address="",
            )
        ]

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "quality_missing_pool_address"
