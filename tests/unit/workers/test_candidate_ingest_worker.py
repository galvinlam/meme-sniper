"""Unit tests for CandidateIngestWorker."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.events import TokenCandidateDetectedEvent
from src.domain.models import TokenCandidate, SourcePlatform, TradeVenue, DetectionMode
from src.services.pubsub import EventBus
from src.workers.candidate_ingest_worker import CandidateIngestWorker


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def candidate_store():
    store = MagicMock()
    store.get = AsyncMock(return_value=None)
    store.add = AsyncMock()
    store.update = AsyncMock()
    return store


@pytest.fixture
def worker(event_bus, candidate_store):
    activity_store = MagicMock()
    activity_store.record = AsyncMock()
    return CandidateIngestWorker(
        event_bus=event_bus,
        candidate_store=candidate_store,
        activity_store=activity_store,
    )


class TestCandidateIngestWorker:
    @pytest.mark.asyncio
    async def test_records_new_candidate(self, worker, candidate_store):
        event = TokenCandidateDetectedEvent(
            candidate=TokenCandidate(
                mint="mint1",
                name="Test",
                symbol="TEST",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.BONDING,
            )
        )

        await worker._on_candidate_detected(event)

        candidate_store.add.assert_called_once()
        worker.activity_store.record.assert_called_once_with("candidate_detected", "mint1")

    @pytest.mark.asyncio
    async def test_updates_existing_candidate(self, worker, candidate_store):
        existing = MagicMock()
        existing.candidate = TokenCandidate(
            mint="mint1",
            name="",
            symbol="",
            source_platform=SourcePlatform.UNKNOWN,
            trade_venue=TradeVenue.UNKNOWN,
            detection_mode=DetectionMode.UNKNOWN,
        )
        candidate_store.get.return_value = existing

        event = TokenCandidateDetectedEvent(
            candidate=TokenCandidate(
                mint="mint1",
                name="Test",
                symbol="TEST",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.RAYDIUM,
                detection_mode=DetectionMode.GRADUATION,
                pool_address="pool123",
                lp_mint="lp123",
                base_mint="mint1",
                quote_mint="So11111111111111111111111111111111111111112",
                pool_base_token_account="base_vault123",
                pool_quote_token_account="quote_vault123",
                token_decimals=6,
                quote_decimals=9,
            )
        )

        await worker._on_candidate_detected(event)

        candidate_store.update.assert_called_once()
        worker.activity_store.record.assert_not_called()
        assert existing.candidate.name == "Test"
        assert existing.candidate.trade_venue == TradeVenue.RAYDIUM
        assert existing.candidate.detection_mode == DetectionMode.GRADUATION
        assert existing.candidate.pool_address == "pool123"
        assert existing.candidate.lp_mint == "lp123"
        assert existing.candidate.base_mint == "mint1"
        assert existing.candidate.quote_mint == "So11111111111111111111111111111111111111112"
        assert existing.candidate.pool_base_token_account == "base_vault123"
        assert existing.candidate.pool_quote_token_account == "quote_vault123"
        assert existing.candidate.token_decimals == 6
        assert existing.candidate.quote_decimals == 9
