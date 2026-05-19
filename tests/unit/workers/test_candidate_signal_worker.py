"""Tests for candidate signal worker."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.events import TradeSignalEvent
from src.domain.models import DetectionMode, SourcePlatform, TokenCandidate, TradeVenue
from src.services.candidate_store import CandidateRecord, CandidateStatus
from src.services.hotlist_store import HotlistEntry, HotlistStatus
from src.services.pubsub import EventBus
from src.workers.candidate_signal_worker import CandidateSignalWorker


@pytest.fixture
def candidate_store():
    store = AsyncMock()
    store.get_by_status = AsyncMock(return_value=[])
    store.update_status = AsyncMock()
    return store


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def hotlist_store():
    store = MagicMock()
    store.get = AsyncMock(return_value=None)
    store.add = AsyncMock()
    return store


def _record(
    mint: str = "mint1",
    venue: TradeVenue = TradeVenue.PUMPSWAP,
    score: float = 85.0,
    signal_profile: str = "mature_continuation",
) -> CandidateRecord:
    candidate = TokenCandidate(
        mint=mint,
        source_platform=SourcePlatform.PUMPFUN,
        trade_venue=venue,
        detection_mode=DetectionMode.GRADUATION,
        initial_liquidity_usd=25_000.0,
        momentum_score=82.0,
        structure_score=62.0,
        maturity_score=62.0,
        maturity_delta=9.0,
        maturity_phase="developing",
        signal_profile=signal_profile,
        final_score=score,
        price_change_m5=12.5,
        volume_m5=15_000.0,
        volume_m15=22_000.0,
        volume_acceleration=2.1,
        m5_buys=20,
        m5_sells=5,
        m5_buyers=18,
        m5_sellers=4,
        migration_observation_complete=True,
        migration_observation_score=0.8,
        migration_observation_trade_count=6,
        migration_observation_classification="developing_breakout",
        migration_observed_unique_buyers=5,
        buy_pressure_ratio=0.8,
        buyer_breadth_ratio=0.72,
        new_buyers_ratio=0.75,
        top_wallet_share_estimate=0.25,
        current_liquidity_usd=25_000.0,
    )
    return CandidateRecord(candidate=candidate, status=CandidateStatus.MOMENTUM_TRACKING)


def _assert_pumpswap_grad_handoff_discarded(candidate_store, mint: str) -> None:
    candidate_store.update_status.assert_awaited_once_with(
        mint,
        CandidateStatus.DISCARDED,
        discard_reason="hotlist_owned_pumpswap_grad",
        notes="pumpswap_grad_handoff_to_hotlist",
    )


class TestCandidateSignalWorker:
    @pytest.mark.asyncio
    async def test_discards_denylisted_hrp_before_candidate_signal(self, candidate_store, event_bus):
        record = _record(venue=TradeVenue.PUMPSWAP, score=95.0)
        record.candidate.name = "Hormuz Reserve Protocol"
        record.candidate.symbol = "HRP"
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_awaited_once_with(
            "mint1",
            CandidateStatus.DISCARDED,
            discard_reason="denylisted_token_identity",
            notes="symbol=HRP",
        )

    @pytest.mark.asyncio
    async def test_emits_signal_and_marks_signaled(self, candidate_store, event_bus):
        record = _record(venue=TradeVenue.RAYDIUM, signal_profile="developing_breakout")
        record.candidate.current_liquidity_usd = 24_000.0
        record.candidate.volume_m5 = 38_000.0
        record.candidate.volume_m15 = 38_000.0
        record.candidate.m5_buys = 180
        record.candidate.m5_sells = 60
        record.candidate.m5_buyers = 96
        record.candidate.m5_sellers = 42
        record.candidate.buy_pressure_ratio = 0.74
        record.candidate.buyer_breadth_ratio = 0.42
        record.candidate.volume_acceleration = 0.82
        record.candidate.price_change_m5 = 24.0
        record.candidate.unique_traders_m5 = 28
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert len(received) == 1
        assert received[0].mint == "mint1"
        assert received[0].source == "candidate_pipeline"
        assert received[0].source_platform == "pumpfun"
        assert received[0].trade_venue == "raydium"
        assert received[0].detection_mode == "graduation"
        assert received[0].current_tape_gate == "candidate_current_tape"
        assert received[0].current_tape_failures == []
        candidate_store.update_status.assert_awaited_once_with(
            "mint1",
            CandidateStatus.SIGNALED,
            notes="candidate_signal score=85.00 threshold=78.00",
        )

    @pytest.mark.asyncio
    async def test_blocks_candidate_signal_on_recent_red_price_candle_when_m1_missing(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(venue=TradeVenue.RAYDIUM, signal_profile="developing_breakout")
        record.candidate.current_liquidity_usd = 188_331.43
        record.candidate.current_price_usd = 0.0005154
        record.candidate.price_change_m1 = None
        record.candidate.price_change_m5 = 6.71
        record.candidate.volume_m5 = 62_191.73
        record.candidate.volume_m15 = 186_575.19
        record.candidate.m5_buys = 580
        record.candidate.m5_sells = 220
        now = time.time()
        record.price_usd_history = [
            {"ts": now - 96.0, "price_usd": 0.0004978},
            {"ts": now - 68.0, "price_usd": 0.0005360},
        ]
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_below_threshold_is_retained(self, candidate_store, event_bus):
        record = _record(score=75.0)
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_raydium_uses_lower_signal_threshold(self, candidate_store, event_bus):
        record = _record(venue=TradeVenue.RAYDIUM, score=79.0)
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert len(received) == 1
        assert received[0].trade_venue == "raydium"

    @pytest.mark.asyncio
    async def test_raydium_direct_uses_higher_threshold(self, candidate_store, event_bus):
        record = _record(venue=TradeVenue.RAYDIUM, score=79.0)
        record.candidate.source_platform = SourcePlatform.RAYDIUM_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.t_detected -= 120.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_raydium_direct_candidate_without_hotlist_owner_is_retained_even_when_direct_flag_enabled(self, candidate_store, event_bus):
        record = _record(venue=TradeVenue.RAYDIUM, score=85.0)
        record.candidate.source_platform = SourcePlatform.RAYDIUM_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.t_detected -= 600.0
        record.candidate.current_liquidity_usd = 96_000.0
        record.candidate.volume_m5 = 36_000.0
        record.candidate.volume_m15 = 110_000.0
        record.candidate.m5_buys = 188
        record.candidate.m5_sells = 72
        record.candidate.m5_buyers = 92
        record.candidate.buy_pressure_ratio = 0.72
        record.candidate.buyer_breadth_ratio = 0.46
        record.candidate.momentum_score = 68.0
        record.candidate.structure_score = 64.0
        record.candidate.volume_acceleration = 0.66
        record.candidate.price_change_m5 = 8.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_requires_maturity_profile(self, candidate_store, event_bus):
        record = _record(score=90.0)
        record.candidate.signal_profile = "monitor"
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_raydium_direct_candidate_is_discarded_when_hotlist_already_owns_it(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(venue=TradeVenue.RAYDIUM, score=85.0)
        record.candidate.source_platform = SourcePlatform.RAYDIUM_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="organic_raydium",
            source_platform=SourcePlatform.RAYDIUM_DIRECT,
            trade_venue=TradeVenue.RAYDIUM,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_detail="organic_pool_clmm",
            t_added=record.t_detected,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        hotlist_store.add.assert_not_awaited()
        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="hotlist_owned_raydium_direct_pool",
            notes="raydium_direct_handoff_to_hotlist",
        )

    @pytest.mark.asyncio
    async def test_pumpswap_grad_rehydrates_hotlist_when_owner_missing(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=78.0, signal_profile="developing_breakout")
        record.candidate.pool_address = "pump_pool_1"
        record.candidate.current_liquidity_usd = 28_500.0
        record.candidate.current_price_usd = 0.000071
        record.candidate.price_change_m5 = 7.2
        record.candidate.m5_buys = 438
        record.candidate.m5_sells = 259
        record.candidate.volume_m5 = 72_948.0
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.000071}]
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        assert received == []
        _assert_pumpswap_grad_handoff_discarded(candidate_store, record.candidate.mint)
        hotlist_store.get.assert_awaited_once_with(record.candidate.mint)
        hotlist_store.add.assert_awaited_once()
        entry = hotlist_store.add.await_args.args[0]
        assert isinstance(entry, HotlistEntry)
        assert entry.mint == record.candidate.mint
        assert entry.source == "pump_grad"
        assert entry.source_detail == "default_pumpswap_grad"
        assert entry.pool_address == "pump_pool_1"
        assert entry.trade_venue == TradeVenue.PUMPSWAP
        assert entry.detection_mode == DetectionMode.GRADUATION
        assert entry.price_usd_history == [{"ts": 1.0, "price_usd": 0.000071}]
        assert entry.tracking_peak_price_usd == pytest.approx(0.000071)

    @pytest.mark.asyncio
    async def test_pumpswap_grad_rehydrates_hotlist_when_owner_is_dormant(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=78.0, signal_profile="developing_breakout")
        record.candidate.pool_address = "pump_pool_reclaim"
        record.candidate.current_liquidity_usd = 28_500.0
        record.candidate.current_price_usd = 0.000071
        record.candidate.price_change_m5 = 7.2
        record.candidate.m5_buys = 438
        record.candidate.m5_sells = 259
        record.candidate.volume_m5 = 72_948.0
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.000071}]
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address="stale_pool",
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        _assert_pumpswap_grad_handoff_discarded(candidate_store, record.candidate.mint)
        hotlist_store.add.assert_awaited_once()
        entry = hotlist_store.add.await_args.args[0]
        assert entry.pool_address == "pump_pool_reclaim"
        assert entry.status == HotlistStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_pumpswap_grad_rehydrates_dormant_owner_below_old_liq_volume_floor(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=78.0, signal_profile="developing_breakout")
        record.candidate.pool_address = "pump_pool_sustained"
        record.candidate.current_liquidity_usd = 23_500.0
        record.candidate.current_price_usd = 0.000090
        record.candidate.price_change_m5 = 3.34
        record.candidate.price_change_m1 = -0.02
        record.candidate.m5_buys = 1036
        record.candidate.m5_sells = 269
        record.candidate.m5_buyers = 4
        record.candidate.m5_sellers = 1
        record.candidate.buyer_identity_available = True
        record.candidate.buy_pressure_ratio = 0.80
        record.candidate.buyer_breadth_ratio = 0.80
        record.candidate.volume_m5 = 19_700.0
        record.candidate.volume_m15 = 0.0
        record.candidate.volume_acceleration = 1_337.0
        record.candidate.momentum_score = 94.0
        record.candidate.structure_score = 70.0
        record.price_usd_history = [
            {"ts": 1.0, "price_usd": 0.000075},
            {"ts": 2.0, "price_usd": 0.000080},
            {"ts": 3.0, "price_usd": 0.000087},
        ]
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address="stale_pool",
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        _assert_pumpswap_grad_handoff_discarded(candidate_store, record.candidate.mint)
        hotlist_store.add.assert_awaited_once()
        entry = hotlist_store.add.await_args.args[0]
        assert entry.pool_address == "pump_pool_sustained"
        assert entry.status == HotlistStatus.ACTIVE
        assert entry.price_usd_history[-1]["price_usd"] == pytest.approx(0.000090)
        assert entry.tracking_peak_price_usd == pytest.approx(0.000090)

    @pytest.mark.asyncio
    async def test_pumpswap_grad_does_not_rehydrate_dormant_owner_on_weak_reclaim(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=54.0, signal_profile="developing_breakout")
        record.candidate.pool_address = "pump_pool_churn"
        record.candidate.current_liquidity_usd = 22_500.0
        record.candidate.current_price_usd = 0.000071
        record.candidate.price_change_m5 = 11.6
        record.candidate.m5_buys = 650
        record.candidate.m5_sells = 160
        record.candidate.volume_m5 = 17_500.0
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.000071}]
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address="stale_pool",
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="dormant_pumpswap_grad_not_rehydrated",
            notes="pumpswap_grad_dormant_owner_failed_rehydration",
        )
        hotlist_store.add.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_rehydrates_dormant_owner_on_second_leg_reclaim(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=78.0, signal_profile="early_sniper")
        record.candidate.pool_address = "pump_pool_second_leg"
        record.candidate.current_liquidity_usd = 26_952.44
        record.candidate.current_price_usd = 0.0001489
        record.candidate.price_change_m5 = 9.55
        record.candidate.price_change_m1 = 30.54
        record.candidate.m5_buys = 652
        record.candidate.m5_sells = 610
        record.candidate.m5_buyers = None
        record.candidate.m5_sellers = None
        record.candidate.buyer_identity_available = False
        record.candidate.buy_pressure_ratio = 0.5906
        record.candidate.buyer_breadth_ratio = None
        record.candidate.volume_m5 = 64_835.19
        record.candidate.volume_m15 = 64_835.19
        record.candidate.momentum_score = 35.35
        record.candidate.structure_score = 52.71
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "launch_warmup"
        record.price_usd_history = [
            {"ts": 1.0, "price_usd": 0.0000816},
            {"ts": 2.0, "price_usd": 0.0001032},
        ]
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address="stale_pool",
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        _assert_pumpswap_grad_handoff_discarded(candidate_store, record.candidate.mint)
        hotlist_store.add.assert_awaited_once()
        entry = hotlist_store.add.await_args.args[0]
        assert entry.pool_address == "pump_pool_second_leg"
        assert entry.status == HotlistStatus.ACTIVE
        assert entry.tracking_peak_price_usd == pytest.approx(0.0001489)

    @pytest.mark.asyncio
    async def test_pumpswap_grad_second_leg_reclaim_still_blocks_low_liq_low_score(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=74.0, signal_profile="early_sniper")
        record.candidate.pool_address = "pump_pool_low_liq"
        record.candidate.current_liquidity_usd = 16_750.84
        record.candidate.current_price_usd = 0.000045
        record.candidate.price_change_m5 = 28.74
        record.candidate.price_change_m1 = 28.60
        record.candidate.m5_buys = 280
        record.candidate.m5_sells = 221
        record.candidate.buyer_identity_available = False
        record.candidate.buy_pressure_ratio = 0.6103
        record.candidate.volume_m5 = 21_839.22
        record.candidate.volume_m15 = 21_839.22
        record.candidate.momentum_score = 37.60
        record.candidate.structure_score = 61.07
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.000035}]
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address="stale_pool",
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="dormant_pumpswap_grad_not_rehydrated",
            notes="pumpswap_grad_dormant_owner_failed_rehydration",
        )
        hotlist_store.add.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_rehydrates_near_floor_high_participation_reclaim(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=78.0, signal_profile="developing_breakout")
        record.candidate.pool_address = "pump_pool_near_floor_participation"
        record.candidate.current_liquidity_usd = 19_650.0
        record.candidate.current_price_usd = 0.000074
        record.candidate.price_change_m5 = 7.0
        record.candidate.price_change_m1 = 2.0
        record.candidate.m5_buys = 1_650
        record.candidate.m5_sells = 275
        record.candidate.m5_buyers = None
        record.candidate.m5_sellers = None
        record.candidate.buyer_identity_available = False
        record.candidate.buy_pressure_ratio = 0.79
        record.candidate.buyer_breadth_ratio = None
        record.candidate.volume_m5 = 32_900.0
        record.candidate.volume_m15 = 32_900.0
        record.candidate.momentum_score = 58.0
        record.candidate.structure_score = 56.5
        record.price_usd_history = [
            {"ts": 1.0, "price_usd": 0.000069},
            {"ts": 2.0, "price_usd": 0.000072},
        ]
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address="stale_pool",
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        _assert_pumpswap_grad_handoff_discarded(candidate_store, record.candidate.mint)
        hotlist_store.add.assert_awaited_once()
        entry = hotlist_store.add.await_args.args[0]
        assert entry.pool_address == "pump_pool_near_floor_participation"
        assert entry.status == HotlistStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_pumpswap_grad_rehydrates_high_liq_second_leg_without_ratio_floor(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=74.0, signal_profile="arming")
        record.candidate.pool_address = "pump_pool_high_liq_second_leg"
        record.candidate.current_liquidity_usd = 72_497.21
        record.candidate.current_price_usd = 0.0008034
        record.candidate.price_change_m5 = 5.78
        record.candidate.price_change_m1 = 14.78
        record.candidate.m5_buys = 434
        record.candidate.m5_sells = 254
        record.candidate.m5_buyers = None
        record.candidate.m5_sellers = None
        record.candidate.buyer_identity_available = False
        record.candidate.buy_pressure_ratio = 0.6746
        record.candidate.buyer_breadth_ratio = None
        record.candidate.volume_m5 = 70_272.53
        record.candidate.volume_m15 = 70_272.53
        record.candidate.momentum_score = 44.95
        record.candidate.structure_score = 51.43
        record.price_usd_history = [
            {"ts": 1.0, "price_usd": 0.0006999},
            {"ts": 2.0, "price_usd": 0.0007082},
        ]
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address="stale_pool",
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        _assert_pumpswap_grad_handoff_discarded(candidate_store, record.candidate.mint)
        hotlist_store.add.assert_awaited_once()
        entry = hotlist_store.add.await_args.args[0]
        assert entry.pool_address == "pump_pool_high_liq_second_leg"
        assert entry.status == HotlistStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_raydium_direct_rehydrates_hotlist_when_owner_missing(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(venue=TradeVenue.RAYDIUM, score=85.0)
        record.candidate.source_platform = SourcePlatform.RAYDIUM_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.pool_address = "ray_pool_1"
        record.candidate.current_liquidity_usd = 68_000.0
        record.candidate.current_price_usd = 0.00011
        record.candidate.price_change_m5 = 2.5
        record.candidate.m5_buys = 84
        record.candidate.m5_sells = 30
        record.candidate.volume_m5 = 7_500.0
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.00011}]
        record.t_detected -= 600.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="hotlist_owned_raydium_direct_pool",
            notes="raydium_direct_handoff_to_hotlist",
        )
        hotlist_store.get.assert_awaited_once_with(record.candidate.mint)
        hotlist_store.add.assert_awaited_once()
        entry = hotlist_store.add.await_args.args[0]
        assert isinstance(entry, HotlistEntry)
        assert entry.mint == record.candidate.mint
        assert entry.source == "organic_raydium"
        assert entry.source_detail == "organic_pool_clmm"
        assert entry.pool_address == "ray_pool_1"
        assert entry.trade_venue == TradeVenue.RAYDIUM
        assert entry.detection_mode == DetectionMode.DIRECT_POOL
        assert entry.price_usd_history == [{"ts": 1.0, "price_usd": 0.00011}]
        assert entry.tracking_peak_price_usd == pytest.approx(0.00011)

    @pytest.mark.asyncio
    async def test_raydium_direct_rehydrates_hotlist_when_owner_is_dormant(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(venue=TradeVenue.RAYDIUM, score=85.0)
        record.candidate.source_platform = SourcePlatform.RAYDIUM_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.pool_address = "ray_pool_reclaim"
        record.candidate.current_liquidity_usd = 68_000.0
        record.candidate.current_price_usd = 0.00011
        record.candidate.price_change_m5 = 2.5
        record.candidate.m5_buys = 84
        record.candidate.m5_sells = 30
        record.candidate.volume_m5 = 7_500.0
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.00011}]
        record.t_detected -= 600.0
        candidate_store.get_by_status.return_value = [record]
        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="organic_raydium",
            source_platform=SourcePlatform.RAYDIUM_DIRECT,
            trade_venue=TradeVenue.RAYDIUM,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_detail="organic_pool_clmm",
            pool_address="stale_ray_pool",
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="hotlist_owned_raydium_direct_pool",
            notes="raydium_direct_handoff_to_hotlist",
        )
        hotlist_store.add.assert_awaited_once()
        entry = hotlist_store.add.await_args.args[0]
        assert entry.pool_address == "ray_pool_reclaim"
        assert entry.status == HotlistStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_raydium_direct_does_not_rehydrate_hotlist_without_live_market_context(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(venue=TradeVenue.RAYDIUM, score=85.0)
        record.candidate.source_platform = SourcePlatform.RAYDIUM_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.current_liquidity_usd = 0.0
        record.candidate.current_price_usd = 0.0
        record.price_usd_history = []
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="raydium_direct_dead_or_untradeable",
            notes="raydium_direct_candidate_closed_without_handoff",
        )
        hotlist_store.add.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_raydium_direct_does_not_rehydrate_when_hotlist_owner_is_cold(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(venue=TradeVenue.RAYDIUM, score=85.0)
        record.candidate.source_platform = SourcePlatform.RAYDIUM_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.pool_address = "ray_pool_cold"
        record.candidate.current_liquidity_usd = 146_000.0
        record.candidate.current_price_usd = 0.000125
        record.candidate.price_change_m5 = 0.4
        record.candidate.m5_buys = 54
        record.candidate.m5_sells = 54
        record.candidate.volume_m5 = 19_400.0
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.000125}]
        record.t_detected -= 10_800.0
        candidate_store.get_by_status.return_value = [record]

        cold_entry = HotlistEntry(
            mint=record.candidate.mint,
            source="organic_raydium",
            source_platform=SourcePlatform.RAYDIUM_DIRECT,
            trade_venue=TradeVenue.RAYDIUM,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_detail="organic_pool_clmm",
            pool_address=record.candidate.pool_address,
            t_added=record.t_detected,
            status=HotlistStatus.COLD,
        )
        hotlist_store.get.return_value = cold_entry

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="hotlist_closed_raydium_direct_pool",
            notes="raydium_direct_candidate_closed_by_hotlist_owner",
        )
        hotlist_store.add.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_does_not_rehydrate_when_hotlist_owner_is_cold(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=50.0, signal_profile="developing_breakout")
        record.candidate.pool_address = "pump_pool_cold"
        record.candidate.current_liquidity_usd = 28_500.0
        record.candidate.current_price_usd = 0.000071
        record.candidate.price_change_m5 = 1.8
        record.candidate.m5_buys = 42
        record.candidate.m5_sells = 39
        record.candidate.volume_m5 = 12_400.0
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.000071}]
        candidate_store.get_by_status.return_value = [record]

        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address=record.candidate.pool_address,
            t_added=record.t_detected,
            status=HotlistStatus.COLD,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        hotlist_store.add.assert_not_awaited()
        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="hotlist_closed_pumpswap_grad",
            notes="pumpswap_grad_candidate_closed_by_hotlist_owner",
        )

    @pytest.mark.asyncio
    async def test_pumpswap_grad_discards_dormant_owner_when_rehydration_fails(
        self,
        candidate_store,
        event_bus,
        hotlist_store,
    ):
        record = _record(score=78.0, signal_profile="developing_breakout")
        record.candidate.pool_address = "pump_pool_dormant"
        record.candidate.current_liquidity_usd = 16_000.0
        record.candidate.current_price_usd = 0.000044
        record.candidate.price_change_m5 = 1.2
        record.candidate.price_change_m1 = -2.5
        record.candidate.m5_buys = 44
        record.candidate.m5_sells = 41
        record.candidate.volume_m5 = 3_800.0
        record.candidate.volume_confirmation_usd = 3_800.0
        record.price_usd_history = [{"ts": 1.0, "price_usd": 0.000044}]
        candidate_store.get_by_status.return_value = [record]

        hotlist_store.get.return_value = HotlistEntry(
            mint=record.candidate.mint,
            source="pump_grad",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
            source_detail="default_pumpswap_grad",
            pool_address=record.candidate.pool_address,
            t_added=record.t_detected,
            status=HotlistStatus.DORMANT,
        )

        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
        )

        await worker._run_cycle()

        hotlist_store.add.assert_not_awaited()
        candidate_store.update_status.assert_awaited_once_with(
            record.candidate.mint,
            CandidateStatus.DISCARDED,
            discard_reason="dormant_pumpswap_grad_not_rehydrated",
            notes="pumpswap_grad_dormant_owner_failed_rehydration",
        )

    @pytest.mark.asyncio
    async def test_pumpswap_grad_arming_profile_is_not_emitted_directly(self, candidate_store, event_bus):
        record = _record(score=90.0, signal_profile="arming")
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_raydium_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_early_sniper_blocks_excessive_front_loaded_volatility(self, candidate_store, event_bus):
        record = _record(score=90.0, signal_profile="early_sniper")
        record.candidate.current_liquidity_usd = 42_000.0
        record.candidate.volume_m5 = 95_000.0
        record.candidate.volume_m15 = 110_000.0
        record.candidate.m5_buys = 320
        record.candidate.m5_sells = 110
        record.candidate.m5_buyers = 140
        record.candidate.m5_sellers = 58
        record.candidate.buy_pressure_ratio = 0.71
        record.candidate.buyer_breadth_ratio = 0.42
        record.candidate.volume_acceleration = 1.15
        record.candidate.price_change_m5 = 78.0
        record.candidate.price_change_m1 = 12.5
        record.tracking_liq_build_streak = 1
        record.tracking_volume_build_streak = 0
        record.tracking_buys_build_streak = 0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_early_sniper_allows_strong_vendor_breakout_above_40_percent_m5(self, candidate_store, event_bus):
        record = _record(score=86.0, signal_profile="early_sniper")
        record.candidate.current_liquidity_usd = 52_000.0
        record.candidate.volume_m5 = 120_000.0
        record.candidate.volume_m15 = 120_000.0
        record.candidate.m5_buys = 712
        record.candidate.m5_sells = 458
        record.candidate.m5_buyers = None
        record.candidate.m5_sellers = None
        record.candidate.buyer_identity_available = False
        record.candidate.buy_pressure_ratio = 0.608
        record.candidate.buyer_breadth_ratio = None
        record.candidate.price_change_m5 = 43.2
        record.candidate.price_change_m1 = 9.4
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.unique_traders_m5 = 0
        record.tracking_liq_fade_streak = 0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    async def test_breakout_rejects_thin_initial_activity_even_with_high_score(self, candidate_store, event_bus):
        record = _record(score=90.0, signal_profile="developing_breakout")
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.migration_observation_trade_count = 0
        record.candidate.m5_buys = 400
        record.candidate.volume_m5 = 80_000.0
        record.candidate.buy_pressure_ratio = 0.9
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_candidate_signal_uses_current_liquidity_when_available(self, candidate_store, event_bus):
        record = _record(venue=TradeVenue.RAYDIUM, score=90.0, signal_profile="developing_breakout")
        record.candidate.current_liquidity_usd = 31_500.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert len(received) == 1
        assert received[0].liq_usd == 31_500.0

    @pytest.mark.asyncio
    async def test_pumpswap_grad_early_signal_requires_liquidity_build(self, candidate_store, event_bus):
        record = _record(score=90.0, signal_profile="early_sniper")
        record.candidate.current_liquidity_usd = 24_000.0
        record.candidate.volume_m5 = 38_000.0
        record.candidate.volume_m15 = 44_000.0
        record.candidate.m5_buys = 180
        record.candidate.m5_sells = 60
        record.candidate.m5_buyers = 96
        record.candidate.m5_sellers = 42
        record.candidate.buy_pressure_ratio = 0.74
        record.candidate.buyer_breadth_ratio = 0.42
        record.candidate.volume_acceleration = 0.82
        record.candidate.price_change_m5 = 24.0
        record.candidate.unique_traders_m5 = 28
        record.liq_usd_history = [28_500.0, 24_000.0]
        record.tracking_peak_liq_usd = 28_500.0
        record.tracking_liq_fade_streak = 1
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []

    @pytest.mark.asyncio
    async def test_raydium_direct_requires_liquidity_build(self, candidate_store, event_bus):
        record = _record(venue=TradeVenue.RAYDIUM, score=90.0, signal_profile="arming")
        record.candidate.source_platform = SourcePlatform.RAYDIUM_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.t_detected -= 180.0
        record.candidate.current_liquidity_usd = 42_000.0
        record.candidate.volume_m5 = 42_000.0
        record.candidate.volume_m15 = 54_000.0
        record.candidate.m5_buys = 120
        record.candidate.m5_buyers = 70
        record.candidate.buy_pressure_ratio = 0.71
        record.candidate.buyer_breadth_ratio = 0.38
        record.candidate.momentum_score = 61.0
        record.candidate.structure_score = 52.0
        record.candidate.volume_acceleration = 0.78
        record.candidate.price_change_m5 = 18.0
        record.liq_usd_history = [46_000.0, 42_000.0]
        record.tracking_peak_liq_usd = 46_000.0
        record.tracking_liq_fade_streak = 1
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_raydium_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidates_require_signal_emission_flag(self, candidate_store, event_bus):
        record = _record(score=90.0, signal_profile="developing_breakout")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool"
        record.candidate.initial_liquidity_usd = 35_000.0
        record.candidate.m5_buys = 90
        record.candidate.m5_buyers = 45
        record.candidate.buy_pressure_ratio = 0.78
        record.candidate.buyer_breadth_ratio = 0.40
        record.candidate.volume_m5 = 18_000.0
        record.candidate.volume_m15 = 42_000.0
        record.candidate.volume_acceleration = 1.2
        record.candidate.unique_traders_m5 = 60
        record.t_detected -= 35.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_emits_when_enabled_and_guard_passes(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=86.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool"
        record.candidate.pool_address = "pump_pool_native"
        record.candidate.lp_mint = "lp_mint_native"
        record.candidate.base_mint = "mint1"
        record.candidate.quote_mint = "So11111111111111111111111111111111111111112"
        record.candidate.pool_base_token_account = "base_vault_native"
        record.candidate.pool_quote_token_account = "quote_vault_native"
        record.candidate.token_decimals = 6
        record.candidate.quote_decimals = 9
        record.candidate.initial_liquidity_usd = 90_000.0
        record.candidate.current_liquidity_usd = 90_000.0
        record.candidate.m5_buys = 20
        record.candidate.m5_sells = 2
        record.candidate.m5_buyers = 16
        record.candidate.buy_pressure_ratio = 0.90
        record.candidate.buyer_breadth_ratio = 0.40
        record.candidate.buy_volume_m5_usd = 900.0
        record.candidate.sell_volume_m5_usd = 100.0
        record.candidate.buy_sell_volume_ratio = 9.0
        record.candidate.volume_m5 = 1_000.0
        record.candidate.volume_m15 = 1_000.0
        record.candidate.volume_acceleration = 1.2
        record.candidate.price_change_m1 = 8.0
        record.candidate.price_change_m5 = 8.0
        record.candidate.unique_traders_m5 = 20
        record.candidate.two_sided_signer_ratio = 0.08
        record.candidate.same_signer_flip_ratio = 0.04
        record.candidate.top_wallet_share_estimate = 0.18
        gate_first_true_at = time.time() - 5.0
        record.notes = (
            "lane=direct_pool_scalp_audit;classification=direct_pool_scalp_audit;"
            f"gate_first_true_at={gate_first_true_at:.3f}"
        )
        record.momentum_cycle_count = 2
        record.t_detected -= 35.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert len(received) == 1
        assert received[0].source_detail == "direct_pool"
        assert received[0].pool_address == "pump_pool_native"
        assert received[0].lp_mint == "lp_mint_native"
        assert received[0].base_mint == "mint1"
        assert received[0].quote_mint == "So11111111111111111111111111111111111111112"
        assert received[0].pool_base_token_account == "base_vault_native"
        assert received[0].pool_quote_token_account == "quote_vault_native"
        assert received[0].token_decimals == 6
        assert received[0].quote_decimals == 9
        assert received[0].unique_traders_m5 == 20
        assert received[0].two_sided_signer_ratio == pytest.approx(0.08)
        assert received[0].same_signer_flip_ratio == pytest.approx(0.04)
        assert received[0].gate_first_true_at == pytest.approx(gate_first_true_at, abs=0.01)
        assert received[0].gate_to_signal_seconds is not None
        assert received[0].gate_to_signal_seconds <= 10.0
        candidate_store.update_status.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_uses_wss_log_activity_when_decode_lags(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=76.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_lp_control_pending"
        record.candidate.initial_liquidity_usd = 72_000.0
        record.candidate.current_liquidity_usd = 72_000.0
        record.candidate.m5_buys = 0
        record.candidate.m5_sells = 0
        record.candidate.m5_buyers = 0
        record.candidate.m5_sellers = 0
        record.candidate.unique_traders_m5 = 0
        record.candidate.wss_log_events_m5 = 32
        record.candidate.wss_log_buys_m5 = 28
        record.candidate.wss_log_sells_m5 = 4
        record.candidate.decoded_trade_count_m5 = 0
        record.candidate.tape_decode_coverage_ratio = 0.0
        record.candidate.tape_coverage_quality = "log_only"
        record.candidate.buy_pressure_ratio = 0.0
        record.candidate.buyer_breadth_ratio = 0.0
        record.candidate.buy_volume_m5_usd = 740.0
        record.candidate.sell_volume_m5_usd = 160.0
        record.candidate.buy_sell_volume_ratio = 4.625
        record.candidate.volume_m5 = 900.0
        record.candidate.volume_m15 = 900.0
        record.candidate.volume_acceleration = 1.0
        record.candidate.price_change_m1 = 6.0
        record.candidate.price_change_m5 = 9.0
        record.candidate.two_sided_signer_ratio = 0.0
        record.candidate.same_signer_flip_ratio = 0.0
        record.candidate.top_wallet_share_estimate = 0.0
        gate_first_true_at = time.time() - 6.0
        record.notes = (
            "lane=direct_pool_scalp_audit;classification=direct_pool_scalp_audit;"
            f"gate_first_true_at={gate_first_true_at:.3f}"
        )
        record.momentum_cycle_count = 2
        record.t_detected -= 35.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert len(received) == 1
        assert received[0].m5_buys == 28
        assert received[0].m5_sells == 4
        assert received[0].buy_pressure_ratio == pytest.approx(0.875)
        assert "direct_pool_scalp_audit_entry" in received[0].risk_flags
        assert received[0].gate_to_signal_seconds is not None
        assert received[0].gate_to_signal_seconds <= 10.0
        candidate_store.update_status.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_signal_worker_fires_on_next_cycle_after_gate_true(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=76.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_lp_control_pending"
        record.candidate.initial_liquidity_usd = 72_000.0
        record.candidate.current_liquidity_usd = 72_000.0
        record.candidate.wss_log_events_m5 = 32
        record.candidate.wss_log_buys_m5 = 28
        record.candidate.wss_log_sells_m5 = 4
        record.candidate.tape_coverage_quality = "log_only"
        record.candidate.buy_volume_m5_usd = 740.0
        record.candidate.sell_volume_m5_usd = 160.0
        record.candidate.volume_m5 = 900.0
        record.candidate.price_change_m1 = 6.0
        record.candidate.price_change_m5 = 9.0
        record.candidate.same_signer_flip_ratio = 0.0
        record.candidate.two_sided_signer_ratio = 0.0
        record.candidate.top_wallet_share_estimate = 0.0
        record.t_detected -= 35.0

        first_empty_cycle_seen = False
        gate_first_true_at = None
        gate_first_true_perf = None

        async def _records_by_cycle(status):
            nonlocal first_empty_cycle_seen, gate_first_true_at, gate_first_true_perf
            if not first_empty_cycle_seen:
                first_empty_cycle_seen = True
                return []
            if gate_first_true_at is None:
                gate_first_true_at = time.time()
                gate_first_true_perf = time.perf_counter()
                record.notes = (
                    "lane=direct_pool_scalp_audit;classification=direct_pool_scalp_audit;"
                    f"gate_first_true_at={gate_first_true_at:.3f}"
                )
            return [record]

        candidate_store.get_by_status.side_effect = _records_by_cycle
        received = []
        signaled = asyncio.Event()

        async def _capture(event: TradeSignalEvent):
            received.append(event)
            signaled.set()

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            interval_seconds=2.0,
            enable_pumpswap_direct_signal_emission=True,
        )

        task = asyncio.create_task(worker.start())
        try:
            await asyncio.wait_for(signaled.wait(), timeout=2.75)
        finally:
            await worker.stop()
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            else:
                await task

        assert len(received) == 1
        assert gate_first_true_perf is not None
        assert time.perf_counter() - gate_first_true_perf <= 2.75
        assert received[0].gate_to_signal_seconds is not None
        assert received[0].gate_to_signal_seconds <= 2.75

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_does_not_emit_before_twenty_five_second_confirmation(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=86.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_lp_control_pending"
        record.candidate.current_liquidity_usd = 90_000.0
        record.candidate.wss_log_events_m5 = 48
        record.candidate.wss_log_buys_m5 = 44
        record.candidate.wss_log_sells_m5 = 4
        record.candidate.tape_coverage_quality = "log_only"
        record.candidate.buy_volume_m5_usd = 1_200.0
        record.candidate.sell_volume_m5_usd = 100.0
        record.candidate.volume_m5 = 1_300.0
        record.candidate.price_change_m1 = 8.0
        record.candidate.price_change_m5 = 10.0
        record.notes = (
            "lane=direct_pool_scalp_audit;classification=direct_pool_scalp_audit;"
            f"gate_first_true_at={time.time() - 2.0:.3f}"
        )
        record.t_detected -= 24.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_blocks_unresolved_token_safety_even_with_wss_activity(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=86.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_token_safety_pending"
        record.candidate.current_liquidity_usd = 90_000.0
        record.candidate.wss_log_events_m5 = 48
        record.candidate.wss_log_buys_m5 = 44
        record.candidate.wss_log_sells_m5 = 4
        record.candidate.buy_volume_m5_usd = 1_200.0
        record.candidate.sell_volume_m5_usd = 100.0
        record.candidate.volume_m5 = 1_300.0
        record.candidate.price_change_m1 = 8.0
        record.candidate.price_change_m5 = 10.0
        record.notes = (
            "lane=direct_pool_scalp_audit;classification=direct_pool_scalp_audit;"
            f"gate_first_true_at={time.time() - 5.0:.3f}"
        )
        record.t_detected -= 45.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_does_not_emit_from_monitor_profile(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=86.0, signal_profile="monitor")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_creator_controls_lp"
        record.candidate.initial_liquidity_usd = 16_500.0
        record.candidate.m5_buys = 140
        record.candidate.m5_buyers = 78
        record.candidate.buy_pressure_ratio = 0.79
        record.candidate.buyer_breadth_ratio = 0.58
        record.candidate.volume_m5 = 26_000.0
        record.candidate.volume_m15 = 18_000.0
        record.candidate.volume_acceleration = 1.18
        record.candidate.momentum_score = 74.0
        record.candidate.structure_score = 49.0
        record.candidate.price_change_m5 = 20.0
        record.candidate.unique_traders_m5 = 84
        record.candidate.two_sided_signer_ratio = 0.08
        record.candidate.same_signer_flip_ratio = 0.05
        record.candidate.top_wallet_share_estimate = 0.18
        record.momentum_cycle_count = 2
        record.t_detected -= 75.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_does_not_emit_without_reconfirmation(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=86.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_creator_controls_lp"
        record.candidate.initial_liquidity_usd = 16_500.0
        record.candidate.current_liquidity_usd = 16_500.0
        record.candidate.m5_buys = 140
        record.candidate.m5_buyers = 78
        record.candidate.buy_pressure_ratio = 0.79
        record.candidate.buyer_breadth_ratio = 0.58
        record.candidate.volume_m5 = 26_000.0
        record.candidate.volume_m15 = 18_000.0
        record.candidate.volume_acceleration = 1.18
        record.candidate.momentum_score = 74.0
        record.candidate.structure_score = 49.0
        record.candidate.price_change_m5 = 20.0
        record.candidate.unique_traders_m5 = 84
        record.candidate.two_sided_signer_ratio = 0.08
        record.candidate.same_signer_flip_ratio = 0.05
        record.candidate.top_wallet_share_estimate = 0.18
        record.momentum_cycle_count = 1
        record.t_detected -= 75.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_early_sniper_does_not_emit_without_buyer_identity_or_observed_trade_quality(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=80.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_creator_controls_lp"
        record.candidate.initial_liquidity_usd = 45_000.0
        record.candidate.current_liquidity_usd = 45_000.0
        record.candidate.m5_buys = 211
        record.candidate.m5_sells = 132
        record.candidate.m5_buyers = 0
        record.candidate.m5_sellers = 0
        record.candidate.buy_pressure_ratio = 0.615
        record.candidate.buyer_breadth_ratio = 0.0
        record.candidate.volume_m5 = 157_410.89
        record.candidate.volume_m15 = 0.0
        record.candidate.volume_acceleration = 0.0
        record.candidate.momentum_score = 64.0
        record.candidate.structure_score = 42.0
        record.candidate.price_change_m5 = 61.79
        record.candidate.unique_traders_m5 = 0
        record.candidate.top_wallet_share_estimate = 1.0
        record.momentum_cycle_count = 2
        record.t_detected -= 150.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_fast_momentum_guard_no_longer_bypasses_scalp_lane(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=75.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_creator_controls_lp"
        record.candidate.initial_liquidity_usd = 14_500.0
        record.candidate.current_liquidity_usd = 14_500.0
        record.candidate.m5_buys = 145
        record.candidate.m5_sells = 28
        record.candidate.m5_buyers = 20
        record.candidate.m5_sellers = 13
        record.candidate.buy_pressure_ratio = 0.838
        record.candidate.buyer_breadth_ratio = 0.52
        record.candidate.volume_m5 = 42_000.0
        record.candidate.volume_m15 = 0.0
        record.candidate.volume_acceleration = 0.0
        record.candidate.momentum_score = 58.0
        record.candidate.structure_score = 32.0
        record.candidate.price_change_m5 = 46.0
        record.candidate.unique_traders_m5 = 12
        record.candidate.top_wallet_share_estimate = 0.41
        record.momentum_cycle_count = 2
        record.t_detected -= 35.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_fast_momentum_guard_does_not_emit_below_buyer_identity_floor(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=75.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_creator_controls_lp"
        record.candidate.initial_liquidity_usd = 14_500.0
        record.candidate.current_liquidity_usd = 14_500.0
        record.candidate.m5_buys = 145
        record.candidate.m5_sells = 28
        record.candidate.m5_buyers = 9
        record.candidate.m5_sellers = 0
        record.candidate.buy_pressure_ratio = 0.838
        record.candidate.buyer_breadth_ratio = 0.0
        record.candidate.volume_m5 = 42_000.0
        record.candidate.volume_m15 = 0.0
        record.candidate.volume_acceleration = 0.0
        record.candidate.momentum_score = 58.0
        record.candidate.structure_score = 32.0
        record.candidate.price_change_m5 = 46.0
        record.candidate.unique_traders_m5 = 11
        record.candidate.top_wallet_share_estimate = 1.0
        record.momentum_cycle_count = 2
        record.t_detected -= 35.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_unique_trader_floor_only_no_longer_bypasses_scalp_lane(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=75.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_creator_controls_lp"
        record.candidate.initial_liquidity_usd = 14_500.0
        record.candidate.current_liquidity_usd = 14_500.0
        record.candidate.m5_buys = 145
        record.candidate.m5_sells = 28
        record.candidate.m5_buyers = 0
        record.candidate.m5_sellers = 0
        record.candidate.buy_pressure_ratio = 0.838
        record.candidate.buyer_breadth_ratio = 0.0
        record.candidate.volume_m5 = 42_000.0
        record.candidate.volume_m15 = 0.0
        record.candidate.volume_acceleration = 0.0
        record.candidate.momentum_score = 58.0
        record.candidate.structure_score = 32.0
        record.candidate.price_change_m5 = 46.0
        record.candidate.unique_traders_m5 = 12
        record.candidate.top_wallet_share_estimate = 0.41
        record.momentum_cycle_count = 2
        record.t_detected -= 35.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_does_not_emit_after_sixty_second_window(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=86.0, signal_profile="early_sniper")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool"
        record.candidate.initial_liquidity_usd = 45_000.0
        record.candidate.current_liquidity_usd = 45_000.0
        record.candidate.m5_buys = 211
        record.candidate.m5_sells = 132
        record.candidate.buy_pressure_ratio = 0.615
        record.candidate.volume_m5 = 157_410.89
        record.candidate.price_change_m5 = 61.79
        record.t_detected -= 61.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_called()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_pending_safety_uses_standard_direct_pool_guard(self, candidate_store, event_bus):
        record = _record(score=90.0, signal_profile="developing_breakout")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool_token_safety_pending"
        record.candidate.initial_liquidity_usd = 20_500.0
        record.candidate.m5_buys = 90
        record.candidate.m5_buyers = 36
        record.candidate.buy_pressure_ratio = 0.65
        record.candidate.buyer_breadth_ratio = 0.31
        record.candidate.volume_m5 = 12_000.0
        record.candidate.volume_m15 = 36_000.0
        record.candidate.volume_acceleration = 0.86
        record.candidate.momentum_score = 63.0
        record.candidate.structure_score = 52.0
        record.candidate.maturity_score = 46.0
        record.candidate.price_change_m5 = 22.0
        record.momentum_cycle_count = 2
        record.t_detected -= 60.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_early_sniper_uses_earlier_threshold(self, candidate_store, event_bus):
        record = _record(score=77.0, signal_profile="early_sniper")
        record.candidate.current_liquidity_usd = 24_000.0
        record.candidate.volume_m5 = 38_000.0
        record.candidate.volume_m15 = 38_000.0
        record.candidate.m5_buys = 180
        record.candidate.m5_buyers = 64
        record.candidate.buy_pressure_ratio = 0.72
        record.candidate.buyer_breadth_ratio = 0.36
        record.candidate.volume_acceleration = 0.82
        record.candidate.price_change_m5 = 24.0
        record.candidate.unique_traders_m5 = 28
        record.candidate.maturity_score = 18.0
        record.candidate.maturity_delta = 0.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_arming_is_retained_even_above_old_tradeable_window_threshold(self, candidate_store, event_bus):
        record = _record(score=79.0, signal_profile="arming")
        record.candidate.current_liquidity_usd = 19_300.0
        record.candidate.volume_m5 = 33_985.0
        record.candidate.volume_m15 = 0.0
        record.candidate.m5_buys = 407
        record.candidate.m5_sells = 309
        record.candidate.m5_buyers = None
        record.candidate.m5_sellers = None
        record.candidate.buyer_identity_available = False
        record.candidate.buy_pressure_ratio = 0.568
        record.candidate.buyer_breadth_ratio = None
        record.candidate.volume_acceleration = 0.0
        record.candidate.price_change_m5 = 20.31
        record.candidate.price_change_m1 = 0.21
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.unique_traders_m5 = 0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_mature_continuation_can_emit_within_signal_window(self, candidate_store, event_bus):
        record = _record(score=90.0, signal_profile="mature_continuation")
        record.candidate.current_liquidity_usd = 112_000.0
        record.candidate.volume_m5 = 32_000.0
        record.candidate.volume_m15 = 182_000.0
        record.candidate.m5_buys = 188
        record.candidate.m5_sells = 34
        record.candidate.m5_buyers = 142
        record.candidate.m5_sellers = 26
        record.candidate.buy_pressure_ratio = 0.823
        record.candidate.buyer_breadth_ratio = 0.781
        record.candidate.price_change_m5 = 38.4
        record.candidate.price_change_m1 = 4.8
        record.candidate.momentum_score = 68.2
        record.candidate.structure_score = 70.4
        record.candidate.maturity_score = 84.7
        record.candidate.maturity_delta = 31.6
        record.momentum_cycle_count = 2
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_mature_continuation_requires_continuation_confirmation(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=90.0, signal_profile="mature_continuation")
        record.candidate.current_liquidity_usd = 76_000.0
        record.candidate.volume_m5 = 18_000.0
        record.candidate.volume_m15 = 70_000.0
        record.candidate.m5_buys = 108
        record.candidate.m5_sells = 36
        record.candidate.m5_buyers = 74
        record.candidate.m5_sellers = 28
        record.candidate.buy_pressure_ratio = 0.75
        record.candidate.buyer_breadth_ratio = 0.69
        record.candidate.price_change_m5 = 68.0
        record.candidate.price_change_m1 = -2.4
        record.candidate.momentum_score = 63.4
        record.candidate.structure_score = 64.8
        record.candidate.maturity_score = 78.6
        record.candidate.maturity_delta = 24.0
        record.momentum_cycle_count = 1
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_early_sniper_blocks_vendor_only_overextended_recovery(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=88.0, signal_profile="early_sniper")
        record.candidate.current_liquidity_usd = 26_900.0
        record.candidate.volume_m5 = 79_500.0
        record.candidate.volume_m15 = 79_500.0
        record.candidate.m5_buys = 669
        record.candidate.m5_sells = 291
        record.candidate.m5_buyers = 565
        record.candidate.buy_pressure_ratio = 0.697
        record.candidate.buyer_breadth_ratio = 0.864
        record.candidate.volume_acceleration = 0.52
        record.candidate.price_change_m5 = 58.2
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.unique_traders_m5 = 0
        record.candidate.maturity_score = 58.2
        record.candidate.structure_score = 53.7
        record.candidate.momentum_score = 82.5
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_early_sniper_blocks_when_buyer_seller_edge_is_too_small(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=88.0, signal_profile="early_sniper")
        record.candidate.current_liquidity_usd = 26_900.0
        record.candidate.volume_m5 = 79_500.0
        record.candidate.volume_m15 = 79_500.0
        record.candidate.m5_buys = 210
        record.candidate.m5_sells = 190
        record.candidate.m5_buyers = 88
        record.candidate.m5_sellers = 82
        record.candidate.buy_pressure_ratio = 0.69
        record.candidate.buyer_breadth_ratio = 0.52
        record.candidate.volume_acceleration = 0.88
        record.candidate.price_change_m5 = 24.0
        record.candidate.migration_observation_trade_count = 5
        record.candidate.migration_observation_classification = "developing_breakout"
        record.candidate.unique_traders_m5 = 36
        record.candidate.maturity_score = 42.0
        record.candidate.structure_score = 58.0
        record.candidate.momentum_score = 76.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_early_sniper_allows_vendor_flow_breakout_without_identity(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=78.0, signal_profile="early_sniper")
        record.liq_usd_history = [18_500.0, 20_200.0]
        record.tracking_peak_liq_usd = 20_200.0
        record.tracking_liq_build_streak = 1
        record.tracking_volume_build_streak = 1
        record.tracking_buys_build_streak = 1
        record.candidate.current_liquidity_usd = 20_200.0
        record.candidate.volume_m5 = 25_200.0
        record.candidate.volume_m15 = 0.0
        record.candidate.m5_buys = 471
        record.candidate.m5_sells = 371
        record.candidate.m5_buyers = None
        record.candidate.m5_sellers = None
        record.candidate.buyer_identity_available = False
        record.candidate.buy_pressure_ratio = 0.559
        record.candidate.buyer_breadth_ratio = None
        record.candidate.volume_acceleration = 0.0
        record.candidate.price_change_m5 = 21.8
        record.candidate.price_change_m1 = 18.9
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.unique_traders_m5 = 0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_early_sniper_allows_stretched_late_breakout_with_positive_m1(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=88.0, signal_profile="early_sniper")
        record.liq_usd_history = [28_000.0, 31_000.0]
        record.tracking_peak_liq_usd = 34_000.0
        record.tracking_liq_build_streak = 1
        record.candidate.current_liquidity_usd = 33_000.0
        record.candidate.volume_m5 = 82_000.0
        record.candidate.volume_m15 = 82_000.0
        record.candidate.m5_buys = 260
        record.candidate.m5_sells = 120
        record.candidate.m5_buyers = 118
        record.candidate.m5_sellers = 54
        record.candidate.buy_pressure_ratio = 0.74
        record.candidate.buyer_breadth_ratio = 0.69
        record.candidate.volume_acceleration = 1.02
        record.candidate.price_change_m5 = 61.0
        record.candidate.price_change_m1 = 9.0
        record.candidate.migration_observation_trade_count = 5
        record.candidate.migration_observation_classification = "developing_breakout"
        record.candidate.unique_traders_m5 = 42
        record.candidate.maturity_score = 44.0
        record.candidate.structure_score = 61.0
        record.candidate.momentum_score = 78.0
        record.momentum_cycle_count = 3
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_grad_early_sniper_blocks_stretched_shape_on_red_m1(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=88.0, signal_profile="early_sniper")
        record.liq_usd_history = [28_000.0, 31_000.0]
        record.tracking_peak_liq_usd = 34_000.0
        record.candidate.current_liquidity_usd = 33_000.0
        record.candidate.volume_m5 = 82_000.0
        record.candidate.volume_m15 = 82_000.0
        record.candidate.m5_buys = 260
        record.candidate.m5_sells = 120
        record.candidate.m5_buyers = 118
        record.candidate.m5_sellers = 54
        record.candidate.buy_pressure_ratio = 0.74
        record.candidate.buyer_breadth_ratio = 0.69
        record.candidate.volume_acceleration = 1.02
        record.candidate.price_change_m5 = 61.0
        record.candidate.price_change_m1 = -2.0
        record.candidate.migration_observation_trade_count = 5
        record.candidate.migration_observation_classification = "developing_breakout"
        record.candidate.unique_traders_m5 = 42
        record.candidate.maturity_score = 44.0
        record.candidate.structure_score = 61.0
        record.candidate.momentum_score = 78.0
        record.momentum_cycle_count = 3
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_allows_strong_m5_when_m15_is_still_building(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=90.0, signal_profile="developing_breakout")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool"
        record.candidate.initial_liquidity_usd = 21_500.0
        record.candidate.m5_buys = 92
        record.candidate.m5_buyers = 39
        record.candidate.buy_pressure_ratio = 0.70
        record.candidate.buyer_breadth_ratio = 0.34
        record.candidate.volume_m5 = 39_000.0
        record.candidate.volume_m15 = 18_000.0
        record.candidate.volume_acceleration = 1.05
        record.candidate.momentum_score = 64.0
        record.candidate.structure_score = 53.0
        record.candidate.price_change_m5 = 18.0
        record.candidate.unique_traders_m5 = 54
        record.candidate.two_sided_signer_ratio = 0.10
        record.candidate.same_signer_flip_ratio = 0.05
        record.candidate.top_wallet_share_estimate = 0.18
        record.momentum_cycle_count = 2
        record.t_detected -= 60.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_candidate_blocks_churny_tape(self, candidate_store, event_bus):
        record = _record(score=90.0, signal_profile="developing_breakout")
        record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
        record.candidate.detection_mode = DetectionMode.DIRECT_POOL
        record.candidate.source_detail = "direct_pool"
        record.candidate.initial_liquidity_usd = 35_000.0
        record.candidate.m5_buys = 90
        record.candidate.m5_buyers = 45
        record.candidate.buy_pressure_ratio = 0.78
        record.candidate.buyer_breadth_ratio = 0.40
        record.candidate.volume_m5 = 18_000.0
        record.candidate.volume_m15 = 42_000.0
        record.candidate.volume_acceleration = 1.2
        record.candidate.unique_traders_m5 = 60
        record.candidate.same_signer_flip_ratio = 0.26
        record.candidate.two_sided_signer_ratio = 0.44
        record.candidate.top_wallet_share_estimate = 0.45
        record.momentum_cycle_count = 2
        record.t_detected -= 120.0
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            enable_pumpswap_direct_signal_emission=True,
        )

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_breakout_uses_breakout_threshold(self, candidate_store, event_bus):
        record = _record(score=79.0, signal_profile="developing_breakout")
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_breakout_signals_at_new_threshold(self, candidate_store, event_bus):
        record = _record(score=82.0, signal_profile="developing_breakout")
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pumpswap_breakout_blocks_thin_initial_activity_without_recheck_shape(
        self,
        candidate_store,
        event_bus,
    ):
        record = _record(score=90.0, signal_profile="developing_breakout")
        record.candidate.migration_observation_score = 0.0
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.migration_observed_unique_buyers = 0
        record.candidate.initial_liquidity_usd = 23_000.0
        record.candidate.volume_m5 = 24_000.0
        record.candidate.m5_buys = 208
        record.candidate.buy_pressure_ratio = 0.688
        record.candidate.price_change_m5 = 35.86
        candidate_store.get_by_status.return_value = [record]

        received = []

        async def _capture(event: TradeSignalEvent):
            received.append(event)

        event_bus.subscribe("trade_signal", _capture)
        worker = CandidateSignalWorker(candidate_store=candidate_store, event_bus=event_bus)

        await worker._run_cycle()

        assert received == []
        candidate_store.update_status.assert_not_awaited()
