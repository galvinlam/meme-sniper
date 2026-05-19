"""Unit tests for CandidateMomentumWorker."""

import time
from unittest.mock import AsyncMock, MagicMock
from unittest.mock import patch
from types import SimpleNamespace

import pytest

from src.domain.models import TokenCandidate, SourcePlatform, TradeVenue, DetectionMode
from src.services.candidate_store import CandidateRecord, CandidateStatus
from src.workers.candidate_momentum_worker import CandidateMomentumWorker


def make_record(mint="mint1", venue=TradeVenue.PUMPSWAP):
    return CandidateRecord(
        candidate=TokenCandidate(
            mint=mint,
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=venue,
            detection_mode=DetectionMode.BONDING,
        ),
        status=CandidateStatus.QUALITY_CHECKED,
    )


def make_graduation_record(mint="mint1", venue=TradeVenue.PUMPSWAP):
    record = make_record(mint=mint, venue=venue)
    record.candidate.detection_mode = DetectionMode.GRADUATION
    return record


def make_direct_pool_record(mint="mint1"):
    record = make_record(mint=mint, venue=TradeVenue.PUMPSWAP)
    record.candidate.source_platform = SourcePlatform.PUMPSWAP_DIRECT
    record.candidate.detection_mode = DetectionMode.DIRECT_POOL
    record.candidate.source_detail = "direct_pool"
    return record


def make_raydium_grace_record(mint="mint1", liq_usd=5_000.0):
    record = make_record(mint=mint, venue=TradeVenue.RAYDIUM)
    record.status = CandidateStatus.HARD_FILTER_GRACE
    record.candidate.detection_mode = DetectionMode.DIRECT_POOL
    record.candidate.initial_liquidity_usd = liq_usd
    return record


def make_raydium_direct_record(mint="mint1"):
    record = make_record(mint=mint, venue=TradeVenue.RAYDIUM)
    record.candidate.detection_mode = DetectionMode.DIRECT_POOL
    return record


@pytest.fixture
def candidate_store():
    store = MagicMock()
    store.get_by_status = AsyncMock(return_value=[])
    store.update = AsyncMock()
    store.update_status = AsyncMock()
    return store


@pytest.fixture
def gecko_client():
    client = MagicMock()
    client.batch_get_token_data = AsyncMock(return_value={})
    return client


@pytest.fixture
def worker(candidate_store, gecko_client):
    return CandidateMomentumWorker(
        candidate_store=candidate_store,
        market_client=gecko_client,
        interval_seconds=1.0,
    )


@pytest.fixture
def fallback_client():
    client = MagicMock()
    client.batch_get_token_data = AsyncMock(return_value={})
    return client


@pytest.fixture
def tape_store():
    store = MagicMock()
    store.get_snapshots = AsyncMock(return_value={})
    return store


class TestCandidateMomentumWorker:
    def test_market_snapshot_tier_downgrades_weak_pumpswap_monitor(self, worker):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.momentum_cycle_count = 4
        record.candidate.signal_profile = "monitor"
        record.candidate.final_score = 34.0
        record.candidate.price_change_m5 = 2.0
        record.candidate.buy_pressure_ratio = 0.48
        record.candidate.current_liquidity_usd = 9_000.0

        assert worker._market_snapshot_tier_for_record(record) == "low"

    def test_market_snapshot_tier_keeps_tradeable_pumpswap_candidate_at_medium(self, worker):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.momentum_cycle_count = 3
        record.candidate.signal_profile = "arming"
        record.candidate.final_score = 66.0
        record.candidate.price_change_m5 = 18.0
        record.candidate.buy_pressure_ratio = 0.71
        record.candidate.current_liquidity_usd = 28_000.0

        assert worker._market_snapshot_tier_for_record(record) == "medium"

    def test_dead_pumpswap_grad_discards_stale_price_spike_when_tape_is_dead(self, worker):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.current_liquidity_usd = 3_100.0
        record.candidate.volume_m5 = 0.14
        record.candidate.volume_m15 = 28_000.0
        record.candidate.m5_buys = 23
        record.candidate.m5_buyers = 0
        record.candidate.price_change_m5 = 31.02

        assert worker._should_discard_dead_pumpswap_migration(record) is True

    @pytest.mark.asyncio
    async def test_pumpswap_grad_uses_vendor_base_and_merges_local_tape(self, candidate_store, gecko_client, tape_store):
        candidate_store.get_by_status.return_value = [make_graduation_record()]
        tape_store.get_snapshots.return_value = {
            "mint1": {
                "liq_usd": 25_000.0,
                "liq_known": True,
                "m5_buys": 80,
                "m5_sells": 15,
                "m5_buyers": 60,
                "m5_sellers": 10,
                "volume_m5": 18_000.0,
                "volume_m15": 42_000.0,
                "volume_m30": 60_000.0,
                "price_change_m5": 18.0,
                "price_change_m15": 22.0,
                "volume_m1": 2_800.0,
                "unique_traders_m5": 70,
                "pairs": [{"pairAddress": "pool1", "liquidity": {"usd": 25_000.0}}],
            }
        }
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 28_000.0,
                "liq_known": True,
                "m5_buys": 150,
                "m5_sells": 45,
                "m5_buyers": 90,
                "m5_sellers": 21,
                "volume_m5": 46_000.0,
                "volume_m15": 88_000.0,
                "volume_m30": 125_000.0,
                "price_change_m5": 24.0,
                "price_change_m15": 40.0,
            }
        }
        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            tape_store=tape_store,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        gecko_client.batch_get_token_data.assert_awaited_once_with(["mint1"])
        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.m5_buyers == 90
        assert candidate.volume_m15 == 88_000.0
        assert candidate.unique_traders_m5 == 70

    @pytest.mark.asyncio
    async def test_raydium_direct_market_request_keeps_vendor_as_decision_base(self, worker):
        record = make_raydium_direct_record("rayvendor")
        record.status = CandidateStatus.MOMENTUM_TRACKING
        snapshot_service = AsyncMock()
        snapshot_service.replace_interest = AsyncMock()
        snapshot_service.batch_get = AsyncMock(return_value={})
        worker.market_snapshot_service = snapshot_service

        await worker._fetch_market_data([record])

        request = snapshot_service.replace_interest.await_args.args[1][0]
        assert request.use_tape is True
        assert request.tape_as_primary is False
        assert request.skip_vendor_if_local_complete is False

    @pytest.mark.asyncio
    async def test_direct_pool_uses_extended_tape_window_for_buyer_metrics(
        self, candidate_store, gecko_client, tape_store
    ):
        record = make_direct_pool_record()
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        tape_store.get_snapshots.return_value = {
            "mint1": {
                "liq_usd": 32_000.0,
                "liq_known": True,
                "m5_buys": 120,
                "m5_sells": 24,
                "m5_buyers": 78,
                "m5_sellers": 16,
                "volume_m5": 21_000.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "price_change_m5": 14.0,
                "buy_pressure_ratio": 0.83,
                "buyer_breadth_ratio": 0.54,
                "pairs": [{"pairAddress": "pool1", "liquidity": {"usd": 32_000.0}}],
            }
        }
        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            tape_store=tape_store,
            tape_snapshot_max_age_seconds=45.0,
            direct_pool_tape_snapshot_max_age_seconds=180.0,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        gecko_client.batch_get_token_data.assert_awaited_once_with(["mint1"])
        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.m5_buyers == 78
        assert candidate.buyer_breadth_ratio == pytest.approx(0.54)
        assert tape_store.get_snapshots.await_args.kwargs["max_age_seconds"] == 180.0

    @pytest.mark.asyncio
    async def test_raydium_direct_inferrs_sustained_volume_from_hold_flow(
        self, candidate_store, gecko_client
    ):
        record = make_raydium_direct_record("rayhold")
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.tracking_liq_hold_streak = 200
        record.tracking_volume_hold_streak = 3
        record.tracking_buys_hold_streak = 150
        record.tracking_liq_fade_streak = 0
        record.tracking_lower_high_streak = 0
        candidate_store.get_by_status.side_effect = [[], [record], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "rayhold": {
                "liq_usd": 149_626.31,
                "liq_known": True,
                "price_usd": 0.0001302,
                "price_change_m1": 1.01,
                "price_change_m5": 2.55,
                "price_change_m15": 26.49,
                "m5_buys": 54,
                "m5_sells": 54,
                "m5_buyers": None,
                "m5_sellers": None,
                "volume_m5": 18_649.07,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "buy_pressure_ratio": 0.7143,
            }
        }

        test_worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )
        await test_worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        updated_record = update_args[0]
        candidate = updated_record.candidate
        assert candidate.volume_m15 == pytest.approx(55_947.21)
        assert candidate.volume_acceleration == pytest.approx(1.0)
        assert "market_window_inference=raydium_direct_hold_flow_proxy" in updated_record.notes

    @pytest.mark.asyncio
    async def test_direct_pool_uses_vendor_base_and_tape_signer_fields(
        self, candidate_store, gecko_client, tape_store
    ):
        record = make_direct_pool_record()
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        tape_store.get_snapshots.return_value = {
            "mint1": {
                "liq_usd": 8.38,
                "liq_known": True,
                "price_change_m5": 0.0,
                "price_change_m15": 0.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 0.0,
                "volume_m15": 0.0,
                "buy_pressure_ratio": 0.0,
                "buyer_breadth_ratio": 0.0,
                "unique_traders_m5": 91,
                "two_sided_signer_ratio": 0.07,
                "same_signer_flip_ratio": 0.03,
                "top_signer_trade_share": 0.11,
            }
        }
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 40_937.52,
                "liq_known": True,
                "m5_buys": 156,
                "m5_sells": 101,
                "m5_buyers": 75,
                "m5_sellers": 20,
                "volume_m5": 129_648.18,
                "volume_m15": 253_696.0,
                "volume_m30": 253_696.0,
                "price_change_m5": 1.94,
                "price_change_m15": 46.697,
                "buy_pressure_ratio": 0.607,
                "buyer_breadth_ratio": 0.292,
                "pairs": [{"pairAddress": "pool1", "liquidity": {"usd": 40_937.52}}],
            }
        }
        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            tape_store=tape_store,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.current_liquidity_usd == pytest.approx(40_937.52)
        assert candidate.m5_buyers == 75
        assert candidate.unique_traders_m5 == 91
        assert candidate.two_sided_signer_ratio == pytest.approx(0.07)

    @pytest.mark.asyncio
    async def test_direct_pool_candidate_reconciles_dex_base_with_gecko_fallback(
        self, candidate_store, gecko_client, fallback_client, tape_store
    ):
        record = make_direct_pool_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_timestamp = time.time() - 170.0
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_classification = "thin_initial_activity"
        candidate_store.get_by_status.side_effect = [[], [record], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 57_644.68,
                "liq_known": True,
                "m5_buys": 478,
                "m5_sells": 348,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 557_743.07,
                "volume_m15": 0.0,
                "price_change_m5": 743.0,
                "buy_pressure_ratio": 0.5787,
                "buyer_breadth_ratio": 0.0,
            }
        }
        fallback_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 56_908.35,
                "liq_known": True,
                "m5_buys": 463,
                "m5_sells": 338,
                "m5_buyers": 164,
                "m5_sellers": 31,
                "volume_m5": 553_484.77,
                "volume_m15": 553_484.77,
                "volume_m30": 553_484.77,
                "price_change_m5": 77.203,
                "price_change_m15": 77.203,
                "buy_pressure_ratio": 0.5780,
                "buyer_breadth_ratio": 0.8410,
                "pairs": [{"pairAddress": "pool1", "liquidity": {"usd": 56_908.35}}],
            }
        }
        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            fallback_client=fallback_client,
            tape_store=tape_store,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.price_change_m5 == pytest.approx(77.203)
        assert candidate.m5_buyers == 164
        assert candidate.current_liquidity_usd == pytest.approx(56_908.35)
        candidate_store.update_status.assert_awaited_once()
        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "momentum_below_threshold"

    @pytest.mark.asyncio
    async def test_direct_pool_monitor_expires_after_scalp_window(
        self, candidate_store, gecko_client
    ):
        record = make_direct_pool_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_timestamp = time.time() - 240.0
        record.candidate.signal_profile = "monitor"
        record.candidate.final_score = 20.0
        record.candidate.price_change_m5 = 1.0
        candidate_store.get_by_status.side_effect = [[], [record], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 10_000.0,
                "liq_known": True,
                "m5_buys": 10,
                "m5_sells": 8,
                "m5_buyers": 8,
                "m5_sellers": 6,
                "volume_m5": 1_200.0,
                "volume_m15": 1_200.0,
                "price_change_m5": 1.0,
            }
        }
        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        candidate_store.update_status.assert_awaited_once()
        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "momentum_below_threshold"

    def test_pumpswap_grad_early_lane_ignores_thin_initial_activity(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 180.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 32_000.0
        candidate.volume_m5 = 54_000.0
        candidate.volume_m15 = 20_000.0
        candidate.m5_buys = 140
        candidate.m5_sells = 42
        candidate.m5_buyers = 0
        candidate.buy_pressure_ratio = 0.72
        candidate.buyer_breadth_ratio = 0.0
        candidate.volume_acceleration = 0.92
        candidate.price_change_m5 = 34.0
        candidate.migration_observation_score = 0.0
        candidate.migration_observation_trade_count = 0
        candidate.migration_observation_classification = "thin_initial_activity"
        candidate.momentum_score = 55.0
        candidate.structure_score = 44.0
        candidate.maturity_score = 18.0
        candidate.maturity_delta = 0.0

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="ignition")
        unified = SimpleNamespace(conviction=70.0)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)

        assert lane["signal_profile"] == "early_sniper"
        assert float(lane["score"]) >= 74.0

    def test_pumpswap_grad_launch_warmup_is_treated_as_degraded_launch_data(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 180.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.migration_observation_trade_count = 0
        candidate.migration_observation_classification = "launch_warmup"
        candidate.unique_traders_m5 = 0
        candidate.buyer_identity_available = False

        assert worker._has_degraded_pumpswap_grad_launch_data(candidate) is True

    def test_pumpswap_grad_recovery_lane_promotes_strong_live_flow_after_thin_first_read(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 900.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 26_000.0
        candidate.volume_m5 = 38_000.0
        candidate.volume_m15 = 92_000.0
        candidate.m5_buys = 180
        candidate.m5_sells = 72
        candidate.m5_buyers = 64
        candidate.buy_pressure_ratio = 0.72
        candidate.buyer_breadth_ratio = 0.36
        candidate.volume_acceleration = 0.58
        candidate.price_change_m5 = 28.0
        candidate.migration_observation_score = 0.0
        candidate.migration_observation_trade_count = 0
        candidate.migration_observation_classification = "thin_initial_activity"
        candidate.unique_traders_m5 = 24
        candidate.momentum_score = 47.0
        candidate.structure_score = 38.0
        candidate.maturity_score = 20.0
        candidate.maturity_delta = 0.0

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="ignition")
        unified = SimpleNamespace(conviction=56.0)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)

        assert lane["signal_profile"] == "arming"
        assert "recommended_lane=developing_continuation" in lane["notes"]

    def test_pumpswap_grad_recovery_does_not_promote_vendor_only_overextended_shape(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 300.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 26_900.0
        candidate.volume_m5 = 79_500.0
        candidate.volume_m15 = 79_500.0
        candidate.m5_buys = 669
        candidate.m5_sells = 291
        candidate.m5_buyers = 565
        candidate.buy_pressure_ratio = 0.697
        candidate.buyer_breadth_ratio = 0.864
        candidate.volume_acceleration = 0.52
        candidate.price_change_m5 = 58.2
        candidate.migration_observation_score = 0.0
        candidate.migration_observation_trade_count = 0
        candidate.migration_observation_classification = "thin_initial_activity"
        candidate.unique_traders_m5 = 0
        candidate.momentum_score = 82.5
        candidate.structure_score = 53.7
        candidate.maturity_score = 58.2
        candidate.maturity_delta = 51.5

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="ignition")
        unified = SimpleNamespace(conviction=72.0)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)

        assert lane["signal_profile"] != "early_sniper"

    def test_pumpswap_grad_early_lane_allows_stretched_late_breakout_with_positive_m1(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 240.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 36_000.0
        candidate.volume_m5 = 82_000.0
        candidate.volume_m15 = 82_000.0
        candidate.m5_buys = 240
        candidate.m5_sells = 102
        candidate.m5_buyers = 122
        candidate.m5_sellers = 41
        candidate.buy_pressure_ratio = 0.76
        candidate.buyer_breadth_ratio = 0.75
        candidate.volume_acceleration = 0.95
        candidate.price_change_m5 = 61.0
        candidate.price_change_m1 = 8.0
        candidate.migration_observation_score = 0.55
        candidate.migration_observation_trade_count = 5
        candidate.migration_observation_classification = "developing_breakout"
        candidate.unique_traders_m5 = 42
        candidate.momentum_score = 72.0
        candidate.structure_score = 58.0
        candidate.maturity_score = 24.0
        candidate.maturity_delta = 0.0

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="ignition")
        unified = SimpleNamespace(conviction=72.0)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)

        assert lane["signal_profile"] == "early_sniper"

    def test_pumpswap_grad_early_lane_requires_meaningful_buy_side_edge(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 180.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 32_000.0
        candidate.volume_m5 = 54_000.0
        candidate.volume_m15 = 54_000.0
        candidate.m5_buys = 210
        candidate.m5_sells = 190
        candidate.m5_buyers = 88
        candidate.m5_sellers = 82
        candidate.buy_pressure_ratio = 0.69
        candidate.buyer_breadth_ratio = 0.52
        candidate.volume_acceleration = 0.92
        candidate.price_change_m5 = 24.0
        candidate.migration_observation_score = 0.5
        candidate.migration_observation_trade_count = 5
        candidate.migration_observation_classification = "developing_breakout"
        candidate.unique_traders_m5 = 36
        candidate.momentum_score = 72.0
        candidate.structure_score = 52.0
        candidate.maturity_score = 18.0
        candidate.maturity_delta = 0.0

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="ignition")
        unified = SimpleNamespace(conviction=70.0)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)
        assert lane["signal_profile"] != "early_sniper"

    def test_pumpswap_grad_vendor_breakout_promotes_degraded_launch_on_real_build(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 600.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 20_200.0
        candidate.volume_m5 = 25_200.0
        candidate.volume_m15 = 0.0
        candidate.m5_buys = 471
        candidate.m5_sells = 371
        candidate.m5_buyers = None
        candidate.m5_sellers = None
        candidate.buyer_identity_available = False
        candidate.buy_pressure_ratio = 0.559
        candidate.buyer_breadth_ratio = None
        candidate.volume_acceleration = 0.0
        candidate.price_change_m5 = 21.8
        candidate.price_change_m1 = 18.9
        candidate.migration_observation_trade_count = 0
        candidate.migration_observation_classification = "thin_initial_activity"
        candidate.unique_traders_m5 = 0
        candidate.momentum_score = 31.8
        candidate.structure_score = 49.4
        candidate.maturity_score = 23.1
        candidate.maturity_delta = 0.35
        record.tracking_liq_build_streak = 1
        record.tracking_volume_build_streak = 1
        record.tracking_buys_build_streak = 1

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="noise")
        unified = SimpleNamespace(conviction=29.4)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)

        assert lane["signal_profile"] == "early_sniper"
        assert "classification=early_vendor_breakout" in lane["notes"]
        assert float(lane["score"]) >= 76.0

    def test_pumpswap_grad_tradeable_window_promotes_to_arming(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 480.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 19_300.0
        candidate.volume_m5 = 33_985.0
        candidate.volume_m15 = 0.0
        candidate.m5_buys = 407
        candidate.m5_sells = 309
        candidate.m5_buyers = None
        candidate.m5_sellers = None
        candidate.buyer_identity_available = False
        candidate.buy_pressure_ratio = 0.568
        candidate.buyer_breadth_ratio = None
        candidate.volume_acceleration = 0.0
        candidate.price_change_m5 = 20.31
        candidate.price_change_m1 = 0.21
        candidate.migration_observation_trade_count = 0
        candidate.migration_observation_classification = "thin_initial_activity"
        candidate.unique_traders_m5 = 0
        record.tracking_liq_fade_streak = 0

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="noise")
        unified = SimpleNamespace(conviction=29.8)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)

        assert lane["signal_profile"] == "arming"
        assert "classification=grad_tradeable_window_arming" in lane["notes"]
        assert float(lane["score"]) >= 74.0

    def test_pumpswap_grad_tradeable_window_accepts_hold_streaks(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 480.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 19_450.0
        candidate.volume_m5 = 31_400.0
        candidate.volume_m15 = 0.0
        candidate.m5_buys = 389
        candidate.m5_sells = 288
        candidate.m5_buyers = None
        candidate.m5_sellers = None
        candidate.buyer_identity_available = False
        candidate.buy_pressure_ratio = 0.575
        candidate.buyer_breadth_ratio = None
        candidate.volume_acceleration = 0.0
        candidate.price_change_m5 = 18.8
        candidate.price_change_m1 = 0.31
        candidate.migration_observation_trade_count = 0
        candidate.migration_observation_classification = "launch_warmup"
        candidate.unique_traders_m5 = 0
        record.tracking_liq_hold_streak = 1
        record.tracking_volume_hold_streak = 1
        record.tracking_buys_hold_streak = 1
        record.tracking_liq_fade_streak = 0

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="noise")
        unified = SimpleNamespace(conviction=29.6)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)

        assert lane["signal_profile"] == "arming"
        assert "classification=grad_tradeable_window_arming" in lane["notes"]
        assert float(lane["score"]) >= 74.0

    def test_pumpswap_grad_strong_vendor_breakout_promotes_to_early_sniper(
        self,
        worker,
    ):
        record = make_graduation_record()
        candidate = record.candidate
        candidate.detected_at = time.time() - 360.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.current_liquidity_usd = 52_000.0
        candidate.volume_m5 = 120_000.0
        candidate.volume_m15 = 0.0
        candidate.m5_buys = 712
        candidate.m5_sells = 458
        candidate.m5_buyers = None
        candidate.m5_sellers = None
        candidate.buyer_identity_available = False
        candidate.buy_pressure_ratio = 0.608
        candidate.buyer_breadth_ratio = None
        candidate.price_change_m5 = 43.2
        candidate.price_change_m1 = 9.4
        candidate.migration_observation_trade_count = 0
        candidate.migration_observation_classification = "thin_initial_activity"
        candidate.unique_traders_m5 = 0
        record.tracking_liq_fade_streak = 0

        phase = SimpleNamespace(signal_profile="monitor", maturity_phase="noise")
        unified = SimpleNamespace(conviction=34.3)

        lane = worker._evaluate_pumpswap_migration_lane(record, phase, unified)

        assert lane["signal_profile"] == "early_sniper"
        assert "classification=strong_vendor_breakout" in lane["notes"]
        assert float(lane["score"]) >= 84.0

    def test_keeps_pumpswap_grad_active_tracking_when_live_flow_recovers(self, worker):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        candidate = record.candidate
        candidate.detected_at = time.time() - 2400.0
        candidate.migration_timestamp = candidate.detected_at
        candidate.signal_profile = "monitor"
        candidate.final_score = 18.0
        candidate.current_liquidity_usd = 22_000.0
        candidate.volume_m5 = 22_000.0
        candidate.volume_m15 = 64_000.0
        candidate.m5_buys = 95
        candidate.buy_pressure_ratio = 0.61
        candidate.price_change_m5 = 18.0

        assert worker._should_keep_active_tracking(record) is True

    @pytest.mark.asyncio
    async def test_candidate_buyer_breadth_uses_participant_denominator_when_snapshot_omits_it(
        self, candidate_store, gecko_client, tape_store
    ):
        record = make_direct_pool_record()
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        tape_store.get_snapshots.return_value = {}
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 52_000.0,
                "liq_known": True,
                "m5_buys": 420,
                "m5_sells": 180,
                "m5_buyers": 160,
                "m5_sellers": 40,
                "volume_m5": 95_000.0,
                "volume_m15": 180_000.0,
                "volume_m30": 180_000.0,
                "price_change_m5": 12.0,
                "pairs": [{"pairAddress": "pool1", "liquidity": {"usd": 52_000.0}}],
            }
        }
        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            tape_store=tape_store,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.buyer_breadth_ratio == pytest.approx(0.8)

    @pytest.mark.asyncio
    async def test_advances_candidate_with_live_signal(self, worker, candidate_store, gecko_client):
        candidate_store.get_by_status.return_value = [make_record()]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 120000.0,
                "m5_buys": 220,
                "m5_sells": 40,
                "m5_buyers": 180,
                "m5_sellers": 40,
                "volume_m5": 150000.0,
                "volume_m15": 220000.0,
                "volume_m30": 300000.0,
                "price_change_m5": 35.0,
            }
        }

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.MOMENTUM_TRACKING
        assert "conviction=" in kwargs["notes"]
        assert "maturity=" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_discards_candidate_without_live_signal(self, worker, candidate_store, gecko_client):
        candidate_store.get_by_status.return_value = [make_record()]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 0.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "volume_m5": 0.0,
                "price_change_m5": 0.0,
            }
        }

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "momentum_below_threshold"

    @pytest.mark.asyncio
    async def test_pumpswap_graduation_is_not_discarded_for_early_weak_momentum(self, worker, candidate_store, gecko_client):
        candidate_store.get_by_status.return_value = [make_graduation_record()]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 16_000.0,
                "m5_buys": 30,
                "m5_sells": 11,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 3_000.0,
                "volume_m15": 0.0,
                "price_change_m5": 2.0,
            }
        }

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.MOMENTUM_TRACKING
        assert "deferred_candidate_threshold" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_direct_pool_strong_early_flow_promotes_to_early_sniper(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.candidate.initial_liquidity_usd = 88_000.0
        record.candidate.current_liquidity_usd = 88_000.0
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 88_000.0,
                "m5_buys": 880,
                "m5_sells": 180,
                "m5_buyers": 240,
                "m5_sellers": 65,
                "unique_traders_m5": 250,
                "volume_m5": 92_000.0,
                "volume_m15": 170_000.0,
                "volume_m30": 250_000.0,
                "price_change_m1": 16.0,
                "price_change_m5": 16.0,
                "buy_pressure_ratio": 0.81,
                "buyer_breadth_ratio": 0.47,
                "top_signer_trade_share": 0.18,
            }
        }
        record.candidate.migration_timestamp = time.time() - 35.0
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.72
        record.candidate.migration_observation_trade_count = 8
        record.candidate.migration_observed_unique_buyers = 6

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "early_sniper"
        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.MOMENTUM_TRACKING
        assert "deferred_candidate_threshold" in kwargs["notes"]
        assert "classification=direct_pool_scalp_audit" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_scalp_audit_lane_uses_25_to_60_second_window_without_price_cap(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.candidate.initial_liquidity_usd = 90_000.0
        record.candidate.current_liquidity_usd = 90_000.0
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 90_000.0,
                "m5_buys": 58,
                "m5_sells": 16,
                "m5_buyers": 22,
                "m5_sellers": 7,
                "unique_traders_m5": 25,
                "volume_m5": 16_000.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "buy_volume_m5_usd": 12_200.0,
                "sell_volume_m5_usd": 3_800.0,
                "buy_sell_volume_ratio": 3.21,
                "price_change_m1": 18.0,
                "price_change_m5": 132.0,
                "buy_pressure_ratio": 0.82,
                "buyer_breadth_ratio": 0.30,
                "top_signer_trade_share": 0.18,
            }
        }
        record.candidate.migration_timestamp = time.time() - 35.0

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "early_sniper"
        assert candidate.final_score >= 74.0
        assert "classification=direct_pool_scalp_audit" in update_args[0].notes
        assert "buy_volume_share=" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_scalp_audit_lane_uses_tape_participation_over_volume_ratio(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.candidate.initial_liquidity_usd = 87_000.0
        record.candidate.current_liquidity_usd = 87_000.0
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 87_000.0,
                "m5_buys": 18,
                "m5_sells": 1,
                "m5_buyers": 14,
                "m5_sellers": 1,
                "unique_traders_m5": 16,
                "volume_m5": 76.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "buy_volume_m5_usd": 68.0,
                "sell_volume_m5_usd": 8.0,
                "buy_sell_volume_ratio": 8.5,
                "price_change_m1": 5.46,
                "price_change_m5": 5.46,
                "buy_pressure_ratio": 0.9,
                "buyer_breadth_ratio": 0.8,
                "top_signer_trade_share": 0.18,
            }
        }
        record.candidate.migration_timestamp = time.time() - 35.0

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "early_sniper"
        assert "classification=direct_pool_scalp_audit" in update_args[0].notes
        assert "volume_over_liq_ratio=0.001" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_scalp_audit_requires_tape_buyer_identity(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 87_000.0,
                "m5_buys": 10,
                "m5_sells": 0,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "unique_traders_m5": 0,
                "volume_m5": 100.0,
                "buy_volume_m5_usd": 100.0,
                "sell_volume_m5_usd": 0.0,
                "price_change_m1": 5.0,
                "price_change_m5": 5.0,
                "buy_pressure_ratio": 1.0,
            }
        }
        record.candidate.migration_timestamp = time.time() - 35.0

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        assert "classification=direct_pool_scalp_audit" not in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_scalp_audit_accepts_strong_wss_activity_with_low_decode_coverage(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.candidate.initial_liquidity_usd = 90_000.0
        record.candidate.current_liquidity_usd = 90_000.0
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 90_000.0,
                "m5_buys": 4,
                "m5_sells": 1,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "unique_traders_m5": 0,
                "log_event_count_m5": 32,
                "log_buy_count_m5": 27,
                "log_sell_count_m5": 5,
                "decoded_trade_count_m5": 5,
                "tape_decode_coverage_ratio": 0.15625,
                "tape_coverage_quality": "sampled",
                "volume_m5": 220.0,
                "buy_volume_m5_usd": 176.0,
                "sell_volume_m5_usd": 44.0,
                "buy_sell_volume_ratio": 4.0,
                "price_change_m1": 9.0,
                "price_change_m5": 9.0,
                "buy_pressure_ratio": 0.84375,
                "buyer_breadth_ratio": None,
                "top_signer_trade_share": 0.0,
            }
        }
        record.candidate.migration_timestamp = time.time() - 35.0

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "early_sniper"
        assert candidate.buyer_identity_available is False
        assert candidate.wss_log_events_m5 == 32
        assert "classification=direct_pool_scalp_audit" in update_args[0].notes
        assert "tape_coverage_quality=sampled" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_scalp_audit_accepts_creator_lp_control_risk(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.candidate.source_detail = "direct_pool_creator_controls_lp"
        record.candidate.initial_liquidity_usd = 120_000.0
        record.candidate.current_liquidity_usd = 120_000.0
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 120_000.0,
                "m5_buys": 24,
                "m5_sells": 3,
                "m5_buyers": 21,
                "m5_sellers": 3,
                "unique_traders_m5": 23,
                "volume_m5": 2_400.0,
                "buy_volume_m5_usd": 2_200.0,
                "sell_volume_m5_usd": 200.0,
                "buy_sell_volume_ratio": 11.0,
                "price_change_m1": 12.0,
                "price_change_m5": 12.0,
                "buy_pressure_ratio": 0.89,
                "buyer_breadth_ratio": 0.82,
                "top_signer_trade_share": 0.12,
            }
        }
        record.candidate.migration_timestamp = time.time() - 35.0

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "early_sniper"
        assert "classification=direct_pool_scalp_audit" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_scalp_audit_accepts_lp_control_pending_risk(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.candidate.source_detail = "direct_pool_lp_control_pending"
        record.candidate.initial_liquidity_usd = 120_000.0
        record.candidate.current_liquidity_usd = 120_000.0
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 120_000.0,
                "m5_buys": 24,
                "m5_sells": 3,
                "m5_buyers": 21,
                "m5_sellers": 3,
                "unique_traders_m5": 23,
                "volume_m5": 2_400.0,
                "buy_volume_m5_usd": 2_200.0,
                "sell_volume_m5_usd": 200.0,
                "buy_sell_volume_ratio": 11.0,
                "price_change_m1": 12.0,
                "price_change_m5": 12.0,
                "buy_pressure_ratio": 0.89,
                "buyer_breadth_ratio": 0.82,
                "top_signer_trade_share": 0.12,
            }
        }
        record.candidate.migration_timestamp = time.time() - 35.0

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "early_sniper"
        assert "classification=direct_pool_scalp_audit" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_monitor_is_not_one_shot_discarded_before_tradeable_window(self, candidate_store, gecko_client):
        record = make_direct_pool_record()
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 52_000.0,
                "m5_buys": 520,
                "m5_sells": 110,
                "m5_buyers": 170,
                "m5_sellers": 50,
                "volume_m5": 44_000.0,
                "volume_m15": 80_000.0,
                "volume_m30": 120_000.0,
                "price_change_m5": 10.5,
                "buy_pressure_ratio": 0.69,
                "buyer_breadth_ratio": 0.41,
            }
        }
        record.candidate.migration_timestamp = time.time() - 45.0
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.68
        record.candidate.migration_observation_trade_count = 6
        record.candidate.migration_observed_unique_buyers = 5

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        args, _ = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.MOMENTUM_TRACKING
        update_args, _ = candidate_store.update.await_args
        assert update_args[0].candidate.signal_profile == "monitor"
        assert "classification=direct_pool_not_scalp_audit" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_requires_over_1000_trades_and_non_red_tape_for_breakout(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 64_000.0,
                "m5_buys": 920,
                "m5_sells": 150,
                "m5_buyers": 280,
                "m5_sellers": 70,
                "volume_m5": 95_000.0,
                "volume_m15": 180_000.0,
                "volume_m30": 260_000.0,
                "price_change_m5": -3.0,
                "buy_pressure_ratio": 0.86,
                "buyer_breadth_ratio": 0.48,
            }
        }
        record.candidate.migration_timestamp = time.time() - 140.0
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.8
        record.candidate.migration_observation_trade_count = 10
        record.candidate.migration_observed_unique_buyers = 7

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "monitor"

    @pytest.mark.asyncio
    async def test_direct_pool_thin_initial_activity_can_promote_to_arming_after_tradeable_window(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_timestamp = time.time() - 60.0
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.0
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 82_000.0,
                "m5_buys": 980,
                "m5_sells": 140,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 88_000.0,
                "volume_m15": 155_000.0,
                "volume_m30": 230_000.0,
                "price_change_m5": 14.5,
                "buy_pressure_ratio": 0.83,
                "buyer_breadth_ratio": 0.0,
            }
        }

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "monitor"
        assert "lane=direct_pool_monitor" in update_args[0].notes
        assert "classification=direct_pool_not_scalp_audit" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_thin_initial_activity_can_promote_to_early_sniper_without_buyer_identity(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.candidate.migration_timestamp = time.time() - 60.0
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.0
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 45_000.0,
                "m5_buys": 211,
                "m5_sells": 132,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 157_410.89,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "price_change_m5": 61.79,
                "buy_pressure_ratio": 0.615,
                "buyer_breadth_ratio": 0.0,
            }
        }

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "monitor"
        assert "classification=direct_pool_not_scalp_audit" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_direct_pool_churn_blocks_tradeable_window_arming(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_timestamp = time.time() - 150.0
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.0
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 82_000.0,
                "m5_buys": 980,
                "m5_sells": 140,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 88_000.0,
                "volume_m15": 155_000.0,
                "volume_m30": 230_000.0,
                "price_change_m5": 14.5,
                "buy_pressure_ratio": 0.83,
                "buyer_breadth_ratio": 0.0,
                "unique_traders_m5": 18,
                "two_sided_signer_ratio": 0.55,
                "same_signer_flip_ratio": 0.32,
                "top_signer_trade_share": 0.44,
            }
        }

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "monitor"
        assert "lane=direct_pool_monitor" in update_args[0].notes
        assert "churn_penalty=" in update_args[0].notes

    @pytest.mark.asyncio
    async def test_stale_direct_pool_monitor_is_discarded_when_current_flow_is_dead(
        self,
        candidate_store,
        gecko_client,
    ):
        record = make_direct_pool_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_timestamp = time.time() - 600.0
        record.candidate.initial_liquidity_usd = 210_000.0
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 0.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 0.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "price_change_m5": 0.0,
                "buy_pressure_ratio": 0.0,
                "buyer_breadth_ratio": 0.0,
            }
        }

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.current_liquidity_usd == 0.0
        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "momentum_below_threshold"

    @pytest.mark.asyncio
    async def test_direct_pool_observed_activity_does_not_create_legacy_scoring_bonus(
        self,
        candidate_store,
        gecko_client,
    ):
        thin_record = make_direct_pool_record(mint="mint_thin")
        thin_record.status = CandidateStatus.MOMENTUM_TRACKING
        thin_record.candidate.migration_timestamp = time.time() - 150.0
        thin_record.candidate.migration_observation_complete = True
        thin_record.candidate.migration_observation_score = 0.0
        thin_record.candidate.migration_observation_trade_count = 0
        thin_record.candidate.migration_observation_classification = "thin_initial_activity"

        observed_record = make_direct_pool_record(mint="mint_observed")
        observed_record.status = CandidateStatus.MOMENTUM_TRACKING
        observed_record.candidate.migration_timestamp = time.time() - 150.0
        observed_record.candidate.migration_observation_complete = True
        observed_record.candidate.migration_observation_score = 0.65
        observed_record.candidate.migration_observation_trade_count = 7
        observed_record.candidate.migration_observation_classification = "developing_breakout"
        observed_record.candidate.migration_observed_unique_buyers = 5

        candidate_store.get_by_status.side_effect = [
            [],
            [thin_record, observed_record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint_thin": {
                "liq_usd": 52_000.0,
                "m5_buys": 860,
                "m5_sells": 130,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 76_000.0,
                "volume_m15": 140_000.0,
                "volume_m30": 220_000.0,
                "price_change_m5": 12.0,
                "buy_pressure_ratio": 0.82,
                "buyer_breadth_ratio": 0.0,
            },
            "mint_observed": {
                "liq_usd": 52_000.0,
                "m5_buys": 860,
                "m5_sells": 130,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 76_000.0,
                "volume_m15": 140_000.0,
                "volume_m30": 220_000.0,
                "price_change_m5": 12.0,
                "buy_pressure_ratio": 0.82,
                "buyer_breadth_ratio": 0.0,
            },
        }

        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        assert candidate_store.update.await_count == 2
        first_record = candidate_store.update.await_args_list[0].args[0]
        second_record = candidate_store.update.await_args_list[1].args[0]
        assert "observed_activity_bonus=" not in first_record.notes
        assert "observed_activity_bonus=" not in second_record.notes
        assert "classification=direct_pool_not_scalp_audit" in first_record.notes
        assert "classification=direct_pool_not_scalp_audit" in second_record.notes

    @pytest.mark.asyncio
    async def test_raydium_uses_lower_threshold(self, worker, candidate_store, gecko_client):
        candidate_store.get_by_status.return_value = [make_record(venue=TradeVenue.RAYDIUM)]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 160000.0,
                "m5_buys": 120,
                "m5_sells": 25,
                "m5_buyers": 90,
                "m5_sellers": 25,
                "volume_m5": 100000.0,
                "volume_m15": 180000.0,
                "volume_m30": 260000.0,
                "price_change_m5": 28.0,
            }
        }

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.MOMENTUM_TRACKING

    @pytest.mark.asyncio
    async def test_raydium_hard_filter_grace_candidate_enters_momentum_tracking(
        self,
        worker,
        candidate_store,
        gecko_client,
    ):
        record = make_raydium_grace_record()
        candidate_store.get_by_status.side_effect = [
            [],
            [],
            [],
            [record],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 9_500.0,
                "m5_buys": 40,
                "m5_sells": 10,
                "m5_buyers": 32,
                "m5_sellers": 9,
                "volume_m5": 18_000.0,
                "volume_m15": 33_000.0,
                "volume_m30": 48_000.0,
                "price_change_m5": 12.0,
            }
        }

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.MOMENTUM_TRACKING
        assert "deferred_candidate_threshold" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_raydium_direct_blank_first_snapshot_enters_warmup_grace(
        self,
        worker,
        candidate_store,
        gecko_client,
    ):
        record = make_raydium_direct_record()
        candidate_store.get_by_status.side_effect = [[record], [], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 0.0,
                "liq_known": False,
                "m5_buys": 0,
                "m5_sells": 0,
                "volume_m5": 0.0,
                "volume_m15": 0.0,
                "price_change_m5": 0.0,
                "pairs": [],
            }
        }

        await worker._run_cycle()

        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.HARD_FILTER_GRACE
        assert "raydium_direct_market_warmup" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_raydium_direct_discards_denylisted_hrp_identity_from_market_snapshot(
        self,
        worker,
        candidate_store,
        gecko_client,
    ):
        record = make_raydium_direct_record("rayhrp")
        record.candidate.name = ""
        record.candidate.symbol = ""
        candidate_store.get_by_status.return_value = [record]
        gecko_client.batch_get_token_data.return_value = {
            "rayhrp": {
                "token_name": "Hormuz Reserve Protocol",
                "token_symbol": "HRP",
                "liq_usd": 80_000.0,
                "liq_known": True,
                "m5_buys": 200,
                "m5_sells": 40,
                "m5_buyers": 120,
                "m5_sellers": 30,
                "volume_m5": 70_000.0,
                "volume_m15": 150_000.0,
                "volume_m30": 220_000.0,
                "price_change_m5": 8.0,
            }
        }

        await worker._run_cycle()

        candidate_store.update.assert_not_awaited()
        args, kwargs = candidate_store.update_status.await_args
        assert args[1] == CandidateStatus.DISCARDED
        assert kwargs["discard_reason"] == "denylisted_token_identity"
        assert "market_symbol=HRP" in kwargs["notes"]

    @pytest.mark.asyncio
    async def test_raydium_direct_tracks_price_history_from_live_snapshot(
        self,
        worker,
        candidate_store,
        gecko_client,
    ):
        record = make_raydium_direct_record()
        record.price_usd_history = [{"ts": 1000.0, "price_usd": 0.00002941}]
        candidate_store.get_by_status.return_value = [record]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 52_400.0,
                "liq_known": True,
                "price_usd": 0.00003311,
                "m5_buys": 142,
                "m5_sells": 35,
                "m5_buyers": 97,
                "m5_sellers": 28,
                "volume_m5": 6_188.03,
                "volume_m15": 21_004.77,
                "volume_m30": 30_882.13,
                "price_change_m5": 3.35,
            }
        }

        with patch("time.time", return_value=2000.0):
            await worker._run_cycle()

        updated_record = candidate_store.update.await_args.args[0]
        assert updated_record.candidate.current_price_usd == pytest.approx(0.00003311)
        assert updated_record.tracking_prev_price_usd == pytest.approx(0.00002941)
        assert updated_record.price_usd_history[-1]["price_usd"] == pytest.approx(0.00003311)
        assert updated_record.price_usd_history[-1]["ts"] == pytest.approx(2000.0)


    @pytest.mark.asyncio
    async def test_worker_uses_gecko_batch_payload(self, worker, candidate_store, gecko_client):
        candidate_store.get_by_status.return_value = [make_record()]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 85000.0,
                "m5_buys": 80,
                "m5_sells": 20,
                "m5_buyers": 60,
                "m5_sellers": 15,
                "volume_m5": 42000.0,
                "volume_m15": 90000.0,
                "volume_m30": 150000.0,
                "price_change_m5": 18.0,
            }
        }

        await worker._run_cycle()

        gecko_client.batch_get_token_data.assert_awaited_once_with(["mint1"])
        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.m5_buyers == 60
        assert candidate.buyer_breadth_ratio > 0.0
        assert candidate.new_buyers_ratio > 0.0
        assert candidate.final_score > 0.0

    @pytest.mark.asyncio
    async def test_rescores_existing_momentum_tracking_record(self, worker, candidate_store, gecko_client):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.8
        record.candidate.migration_observation_trade_count = 6
        record.candidate.migration_observed_unique_buyers = 5
        record.candidate.migration_observation_classification = "developing_breakout"
        record.candidate.migration_timestamp = record.t_detected
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 18_000.0,
                "m5_buys": 90,
                "m5_sells": 18,
                "m5_buyers": 72,
                "m5_sellers": 12,
                "volume_m5": 15_000.0,
                "volume_m15": 32_000.0,
                "volume_m30": 45_000.0,
                "price_change_m5": 28.0,
            }
        }

        await worker._run_cycle()

        candidate_store.update_status.assert_not_awaited()
        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "arming"
        assert candidate.final_score >= 74.0

    @pytest.mark.asyncio
    async def test_thin_initial_activity_does_not_become_fresh_breakout(self, worker, candidate_store, gecko_client):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.0
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.migration_timestamp = record.t_detected
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 34_000.0,
                "m5_buys": 165,
                "m5_sells": 72,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 15_000.0,
                "volume_m15": 55_000.0,
                "volume_m30": 120_000.0,
                "price_change_m5": 28.0,
            }
        }

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile in {"monitor", "arming", "developing_breakout", "early_sniper"}

    @pytest.mark.asyncio
    async def test_thin_initial_activity_strong_flow_stays_watchlisted_until_persistence_builds(
        self,
        worker,
        candidate_store,
        gecko_client,
    ):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.0
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.migration_timestamp = record.t_detected - 300.0
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 28_500.0,
                "m5_buys": 550,
                "m5_sells": 332,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 73_000.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "price_change_m5": 19.2,
                "buy_pressure_ratio": 0.623,
            }
        }

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile in {"monitor", "arming"}
        assert candidate.final_score <= 74.0

    @pytest.mark.asyncio
    async def test_missing_buyer_uniques_do_not_force_negative_tape_breakout(self, worker, candidate_store, gecko_client):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.8
        record.candidate.migration_observation_trade_count = 6
        record.candidate.migration_observed_unique_buyers = 5
        record.candidate.migration_observation_classification = "developing_breakout"
        record.candidate.migration_timestamp = record.t_detected
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 22_000.0,
                "m5_buys": 760,
                "m5_sells": 120,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 15_500.0,
                "volume_m15": 65_000.0,
                "volume_m30": 65_000.0,
                "price_change_m5": -41.0,
            }
        }

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "monitor"
        assert candidate.final_score < 78.0

    @pytest.mark.asyncio
    async def test_missing_volume_baseline_does_not_get_free_acceleration_pass(
        self,
        worker,
        candidate_store,
        gecko_client,
    ):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.8
        record.candidate.migration_observation_trade_count = 6
        record.candidate.migration_observed_unique_buyers = 5
        record.candidate.migration_observation_classification = "developing_breakout"
        record.candidate.migration_timestamp = record.t_detected
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 26_000.0,
                "m5_buys": 120,
                "m5_sells": 20,
                "m5_buyers": 55,
                "m5_sellers": 10,
                "volume_m5": 24_000.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "price_change_m5": 18.0,
                "buy_pressure_ratio": 0.8,
                "buyer_breadth_ratio": 0.5,
            }
        }

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.volume_acceleration == pytest.approx(0.0)
        assert candidate.signal_profile == "monitor"

    @pytest.mark.asyncio
    async def test_preserves_snapshot_breadth_ratio_when_snapshot_provides_it(
        self,
        worker,
        candidate_store,
        gecko_client,
    ):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.5
        record.candidate.migration_timestamp = record.t_detected
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 28_000.0,
                "m5_buys": 120,
                "m5_sells": 40,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "buy_pressure_ratio": 0.75,
                "buyer_breadth_ratio": 0.48,
                "volume_m5": 22_000.0,
                "volume_m15": 48_000.0,
                "volume_m30": 80_000.0,
                "price_change_m5": 16.0,
            }
        }

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.buy_pressure_ratio == pytest.approx(0.75)
        assert candidate.buyer_breadth_ratio == pytest.approx(0.48)

    @pytest.mark.asyncio
    async def test_moves_possible_pumpswap_grad_to_watch_low_cadence(self, worker, candidate_store, gecko_client):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.0
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.migration_timestamp = record.t_detected - 600.0
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 30_000.0,
                "m5_buys": 90,
                "m5_sells": 40,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "buy_pressure_ratio": 0.69,
                "buyer_breadth_ratio": 0.0,
                "volume_m5": 12_000.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "price_change_m5": 4.0,
            }
        }

        await worker._run_cycle()

        candidate_store.update_status.assert_not_awaited()
        update_args, _ = candidate_store.update.await_args
        assert update_args[0].candidate.signal_profile in {"monitor", "developing_breakout", "early_sniper"}

    @pytest.mark.asyncio
    async def test_refreshes_low_cadence_only_when_due(self, candidate_store, gecko_client):
        record = make_graduation_record()
        record.status = CandidateStatus.WATCH_LOW_CADENCE
        record.t_updated = record.t_detected
        candidate_store.get_by_status.side_effect = [
            [],
            [],
            [record],
            [],
        ]
        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
            low_cadence_refresh_seconds_pumpswap=300.0,
        )

        records = await worker._records_to_score()

        assert records == []

    @pytest.mark.asyncio
    async def test_expires_stale_low_score_pumpswap_monitor(self, worker, candidate_store, gecko_client):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.0
        record.candidate.migration_observation_trade_count = 0
        record.candidate.migration_observation_classification = "thin_initial_activity"
        record.candidate.migration_timestamp = record.t_detected - 1_200.0
        candidate_store.get_by_status.side_effect = [
            [],
            [record],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 9_000.0,
                "m5_buys": 8,
                "m5_sells": 35,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 1_500.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
                "price_change_m5": -18.0,
            }
        }

        await worker._run_cycle()

        candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_classifies_large_sniper_as_blowoff_watch(self, worker, candidate_store, gecko_client):
        record = make_graduation_record()
        record.candidate.migration_observation_complete = True
        record.candidate.migration_observation_score = 0.45
        record.candidate.migration_observation_trade_count = 4
        record.candidate.migration_observed_unique_buyers = 3
        record.candidate.migration_observation_classification = "blowoff_watch"
        record.candidate.migration_large_sniper = True
        record.candidate.migration_timestamp = record.t_detected
        candidate_store.get_by_status.side_effect = [
            [record],
            [],
            [],
            [],
        ]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 22_000.0,
                "m5_buys": 70,
                "m5_sells": 10,
                "m5_buyers": 55,
                "m5_sellers": 7,
                "volume_m5": 18_000.0,
                "volume_m15": 20_000.0,
                "volume_m30": 24_000.0,
                "price_change_m5": 40.0,
            }
        }

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.signal_profile == "blowoff_watch"

    @pytest.mark.asyncio
    async def test_missing_buyer_identity_stays_unknown_not_zero(
        self, candidate_store, gecko_client
    ):
        record = make_graduation_record()
        record.status = CandidateStatus.MOMENTUM_TRACKING
        candidate_store.get_by_status.side_effect = [[], [record], [], []]
        gecko_client.batch_get_token_data.return_value = {
            "mint1": {
                "liq_usd": 30_000.0,
                "liq_known": True,
                "price_usd": 0.00012,
                "price_change_m5": 32.0,
                "volume_m5": 22_000.0,
                "volume_m15": 40_000.0,
                "m5_buys": 180,
                "m5_sells": 120,
                "m5_buyers": None,
                "m5_sellers": None,
                "buyer_breadth_ratio": None,
                "_market_unavailable_fields": ["m5_buyers", "m5_sellers", "buyer_breadth_ratio"],
            }
        }
        worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=gecko_client,
            interval_seconds=1.0,
        )

        await worker._run_cycle()

        update_args, _ = candidate_store.update.await_args
        candidate = update_args[0].candidate
        assert candidate.buyer_identity_available is False
        assert candidate.m5_buyers is None
        assert candidate.m5_sellers is None
        assert candidate.buyer_breadth_ratio is None
