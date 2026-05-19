"""Unit tests for HotlistMomentumWorker."""

import time
import pytest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace
from src.workers.hotlist_momentum_worker import HotlistMomentumWorker
from src.services.hotlist_store import HotlistEntry, HotlistStatus
from src.domain.events import TradeSignalEvent
from src.domain.models import DetectionMode, TradeVenue


def make_entry(mint="m1", source="pump_grad", pre_boost=0.1, cycle_count=0, history=None) -> HotlistEntry:
    return HotlistEntry(
        mint=mint,
        source=source,
        t_added=1000.0,
        pre_boost=pre_boost,
        cycle_count=cycle_count,
        conviction_history=history or [],
    )


def make_worker(
    entries=None,
    market_data=None,
    fallback_data=None,
    is_signaled=False,
    **worker_kwargs,
):
    hotlist_store = AsyncMock()
    hotlist_store.get_all_monitoring = AsyncMock(return_value=entries or [])
    hotlist_store.get_all_active = AsyncMock(return_value=entries or [])
    hotlist_store.get = AsyncMock()
    hotlist_store.is_signaled = AsyncMock(return_value=is_signaled)
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.update_pool_address = AsyncMock(return_value=True)
    hotlist_store.set_lifecycle_state = AsyncMock(return_value=True)
    hotlist_store.mark_signaled = AsyncMock()
    hotlist_store.mark_expired = AsyncMock()
    hotlist_store.mark_dormant = AsyncMock()
    hotlist_store.mark_cold = AsyncMock()
    hotlist_store.reactivate = AsyncMock()
    hotlist_store.handle_dead_token_liquidity = AsyncMock(return_value=False)
    hotlist_store.reset_dead_token_liquidity_tracking = AsyncMock(return_value=True)
    hotlist_store._store = AsyncMock()

    market_client = AsyncMock()
    market_client.batch_get_token_data = AsyncMock(return_value=market_data or {})

    fallback_client = AsyncMock()
    fallback_client.batch_get_token_data = AsyncMock(return_value=fallback_data or {})

    tape_store = AsyncMock()
    tape_store.get_snapshots = AsyncMock(return_value={})

    rpc = AsyncMock()
    rpc.get_multiple_accounts_json_parsed = AsyncMock()

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = HotlistMomentumWorker(
        hotlist_store=hotlist_store,
        market_client=market_client,
        fallback_client=fallback_client,
        tape_store=tape_store,
        rpc=rpc,
        event_bus=event_bus,
        interval_seconds=30.0,
        signal_threshold=75.0,
        signal_min_liq_usd=20_000.0,
        signal_min_m5_buys=10,
        signal_min_m5_buyers=8,
        signal_min_volume_m5_usd=1_000.0,
        signal_min_m5_buys_no_context=12,
        signal_min_m5_buyers_no_context=8,
        signal_min_volume_m5_usd_no_context=1_500.0,
        signal_min_cycles_no_context_pumpswap=4,
        no_context_persistence_threshold=68.0,
        max_cycles=120,
        **worker_kwargs,
    )
    worker._test_tape_store = tape_store
    return worker, hotlist_store, market_client, fallback_client, event_bus


GOOD_DEX = {
    "liq_usd": 80_000.0,
    "price_change_m5": 25.0,
    "price_change_m15": 30.0,
    "m5_buys": 80,
    "m5_sells": 20,
    "m5_buyers": 35,
    "m5_sellers": 10,
    "volume_m5": 40_000.0,
    "volume_m15": 60_000.0,
    "volume_m30": 90_000.0,
}


@pytest.mark.asyncio
async def test_hotlist_discards_denylisted_hrp_identity_before_scoring_or_signal():
    entry = make_entry(mint="rayhrp", source="organic_raydium", cycle_count=8)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    worker, hotlist_store, _market_client, _fallback_client, event_bus = make_worker(
        entries=[entry],
        market_data={
            "rayhrp": {
                "token_name": "Hormuz Reserve Protocol",
                "token_symbol": "HRP",
                "liq_usd": 120_000.0,
                "liq_known": True,
                "m5_buys": 250,
                "m5_sells": 40,
                "m5_buyers": 160,
                "m5_sellers": 25,
                "volume_m5": 90_000.0,
                "volume_m15": 210_000.0,
                "price_change_m5": 7.5,
            }
        },
        enable_raydium_direct_signal_emission=True,
    )
    scorer_guard = patch.object(
        worker,
        "_compute_conviction_detailed",
        side_effect=AssertionError("denylisted identity should not be scored"),
    )

    with scorer_guard as scorer:
        await worker._run_cycle()

    hotlist_store.mark_discarded.assert_awaited_once_with(
        "rayhrp",
        "denylisted_token_identity",
    )
    scorer.assert_not_called()
    event_bus.publish.assert_not_awaited()


def test_market_snapshot_tier_downgrades_weak_screening_pumpswap_grad():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=6)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.signal_stage = "screening"
    entry.latest_conviction = 42.0
    entry.latest_tradeability_score = 44.0
    entry.latest_momentum_score = 38.0
    entry.latest_structure_score = 41.0
    entry.t_added = time.time() - 600.0

    assert worker._market_snapshot_tier_for_entry(entry) == "low"


def test_market_snapshot_tier_keeps_near_fire_pumpswap_grad_at_medium():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=4)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.signal_stage = "screening"
    entry.latest_conviction = 67.0
    entry.latest_tradeability_score = 63.0
    entry.latest_momentum_score = 59.0
    entry.latest_structure_score = 61.0
    entry.t_added = time.time() - 240.0

    assert worker._market_snapshot_tier_for_entry(entry) == "medium"


def test_pumpswap_grad_tradeable_window_keepalive_keeps_low_liq_high_tape_grad():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=6)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "arming"
    entry.latest_tradeability_score = 100.0
    entry.latest_conviction = 54.0
    entry.t_added = time.time() - 300.0

    assert worker._passes_pumpswap_grad_tradeable_window_keepalive(
        entry=entry,
        components={
            "liq_usd": 21_900.0,
            "volume_m5": 17_500.0,
            "m5_buys": 650,
            "m5_sells": 160,
            "buy_pressure_ratio": 0.80,
            "price_change_m5": 11.6,
            "price_change_m1": None,
        },
    )


def test_pumpswap_grad_participation_watch_keeps_heavy_buy_tape_during_cooldown():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=16)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.t_added = time.time() - 1_800.0

    assert worker._passes_pumpswap_grad_participation_watch_keepalive(
        entry=entry,
        components={
            "liq_usd": 19_650.0,
            "volume_m5": 32_900.0,
            "volume_m15": 32_900.0,
            "m5_buys": 1_663,
            "m5_sells": 276,
            "buy_pressure_ratio": 0.79,
            "price_change_m5": 6.6,
            "price_change_m1": -5.18,
        },
    )


@pytest.mark.asyncio
async def test_pumpswap_grad_does_not_go_dormant_with_heavy_participation_cooldown():
    entry = make_entry(
        mint="grad1",
        cycle_count=18,
        history=[80.0, 60.0, 40.0],
    )
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = 1000.0
    entry.price_usd_history = [{"ts": 1000.0, "price_usd": 1.00}]
    worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
    worker._compute_conviction_detailed = lambda e, _d: (
        59.0,
        {
            "liq_usd": 19_650.0,
            "liq_known": True,
            "price_usd": 0.95,
            "price_change_m1": -5.18,
            "price_change_m5": 6.6,
            "price_change_m15": 18.0,
            "volume_m5": 32_900.0,
            "volume_m15": 32_900.0,
            "volume_acceleration": 0.90,
            "m5_buys": 1_663,
            "m5_sells": 276,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.79,
            "buyer_breadth_ratio": 0.0,
            "momentum_score": 58.0,
            "structure_score": 56.5,
            "maturity_score": 44.0,
            "maturity_delta": 0.0,
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "conviction_model": "unified_maturity",
        },
    )

    with patch("time.time", return_value=2800.0):
        await worker._run_cycle()

    store.mark_dormant.assert_not_called()
    assert any(
        kwargs.get("lifecycle_state") == "armed"
        and str(kwargs.get("reason", "")).startswith("armed:")
        for _, kwargs in store.set_lifecycle_state.await_args_list
    )


def test_market_snapshot_tier_keeps_fresh_high_liq_raydium_direct_at_medium():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium", cycle_count=12)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.status = HotlistStatus.ACTIVE
    entry.signal_stage = "screening"
    entry.latest_conviction = 28.0
    entry.tracking_peak_liq_usd = 60_500.0

    assert worker._market_snapshot_tier_for_entry(entry) == "medium"


@pytest.mark.asyncio
async def test_raydium_direct_market_request_allows_gecko_when_dex_can_be_blank():
    entry = make_entry(mint="rayblank", source="organic_raydium", cycle_count=12)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.status = HotlistStatus.ACTIVE
    entry.signal_stage = "screening"
    entry.latest_conviction = 28.0
    entry.tracking_peak_liq_usd = 60_500.0
    worker, *_ = make_worker(entries=[entry])
    snapshot_service = AsyncMock()
    snapshot_service.replace_interest = AsyncMock()
    snapshot_service.batch_get = AsyncMock(return_value={})
    worker.market_snapshot_service = snapshot_service

    await worker._fetch_market_data([entry])

    request = snapshot_service.replace_interest.await_args.args[1][0]
    assert request.market_tier == "medium"
    assert request.gecko_materiality_required is True
    assert request.allow_single_mint_gecko is True
    assert request.use_tape is True
    assert request.tape_as_primary is False
    assert request.skip_vendor_if_local_complete is False


@pytest.mark.asyncio
async def test_pumpswap_grad_market_request_keeps_vendor_as_decision_base():
    entry = make_entry(mint="gradlive")
    entry.source = "pump_grad"
    entry.source_detail = "no_watchlist_context"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.status = HotlistStatus.ACTIVE
    entry.signal_stage = "screening"
    worker, *_ = make_worker(entries=[entry])
    snapshot_service = AsyncMock()
    snapshot_service.replace_interest = AsyncMock()
    snapshot_service.batch_get = AsyncMock(return_value={})
    worker.market_snapshot_service = snapshot_service

    await worker._fetch_market_data([entry])

    request = snapshot_service.replace_interest.await_args.args[1][0]
    assert request.use_tape is True
    assert request.tape_as_primary is False
    assert request.skip_vendor_if_local_complete is False


def test_raydium_direct_dead_flow_gate_preserves_high_liq_indexing_warmup():
    worker, *_ = make_worker(raydium_direct_screening_max_cycles=90)
    entry = make_entry(source="organic_raydium", cycle_count=12)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.status = HotlistStatus.ACTIVE
    entry.signal_stage = "screening"
    entry.tracking_peak_liq_usd = 60_500.0
    entry.liq_usd_history = [59_800.0, 60_500.0]
    entry.tracking_liq_hold_streak = 8

    passed, context = worker._passes_dead_flow_dormancy_gate(
        entry=entry,
        conviction=28.0,
        next_cycle_count=13,
        components={
            "liq_usd": 60_500.0,
            "liq_known": True,
            "price_change_m5": 0.0,
            "price_change_m15": 0.0,
            "volume_m5": 0.0,
            "volume_m15": 0.0,
            "volume_acceleration": 0.0,
            "maturity_delta": 0.0,
            "m5_buys": 0,
            "m5_sells": 0,
            "m5_buyers": 0,
            "m5_sellers": 0,
        },
    )

    assert passed is False
    assert context["dead_flow_failures"] == ["raydium_direct_indexing_warmup"]


def test_market_metrics_honors_explicit_unknown_liquidity_flag():
    worker, *_ = make_worker()

    metrics = worker._market_metrics(
        {
            "liq_usd": 0.0,
            "liq_known": False,
            "price_usd": 0.000123,
            "price_change_m5": 0.0,
            "price_change_m15": 0.0,
            "m5_buys": 0,
            "m5_sells": 0,
            "volume_m5": 0.0,
            "volume_m15": 0.0,
            "volume_m30": 0.0,
            "pairs": [{"pairAddress": "pair1", "priceUsd": "0.000123"}],
        }
    )

    assert metrics["liq_known"] is False


@pytest.mark.asyncio
async def test_skips_incomplete_zero_liquidity_snapshot_for_pumpswap_grad():
    entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=12)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "screening"
    entry.status = HotlistStatus.ACTIVE
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={
            "hot1": {
                "liq_usd": 0.0,
                "liq_known": False,
                "price_usd": 0.000041,
                "pairs": [{"pairAddress": "pair1", "priceUsd": "0.000041"}],
            }
        },
    )

    await worker._run_cycle()

    store.handle_dead_token_liquidity.assert_not_awaited()
    store.update_conviction.assert_not_awaited()
    event_bus.publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_raydium_direct_run_cycle_persists_price_usd_history():
    entry = make_entry(mint="ray1", source="organic_raydium", cycle_count=6)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.status = HotlistStatus.ACTIVE
    entry.signal_stage = "screening"
    entry.price_usd_history = [{"ts": 1000.0, "price_usd": 0.00002941}]
    worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"ray1": {}})
    worker._compute_conviction_detailed = lambda e, _d: (
        38.0,
        {
            "liq_usd": 52_400.0,
            "liq_known": True,
            "price_usd": 0.00003311,
            "price_change_m1": 0.4,
            "price_change_m5": 3.35,
            "price_change_m15": 11.2,
            "volume_m5": 6_188.03,
            "volume_m15": 21_004.77,
            "volume_m30": 30_882.13,
            "volume_acceleration": 0.88,
            "m5_buys": 142,
            "m5_sells": 35,
            "m5_buyers": 97,
            "m5_sellers": 28,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.79,
            "buyer_breadth_ratio": 0.78,
            "momentum_score": 59.3,
            "structure_score": 48.9,
            "maturity_score": 27.0,
            "maturity_phase": "ignition",
            "signal_profile": "monitor",
            "conviction_model": "unified_maturity",
            "tradeability_score": 78.8,
        },
    )

    with patch("time.time", return_value=2000.0):
        await worker._run_cycle()

    kwargs = store.update_conviction.await_args.kwargs
    assert kwargs["price_usd"] == pytest.approx(0.00003311)


@pytest.mark.asyncio
async def test_raydium_direct_dormant_arming_entry_reactivates():
    entry = make_entry(mint="ray1", source="organic_raydium", cycle_count=76)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.status = HotlistStatus.DORMANT
    entry.lifecycle_state = "screening"
    entry.signal_stage = "arming"
    worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"ray1": {}})
    worker._compute_conviction_detailed = lambda e, _d: (
        82.0,
        {
            "liq_usd": 150_000.0,
            "liq_known": True,
            "price_usd": 0.000328,
            "price_change_m1": 1.2,
            "price_change_m5": 6.4,
            "price_change_m15": 21.0,
            "volume_m5": 35_000.0,
            "volume_m15": 128_000.0,
            "volume_m30": 210_000.0,
            "volume_acceleration": 0.82,
            "m5_buys": 368,
            "m5_sells": 90,
            "m5_buyers": 210,
            "m5_sellers": 70,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.80,
            "buyer_breadth_ratio": 0.75,
            "momentum_score": 72.0,
            "structure_score": 70.0,
            "maturity_score": 42.0,
            "maturity_phase": "developing",
            "signal_profile": "monitor",
            "conviction_model": "unified_maturity_raydium_steady_runner",
            "tradeability_score": 100.0,
            "signal_stage": "arming",
        },
    )

    await worker._run_cycle()

    store.reactivate.assert_awaited_once_with("ray1")
    store.update_conviction.assert_awaited_once()


@pytest.mark.asyncio
async def test_pumpswap_grad_overextended_model_veto_blocks_early_grad_momentum_fire():
    entry = make_entry(mint="jack1", source="pump_grad", cycle_count=5)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.status = HotlistStatus.ACTIVE
    entry.signal_stage = "arming"
    entry.t_added = 1000.0
    worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"jack1": {}})
    worker._compute_conviction_detailed = lambda e, _d: (
        77.3118,
        {
            "liq_usd": 26_472.12,
            "liq_known": True,
            "price_usd": 0.00010898895810821837,
            "price_change_m1": 208.7293836327306,
            "price_change_m5": 109.126,
            "price_change_m15": 109.126,
            "volume_m5": 15_493.84,
            "volume_m15": 15_493.84,
            "volume_m30": 15_493.84,
            "volume_acceleration": 3.0,
            "m5_buys": 117,
            "m5_sells": 39,
            "m5_buyers": 109,
            "m5_sellers": 12,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8103,
            "buyer_breadth_ratio": 0.9008,
            "momentum_score": 95.4664,
            "structure_score": 57.5509,
            "maturity_score": 51.4936,
            "maturity_delta": 28.1584,
            "maturity_phase": "ignition",
            "signal_profile": "arming",
            "continuation_style": "burst_continuation",
            "tradeability_score": 100.0,
            "shadow_archetype": "breakout",
            "shadow_archetype_score": 74.9301,
            "shadow_archetype_scores": {
                "breakout": 74.9301,
                "developing_continuation": 43.8732,
                "mature_pullback": 43.014,
            },
            "new_buyers_ratio": 0.9316,
            "top_wallet_share_estimate": 0.0684,
            "conviction_model": "unified_maturity",
        },
    )

    with patch("time.time", return_value=1067.0):
        await worker._run_cycle()

    event_bus.publish.assert_not_awaited()


def test_signal_liquidity_gate_allows_strong_near_floor_pumpswap_grad():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=30)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.signal_stage = "arming"
    entry.t_watch_started = time.time() - 240.0

    passed, context = worker._passes_signal_liquidity_gate(
        entry=entry,
        conviction=67.9,
        components={
            "liq_known": True,
            "liq_usd": 19_250.0,
            "price_change_m5": 36.3,
            "price_change_m1": 37.8,
            "volume_m5": 24_250.0,
            "volume_m15": 41_856.0,
            "volume_acceleration": 1.74,
            "m5_buys": 732,
            "m5_buyers": 630,
            "buy_pressure_ratio": 0.802,
            "buyer_breadth_ratio": 0.813,
            "buyer_identity_available": True,
            "momentum_score": 75.6,
            "maturity_score": 52.4,
            "maturity_delta": 5.3,
            "signal_profile": "developing_breakout",
            "pumpswap_grad_recommended_stage": "confirmed",
            "pumpswap_grad_should_fire": True,
        },
    )

    assert passed is True
    assert context["gate_signal_liquidity_policy"] == "near_floor_exception"
    assert context["gate_signal_liq_floor"] == pytest.approx(20_000.0)


def test_signal_liquidity_gate_allows_elite_continuation_near_floor_pumpswap_grad():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=45)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "arming"
    entry.t_watch_started = time.time() - 900.0

    passed, context = worker._passes_signal_liquidity_gate(
        entry=entry,
        conviction=71.93,
        components={
            "liq_known": True,
            "liq_usd": 19_009.25,
            "price_change_m5": 6.335,
            "price_change_m1": 0.4,
            "volume_m5": 39_187.27,
            "volume_m15": 121_984.28,
            "volume_acceleration": 1.22,
            "m5_buys": 1669,
            "m5_buyers": 1325,
            "buy_pressure_ratio": 0.8321,
            "buyer_breadth_ratio": 0.8298,
            "buyer_identity_available": True,
            "momentum_score": 71.4,
            "maturity_score": 55.2625,
            "maturity_delta": 16.6135,
            "signal_profile": "mature_continuation",
            "pumpswap_grad_recommended_stage": "confirmed",
            "pumpswap_grad_should_fire": True,
        },
    )

    assert passed is True
    assert context["gate_signal_liquidity_policy"] == "elite_continuation_near_floor_exception"


def test_signal_liquidity_gate_allows_elite_near_floor_broad_participation_cooldown():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=61)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - (18 * 60)
    entry.t_watch_started = entry.t_added

    passed, context = worker._passes_signal_liquidity_gate(
        entry=entry,
        conviction=67.2839,
        components={
            "liq_known": True,
            "liq_usd": 18_045.87,
            "price_change_m1": -2.5608,
            "price_change_m5": 12.53,
            "price_change_m15": 36.278,
            "volume_m5": 37_302.74,
            "volume_m15": 125_232.41,
            "volume_acceleration": 0.8936,
            "m5_buys": 2_153,
            "m5_buyers": 1_545,
            "buy_pressure_ratio": 0.8642,
            "buyer_breadth_ratio": 0.8397,
            "buyer_identity_available": True,
            "momentum_score": 70.0,
            "maturity_score": 56.886,
            "maturity_delta": 10.0,
            "signal_profile": "developing_breakout",
            "pumpswap_grad_recommended_stage": "confirmed",
            "pumpswap_grad_should_fire": True,
        },
    )

    assert passed is True
    assert context["gate_signal_liquidity_policy"] == "elite_near_floor_participation_exception"


def test_arming_developing_continuation_blocks_stale_low_liq_late_cross():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=92)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - (27 * 60)
    entry.t_watch_started = entry.t_added
    entry.tracking_liq_hold_streak = 10
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passed, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=68.6486,
        next_cycle_count=93,
        components={
            "signal_stage": "arming",
            "liq_usd": 20_342.84,
            "price_usd": 0.00006675,
            "price_change_m1": 8.1848,
            "price_change_m5": 4.7,
            "price_change_m15": 35.317,
            "volume_m5": 29_844.59,
            "volume_m15": 109_721.12,
            "volume_acceleration": 0.816,
            "m5_buys": 2_042,
            "m5_sells": 248,
            "m5_buyers": 1_793,
            "m5_sellers": 234,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8888,
            "buyer_breadth_ratio": 0.8846,
            "new_buyers_ratio": 0.8781,
            "top_wallet_share_estimate": 0.1219,
            "momentum_score": 70.0,
            "structure_score": 91.175,
            "maturity_score": 60.0481,
            "signal_profile": "mature_continuation",
            "continuation_style": "broad_continuation",
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 89.6955,
            "shadow_archetype_scores": {"developing_continuation": 89.6955},
            "pumpswap_grad_should_fire": True,
            "pumpswap_grad_trigger_path": "arming_runner_promotion",
            "pumpswap_grad_recommended_lane": "developing_continuation",
        },
        tradeable_direct_signal_context={
            "direct_signal_action": "emit",
            "tradeable_signal_lane": "developing_continuation",
        },
    )

    assert passed is False
    assert "stale_low_liq_continuation" in context["promotion_failures"]


def test_arming_developing_continuation_blocks_late_dex_only_mature_continuation_above_liq_floor():
    worker, *_ = make_worker()
    entry = make_entry(
        mint="J34kJALFnK2ysjHC8aprkzn3uEf2x1BRC3WMWQswpump",
        source="pump_grad",
        cycle_count=106,
    )
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - (29 * 60)
    entry.t_watch_started = entry.t_added
    entry.tracking_liq_hold_streak = 10
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passed, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=67.9672,
        next_cycle_count=107,
        components={
            "signal_stage": "arming",
            "liq_usd": 31_857.2,
            "price_change_m1": 11.1813,
            "price_change_m5": 3.359,
            "price_change_m15": 29.553,
            "volume_m5": 43_274.97,
            "volume_m15": 142_359.29,
            "volume_acceleration": 0.912,
            "m5_buys": 506,
            "m5_sells": 105,
            "m5_buyers": 537,
            "m5_sellers": 48,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8641,
            "buyer_breadth_ratio": 0.9179,
            "new_buyers_ratio": 1.0,
            "top_wallet_share_estimate": 0.0,
            "buy_volume_m5_usd": 0.0,
            "sell_volume_m5_usd": 0.0,
            "momentum_score": 70.0,
            "structure_score": 86.0322,
            "maturity_score": 66.3318,
            "signal_profile": "mature_continuation",
            "continuation_style": "broad_continuation",
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 83.3419,
            "shadow_archetype_scores": {"developing_continuation": 83.3419},
            "pumpswap_grad_should_fire": True,
            "pumpswap_grad_trigger_path": "arming_runner_promotion",
            "pumpswap_grad_recommended_lane": "developing_continuation",
            "_market_data_source": "dexscreener",
        },
        tradeable_direct_signal_context={
            "direct_signal_action": "emit",
            "tradeable_signal_lane": "developing_continuation",
        },
    )

    assert passed is False
    assert "late_mature_continuation" in context["promotion_failures"]
    assert "late_dex_only_continuation" in context["promotion_failures"]


def test_arming_developing_continuation_blocks_late_decisive_reclaim_mature_continuation():
    worker, *_ = make_worker()
    entry = make_entry(
        mint="9EZ8N5ukVzSQJGu2K38f1ZydTK6JrqCx57j8yTipump",
        source="pump_grad",
        cycle_count=65,
    )
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - int(20.5 * 60)
    entry.t_watch_started = entry.t_added
    entry.tracking_liq_hold_streak = 10
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passed, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=72.1466,
        next_cycle_count=66,
        components={
            "signal_stage": "arming",
            "liq_usd": 52_489.35,
            "price_change_m1": 3.0,
            "price_change_m5": 11.55,
            "price_change_m15": 25.0,
            "volume_m5": 59_264.99,
            "volume_m15": 185_406.08,
            "volume_acceleration": 0.9589,
            "m5_buys": 679,
            "m5_sells": 123,
            "m5_buyers": 446,
            "m5_sellers": 81,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8465,
            "buyer_breadth_ratio": 0.8463,
            "new_buyers_ratio": 0.6568,
            "top_wallet_share_estimate": 0.3432,
            "buy_volume_m5_usd": 0.0,
            "sell_volume_m5_usd": 0.0,
            "momentum_score": 70.0,
            "structure_score": 82.0,
            "maturity_score": 67.5255,
            "signal_profile": "mature_continuation",
            "continuation_style": "standard_continuation",
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 82.0,
            "shadow_archetype_scores": {"developing_continuation": 82.0},
            "pumpswap_grad_should_fire": True,
            "pumpswap_grad_trigger_path": "arming_runner_promotion",
            "pumpswap_grad_recommended_lane": "developing_continuation",
            "_market_data_source": "dexscreener",
        },
        tradeable_direct_signal_context={
            "direct_signal_action": "emit",
            "tradeable_signal_lane": "developing_continuation",
        },
    )

    assert context["gate_decisive_participation_reclaim"] is True
    assert passed is False
    assert "late_mature_continuation" in context["promotion_failures"]


def test_arming_developing_continuation_blocks_late_extended_ignition_continuation():
    worker, *_ = make_worker()
    entry = make_entry(
        mint="DosHbRM2QC3Wqc8QVbqB7eudGrA12jMmsngNQwYtpump",
        source="pump_grad",
        cycle_count=79,
    )
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - (22 * 60)
    entry.t_watch_started = entry.t_added
    entry.tracking_liq_hold_streak = 10
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passed, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=64.0,
        next_cycle_count=80,
        components={
            "signal_stage": "arming",
            "liq_usd": 22_368.56,
            "price_change_m1": 3.0,
            "price_change_m5": 19.22,
            "price_change_m15": 30.0,
            "volume_m5": 36_612.6,
            "volume_m15": 93_087.22,
            "volume_acceleration": 1.1799,
            "m5_buys": 1_861,
            "m5_sells": 256,
            "m5_buyers": 1_034,
            "m5_sellers": 169,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8713,
            "buyer_breadth_ratio": 0.8595,
            "new_buyers_ratio": 0.5556,
            "top_wallet_share_estimate": 0.4444,
            "buy_volume_m5_usd": 0.0,
            "sell_volume_m5_usd": 0.0,
            "momentum_score": 70.0,
            "structure_score": 80.0,
            "maturity_score": 44.4116,
            "signal_profile": "developing_breakout",
            "maturity_phase": "ignition",
            "continuation_style": "standard_continuation",
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 82.0,
            "shadow_archetype_scores": {"developing_continuation": 82.0},
            "pumpswap_grad_should_fire": True,
            "pumpswap_grad_trigger_path": "arming_runner_promotion",
            "pumpswap_grad_recommended_lane": "developing_continuation",
            "_market_data_source": "dexscreener",
        },
        tradeable_direct_signal_context={
            "direct_signal_action": "emit",
            "tradeable_signal_lane": "developing_continuation",
        },
    )

    assert passed is False
    assert "late_extended_continuation" in context["promotion_failures"]


def test_arming_developing_continuation_blocks_generic_early_continuation_without_named_subtype():
    worker, *_ = make_worker()
    entry = make_entry(mint="generic-developing", source="pump_grad", cycle_count=9)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - 900.0
    entry.t_watch_started = entry.t_added
    entry.tracking_liq_build_streak = 1
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passed, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=63.5,
        next_cycle_count=10,
        components={
            "signal_stage": "arming",
            "liq_usd": 27_200.0,
            "price_change_m1": 1.4,
            "price_change_m5": 4.2,
            "price_change_m15": 18.0,
            "volume_m5": 14_800.0,
            "volume_m15": 52_400.0,
            "volume_acceleration": 0.72,
            "m5_buys": 236,
            "m5_sells": 74,
            "m5_buyers": 182,
            "m5_sellers": 69,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.761,
            "buyer_breadth_ratio": 0.725,
            "new_buyers_ratio": 0.88,
            "top_wallet_share_estimate": 0.10,
            "momentum_score": 60.5,
            "structure_score": 63.0,
            "maturity_score": 50.0,
            "signal_profile": "developing_breakout",
            "maturity_phase": "ignition",
            "continuation_style": "broad_sponsorship_continuation",
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 77.0,
            "shadow_archetype_scores": {"developing_continuation": 77.0},
            "pumpswap_grad_should_fire": True,
            "pumpswap_grad_trigger_path": "arming_runner_promotion",
            "pumpswap_grad_recommended_lane": "developing_continuation",
            "_market_data_source": "dexscreener",
        },
        tradeable_direct_signal_context={
            "direct_signal_action": "emit",
            "tradeable_signal_lane": "developing_continuation",
        },
    )

    assert passed is False
    assert "developing_continuation_requires_named_subtype" in context["promotion_failures"]


def test_default_pumpswap_grad_watch_delay_is_shortened():
    worker, *_ = make_worker()

    assert worker.pumpswap_grad_min_watch_seconds == 900.0
    assert worker.pumpswap_grad_early_spike_max_age_seconds == 1800.0


def test_compute_conviction_infers_raydium_direct_sustained_volume_from_hold_flow():
    worker, *_ = make_worker()
    entry = make_entry(mint="rayinf", source="organic_raydium")
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.tracking_liq_hold_streak = 200
    entry.tracking_volume_hold_streak = 3
    entry.tracking_buys_hold_streak = 199
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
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
            "buyer_identity_available": False,
        },
    )

    assert conviction > 0.0
    assert components["volume_m15"] == pytest.approx(55_947.21)
    assert components["volume_m30"] == pytest.approx(111_894.42)
    assert components["volume_acceleration"] == pytest.approx(1.0)
    assert components["market_window_inference"] == "raydium_direct_hold_flow_proxy"


def test_raydium_direct_metrics_use_tracked_raydium_pair_over_larger_pumpswap_pair():
    entry = make_entry(mint="raypair", source="organic_raydium", cycle_count=8)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.pool_address = "ray-pair"
    worker, *_ = make_worker(entries=[entry])

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
            "liq_usd": 300_000.0,
            "liq_known": True,
            "price_change_m5": 8.0,
            "price_change_m15": 8.0,
            "volume_m5": 20_000.0,
            "volume_m15": 60_000.0,
            "m5_buys": 200,
            "m5_sells": 40,
            "pairs": [
                {
                    "dexId": "pumpswap",
                    "pairAddress": "pump-pair",
                    "liquidity": {"usd": 300_000.0},
                    "priceUsd": "0.002",
                    "priceChange": {"m5": 8.0, "m15": 8.0},
                    "volume": {"m5": 20_000.0, "m15": 60_000.0},
                    "txns": {"m5": {"buys": 200, "sells": 40}},
                },
                {
                    "dexId": "raydium",
                    "pairAddress": "ray-pair",
                    "liquidity": {"usd": 55_000.0},
                    "priceUsd": "0.001",
                    "priceChange": {"m5": 0.1, "m15": 1.0},
                    "volume": {"m5": 2_700.0, "m15": 8_000.0},
                    "txns": {"m5": {"buys": 12, "sells": 4}},
                },
            ],
        },
    )

    assert conviction > 0.0
    assert components["liq_usd"] == pytest.approx(55_000.0)
    assert components["volume_m5"] == pytest.approx(2_700.0)
    assert components["m5_buys"] == 12
    assert components["price_change_m5"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("trade_venue", "detection_mode", "source_detail"),
    [
        (TradeVenue.PUMPSWAP, DetectionMode.GRADUATION, "default_pumpswap_grad"),
        (TradeVenue.RAYDIUM, DetectionMode.DIRECT_POOL, "organic_pool_clmm"),
    ],
)
def test_fresh_cached_market_snapshot_ignores_blank_zero_snapshot(
    trade_venue,
    detection_mode,
    source_detail,
):
    worker, *_ = make_worker()
    entry = make_entry(mint="cache0")
    entry.trade_venue = trade_venue
    entry.detection_mode = detection_mode
    entry.source_detail = source_detail
    entry.cached_gecko_snapshot = {
        "liq_usd": 0.0,
        "liq_known": True,
        "price_usd": 0.0,
        "volume_m5": 0.0,
        "volume_m15": 0.0,
        "m5_buys": 0,
        "m5_sells": 0,
        "m5_buyers": 0,
        "m5_sellers": 0,
        "pairs": [],
        "_market_unavailable_fields": [
            "volume_m5",
            "volume_m15",
            "m5_buys",
            "m5_sells",
            "m5_buyers",
            "m5_sellers",
        ],
    }
    entry.cached_gecko_snapshot_updated_at = time.time()

    assert worker._fresh_cached_market_snapshot(entry) is None


@pytest.mark.parametrize(
    ("trade_venue", "detection_mode", "source_detail"),
    [
        (TradeVenue.PUMPSWAP, DetectionMode.GRADUATION, "default_pumpswap_grad"),
        (TradeVenue.RAYDIUM, DetectionMode.DIRECT_POOL, "organic_pool_clmm"),
    ],
)
def test_compute_conviction_marks_blank_market_data_unusable_across_venues(
    trade_venue,
    detection_mode,
    source_detail,
):
    worker, *_ = make_worker()
    entry = make_entry(mint="blank0")
    entry.trade_venue = trade_venue
    entry.detection_mode = detection_mode
    entry.source_detail = source_detail

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
            "liq_usd": 0.0,
            "liq_known": True,
            "price_usd": 0.0,
            "volume_m5": 0.0,
            "volume_m15": 0.0,
            "m5_buys": 0,
            "m5_sells": 0,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "pairs": [],
        },
    )

    assert conviction == 0.0
    assert components["_market_data_unusable"] is True


def test_pumpswap_grad_ignores_pumpfun_pair_before_pumpswap_pair_is_live():
    worker, *_ = make_worker()
    entry = make_entry(mint="grad_not_ready", source="pump_grad", cycle_count=1)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.pool_address = "pump-swap-pool"

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
            "liq_usd": 0.0,
            "liq_known": True,
            "price_usd": 0.000027,
            "price_change_m5": 832.0,
            "price_change_m15": 832.0,
            "volume_m5": 49_061.83,
            "volume_m15": 49_061.83,
            "volume_m30": 49_061.83,
            "m5_buys": 660,
            "m5_sells": 430,
            "pairs": [
                {
                    "dexId": "pumpfun",
                    "pairAddress": "pumpfun-pair",
                    "liquidity": {},
                    "priceUsd": "0.000027",
                    "priceChange": {"m5": 832.0, "m15": 832.0},
                    "volume": {"m5": 49_061.83, "m15": 49_061.83},
                    "txns": {"m5": {"buys": 660, "sells": 430}},
                }
            ],
        },
    )

    assert conviction == 0.0
    assert components["_market_data_unusable"] is True
    assert components["_market_unusable_reason"] == "pumpswap_grad_pair_not_ready"
    assert components["volume_m5"] == 0.0


def test_early_dump_no_recovery_gate_discards_obvious_dead_grad():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=2)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_watch_started = time.time() - 180.0
    entry.tracking_peak_liq_usd = 16_500.0
    entry.liq_usd_history = [15_900.0, 12_400.0]
    entry.tracking_liq_build_streak = 0
    entry.tracking_liq_fade_streak = 1
    entry.tracking_volume_build_streak = 0
    entry.tracking_buys_build_streak = 0

    passes, context = worker._passes_early_dump_no_recovery_gate(
        entry=entry,
        components={
            "liq_known": True,
            "liq_usd": 6_800.0,
            "price_change_m5": -21.0,
            "price_change_m1": -4.5,
            "buy_pressure_ratio": 0.44,
            "m5_buys": 31,
            "m5_sells": 40,
            "buyer_identity_available": False,
        },
        next_cycle_count=3,
    )

    assert passes is True
    assert context["gate_liq_usd"] == pytest.approx(6800.0)
    assert context["gate_buy_pressure_ratio"] == pytest.approx(0.44)


def test_liquidity_build_gate_allows_high_retention_hold_without_build_streak():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=100)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.tracking_peak_liq_usd = 25_009.3
    entry.liq_usd_history = [24_777.63]
    entry.tracking_liq_build_streak = 0
    entry.tracking_liq_fade_streak = 0

    passed, context = worker._passes_liquidity_build_gate(
        entry=entry,
        components={"liq_usd": 24_794.2},
        stretched=False,
    )

    assert passed is True
    assert context["gate_liq_slope"] == pytest.approx(1.0007, rel=1e-3)
    assert context["gate_liq_retention"] == pytest.approx(0.9914, rel=1e-3)


class TestComputeConviction:
    def test_happy_path_returns_nonzero(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.20)
        result = worker._compute_conviction(entry, GOOD_DEX)
        assert 0.0 < result <= 100.0

    def test_all_zeros_returns_zero(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        result = worker._compute_conviction(entry, {
            "liq_usd": 0.0, "price_change_m5": 0.0,
            "price_change_m15": 0.0,
            "m5_buys": 0, "m5_sells": 0,
            "m5_buyers": 0, "m5_sellers": 0,
            "volume_m5": 0.0, "volume_m15": 0.0, "volume_m30": 0.0,
        })
        assert result == 0.0

    def test_missing_dex_data_returns_zero_no_crash(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        result = worker._compute_conviction(entry, {})
        assert result == 0.0

    def test_falls_back_to_pairs_when_flattened_fields_missing(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.20)
        result = worker._compute_conviction(entry, {
            "liq_usd": "80000",
            "pairs": [
                {
                    "liquidity": {"usd": "80000"},
                    "priceChange": {"m5": "25", "m15": "30"},
                    "txns": {"m5": {"buys": "80", "sells": "20", "buyers": "35", "sellers": "10"}},
                    "volume": {"m5": "40000", "m15": "60000", "m30": "90000"},
                }
            ],
        })
        assert 40.0 < result <= 100.0

    def test_low_buyer_breadth_penalizes_high_volume_churn(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        broad_result = worker._compute_conviction(entry, {
            "liq_usd": 80_000.0,
            "price_change_m5": 10.0,
            "price_change_m15": 12.0,
            "m5_buys": 80,
            "m5_sells": 20,
            "m5_buyers": 40,
            "m5_sellers": 10,
            "volume_m5": 40_000.0,
            "volume_m15": 60_000.0,
            "volume_m30": 90_000.0,
        })
        churn_result = worker._compute_conviction(entry, {
            "liq_usd": 80_000.0,
            "price_change_m5": 10.0,
            "price_change_m15": 12.0,
            "m5_buys": 80,
            "m5_sells": 20,
            "m5_buyers": 8,
            "m5_sellers": 4,
            "volume_m5": 40_000.0,
            "volume_m15": 60_000.0,
            "volume_m30": 90_000.0,
        })
        assert broad_result > churn_result

    def test_compute_conviction_uses_participant_breadth_not_trade_count(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        conviction, components = worker._compute_conviction_detailed(
            entry,
            {
                "liq_usd": 90_000.0,
                "price_change_m5": 6.0,
                "price_change_m15": 22.0,
                "m5_buys": 420,
                "m5_sells": 180,
                "m5_buyers": 160,
                "m5_sellers": 40,
                "volume_m5": 95_000.0,
                "volume_m15": 180_000.0,
                "volume_m30": 240_000.0,
            },
        )
        assert conviction > 0.0
        assert components["buyer_breadth_ratio"] == pytest.approx(0.8)

    def test_volume_acceleration_improves_score(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        flat_result = worker._compute_conviction(entry, {
            "liq_usd": 80_000.0,
            "price_change_m5": 10.0,
            "price_change_m15": 12.0,
            "m5_buys": 60,
            "m5_sells": 20,
            "m5_buyers": 25,
            "m5_sellers": 8,
            "volume_m5": 20_000.0,
            "volume_m15": 60_000.0,
            "volume_m30": 120_000.0,
        })
        accel_result = worker._compute_conviction(entry, {
            "liq_usd": 80_000.0,
            "price_change_m5": 10.0,
            "price_change_m15": 12.0,
            "m5_buys": 60,
            "m5_sells": 20,
            "m5_buyers": 25,
            "m5_sellers": 8,
            "volume_m5": 40_000.0,
            "volume_m15": 60_000.0,
            "volume_m30": 120_000.0,
        })
        assert accel_result > flat_result

    def test_trend_boost_applied_with_rising_history(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, history=[0.3, 0.5])
        result_no_hist = worker._compute_conviction(make_entry(pre_boost=0.0), GOOD_DEX)
        result_with_hist = worker._compute_conviction(entry, GOOD_DEX)
        assert result_with_hist > result_no_hist

    def test_conviction_clamped_to_one(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=1.0, history=[1.0, 1.0, 1.0])
        result = worker._compute_conviction(entry, {
            "liq_usd": 1_000_000.0,
            "price_change_m5": 100.0,
            "price_change_m15": 100.0,
            "m5_buys": 1000,
            "m5_sells": 1,
            "m5_buyers": 900,
            "m5_sellers": 1,
            "volume_m5": 1_000_000.0,
            "volume_m15": 1_000_000.0,
            "volume_m30": 2_000_000.0,
        })
        assert result <= 100.0

    def test_negative_price_change_reduces_score(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        result = worker._compute_conviction(entry, {
            "liq_usd": 50_000.0, "price_change_m5": -10.0,
            "price_change_m15": -5.0,
            "m5_buys": 50, "m5_sells": 50,
            "m5_buyers": 10, "m5_sellers": 10,
            "volume_m5": 10_000.0, "volume_m15": 30_000.0, "volume_m30": 60_000.0,
        })
        assert result >= 0.0

    def test_market_metrics_sanitizes_zero_liquidity_price_outlier(self):
        worker, *_ = make_worker()
        metrics = worker._market_metrics(
            {
                "liq_usd": 0.0,
                "price_change_m5": 721533.0,
                "price_change_m15": 721533.0,
                "m5_buys": 3,
                "m5_sells": 1,
                "m5_buyers": 3,
                "m5_sellers": 1,
                "volume_m5": 1200.0,
                "volume_m15": 1200.0,
                "volume_m30": 1200.0,
            }
        )
        assert metrics["_market_outlier_sanitized"] is True
        assert metrics["price_change_m5"] == 0.0
        assert metrics["volume_m5"] == 0.0
        assert metrics["m5_buys"] == 0

    def test_early_pumpswap_grad_live_flow_uplift_raises_low_conviction(self):
        worker, *_ = make_worker()
        entry = make_entry(source="pump_grad")
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 600.0

        uplift = worker._early_pumpswap_grad_live_flow_uplift(
            entry=entry,
            conviction=34.0,
            components={
                "liq_usd": 23_000.0,
                "volume_m5": 34_000.0,
                "volume_m15": 34_000.0,
                "m5_buys": 321,
                "m5_buyers": 87,
                "buy_pressure_ratio": 0.72,
                "buyer_breadth_ratio": 0.33,
                "momentum_score": 61.0,
                "structure_score": 36.0,
                "price_change_m5": 75.0,
                "tradeability_score": 82.0,
            },
        )
        assert uplift > 0.0


def test_signal_maturity_gate_blocks_pumpswap_grad_after_max_signal_age():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad")
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 5500.0

    passes, context = worker._passes_signal_maturity_gate(
        entry=entry,
        components={
            "momentum_score": 58.0,
            "maturity_score": 20.0,
            "maturity_delta": 0.0,
            "signal_profile": "developing_breakout",
            "continuation_style": "broad_continuation",
        },
    )

    assert passes is False
    assert context["maturity_requirement"] == "pumpswap_grad_max_signal_age"


def test_broad_continuation_gate_blocks_early_pumpswap_grad_without_fresh_flow():
    worker, *_ = make_worker()
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 180.0
    entry.tracking_liq_build_streak = 1
    entry.tracking_volume_build_streak = 1

    passes, context = worker._passes_broad_continuation_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_continuation",
            "liq_usd": 64_000.0,
            "momentum_score": 59.0,
            "volume_acceleration": 0.82,
            "buy_pressure_ratio": 0.73,
            "buyer_breadth_ratio": 0.61,
            "maturity_score": 18.0,
            "maturity_delta": 0.0,
            "price_change_m5": 28.0,
            "price_change_m1": 0.9,
            "volume_m5": 42_000.0,
        },
    )

    assert passes is False
    assert "continuation_lane_volume_confirmation" in context["signal_strategy_failures"]


def test_broad_continuation_gate_waits_for_timing_confirmation_on_early_grad():
    worker, *_ = make_worker()
    entry = make_entry(cycle_count=3)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 180.0

    passes, context = worker._passes_broad_continuation_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_continuation",
            "liq_usd": 64_000.0,
            "momentum_score": 59.0,
            "volume_acceleration": 0.82,
            "buy_pressure_ratio": 0.73,
            "buyer_breadth_ratio": 0.61,
            "maturity_score": 18.0,
            "maturity_delta": 0.0,
            "price_change_m5": 28.0,
            "price_change_m1": 0.9,
            "volume_m5": 42_000.0,
        },
    )

    assert passes is False
    assert "timing_confirmation" in context["signal_strategy_failures"]
    assert context["gate_timing_confirmation"] is False


def test_gap_and_hold_continuation_promotion_allows_earlier_reclaim_after_jump():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=95, history=[57.4, 58.1, 58.6])
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - 1_800.0
    entry.t_watch_started = time.time() - 720.0
    entry.tracking_liq_hold_streak = 5
    entry.tracking_volume_hold_streak = 4
    entry.tracking_buys_hold_streak = 4
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.price_usd_history = [
        {"ts": 1.0, "price_usd": 0.0000211281},
        {"ts": 2.0, "price_usd": 0.0000211281},
        {"ts": 3.0, "price_usd": 0.0000211281},
        {"ts": 4.0, "price_usd": 0.0001412235},
        {"ts": 5.0, "price_usd": 0.0001490581},
        {"ts": 6.0, "price_usd": 0.0001612325},
        {"ts": 7.0, "price_usd": 0.0001485043},
        {"ts": 8.0, "price_usd": 0.0001635957},
    ]

    passes, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=60.5,
        next_cycle_count=96,
        components={
            "signal_stage": "arming",
            "continuation_style": "broad_sponsorship_continuation",
            "signal_profile": "developing_breakout",
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_scores": {"developing_continuation": 82.0},
            "liq_usd": 33_800.0,
            "price_usd": 0.0001662594,
            "price_change_m5": 11.2,
            "price_change_m1": 3.4,
            "volume_m5": 21_000.0,
            "volume_m15": 98_000.0,
            "volume_acceleration": 0.42,
            "m5_buys": 210,
            "m5_buyers": 170,
            "buy_pressure_ratio": 0.71,
            "buyer_breadth_ratio": 0.72,
            "buyer_identity_available": True,
            "new_buyers_ratio": 0.86,
            "momentum_score": 57.0,
            "structure_score": 82.0,
            "maturity_score": 58.0,
        },
        tradeable_direct_signal_context={
            "direct_signal_action": "emit",
            "tradeable_signal_lane": "developing_continuation",
        },
    )

    assert passes is True
    assert context["promotion_trigger_path"] == "arming_gap_and_hold_promotion"


def test_tradeable_promotion_allows_broad_first_runup_with_near_floor_liquidity():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=23, history=[45.0, 63.0, 73.5])
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - 500.0
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passes, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=73.5286,
        next_cycle_count=24,
        components={
            "signal_stage": "arming",
            "continuation_style": "standard_continuation",
            "signal_profile": "developing_breakout",
            "shadow_archetype": "breakout",
            "shadow_archetype_scores": {
                "breakout": 71.0,
                "developing_continuation": 70.0,
            },
            "liq_usd": 20_809.99,
            "price_change_m5": 33.31,
            "price_change_m1": 3.2073,
            "price_change_m15": 84.986,
            "volume_m5": 126_215.09,
            "volume_m15": 80_000.0,
            "volume_acceleration": 1.8333,
            "m5_buys": 1_697,
            "m5_sells": 442,
            "m5_buyers": 1_260,
            "m5_sellers": 267,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.7933,
            "buyer_breadth_ratio": 0.8251,
            "new_buyers_ratio": 0.7425,
            "top_wallet_share_estimate": 0.26,
            "buy_volume_m5_usd": 92_000.0,
            "sell_volume_m5_usd": 34_000.0,
            "buy_sell_volume_ratio": 2.70,
            "momentum_score": 76.0192,
            "structure_score": 71.6814,
            "maturity_score": 45.0,
            "_market_data_source": "pumpswap_tape",
        },
        tradeable_direct_signal_context={
            "direct_signal_action": "demote_to_arming",
            "tradeable_signal_lane": "early_spike_tradeable",
        },
    )

    assert passes is True
    assert context["promotion_trigger_path"] == "arming_first_runup_participation"
    assert context["tradeable_signal_lane"] == "early_spike_tradeable"


def _make_atk_first_runup_entry() -> HotlistEntry:
    entry = make_entry(source="pump_grad", cycle_count=9, history=[42.0, 58.0, 64.0])
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - 540.0
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    return entry


def _atk_first_runup_components(**overrides) -> dict:
    components = {
        "signal_stage": "arming",
        "continuation_style": "standard_continuation",
        "signal_profile": "developing_breakout",
        "liq_usd": 22_500.0,
        "price_change_m1": 11.0,
        "price_change_m5": 52.0,
        "volume_m5": 38_400.0,
        "volume_m15": 25_000.0,
        "volume_acceleration": 0.0,
        "m5_buys": 2_700,
        "m5_sells": 420,
        "m5_buyers": 174,
        "m5_sellers": 42,
        "buyer_identity_available": True,
        "buy_pressure_ratio": 0.866,
        "buyer_breadth_ratio": 0.806,
        "new_buyers_ratio": 0.72,
        "top_wallet_share_estimate": 0.28,
        "buy_volume_m5_usd": 29_500.0,
        "sell_volume_m5_usd": 8_900.0,
        "buy_sell_volume_ratio": 3.31,
        "momentum_score": 100.0,
        "structure_score": 61.0,
        "maturity_score": 42.0,
        "maturity_delta": -2.0,
        "pumpswap_grad_should_fire": True,
        "pumpswap_grad_trigger_path": "arming_tradeable_spike_promotion",
        "pumpswap_grad_recommended_lane": "early_tradeable_spike",
        "_market_data_source": "pumpswap_tape",
    }
    components.update(overrides)
    return components


def test_tradeable_promotion_allows_model_confirmed_first_runup_momentum():
    worker, *_ = make_worker()
    entry = _make_atk_first_runup_entry()

    passes, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=64.0,
        next_cycle_count=10,
        components=_atk_first_runup_components(),
        tradeable_direct_signal_context={"direct_signal_action": "demote_to_arming"},
    )

    assert passes is True
    assert context["promotion_trigger_path"] == "arming_first_runup_momentum"
    assert context["tradeable_signal_lane"] == "early_spike_tradeable"


def test_tradeable_promotion_allows_first_runup_before_large_m5_extension():
    worker, *_ = make_worker()
    entry = _make_atk_first_runup_entry()

    passes, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=64.0,
        next_cycle_count=10,
        components=_atk_first_runup_components(price_change_m5=12.0),
        tradeable_direct_signal_context={"direct_signal_action": "demote_to_arming"},
    )

    assert passes is True
    assert context["promotion_trigger_path"] == "arming_first_runup_momentum"


@pytest.mark.parametrize(
    ("component_overrides", "entry_overrides", "expected_failure"),
    [
        ({"price_change_m1": -0.1}, {}, "price_change_m1"),
        ({"price_change_m5": 7.9}, {}, "price_change_m5"),
        ({"m5_buyers": 80, "buyer_breadth_ratio": 0.45}, {}, "m5_buyers"),
        ({"liq_usd": 19_999.0}, {}, "liq_usd"),
        ({"volume_m5": 34_999.0, "volume_m15": 20_000.0}, {}, "volume_confirmation"),
        ({}, {"tracking_liq_fade_streak": 1}, "tracking_liq_fade_streak"),
        ({}, {"tracking_lower_high_streak": 1}, "tracking_lower_high_streak"),
    ],
)
def test_tradeable_promotion_blocks_weak_first_runup_momentum(
    component_overrides,
    entry_overrides,
    expected_failure,
):
    worker, *_ = make_worker()
    entry = _make_atk_first_runup_entry()
    for attr, value in entry_overrides.items():
        setattr(entry, attr, value)

    passes, context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=64.0,
        next_cycle_count=10,
        components=_atk_first_runup_components(**component_overrides),
        tradeable_direct_signal_context={"direct_signal_action": "demote_to_arming"},
    )

    assert passes is False
    assert expected_failure in context["promotion_failures"]


def test_momentum_signal_gate_allows_decisive_pumpswap_hold_without_build_or_maturity():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=143, history=[63.8, 64.0, 64.0])
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 1_900.0
    entry.t_watch_started = time.time() - 1_300.0
    entry.liq_usd_history = [24_568.86]
    entry.tracking_peak_liq_usd = 26_142.06
    entry.tracking_liq_hold_streak = 5
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passed, context = worker._passes_momentum_signal_gate(
        entry=entry,
        components={
            "liq_usd": 24_568.86,
            "liq_known": True,
            "price_change_m5": 22.219,
            "price_change_m1": 1.3586,
            "price_change_m15": 98.579,
            "volume_m5": 24_464.79,
            "volume_m15": 84_056.89,
            "volume_acceleration": 0.8732,
            "m5_buys": 2_131,
            "m5_sells": 221,
            "m5_buyers": 969,
            "m5_sellers": 169,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8842,
            "buyer_breadth_ratio": 0.8515,
            "momentum_score": 70.0,
            "structure_score": 90.867,
            "maturity_score": 39.0361,
            "maturity_delta": 0.0,
        },
    )

    assert passed is True
    assert context["gate_decisive_live_tape_override"] is True
    assert context["gate_liquidity_policy"] == "build"


def test_momentum_signal_gate_allows_early_broad_pumpswap_participation():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=52, history=[63.8, 64.0, 64.0])
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.t_added = time.time() - 960.0
    entry.t_watch_started = time.time() - 960.0
    entry.liq_usd_history = [23_928.26, 24_305.26]
    entry.tracking_peak_liq_usd = 24_305.26
    entry.tracking_liq_hold_streak = 30
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passed, context = worker._passes_momentum_signal_gate(
        entry=entry,
        components={
            "liq_usd": 24_305.26,
            "liq_known": True,
            "price_change_m5": 10.35,
            "price_change_m1": 3.0546,
            "price_change_m15": 10.053,
            "volume_m5": 15_106.38,
            "volume_m15": 44_358.23,
            "volume_acceleration": 1.0217,
            "m5_buys": 671,
            "m5_sells": 134,
            "m5_buyers": 280,
            "m5_sellers": 51,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8385,
            "buyer_breadth_ratio": 0.8459,
            "new_buyers_ratio": 0.4173,
            "top_wallet_share_estimate": 0.5827,
            "momentum_score": 69.0098,
            "structure_score": 91.3876,
            "maturity_score": 31.3751,
            "maturity_delta": 0.0,
        },
    )

    assert passed is True
    assert context["gate_decisive_live_tape_override"] is True
    assert context["gate_decisive_participation_early_broad"] is True


def test_broad_sponsorship_gate_blocks_spent_gap_and_hold_continuation():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=120, history=[61.0, 62.2, 63.1])
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 2_100.0
    entry.t_watch_started = time.time() - 1_100.0
    entry.tracking_liq_hold_streak = 8
    entry.tracking_volume_hold_streak = 5
    entry.tracking_buys_hold_streak = 5
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.price_usd_history = [
        {"ts": 1.0, "price_usd": 0.0000211281},
        {"ts": 2.0, "price_usd": 0.0000211281},
        {"ts": 3.0, "price_usd": 0.0001412235},
        {"ts": 4.0, "price_usd": 0.0001490581},
        {"ts": 5.0, "price_usd": 0.0001612325},
        {"ts": 6.0, "price_usd": 0.0001485043},
        {"ts": 7.0, "price_usd": 0.0001662594},
        {"ts": 8.0, "price_usd": 0.0001719570},
        {"ts": 9.0, "price_usd": 0.0001827784},
        {"ts": 10.0, "price_usd": 0.0002135927},
    ]

    passes, context = worker._passes_broad_sponsorship_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_sponsorship_continuation",
            "signal_profile": "developing_breakout",
            "liq_usd": 38_036.79,
            "price_usd": 0.0002373434,
            "price_change_m5": 14.638,
            "volume_m5": 10_933.2,
            "volume_m15": 91_847.98,
            "volume_acceleration": 0.3571,
            "buy_pressure_ratio": 0.7192,
            "buyer_breadth_ratio": 0.7222,
            "momentum_score": 55.0553,
            "maturity_score": 64.4164,
            "maturity_delta": 0.0,
            "price_change_m1": 1.2,
        },
    )

    assert passes is False
    assert "spent_gap_hold_extension" in context["signal_strategy_failures"]


def test_broad_sponsorship_gate_blocks_stale_late_reconfirmation_for_no_context_grad():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad", cycle_count=264, history=[62.0, 63.0, 64.0])
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 3_500.0
    entry.t_watch_started = time.time() - 3_300.0
    entry.signal_stage = "arming"
    entry.tracking_liq_hold_streak = 9
    entry.tracking_volume_hold_streak = 6
    entry.tracking_buys_hold_streak = 5
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passes, context = worker._passes_broad_sponsorship_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_sponsorship_continuation",
            "signal_profile": "developing_breakout",
            "liq_usd": 31_181.09,
            "price_usd": 0.0001537851,
            "price_change_m5": 5.557,
            "price_change_m1": 0.6,
            "volume_m5": 15_217.44,
            "volume_m15": 43_661.69,
            "volume_acceleration": 0.4671,
            "buy_pressure_ratio": 0.9587,
            "buyer_breadth_ratio": 0.9625,
            "momentum_score": 70.0,
            "maturity_score": 55.2093,
            "maturity_delta": 5.4443,
        },
    )

    assert passes is False
    assert "stale_late_reconfirmation" in context["signal_strategy_failures"]


def test_broad_continuation_gate_requires_fresh_flow_for_mature_reclaim():
    worker, *_ = make_worker()
    entry = make_entry(cycle_count=4)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 240.0

    passes, context = worker._passes_broad_continuation_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_continuation",
            "liq_usd": 64_000.0,
            "momentum_score": 59.0,
            "volume_acceleration": 0.82,
            "buy_pressure_ratio": 0.73,
            "buyer_breadth_ratio": 0.61,
            "maturity_score": 18.0,
            "maturity_delta": 0.0,
            "price_change_m5": 28.0,
            "price_change_m1": 0.9,
            "volume_m5": 42_000.0,
        },
    )

    assert passes is False
    assert "continuation_lane_volume_confirmation" in context["signal_strategy_failures"]
    assert context["gate_timing_mature_reclaim"] is True


def test_broad_continuation_gate_blocks_low_liquidity_no_context_first_buy():
    worker, *_ = make_worker()
    entry = make_entry(cycle_count=5)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 360.0
    entry.tracking_liq_hold_streak = 4
    entry.tracking_volume_hold_streak = 3
    entry.tracking_buys_hold_streak = 3
    entry.liq_usd_history = [23_200.0]
    entry.tracking_peak_liq_usd = 24_500.0

    passes, context = worker._passes_broad_continuation_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_continuation",
            "liq_usd": 23_800.0,
            "momentum_score": 66.0,
            "volume_acceleration": 1.04,
            "buy_pressure_ratio": 0.79,
            "buyer_breadth_ratio": 0.71,
            "maturity_score": 67.0,
            "maturity_delta": 3.0,
            "price_change_m5": 8.0,
            "price_change_m1": 0.9,
            "volume_m5": 31_000.0,
            "volume_m15": 88_000.0,
        },
    )

    assert passes is False
    assert "continuation_lane_liquidity_floor" in context["signal_strategy_failures"]


def test_broad_sponsorship_gate_waits_for_timing_confirmation_on_early_grad():
    worker, *_ = make_worker()
    entry = make_entry(cycle_count=3)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 180.0

    passes, context = worker._passes_broad_sponsorship_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_sponsorship_continuation",
            "liq_usd": 27_000.0,
            "momentum_score": 67.1,
            "volume_acceleration": 0.63,
            "buy_pressure_ratio": 0.816,
            "buyer_breadth_ratio": 0.74,
            "maturity_score": 60.3,
            "maturity_delta": 0.0,
            "price_change_m5": 1.2,
            "price_change_m1": 0.4,
            "volume_m5": 20_500.0,
            "volume_m15": 97_900.0,
            "signal_profile": "mature_continuation",
        },
    )

    assert passes is False
    assert "timing_confirmation" in context["signal_strategy_failures"]


def test_broad_sponsorship_gate_blocks_low_liquidity_no_context_first_buy():
    worker, *_ = make_worker()
    entry = make_entry(cycle_count=8)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 660.0
    entry.tracking_liq_hold_streak = 6
    entry.tracking_volume_hold_streak = 4
    entry.tracking_buys_hold_streak = 4
    entry.liq_usd_history = [22_900.0]
    entry.tracking_peak_liq_usd = 24_400.0

    passes, context = worker._passes_broad_sponsorship_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_sponsorship_continuation",
            "signal_profile": "mature_continuation",
            "liq_usd": 24_200.0,
            "momentum_score": 68.0,
            "volume_acceleration": 0.82,
            "buy_pressure_ratio": 0.84,
            "buyer_breadth_ratio": 0.76,
            "maturity_score": 60.0,
            "maturity_delta": 1.2,
            "price_change_m5": 3.4,
            "price_change_m1": 0.5,
            "volume_m5": 24_000.0,
            "volume_m15": 92_000.0,
        },
    )

    assert passes is False
    assert "continuation_lane_liquidity_floor" in context["signal_strategy_failures"]


def test_broad_continuation_gate_blocks_stretched_weak_early_pumpswap_grad():
    worker, *_ = make_worker()
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 240.0

    passes, context = worker._passes_broad_continuation_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_continuation",
            "liq_usd": 69_386.2,
            "momentum_score": 55.1965,
            "volume_acceleration": 1.0424,
            "buy_pressure_ratio": 0.7149,
            "buyer_breadth_ratio": 0.7649,
            "maturity_score": 79.479,
            "maturity_delta": 3.1,
            "price_change_m5": 47.316,
            "volume_m5": 242_490.7,
        },
    )

    assert passes is False
    assert "momentum_score" in context["signal_strategy_failures"]
    assert "buy_pressure_ratio" in context["signal_strategy_failures"]
    assert "liq_usd" in context["signal_strategy_failures"]
    assert "price_change_m1_unavailable" in context["signal_strategy_failures"]


def test_broad_continuation_gate_blocks_early_pumpswap_grad_on_red_short_window():
    worker, *_ = make_worker()
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 240.0

    passes, context = worker._passes_broad_continuation_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_continuation",
            "liq_usd": 92_000.0,
            "momentum_score": 63.0,
            "volume_acceleration": 1.08,
            "buy_pressure_ratio": 0.78,
            "buyer_breadth_ratio": 0.72,
            "maturity_score": 71.0,
            "maturity_delta": 4.0,
            "price_change_m5": 31.0,
            "price_change_m1": -1.8,
            "volume_m5": 58_000.0,
        },
    )

    assert passes is False
    assert "price_change_m1" in context["signal_strategy_failures"]


def test_broad_continuation_gate_requires_warmup_when_m1_unavailable():
    worker, *_ = make_worker()
    entry = make_entry(cycle_count=2)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 240.0
    entry.liq_usd_history = [31_000.0]
    entry.tracking_peak_liq_usd = 31_000.0

    passes, context = worker._passes_broad_continuation_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_continuation",
            "liq_usd": 31_200.0,
            "momentum_score": 63.0,
            "volume_acceleration": 1.02,
            "buy_pressure_ratio": 0.76,
            "buyer_breadth_ratio": 0.66,
            "maturity_score": 71.0,
            "maturity_delta": 4.0,
            "price_change_m5": 21.0,
            "volume_m5": 36_000.0,
        },
    )

    assert passes is False
    assert "price_change_m1_warmup" in context["signal_strategy_failures"]

def test_broad_continuation_gate_blocks_early_pumpswap_grad_on_liquidity_fade():
    worker, *_ = make_worker()
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source = "pump_grad"
    entry.t_added = time.time() - 240.0
    entry.liq_usd_history = [92_000.0]
    entry.tracking_peak_liq_usd = 92_000.0
    entry.tracking_liq_fade_streak = 1

    passes, context = worker._passes_broad_continuation_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_continuation",
            "liq_usd": 78_000.0,
            "momentum_score": 64.0,
            "volume_acceleration": 1.02,
            "buy_pressure_ratio": 0.79,
            "buyer_breadth_ratio": 0.70,
            "maturity_score": 72.0,
            "maturity_delta": 3.0,
            "price_change_m5": 22.0,
            "price_change_m1": 0.8,
            "volume_m5": 60_000.0,
        },
    )

    assert passes is False
    assert "liquidity_retention" in context["signal_strategy_failures"]


def test_raydium_direct_pool_persistence_requires_liquidity_build():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium")
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.t_added = time.time() - 180.0
    entry.liq_usd_history = [45_000.0]
    entry.tracking_peak_liq_usd = 45_000.0
    entry.tracking_liq_fade_streak = 1

    passes, context = worker._passes_raydium_direct_pool_persistence_gate(
        entry=entry,
        next_cycle_count=2,
        components={
            "liq_usd": 42_000.0,
            "momentum_score": 61.0,
            "volume_acceleration": 0.72,
            "buy_pressure_ratio": 0.70,
            "buyer_breadth_ratio": 0.38,
            "volume_m5": 41_000.0,
            "volume_m15": 52_000.0,
            "m5_buys": 120,
            "m5_buyers": 70,
            "price_change_m5": 18.0,
        },
    )

    assert passes is False
    assert context["gate_liquidity_policy"] == "build"


def test_raydium_direct_pool_persistence_allows_steady_flow_without_buyer_identity():
    worker, *_ = make_worker(
        raydium_direct_min_age_seconds=300.0,
        raydium_direct_max_age_seconds=0.0,
        raydium_direct_min_liq_usd=60_000.0,
        raydium_direct_min_volume_confirmation_usd=60_000.0,
        raydium_direct_min_volume_m15_over_m5_ratio=2.2,
        raydium_direct_max_volume_m15_over_m5_ratio=8.0,
        raydium_direct_min_m5_buys=45,
        raydium_direct_min_m5_buyers=35,
        raydium_direct_min_m5_total_trades=90,
        raydium_direct_min_buy_pressure_ratio=0.50,
        raydium_direct_min_momentum_score=42.0,
        raydium_direct_min_volume_acceleration=0.0,
        raydium_direct_min_price_change_m5=0.5,
        raydium_direct_min_price_change_m15=0.0,
        raydium_direct_max_price_change_m15=25.0,
        raydium_direct_max_price_change_m5_share_of_m15=0.35,
        raydium_direct_max_price_change_m5=12.0,
        raydium_direct_min_persistence_cycles=4,
    )
    entry = make_entry(source="organic_raydium")
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 660.0
    entry.liq_usd_history = [74_000.0]
    entry.tracking_peak_liq_usd = 76_000.0
    entry.tracking_liq_build_streak = 0
    entry.tracking_liq_hold_streak = 2
    entry.tracking_liq_fade_streak = 0
    entry.tracking_volume_build_streak = 0
    entry.tracking_volume_hold_streak = 2
    entry.tracking_buys_build_streak = 0
    entry.tracking_buys_hold_streak = 1
    entry.tracking_lower_high_streak = 0

    passes, context = worker._passes_raydium_direct_pool_persistence_gate(
        entry=entry,
        next_cycle_count=4,
        components={
            "liq_usd": 73_200.0,
            "momentum_score": 47.0,
            "maturity_score": 58.0,
            "volume_acceleration": 0.18,
            "buy_pressure_ratio": 0.61,
            "buyer_breadth_ratio": 0.0,
            "buyer_identity_available": False,
            "volume_m5": 38_000.0,
                "volume_m15": 121_000.0,
                "m5_buys": 57,
                "m5_sells": 35,
                "m5_buyers": 0,
                "price_change_m5": 3.8,
                "price_change_m15": 11.5,
            },
        )

    assert passes is True
    assert context["gate_raydium_direct_buyer_identity_available"] is False
    assert context["gate_liquidity_policy"] == "build_or_hold"
    assert context["gate_raydium_direct_steady_flow_passes"] is True


def test_raydium_direct_pool_persistence_allows_high_liq_hold_flow_early_buy_shape():
    worker, *_ = make_worker(
        raydium_direct_min_age_seconds=300.0,
        raydium_direct_min_liq_usd=60_000.0,
        raydium_direct_min_volume_confirmation_usd=60_000.0,
        raydium_direct_min_m5_buys=45,
        raydium_direct_min_m5_total_trades=90,
        raydium_direct_min_buy_pressure_ratio=0.50,
        raydium_direct_min_momentum_score=42.0,
        raydium_direct_min_price_change_m5=0.5,
        raydium_direct_min_price_change_m15=0.0,
        raydium_direct_max_price_change_m15=25.0,
        raydium_direct_max_price_change_m5=12.0,
        raydium_direct_min_persistence_cycles=4,
    )
    entry = make_entry(source="organic_raydium", cycle_count=18)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 1036.0
    entry.liq_usd_history = [97_951.49]
    entry.tracking_peak_liq_usd = 97_951.49
    entry.tracking_liq_hold_streak = 16
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.tracking_volume_hold_streak = 3
    entry.tracking_buys_hold_streak = 3

    passes, context = worker._passes_raydium_direct_pool_persistence_gate(
        entry=entry,
        next_cycle_count=18,
        components={
            "liq_usd": 97_931.59,
            "momentum_score": 52.1349,
            "maturity_score": 38.6124,
            "volume_acceleration": 1.0,
            "buy_pressure_ratio": 0.7374,
            "buyer_breadth_ratio": 0.7374,
            "buyer_identity_available": False,
            "volume_m5": 16_543.12,
            "volume_m15": 49_629.36,
            "m5_buys": 132,
            "m5_sells": 47,
            "m5_buyers": None,
            "price_change_m5": 4.95,
            "price_change_m15": 0.0,
            "price_change_m1": None,
        },
    )

    assert passes is True
    assert context["gate_raydium_direct_high_liq_steady_runner_override"] is True
    assert context["gate_raydium_direct_buyer_identity_available"] is False


def test_raydium_direct_momentum_gate_allows_high_liq_steady_runner_without_maturity_floor():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium", cycle_count=28)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.tracking_liq_hold_streak = 27
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passes, context = worker._passes_momentum_signal_gate(
        entry=entry,
        components={
            "liq_usd": 107_000.0,
            "volume_m5": 16_500.0,
            "volume_m15": 49_600.0,
            "m5_buys": 132,
            "m5_sells": 47,
            "buy_pressure_ratio": 0.7374,
            "buyer_breadth_ratio": 0.7374,
            "buyer_identity_available": False,
            "momentum_score": 52.1,
            "structure_score": 73.0,
            "maturity_score": 38.6,
            "maturity_delta": 0.0,
            "volume_acceleration": 1.0,
            "price_change_m5": 4.95,
            "price_change_m1": None,
        },
    )

    assert passes is True
    assert context["signal_strategy_gate"] == "raydium_direct_runner"


def test_raydium_steady_runner_conviction_uplift_uses_current_participation_when_hold_streaks_reset():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium", cycle_count=28)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.tracking_liq_hold_streak = 27
    entry.tracking_volume_hold_streak = 0
    entry.tracking_buys_hold_streak = 0
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    uplift = worker._compute_raydium_steady_runner_conviction_uplift(
        entry=entry,
        liq_usd=107_000.0,
        volume_m5=16_500.0,
        volume_m15=49_600.0,
        volume_m30=49_600.0,
        m5_buys=132,
        m5_sells=47,
        buy_pressure_ratio=0.7374,
        momentum_score=52.1,
        structure_score=73.0,
        maturity_score=38.6,
        price_change_m5=4.95,
        price_change_m15=0.0,
    )

    assert uplift >= 18.0


def test_raydium_direct_arming_gate_allows_steady_runner_before_fire_confirmation():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium", cycle_count=152)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 7200.0
    entry.tracking_liq_hold_streak = 151
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passes, context = worker._passes_raydium_direct_arming_gate(
        entry=entry,
        conviction=38.4,
        tradeability_score=77.8,
        maturity_score=27.5,
        components={
            "liq_usd": 52_394.62,
            "price_change_m5": 3.35,
            "price_change_m15": 44.88,
            "price_change_m1": 0.4,
            "m5_buys": 141,
            "m5_sells": 35,
            "m5_buyers": None,
            "m5_sellers": None,
            "buyer_identity_available": False,
            "buy_pressure_ratio": 0.72,
            "buyer_breadth_ratio": 0.0,
            "momentum_score": 58.7,
            "volume_m5": 5_788.22,
            "volume_m15": 21_031.22,
            "volume_acceleration": 0.0,
        },
    )

    assert passes is True
    assert context["arming_gate"] == "raydium_direct_runner_arming"
    assert context["gate_raydium_direct_arming_liq_hold_streak"] == 151


def test_raydium_direct_arming_gate_allows_high_liq_strong_tx_hold_with_lower_volume():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium", cycle_count=42)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 610.0
    entry.tracking_liq_hold_streak = 41
    entry.tracking_volume_hold_streak = 41
    entry.tracking_buys_hold_streak = 8
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passes, context = worker._passes_raydium_direct_arming_gate(
        entry=entry,
        conviction=33.97,
        tradeability_score=67.36,
        maturity_score=26.90,
        components={
            "liq_usd": 51_981.89,
            "price_change_m5": 2.32,
            "price_change_m15": 6.87,
            "price_change_m1": 0.52,
            "m5_buys": 255,
            "m5_sells": 112,
            "m5_buyers": None,
            "m5_sellers": None,
            "buyer_identity_available": False,
            "buy_pressure_ratio": 0.7895,
            "buyer_breadth_ratio": 0.0,
            "momentum_score": 47.27,
            "volume_m5": 5_348.56,
            "volume_m15": 4_912.0,
            "volume_acceleration": 0.0,
        },
    )

    assert passes is True
    assert context["arming_gate"] == "raydium_direct_runner_arming"
    assert context["gate_raydium_direct_arming_hold_override"] is True


def test_raydium_steady_runner_long_hold_profile_arms_from_finalize():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium", cycle_count=160, history=[24.0, 28.0, 31.0])
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 10_800.0
    entry.latest_maturity_score = 41.0
    entry.tracking_liq_hold_streak = 150
    entry.tracking_volume_hold_streak = 40
    entry.tracking_buys_hold_streak = 36
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.liq_usd_history = [120_000.0, 129_500.0, 138_000.0]
    entry.tracking_peak_liq_usd = 140_000.0

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
            "liq_usd": 144_800.0,
            "price_usd": 0.000112,
            "price_change_m1": 0.7,
            "price_change_m5": 4.8,
            "price_change_m15": 16.4,
            "volume_m5": 19_400.0,
            "volume_m15": 82_600.0,
            "volume_m30": 165_000.0,
            "m5_buys": 132,
            "m5_sells": 64,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buyer_identity_available": False,
            "buy_pressure_ratio": 0.6735,
            "buyer_breadth_ratio": 0.0,
            "volume_acceleration": 0.42,
        },
    )
    conviction, components, maturity_score, _ = worker._finalize_conviction_and_components(
        entry=entry,
        conviction=conviction,
        components=components,
        next_cycle_count=entry.cycle_count + 1,
    )

    assert components["conviction_model"] == "unified_maturity_raydium_steady_runner"
    assert components["raydium_steady_runner_bonus"] > 0.0
    assert conviction >= 35.0
    assert components["tradeability_score"] >= 70.0
    assert components["signal_stage"] == "arming"
    assert maturity_score >= 28.0


def test_raydium_mid_liq_participation_climb_arms_from_finalize():
    worker, *_ = make_worker()
    entry = make_entry(
        mint="ray-mid-liq-steady-climb",
        source="organic_raydium",
        cycle_count=90,
        history=[33.0, 35.0, 37.0],
    )
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 1120.0
    entry.t_watch_started = time.time() - 1120.0
    entry.latest_maturity_score = 25.8
    entry.tracking_liq_hold_streak = 89
    entry.tracking_volume_hold_streak = 0
    entry.tracking_buys_hold_streak = 0
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
            "liq_usd": 50_246.03,
            "liq_known": True,
            "price_usd": 0.00002672,
            "price_change_m1": 0.3,
            "price_change_m5": 1.71,
            "price_change_m15": 0.0,
            "volume_m5": 6_181.65,
            "volume_m15": 0.0,
            "volume_m30": 0.0,
            "m5_buys": 117,
            "m5_sells": 69,
            "m5_buyers": None,
            "m5_sellers": None,
            "buyer_identity_available": False,
            "buy_pressure_ratio": 0.629,
            "buyer_breadth_ratio": 0.629,
        },
    )
    conviction, components, maturity_score, _ = worker._finalize_conviction_and_components(
        entry=entry,
        conviction=conviction,
        components=components,
        next_cycle_count=entry.cycle_count + 1,
    )

    assert components["market_window_inference"] == "raydium_direct_active_participation_proxy"
    assert components["raydium_steady_runner_bonus"] > 0.0
    assert conviction >= 35.0
    assert components["tradeability_score"] >= 60.0
    assert components["signal_stage"] == "arming"
    assert maturity_score >= 24.0


def test_raydium_live_participation_stage_promotion_accepts_scored_mid_liq_climb():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium", cycle_count=125)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.tracking_liq_hold_streak = 116
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    assert worker._passes_raydium_live_participation_stage_promotion(
        entry=entry,
        conviction=50.97,
        tradeability_score=70.64,
        maturity_score=27.0,
        components={
            "liq_usd": 52_583.86,
            "volume_m5": 7_033.09,
            "m5_buys": 131,
            "m5_sells": 77,
            "buy_pressure_ratio": 0.6298,
            "momentum_score": 39.66,
            "structure_score": 55.12,
            "price_change_m5": 2.1,
        },
    ) is True


def test_raydium_direct_arming_gate_rejects_high_liquidity_shell_with_low_activity():
    worker, *_ = make_worker()
    entry = make_entry(source="organic_raydium", cycle_count=18)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 1800.0
    entry.tracking_liq_hold_streak = 5
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    passes, context = worker._passes_raydium_direct_arming_gate(
        entry=entry,
        conviction=39.0,
        tradeability_score=76.0,
        maturity_score=28.0,
        components={
            "liq_usd": 145_000.0,
            "price_change_m5": 0.8,
            "price_change_m15": 1.2,
            "price_change_m1": 0.1,
            "m5_buys": 6,
            "m5_sells": 4,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buyer_identity_available": False,
            "buy_pressure_ratio": 0.50,
            "buyer_breadth_ratio": 0.0,
            "momentum_score": 44.0,
            "volume_m5": 180.0,
            "volume_m15": 740.0,
            "volume_acceleration": 0.0,
        },
    )

    assert passes is False
    assert context["arming_gate"] == "raydium_direct_runner_arming"
    assert "volume_confirmation_usd" in context["arming_gate_failures"]
    assert "total_trades" in context["arming_gate_failures"]


def test_raydium_direct_pool_gate_blocks_fast_recent_price_jump_when_shape_breaks():
    worker, *_ = make_worker(
        raydium_direct_min_age_seconds=300.0,
        raydium_direct_max_age_seconds=0.0,
        raydium_direct_min_liq_usd=60_000.0,
        raydium_direct_min_maturity_score=55.0,
        raydium_direct_min_persistence_cycles=4,
        raydium_direct_min_buyer_breadth_ratio=0.28,
        raydium_direct_min_volume_m15_over_m5_ratio=2.2,
        raydium_direct_max_volume_m15_over_m5_ratio=8.0,
        raydium_direct_min_volume_confirmation_usd=60_000.0,
        raydium_direct_min_m5_buys=45,
        raydium_direct_min_m5_buyers=35,
        raydium_direct_min_m5_total_trades=90,
        raydium_direct_min_buy_pressure_ratio=0.50,
        raydium_direct_min_momentum_score=42.0,
        raydium_direct_min_volume_acceleration=0.0,
        raydium_direct_min_price_change_m5=0.5,
        raydium_direct_min_price_change_m15=0.0,
        raydium_direct_max_price_change_m15=25.0,
        raydium_direct_max_price_change_m5_share_of_m15=0.35,
        raydium_direct_max_price_change_m5=12.0,
    )
    entry = make_entry(source="organic_raydium", pre_boost=0.0, cycle_count=4)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 610.0
    entry.latest_maturity_score = 58.0
    entry.tracking_liq_build_streak = 2
    entry.tracking_liq_fade_streak = 1
    entry.tracking_lower_high_streak = 1
    entry.liq_usd_history = [68_000.0, 74_000.0]
    entry.tracking_peak_liq_usd = 78_000.0

    passes, context = worker._passes_signal_maturity_gate(
        entry,
        {
            "liq_usd": 76_000.0,
            "volume_m5": 31_000.0,
            "volume_m15": 92_000.0,
            "m5_buys": 146,
            "m5_sells": 66,
            "m5_buyers": 81,
            "m5_sellers": 34,
            "maturity_score": 58.0,
            "momentum_score": 66.0,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.43,
            "volume_acceleration": 0.18,
            "price_change_m5": 12.0,
            "price_change_m15": 14.0,
            "price_change_m1": -2.4,
        },
    )

    assert passes is False
    assert context["maturity_requirement"] == "raydium_direct_runner_confirmation"
    assert context["gate_raydium_direct_price_change_m5_share_of_m15"] == pytest.approx(
        12.0 / 14.0, rel=1e-4
    )
    assert context["gate_raydium_direct_early_steady_climb"] is False


def test_raydium_direct_pool_gate_allows_early_jump_with_steady_follow_through():
    worker, *_ = make_worker(
        raydium_direct_min_age_seconds=300.0,
        raydium_direct_max_age_seconds=0.0,
        raydium_direct_min_liq_usd=60_000.0,
        raydium_direct_min_maturity_score=55.0,
        raydium_direct_min_persistence_cycles=4,
        raydium_direct_min_buyer_breadth_ratio=0.28,
        raydium_direct_min_volume_m15_over_m5_ratio=2.2,
        raydium_direct_max_volume_m15_over_m5_ratio=8.0,
        raydium_direct_min_volume_confirmation_usd=60_000.0,
        raydium_direct_min_m5_buys=45,
        raydium_direct_min_m5_buyers=35,
        raydium_direct_min_m5_total_trades=90,
        raydium_direct_min_buy_pressure_ratio=0.50,
        raydium_direct_min_momentum_score=42.0,
        raydium_direct_min_volume_acceleration=0.0,
        raydium_direct_min_price_change_m5=0.5,
        raydium_direct_min_price_change_m15=0.0,
        raydium_direct_max_price_change_m15=25.0,
        raydium_direct_max_price_change_m5_share_of_m15=0.35,
        raydium_direct_max_price_change_m5=12.0,
    )
    entry = make_entry(source="organic_raydium", pre_boost=0.0, cycle_count=4)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 420.0
    entry.latest_maturity_score = 58.0
    entry.tracking_liq_build_streak = 2
    entry.tracking_liq_fade_streak = 0
    entry.tracking_volume_hold_streak = 1
    entry.tracking_lower_high_streak = 0
    entry.liq_usd_history = [70_000.0, 74_000.0]
    entry.tracking_peak_liq_usd = 78_000.0

    passes, context = worker._passes_signal_maturity_gate(
        entry,
        {
            "liq_usd": 76_000.0,
            "volume_m5": 31_000.0,
            "volume_m15": 92_000.0,
            "m5_buys": 146,
            "m5_sells": 66,
            "m5_buyers": 81,
            "m5_sellers": 34,
            "maturity_score": 58.0,
            "momentum_score": 66.0,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.43,
            "volume_acceleration": 0.08,
            "price_change_m5": 12.0,
            "price_change_m15": 14.0,
            "price_change_m1": 0.6,
        },
    )

    assert passes is True
    assert context["maturity_requirement"] == "raydium_direct_runner_confirmation"
    assert context["gate_raydium_direct_price_change_m5_share_of_m15"] == pytest.approx(
        12.0 / 14.0, rel=1e-4
    )
    assert context["gate_raydium_direct_early_steady_climb"] is True


def test_raydium_direct_pool_gate_allows_high_liq_steady_runner_with_lower_maturity():
    worker, *_ = make_worker(
        raydium_direct_min_age_seconds=300.0,
        raydium_direct_max_age_seconds=0.0,
        raydium_direct_min_liq_usd=40_000.0,
        raydium_direct_min_maturity_score=55.0,
        raydium_direct_min_persistence_cycles=4,
        raydium_direct_min_buyer_breadth_ratio=0.28,
        raydium_direct_min_volume_m15_over_m5_ratio=2.2,
        raydium_direct_max_volume_m15_over_m5_ratio=8.0,
        raydium_direct_min_volume_confirmation_usd=60_000.0,
        raydium_direct_min_m5_buys=45,
        raydium_direct_min_m5_buyers=35,
        raydium_direct_min_m5_total_trades=90,
        raydium_direct_min_buy_pressure_ratio=0.50,
        raydium_direct_min_momentum_score=42.0,
        raydium_direct_min_volume_acceleration=0.0,
        raydium_direct_min_price_change_m5=0.5,
        raydium_direct_min_price_change_m15=0.0,
        raydium_direct_max_price_change_m15=25.0,
        raydium_direct_max_price_change_m5_share_of_m15=0.35,
        raydium_direct_max_price_change_m5=12.0,
    )
    entry = make_entry(source="organic_raydium", pre_boost=0.0, cycle_count=118)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 1560.0
    entry.latest_maturity_score = 36.48
    entry.tracking_liq_hold_streak = 117
    entry.tracking_liq_fade_streak = 0
    entry.tracking_volume_hold_streak = 1
    entry.tracking_buys_hold_streak = 1
    entry.tracking_lower_high_streak = 0
    entry.liq_usd_history = [99_016.46, 99_904.32]
    entry.tracking_peak_liq_usd = 99_904.32

    passes, context = worker._passes_signal_maturity_gate(
        entry,
        {
            "liq_usd": 100_524.82,
            "volume_m5": 23_495.24,
            "volume_m15": 66_174.08,
            "m5_buys": 180,
            "m5_sells": 64,
            "m5_buyers": 148,
            "m5_sellers": 53,
            "maturity_score": 36.48,
            "momentum_score": 51.85,
            "buy_pressure_ratio": 0.7377,
            "buyer_breadth_ratio": 0.7363,
            "volume_acceleration": 0.0,
            "price_change_m5": 6.49,
            "price_change_m15": 15.833,
            "price_change_m1": 1.29,
        },
    )

    assert passes is True
    assert context["maturity_requirement"] == "raydium_direct_runner_confirmation"
    assert context["gate_raydium_direct_high_liq_steady_runner_override"] is True


def test_classifies_broad_continuation_for_watchlist_backed_early_pumpswap_grad():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad")
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "watchlist_backed"
    entry.t_added = time.time() - 300.0

    style = worker._classify_continuation_style(
        entry=entry,
        next_cycle_count=2,
        components={
            "liq_usd": 28_000.0,
            "volume_m5": 36_000.0,
            "volume_m15": 52_000.0,
            "price_change_m5": 24.0,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.52,
            "new_buyers_ratio": 0.76,
            "maturity_score": 18.0,
            "maturity_delta": 0.0,
        },
    )

    assert style == "broad_continuation"


def test_early_pumpswap_grad_flow_gate_allows_strong_live_flow_even_with_low_conviction():
    worker, *_ = make_worker()
    entry = make_entry(source="pump_grad")
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 1200.0

    assert worker._passes_early_pumpswap_grad_flow_gate(
        entry=entry,
        conviction=36.0,
        components={
            "liq_usd": 22_000.0,
            "volume_m5": 64_000.0,
            "volume_m15": 180_000.0,
            "m5_buys": 220,
            "m5_buyers": 72,
            "buy_pressure_ratio": 0.73,
            "buyer_breadth_ratio": 0.41,
            "momentum_score": 43.0,
            "price_change_m5": 46.0,
        },
    ) is True


def test_dead_flow_gate_does_not_dormant_early_active_pumpswap_grad():
    worker, *_ = make_worker()
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 240.0
    entry.latest_conviction = 59.0

    flow_dead, context = worker._passes_dead_flow_dormancy_gate(
        entry=entry,
        conviction=59.0,
        components={
            "liq_usd": 28_000.0,
            "liq_known": True,
            "price_change_m5": 10.0,
            "price_change_m15": 16.0,
            "volume_m5": 32_000.0,
            "volume_m15": 40_000.0,
            "volume_acceleration": 0.9,
            "maturity_delta": -1.0,
            "momentum_score": 55.0,
            "m5_buys": 120,
            "m5_buyers": 45,
            "buy_pressure_ratio": 0.72,
            "buyer_breadth_ratio": 0.51,
        },
        next_cycle_count=8,
    )

    assert flow_dead is False
    assert "early_grad_window" in context["dead_flow_failures"]


def test_dead_flow_gate_waits_when_early_pumpswap_vendor_flow_not_indexed():
    worker, *_ = make_worker()
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source = "pump_grad"
    entry.source_detail = "no_watchlist_context"
    entry.t_added = time.time() - 240.0

    flow_dead, context = worker._passes_dead_flow_dormancy_gate(
        entry=entry,
        conviction=24.0,
        components={
            "_market_data_source": "pumpswap_tape",
            "_market_data_primary": "pumpswap_tape",
            "_market_unavailable_fields": ["volume_m5", "m5_buys"],
            "liq_usd": 24_000.0,
            "liq_known": True,
            "price_change_m5": 0.0,
            "price_change_m15": 0.0,
            "volume_m5": 0.0,
            "volume_m15": 0.0,
            "volume_acceleration": 0.0,
            "maturity_delta": -0.5,
            "m5_buys": 0,
            "m5_sells": 0,
        },
        next_cycle_count=8,
    )

    assert flow_dead is False
    assert context["dead_flow_failures"] == ["pumpswap_grad_vendor_flow_warmup"]


@pytest.mark.asyncio
async def test_fetch_market_data_uses_vendor_base_for_pumpswap_grad_and_merges_tape():
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    worker, _, market_client, _, _ = make_worker(entries=[entry])
    tape_store = worker._test_tape_store
    tape_store.get_snapshots.return_value = {
        "m1": {
            "liq_usd": 22_000.0,
            "liq_known": True,
            "price_change_m5": 12.0,
            "price_change_m15": 16.0,
            "m5_buys": 44,
            "m5_sells": 10,
            "m5_buyers": 32,
            "m5_sellers": 8,
            "volume_m5": 16_000.0,
            "volume_m15": 30_000.0,
            "volume_m30": 48_000.0,
            "volume_m1": 2_400.0,
            "unique_traders_m5": 40,
        }
    }
    market_client.batch_get_token_data.return_value = {
        "m1": {
            "liq_usd": 24_000.0,
            "liq_known": True,
            "price_change_m5": 19.0,
            "price_change_m15": 24.0,
            "m5_buys": 130,
            "m5_sells": 35,
            "m5_buyers": 72,
            "m5_sellers": 18,
            "volume_m5": 45_000.0,
            "volume_m15": 86_000.0,
            "volume_m30": 120_000.0,
        }
    }

    result = await worker._fetch_market_data([entry])

    market_client.batch_get_token_data.assert_awaited_once_with(["m1"])
    assert result["m1"]["_market_data_source"] == "gecko+pumpswap_tape"
    assert result["m1"]["volume_m15"] == 86_000.0
    assert result["m1"]["volume_m1"] == 2_400.0
    assert result["m1"]["unique_traders_m5"] == 40


@pytest.mark.asyncio
async def test_fetch_market_data_uses_vendor_base_for_pumpswap_direct_pool_and_merges_tape():
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.DIRECT_POOL
    worker, _, market_client, _, _ = make_worker(entries=[entry])
    tape_store = worker._test_tape_store
    tape_store.get_snapshots.return_value = {
        "m1": {
            "liq_usd": 8.38,
            "liq_known": True,
            "price_change_m5": 0.0,
            "m5_buys": 0,
            "m5_sells": 0,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "volume_m5": 0.0,
            "volume_m15": 0.0,
            "unique_traders_m5": 91,
            "two_sided_signer_ratio": 0.07,
            "same_signer_flip_ratio": 0.03,
            "top_signer_trade_share": 0.11,
        }
    }
    market_client.batch_get_token_data.return_value = {
        "m1": {
            "liq_usd": 40_937.52,
            "liq_known": True,
            "price_change_m5": 1.94,
            "price_change_m15": 46.697,
            "m5_buys": 156,
            "m5_sells": 101,
            "m5_buyers": 75,
            "m5_sellers": 20,
            "volume_m5": 129_648.18,
            "volume_m15": 253_696.0,
            "volume_m30": 253_696.0,
        }
    }

    result = await worker._fetch_market_data([entry])

    assert result["m1"]["_market_data_source"] == "gecko+pumpswap_tape"
    assert result["m1"]["liq_usd"] == pytest.approx(40_937.52)
    assert result["m1"]["m5_buyers"] == 75
    assert result["m1"]["unique_traders_m5"] == 91


@pytest.mark.asyncio
async def test_fetch_market_data_uses_bootstrap_cache_as_fallback_for_pumpswap_grad():
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.cached_gecko_snapshot = {"liq_usd": 42_000.0}
    entry.cached_gecko_snapshot_updated_at = time.time() - 120.0
    worker, _, market_client, _, _ = make_worker(entries=[entry])
    market_client.batch_get_token_data.return_value = {
        "m1": {
            "liq_usd": 43_000.0,
            "liq_known": True,
            "volume_m5": 25_000.0,
            "m5_buys": 120,
        }
    }

    result = await worker._fetch_market_data([entry])

    market_client.batch_get_token_data.assert_awaited_once_with(["m1"])
    assert result["m1"]["_market_data_source"] == "gecko"
    assert result["m1"]["volume_m5"] == 25_000.0


def test_broad_sponsorship_signal_gate_rejects_monitor_profile():
    worker, *_ = make_worker()
    entry = make_entry()
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.source_detail = "no_watchlist_context"
    passes, context = worker._passes_broad_sponsorship_signal_gate(
        entry=entry,
        components={
            "continuation_style": "broad_sponsorship_continuation",
            "signal_profile": "monitor",
            "momentum_score": 70.0,
            "volume_acceleration": 0.8,
            "buy_pressure_ratio": 0.82,
            "buyer_breadth_ratio": 0.74,
            "maturity_score": 64.0,
            "maturity_delta": 2.0,
            "volume_m15": 90_000.0,
            "liq_usd": 40_000.0,
            "price_change_m5": 6.0,
        },
    )
    assert passes is False
    assert "signal_profile" in context["signal_strategy_failures"]


def test_priority_score_boosts_fresh_pumpswap_direct_pool_bootstrap():
    worker, *_ = make_worker()
    direct_entry = make_entry(mint="direct1")
    direct_entry.trade_venue = TradeVenue.PUMPSWAP
    direct_entry.detection_mode = DetectionMode.DIRECT_POOL
    direct_entry.cycle_count = 0
    direct_entry.signal_stage = "screening"
    direct_entry.latest_conviction = 0.0

    grad_entry = make_entry(mint="grad1")
    grad_entry.trade_venue = TradeVenue.PUMPSWAP
    grad_entry.detection_mode = DetectionMode.GRADUATION
    grad_entry.cycle_count = 0
    grad_entry.signal_stage = "screening"
    grad_entry.latest_conviction = 0.0

    assert worker._priority_score(direct_entry) > worker._priority_score(grad_entry)


def test_tradeable_near_mature_setup_no_longer_gets_floor_uplift():
    worker, *_ = make_worker()
    entry = make_entry(pre_boost=0.0, cycle_count=5)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "no_watchlist_context"
    conviction = 65.0
    components = {
        "liq_usd": 30_000.0,
        "volume_m5": 36_000.0,
        "m5_buyers": 190,
        "buy_pressure_ratio": 0.71,
        "buyer_breadth_ratio": 0.48,
        "volume_acceleration": 1.1,
        "momentum_score": 79.0,
        "structure_score": 61.0,
        "maturity_score": 57.0,
        "maturity_delta": 9.0,
        "price_change_m5": 12.0,
        "tradeability_score": 92.0,
        "signal_profile": "early_sniper",
    }
    conviction, components, _, _ = worker._finalize_conviction_and_components(
        entry=entry,
        conviction=conviction,
        components=components,
        next_cycle_count=entry.cycle_count + 1,
    )
    assert components["tradeability_score"] >= 68.0
    assert components["signal_profile"] == "early_sniper"
    assert components["tradeability_floor"] == 0.0
    assert components["tradeability_uplift"] == 0.0
    assert conviction == components["pre_floor_conviction"]
    assert components["signal_stage"] == "arming"


def test_compute_conviction_uses_momentum_priority_for_strong_early_pumpswap_grad():
    worker, *_ = make_worker()
    entry = make_entry(mint="pre-spike-conviction", pre_boost=0.0, cycle_count=7)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.t_added = time.time() - 540.0
    entry.t_watch_started = time.time() - 540.0

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
            "liq_usd": 27_054.38,
            "price_usd": 0.0001098,
            "price_change_m5": 17.572,
            "price_change_m1": 3.9238,
            "price_change_m15": 7.062,
            "volume_m5": 17_636.85,
            "volume_m15": 52_694.92,
            "volume_m30": 52_694.92,
            "m5_buys": 1198,
            "m5_sells": 163,
            "m5_buyers": 323,
            "m5_sellers": 125,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8165,
            "buyer_breadth_ratio": 0.721,
        },
    )

    assert conviction > 70.0
    assert components["conviction_model"] == "unified_momentum_priority"
    assert components["maturity_score"] < 40.0


def test_compute_conviction_applies_raydium_steady_runner_uplift():
    worker, *_ = make_worker()
    entry = make_entry(mint="ray-steadier", pre_boost=0.0, cycle_count=40)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source = "organic_raydium"
    entry.source_detail = "organic_pool_clmm"
    entry.t_added = time.time() - 2400.0
    entry.t_watch_started = time.time() - 2400.0
    entry.tracking_liq_hold_streak = 32
    entry.tracking_volume_hold_streak = 6
    entry.tracking_buys_hold_streak = 6
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
            "liq_usd": 106_640.25,
            "price_usd": 0.00006552,
            "price_change_m5": 4.39,
            "price_change_m15": 14.2,
            "volume_m5": 20_759.87,
            "volume_m15": 56_191.55,
            "volume_m30": 121_425.62,
            "m5_buys": 151,
            "m5_sells": 55,
            "m5_buyers": 82,
            "m5_sellers": 35,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.7317,
            "buyer_breadth_ratio": 0.7,
        },
    )

    assert conviction > 55.0
    assert components["raydium_steady_runner_bonus"] > 0.0
    assert components["conviction_model"] == "unified_maturity_raydium_steady_runner"

    def test_tradeability_floor_requires_stronger_momentum(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=12)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        conviction, components = worker._compute_conviction_detailed(entry, {
            "liq_usd": 27_515.94,
            "price_change_m5": 16.425,
            "price_change_m15": 121.917,
            "m5_buys": 130,
            "m5_sells": 83,
            "m5_buyers": 117,
            "m5_sellers": 45,
            "volume_m5": 11_332.03,
            "volume_m15": 18_328.46,
            "volume_m30": 18_328.46,
        })
        pre_floor_conviction = conviction
        conviction, components, maturity_score, _ = worker._finalize_conviction_and_components(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=entry.cycle_count + 1,
        )
        assert maturity_score < 55.0
        assert components["tradeability_score"] >= 68.0
        assert components["momentum_score"] < worker.tradeability_floor_min_momentum_score
        assert components["tradeability_floor"] == 0.0
        assert conviction == pre_floor_conviction
        assert conviction < worker.signal_threshold

    def test_tradeability_floor_requires_profile_gate_to_pass_on_its_own(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=12)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        conviction = 66.0
        components = {
            "liq_usd": 31_000.0,
            "price_change_m5": 14.0,
            "m5_buys": 220,
            "m5_sells": 78,
            "m5_buyers": 165,
            "volume_m5": 18_500.0,
            "volume_m15": 52_000.0,
            "buyer_breadth_ratio": 0.44,
            "buy_pressure_ratio": 0.69,
            "volume_acceleration": 1.0,
            "momentum_score": 68.0,
            "structure_score": 62.0,
            "maturity_score": 57.0,
            "maturity_delta": 3.0,
            "tradeability_score": 90.0,
            "signal_profile": "monitor",
        }
        pre_floor_conviction = conviction
        conviction, components, _, _ = worker._finalize_conviction_and_components(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=entry.cycle_count + 1,
        )
        assert components["signal_profile"] == "monitor"
        assert components["tradeability_score"] >= 68.0
        assert components["tradeability_floor"] == 0.0
        assert conviction == pre_floor_conviction

    def test_pumpswap_flow_continuation_bonus_lifts_strong_standard_continuation(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=14)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 56.0
        conviction = 64.0
        components = {
            "liq_usd": 30_000.0,
            "price_change_m5": 15.0,
            "volume_m5": 24_000.0,
            "volume_m15": 96_000.0,
            "m5_buys": 480,
            "m5_sells": 70,
            "m5_buyers": 390,
            "m5_sellers": 42,
            "buy_pressure_ratio": 0.84,
            "buyer_breadth_ratio": 0.72,
            "volume_acceleration": 1.3,
            "momentum_score": 72.0,
            "structure_score": 63.0,
            "maturity_score": 58.0,
            "maturity_delta": 2.0,
            "maturity_phase": "developing",
            "signal_profile": "early_sniper",
            "new_buyers_ratio": 0.72,
            "top_wallet_share_estimate": 0.18,
        }
        conviction, components, _, _ = worker._finalize_conviction_and_components(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=entry.cycle_count + 1,
        )
        assert components["continuation_style"] == "standard_continuation"
        assert components["pumpswap_flow_continuation_bonus"] > 0.0
        assert conviction > components["pre_floor_conviction"]

    def test_pumpswap_flow_continuation_bonus_does_not_rescue_monitor_profiles(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=14)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 56.0
        conviction = 64.0
        components = {
            "liq_usd": 30_000.0,
            "price_change_m5": 15.0,
            "volume_m5": 24_000.0,
            "volume_m15": 96_000.0,
            "m5_buys": 480,
            "m5_sells": 70,
            "m5_buyers": 390,
            "m5_sellers": 42,
            "buy_pressure_ratio": 0.84,
            "buyer_breadth_ratio": 0.72,
            "volume_acceleration": 1.3,
            "momentum_score": 72.0,
            "structure_score": 63.0,
            "maturity_score": 58.0,
            "maturity_delta": 2.0,
            "maturity_phase": "developing",
            "signal_profile": "monitor",
            "new_buyers_ratio": 0.72,
            "top_wallet_share_estimate": 0.18,
        }
        conviction, components, _, _ = worker._finalize_conviction_and_components(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=entry.cycle_count + 1,
        )
        assert components["pumpswap_flow_continuation_bonus"] == 0.0
        assert conviction == components["pre_floor_conviction"]

    def test_zero_liquidity_is_neutral_during_fresh_pumpswap_grad_warmup(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=1)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time()
        conviction, components = worker._compute_conviction_detailed(entry, {
            "liq_usd": 0.0,
            "price_change_m5": 6.0,
            "price_change_m15": 8.0,
            "m5_buys": 40,
            "m5_sells": 10,
            "m5_buyers": 20,
            "m5_sellers": 5,
            "volume_m5": 12_000.0,
            "volume_m15": 24_000.0,
            "volume_m30": 36_000.0,
        })
        assert conviction > 0.0
        assert components["liquidity_warmup_active"] is True
        assert components["liq_known"] is False
        assert components["liq_score"] > 0.0

    def test_mature_tradeable_no_longer_gets_forced_to_ninety(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.1, cycle_count=8, history=[70.0, 78.0, 84.0])
        entry.latest_maturity_score = 68.0
        conviction, components = worker._compute_conviction_detailed(entry, {
            "liq_usd": 95_000.0,
            "price_change_m5": 18.0,
            "price_change_m15": 32.0,
            "m5_buys": 180,
            "m5_sells": 35,
            "m5_buyers": 120,
            "m5_sellers": 25,
            "volume_m5": 62_000.0,
            "volume_m15": 150_000.0,
            "volume_m30": 260_000.0,
        })
        conviction, components, maturity_score, _ = worker._finalize_conviction_and_components(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=entry.cycle_count + 1,
        )
        assert maturity_score >= 65.0
        assert components["tradeability_score"] >= 85.0
        assert components["mature_tradeability_floor"] == 0.0
        assert components["mature_tradeability_uplift"] == 0.0
        assert conviction < 90.0
        assert components["signal_stage"] == "confirmed"

    def test_mature_tradeable_floor_requires_premium_current_tape(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.1, cycle_count=8, history=[49.0, 52.0, 54.0])
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 64.0
        conviction, components = worker._compute_conviction_detailed(entry, {
            "liq_usd": 25_342.0,
            "price_change_m5": 5.604,
            "price_change_m15": 9.91,
            "m5_buys": 291,
            "m5_sells": 206,
            "m5_buyers": 226,
            "m5_sellers": 146,
            "volume_m5": 55_524.12,
            "volume_m15": 159_992.68,
            "volume_m30": 240_000.0,
        })
        conviction, components, maturity_score, _ = worker._finalize_conviction_and_components(
            entry=entry,
            conviction=conviction,
            components=components,
            next_cycle_count=entry.cycle_count + 1,
        )
        assert maturity_score >= 65.0
        assert components["tradeability_score"] >= 85.0
        assert components["mature_tradeability_floor"] == 0.0
        assert conviction < 90.0

    def test_signal_current_tape_gate_blocks_soft_mature_continuation(self):
        worker, *_ = make_worker()
        passes, context = worker._passes_signal_current_tape_gate(
            components={
                "momentum_score": 38.1679,
                "structure_score": 71.0559,
            }
        )
        assert passes is False
        assert "weak_current_tape" == context["rejection_reason"]
        assert context["current_tape_failures"] == ["momentum_score"]

    def test_signal_maturity_gate_allows_pumpswap_graduation_with_minimum_maturity(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 52.0
        components = {
            "liq_usd": 45_000.0,
            "volume_m5": 12_000.0,
            "volume_m15": 22_000.0,
            "maturity_score": 57.0,
            "buy_pressure_ratio": 0.64,
            "buyer_breadth_ratio": 0.48,
            "structure_score": 58.0,
            "signal_profile": "monitor",
            "momentum_score": 58.0,
            "maturity_delta": 5.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is True
        assert context["maturity_requirement"] == "maturity_minimum"

    def test_signal_maturity_gate_rejects_negative_maturity_delta(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 52.0
        components = {
            "liq_usd": 45_000.0,
            "volume_m5": 12_000.0,
            "volume_m15": 22_000.0,
            "maturity_score": 57.0,
            "buy_pressure_ratio": 0.64,
            "buyer_breadth_ratio": 0.48,
            "structure_score": 58.0,
            "signal_profile": "monitor",
            "momentum_score": 58.0,
            "maturity_delta": -0.5,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "maturity_delta>=0.0"

    def test_signal_maturity_gate_no_longer_requires_prior_confirmed_maturity(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 44.0
        components = {
            "liq_usd": 45_000.0,
            "volume_m15": 22_000.0,
            "maturity_score": 57.0,
            "buy_pressure_ratio": 0.61,
            "buyer_breadth_ratio": 0.43,
            "signal_profile": "monitor",
            "momentum_score": 58.0,
            "maturity_delta": 5.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is True
        assert context["maturity_requirement"] == "maturity_minimum"

    def test_signal_maturity_gate_allows_pumpswap_direct_pool_strong_participation(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=5)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        components = {
            "liq_usd": 55_000.0,
            "volume_m5": 18_000.0,
            "volume_m15": 42_000.0,
            "m5_buys": 90,
            "m5_buyers": 45,
            "buy_pressure_ratio": 0.68,
            "buyer_breadth_ratio": 0.36,
            "structure_score": 58.0,
            "signal_profile": "monitor",
            "momentum_score": 63.0,
            "volume_acceleration": 0.90,
            "price_change_m5": 8.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is True
        assert context["maturity_requirement"] == "direct_pool_participation"

    def test_direct_pool_gate_blocks_single_window_fakeout(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=0)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        components = {
            "liq_usd": 44_000.0,
            "volume_m5": 31_000.0,
            "volume_m15": 31_000.0,
            "m5_buys": 120,
            "m5_buyers": 50,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.32,
            "signal_profile": "mature_continuation",
            "momentum_score": 79.0,
            "volume_acceleration": 0.80,
            "price_change_m5": 4.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "direct_pool_participation"

    def test_direct_pool_gate_requires_grind_persistence(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=0)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        components = {
            "liq_usd": 25_000.0,
            "volume_m5": 7_000.0,
            "volume_m15": 41_000.0,
            "m5_buys": 52,
            "m5_buyers": 31,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.35,
            "signal_profile": "mature_continuation",
            "momentum_score": 56.0,
            "volume_acceleration": 0.56,
            "price_change_m5": -1.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "direct_pool_participation"

    def test_direct_pool_gate_allows_broad_participation_grind(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=1)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        components = {
            "liq_usd": 25_000.0,
            "volume_m5": 7_000.0,
            "volume_m15": 41_000.0,
            "m5_buys": 52,
            "m5_buyers": 31,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.35,
            "signal_profile": "monitor",
            "momentum_score": 56.0,
            "volume_acceleration": 0.56,
            "price_change_m5": -1.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is True
        assert context["maturity_requirement"] == "direct_pool_early_window"

    def test_direct_pool_gate_allows_strong_momentum_without_prior_cycles(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=0)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        components = {
            "liq_usd": 22_000.0,
            "volume_m5": 24_000.0,
            "volume_m15": 16_000.0,
            "m5_buys": 72,
            "m5_buyers": 36,
            "buy_pressure_ratio": 0.66,
            "buyer_breadth_ratio": 0.31,
            "signal_profile": "developing_breakout",
            "momentum_score": 61.0,
            "volume_acceleration": 0.90,
            "price_change_m5": 5.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is True
        assert context["maturity_requirement"] == "direct_pool_early_window"

    def test_direct_pool_gate_blocks_mature_continuation_profile(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=2)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        entry.t_added = time.time() - 120.0
        components = {
            "liq_usd": 55_000.0,
            "volume_m5": 24_000.0,
            "volume_m15": 36_000.0,
            "m5_buys": 110,
            "m5_buyers": 62,
            "buy_pressure_ratio": 0.73,
            "buyer_breadth_ratio": 0.42,
            "signal_profile": "mature_continuation",
            "momentum_score": 66.0,
            "volume_acceleration": 0.92,
            "price_change_m5": 6.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "direct_pool_no_mature_continuation"
        assert context["gate_direct_pool_watch_age_seconds"] >= 120.0

    def test_direct_pool_gate_blocks_signals_after_five_minutes(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=2)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        entry.t_added = time.time() - 301.0
        components = {
            "liq_usd": 60_000.0,
            "volume_m5": 28_000.0,
            "volume_m15": 44_000.0,
            "m5_buys": 125,
            "m5_buyers": 70,
            "buy_pressure_ratio": 0.75,
            "buyer_breadth_ratio": 0.44,
            "signal_profile": "monitor",
            "momentum_score": 68.0,
            "volume_acceleration": 0.95,
            "price_change_m5": 4.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "direct_pool_early_window"
        assert context["gate_direct_pool_watch_age_seconds"] >= 301.0

    def test_raydium_direct_pool_gate_blocks_early_launch(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=1)
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool"
        entry.t_added = time.time()
        entry.latest_maturity_score = 58.0
        components = {
            "liq_usd": 24_000.0,
            "volume_m5": 18_000.0,
            "volume_m15": 21_000.0,
            "maturity_score": 59.0,
            "buy_pressure_ratio": 0.63,
            "buyer_breadth_ratio": 0.38,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "raydium_direct_pool_persistence"

    def test_raydium_direct_pool_gate_blocks_high_liquidity_shell_with_low_activity(self):
        worker, *_ = make_worker(
            raydium_direct_min_age_seconds=300.0,
            raydium_direct_max_age_seconds=0.0,
            raydium_direct_min_liq_usd=60_000.0,
            raydium_direct_min_volume_confirmation_usd=60_000.0,
            raydium_direct_min_volume_m15_over_m5_ratio=2.2,
            raydium_direct_max_volume_m15_over_m5_ratio=8.0,
            raydium_direct_min_m5_buys=45,
            raydium_direct_min_m5_buyers=35,
            raydium_direct_min_m5_total_trades=90,
            raydium_direct_min_persistence_cycles=4,
        )
        entry = make_entry(pre_boost=0.0, cycle_count=4)
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool_clmm"
        entry.t_added = time.time() - 620.0
        entry.latest_maturity_score = 62.0
        entry.tracking_liq_build_streak = 2
        entry.liq_usd_history = [71_000.0, 74_000.0]
        entry.tracking_peak_liq_usd = 74_000.0
        components = {
            "liq_usd": 72_000.0,
            "volume_m5": 9_500.0,
            "volume_m15": 68_000.0,
            "m5_buys": 24,
            "m5_sells": 11,
            "m5_buyers": 15,
            "m5_sellers": 8,
            "maturity_score": 62.0,
            "momentum_score": 63.0,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.44,
            "volume_acceleration": 0.58,
            "price_change_m5": 6.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "raydium_direct_runner_confirmation"
        assert context["gate_raydium_direct_total_trades"] == 35

    def test_raydium_direct_pool_gate_blocks_negative_first_fifteen_minutes(self):
        worker, *_ = make_worker(
            raydium_direct_min_age_seconds=300.0,
            raydium_direct_max_age_seconds=0.0,
            raydium_direct_min_liq_usd=60_000.0,
            raydium_direct_min_maturity_score=55.0,
            raydium_direct_min_persistence_cycles=4,
            raydium_direct_min_buyer_breadth_ratio=0.28,
            raydium_direct_min_volume_m15_over_m5_ratio=2.2,
            raydium_direct_max_volume_m15_over_m5_ratio=8.0,
            raydium_direct_min_volume_confirmation_usd=60_000.0,
            raydium_direct_min_m5_buys=45,
            raydium_direct_min_m5_buyers=35,
            raydium_direct_min_m5_total_trades=90,
            raydium_direct_min_buy_pressure_ratio=0.50,
            raydium_direct_min_momentum_score=42.0,
            raydium_direct_min_volume_acceleration=0.0,
            raydium_direct_min_price_change_m5=0.5,
            raydium_direct_min_price_change_m15=0.0,
            raydium_direct_max_price_change_m15=25.0,
            raydium_direct_max_price_change_m5_share_of_m15=0.35,
            raydium_direct_max_price_change_m5=12.0,
        )
        entry = make_entry(pre_boost=0.0, cycle_count=4)
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool_clmm"
        entry.t_added = time.time() - 610.0
        entry.latest_maturity_score = 58.0
        entry.tracking_liq_build_streak = 2
        entry.liq_usd_history = [68_000.0, 74_000.0]
        entry.tracking_peak_liq_usd = 78_000.0
        components = {
            "liq_usd": 76_000.0,
            "volume_m5": 31_000.0,
            "volume_m15": 92_000.0,
            "m5_buys": 146,
            "m5_sells": 66,
            "m5_buyers": 81,
            "m5_sellers": 34,
            "maturity_score": 58.0,
            "momentum_score": 66.0,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.43,
            "volume_acceleration": 0.18,
            "price_change_m5": 7.4,
            "price_change_m15": -2.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "raydium_direct_runner_confirmation"
        assert context["gate_raydium_direct_price_change_m15"] == pytest.approx(-2.0)

    def test_raydium_direct_pool_gate_blocks_unsteady_volume_shape(self):
        worker, *_ = make_worker(
            raydium_direct_min_age_seconds=300.0,
            raydium_direct_max_age_seconds=0.0,
            raydium_direct_min_liq_usd=60_000.0,
            raydium_direct_min_maturity_score=55.0,
            raydium_direct_min_persistence_cycles=4,
            raydium_direct_min_buyer_breadth_ratio=0.28,
            raydium_direct_min_volume_m15_over_m5_ratio=2.2,
            raydium_direct_max_volume_m15_over_m5_ratio=8.0,
            raydium_direct_min_volume_confirmation_usd=60_000.0,
            raydium_direct_min_m5_buys=45,
            raydium_direct_min_m5_buyers=35,
            raydium_direct_min_m5_total_trades=90,
            raydium_direct_min_buy_pressure_ratio=0.50,
            raydium_direct_min_momentum_score=42.0,
            raydium_direct_min_volume_acceleration=0.0,
            raydium_direct_min_price_change_m5=0.5,
            raydium_direct_min_price_change_m15=0.0,
            raydium_direct_max_price_change_m15=25.0,
            raydium_direct_max_price_change_m5_share_of_m15=0.35,
            raydium_direct_max_price_change_m5=12.0,
        )
        entry = make_entry(pre_boost=0.0, cycle_count=4)
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool_clmm"
        entry.t_added = time.time() - 610.0
        entry.latest_maturity_score = 58.0
        entry.tracking_liq_build_streak = 2
        entry.liq_usd_history = [68_000.0, 74_000.0]
        entry.tracking_peak_liq_usd = 78_000.0
        components = {
            "liq_usd": 76_000.0,
            "volume_m5": 9_000.0,
            "volume_m15": 90_500.0,
            "m5_buys": 146,
            "m5_sells": 66,
            "m5_buyers": 81,
            "m5_sellers": 34,
            "maturity_score": 58.0,
            "momentum_score": 66.0,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.43,
            "volume_acceleration": 0.10,
            "price_change_m5": 7.4,
            "price_change_m15": 18.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is False
        assert context["maturity_requirement"] == "raydium_direct_runner_confirmation"
        assert context["gate_raydium_direct_volume_m15_over_m5_ratio"] == pytest.approx(90_500.0 / 9_000.0)

    def test_raydium_direct_pool_gate_allows_persistent_launch(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=1)
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool"
        entry.t_added = time.time() - 180.0
        entry.latest_maturity_score = 60.0
        components = {
            "liq_usd": 28_000.0,
            "volume_m5": 16_000.0,
            "volume_m15": 24_000.0,
            "maturity_score": 61.0,
            "buy_pressure_ratio": 0.65,
            "buyer_breadth_ratio": 0.40,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is True
        assert context["maturity_requirement"] == "raydium_direct_pool_persistence"

    def test_raydium_direct_pool_gate_allows_slow_runner_confirmation(self):
        worker, *_ = make_worker(
            raydium_direct_min_age_seconds=300.0,
            raydium_direct_max_age_seconds=0.0,
            raydium_direct_min_liq_usd=60_000.0,
            raydium_direct_min_maturity_score=55.0,
            raydium_direct_min_persistence_cycles=4,
            raydium_direct_min_buyer_breadth_ratio=0.28,
            raydium_direct_min_volume_m15_over_m5_ratio=2.2,
            raydium_direct_max_volume_m15_over_m5_ratio=8.0,
            raydium_direct_min_volume_confirmation_usd=60_000.0,
            raydium_direct_min_m5_buys=45,
            raydium_direct_min_m5_buyers=35,
            raydium_direct_min_m5_total_trades=90,
            raydium_direct_min_buy_pressure_ratio=0.50,
            raydium_direct_min_momentum_score=42.0,
            raydium_direct_min_volume_acceleration=0.0,
            raydium_direct_min_price_change_m5=0.5,
            raydium_direct_min_price_change_m15=0.0,
            raydium_direct_max_price_change_m15=25.0,
            raydium_direct_max_price_change_m5_share_of_m15=0.35,
            raydium_direct_max_price_change_m5=12.0,
        )
        entry = make_entry(pre_boost=0.0, cycle_count=4)
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool_clmm"
        entry.t_added = time.time() - 1810.0
        entry.latest_maturity_score = 58.0
        entry.tracking_liq_build_streak = 2
        entry.liq_usd_history = [68_000.0, 74_000.0]
        entry.tracking_peak_liq_usd = 78_000.0
        components = {
            "liq_usd": 76_000.0,
            "volume_m5": 12_500.0,
            "volume_m15": 86_000.0,
            "m5_buys": 62,
            "m5_sells": 35,
            "m5_buyers": 49,
            "m5_sellers": 34,
            "maturity_score": 58.0,
            "momentum_score": 47.0,
            "buy_pressure_ratio": 0.58,
            "buyer_breadth_ratio": 0.31,
            "volume_acceleration": 0.03,
            "price_change_m5": 2.8,
            "price_change_m15": 13.0,
        }

        passes, context = worker._passes_signal_maturity_gate(entry, components)

        assert passes is True
        assert context["maturity_requirement"] == "raydium_direct_runner_confirmation"
        assert context["gate_raydium_direct_total_trades"] == 97
        assert context["gate_raydium_direct_volume_m15_over_m5_ratio"] == pytest.approx(86_000.0 / 12_500.0)

    @pytest.mark.asyncio
    async def test_raydium_direct_runner_signal_emits_clear_ta_payload(self):
        entry = make_entry(mint="ray1", pre_boost=0.0, cycle_count=2)
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool_clmm"
        entry.t_added = time.time() - 620.0
        entry.latest_maturity_score = 58.0
        entry.signal_stage = "screening"
        entry.tracking_liq_build_streak = 2
        entry.liq_usd_history = [68_000.0, 74_000.0]
        entry.tracking_peak_liq_usd = 78_000.0

        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"ray1": {}},
            enable_raydium_direct_signal_emission=True,
            raydium_direct_min_age_seconds=300.0,
            raydium_direct_max_age_seconds=0.0,
            raydium_direct_min_liq_usd=60_000.0,
            raydium_direct_min_maturity_score=55.0,
            raydium_direct_min_persistence_cycles=4,
            raydium_direct_min_buyer_breadth_ratio=0.28,
            raydium_direct_min_volume_m15_over_m5_ratio=2.2,
            raydium_direct_max_volume_m15_over_m5_ratio=8.0,
            raydium_direct_min_volume_confirmation_usd=60_000.0,
            raydium_direct_min_m5_buys=45,
            raydium_direct_min_m5_buyers=35,
            raydium_direct_min_m5_total_trades=90,
            raydium_direct_min_buy_pressure_ratio=0.50,
            raydium_direct_min_momentum_score=42.0,
            raydium_direct_min_volume_acceleration=0.0,
            raydium_direct_min_price_change_m5=0.5,
            raydium_direct_min_price_change_m15=0.0,
            raydium_direct_max_price_change_m15=25.0,
            raydium_direct_max_price_change_m5_share_of_m15=0.35,
            raydium_direct_max_price_change_m5=12.0,
        )
        worker._compute_conviction_detailed = lambda e, _d: (
            82.0,
            {
                "liq_usd": 76_000.0,
                "liq_known": True,
                "price_usd": 0.00091,
                "price_change_m5": 2.8,
                "price_change_m15": 13.0,
                "volume_m5": 12_500.0,
                "volume_m15": 86_000.0,
                "volume_acceleration": 0.03,
                "m5_buys": 62,
                "m5_sells": 35,
                "m5_buyers": 49,
                "m5_sellers": 34,
                "buy_pressure_ratio": 0.58,
                "buyer_breadth_ratio": 0.31,
                "momentum_score": 47.0,
                "structure_score": 64.0,
                "maturity_score": 58.0,
                "maturity_delta": 8.0,
                "maturity_phase": "developing",
                "signal_profile": "developing_continuation",
                "continuation_style": "standard_continuation",
                "is_mature": False,
                "buyer_identity_available": True,
                "_market_data_source": "dexscreener",
                "conviction_model": "unified_maturity",
                "pre_floor_conviction": 82.0,
            },
        )

        await worker._run_cycle()

        event_bus.publish.assert_awaited_once()
        emitted = event_bus.publish.await_args.args[1]
        assert isinstance(emitted, TradeSignalEvent)
        assert emitted.source == "organic_raydium"
        assert emitted.source_detail == "organic_pool_clmm"
        assert emitted.trade_venue == "raydium"
        assert emitted.detection_mode == "direct_pool"
        assert emitted.tradeable_signal_lane == "raydium_direct_runner"
        assert emitted.trigger_path == "threshold"
        assert emitted.volume_m15 == pytest.approx(86_000.0)
        assert emitted.m5_buys == 62
        assert emitted.buy_pressure_ratio == pytest.approx(0.58)

    @pytest.mark.asyncio
    async def test_raydium_direct_runner_signal_emits_for_4xqb_slow_runner_shape(self):
        entry = make_entry(
            mint="4xQBXTb8WNNmSN2b5asbfvBHspjgaWkLEgYTnQFkTCHw",
            pre_boost=0.0,
            cycle_count=18,
        )
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool_clmm"
        entry.t_added = time.time() - 257.0
        entry.latest_maturity_score = 37.2362
        entry.signal_stage = "arming"
        entry.tracking_liq_hold_streak = 18
        entry.tracking_liq_fade_streak = 0
        entry.tracking_lower_high_streak = 0
        entry.tracking_volume_hold_streak = 18
        entry.tracking_buys_hold_streak = 18
        entry.liq_usd_history = [86_780.20, 90_197.03]
        entry.tracking_peak_liq_usd = 90_197.03

        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"4xQBXTb8WNNmSN2b5asbfvBHspjgaWkLEgYTnQFkTCHw": {}},
            enable_raydium_direct_signal_emission=True,
        )
        worker._compute_conviction_detailed = lambda e, _d: (
            67.7398,
            {
                "liq_usd": 90_197.03,
                "liq_known": True,
                "price_usd": 0.00004708,
                "price_change_m1": 2.1701,
                "price_change_m5": 7.99,
                "price_change_m15": 7.99,
                "volume_m5": 17_097.95,
                "volume_m15": 51_293.85,
                "volume_m30": 51_293.85,
                "volume_acceleration": 1.0,
                "m5_buys": 131,
                "m5_sells": 49,
                "m5_buyers": None,
                "m5_sellers": None,
                "buy_pressure_ratio": 0.7278,
                "buyer_breadth_ratio": 0.7278,
                "momentum_score": 51.0317,
                "structure_score": 67.1147,
                "maturity_score": 37.2362,
                "maturity_delta": 1.3011,
                "maturity_phase": "noise",
                "signal_profile": "monitor",
                "continuation_style": "standard_continuation",
                "is_mature": False,
                "buyer_identity_available": False,
                "_market_data_source": "dexscreener",
                "conviction_model": "unified_maturity_raydium_steady_runner",
                "pre_floor_conviction": 67.7398,
            },
        )

        await worker._run_cycle()

        event_bus.publish.assert_awaited_once()
        emitted = event_bus.publish.await_args.args[1]
        assert isinstance(emitted, TradeSignalEvent)
        assert emitted.trade_venue == "raydium"
        assert emitted.detection_mode == "direct_pool"
        assert emitted.source_detail == "organic_pool_clmm"
        assert emitted.tradeable_signal_lane == "raydium_direct_runner"
        assert emitted.trigger_path == "raydium_direct_runner"
        assert emitted.signal_stage_at_fire == "arming"
        assert emitted.liq_usd == pytest.approx(90_197.03)
        assert emitted.volume_m15 == pytest.approx(51_293.85)
        assert emitted.m5_buys == 131

    def test_late_continuation_floor_rejects_standard_continuation_without_new_quality_thresholds(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 52.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 30_000.0,
                "volume_m15": 18_000.0,
                "maturity_score": 55.0,
                "buy_pressure_ratio": 0.60,
                "buyer_breadth_ratio": 0.44,
                "momentum_score": 42.0,
                "price_change_m5": 6.0,
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_blocks_standard_continuation_below_flow_gate(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 60.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 38_000.0,
                "volume_m5": 10_000.0,
                "volume_m15": 26_000.0,
                "maturity_score": 62.0,
                "buy_pressure_ratio": 0.60,
                "buyer_breadth_ratio": 0.52,
                "momentum_score": 42.0,
                "structure_score": 57.0,
                "price_change_m5": 6.0,
                "continuation_style": "standard_continuation",
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_rejects_standard_grad_without_enough_liquidity_breadth_and_maturity(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 52.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 26_243.15,
                "volume_m5": 19_264.62,
                "volume_m15": 28_338.57,
                "maturity_score": 53.5846,
                "maturity_delta": 0.7977,
                "buy_pressure_ratio": 0.6329,
                "buyer_breadth_ratio": 0.4565,
                "new_buyers_ratio": 0.8514,
                "momentum_score": 44.1766,
                "price_change_m5": 4.5,
                "continuation_style": "standard_continuation",
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_allows_broad_continuation_when_structure_remains_supportive(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 66.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 73_000.0,
                "volume_m5": 5_200.0,
                "volume_m15": 89_800.0,
                "maturity_score": 70.0,
                "maturity_delta": 3.1,
                "buy_pressure_ratio": 0.69,
                "buyer_breadth_ratio": 0.62,
                "new_buyers_ratio": 0.88,
                "momentum_score": 50.1,
                "price_change_m5": 11.0,
                "continuation_style": "broad_continuation",
            },
        )
        assert floor == 76.0

    def test_late_continuation_floor_uses_strong_floor_when_liquidity_volume_and_breadth_are_high(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 60.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 45_000.0,
                "volume_m5": 14_000.0,
                "volume_m15": 35_000.0,
                "maturity_score": 62.0,
                "buy_pressure_ratio": 0.64,
                "buyer_breadth_ratio": 0.53,
                "momentum_score": 56.0,
                "price_change_m5": 9.0,
                "continuation_style": "standard_continuation",
            },
        )
        assert floor == 80.0

    def test_late_continuation_floor_rejects_no_context_standard_grad_with_middling_short_window_shape(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=5)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 100.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=6,
            components={
                "liq_usd": 45_000.0,
                "volume_m5": 181_640.28,
                "volume_m15": 535_060.43,
                "maturity_score": 100.0,
                "buy_pressure_ratio": 0.6318,
                "buyer_breadth_ratio": 0.554,
                "momentum_score": 53.7464,
                "price_change_m5": 36.679,
                "continuation_style": "standard_continuation",
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_allows_stronger_no_context_standard_grad(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=5)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 100.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=6,
            components={
                "liq_usd": 45_000.0,
                "volume_m5": 220_000.0,
                "volume_m15": 620_000.0,
                "maturity_score": 100.0,
                "buy_pressure_ratio": 0.68,
                "buyer_breadth_ratio": 0.60,
                "momentum_score": 66.0,
                "price_change_m5": 36.679,
                "continuation_style": "standard_continuation",
            },
        )
        assert floor == 80.0

    def test_late_continuation_floor_rejects_bad_developing_no_context_standard_grad(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=5)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 64.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=6,
            components={
                "liq_usd": 46_000.0,
                "volume_m5": 24_000.0,
                "volume_m15": 39_000.0,
                "maturity_score": 58.0,
                "maturity_delta": 2.5,
                "buy_pressure_ratio": 0.66,
                "buyer_breadth_ratio": 0.59,
                "momentum_score": 61.0,
                "price_change_m5": 14.0,
                "continuation_style": "standard_continuation",
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_allows_clearly_stronger_mature_no_context_standard_grad(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=5)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 78.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=6,
            components={
                "liq_usd": 48_000.0,
                "volume_m5": 22_000.0,
                "volume_m15": 41_000.0,
                "maturity_score": 67.0,
                "maturity_delta": 4.5,
                "buy_pressure_ratio": 0.69,
                "buyer_breadth_ratio": 0.60,
                "momentum_score": 67.0,
                "price_change_m5": 16.0,
                "continuation_style": "standard_continuation",
            },
        )
        assert floor == 80.0

    def test_late_continuation_floor_preserves_watchlist_backed_standard_grad(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=5)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "watchlist_backed"
        entry.latest_maturity_score = 100.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=6,
            components={
                "liq_usd": 45_000.0,
                "volume_m5": 220_000.0,
                "volume_m15": 620_000.0,
                "maturity_score": 100.0,
                "buy_pressure_ratio": 0.6318,
                "buyer_breadth_ratio": 0.554,
                "momentum_score": 53.7464,
                "price_change_m5": 36.679,
                "continuation_style": "standard_continuation",
            },
        )
        assert floor == 80.0

    def test_classifies_broad_continuation_for_broad_participation_grad(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 66.0

        style = worker._classify_continuation_style(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 73_000.0,
                "volume_m5": 5_200.0,
                "volume_m15": 89_800.0,
                "price_change_m5": 11.0,
                "buy_pressure_ratio": 0.69,
                "buyer_breadth_ratio": 0.62,
                "new_buyers_ratio": 0.88,
                "maturity_score": 70.0,
                "maturity_delta": 3.1,
            },
        )

        assert style == "broad_continuation"

    def test_classifies_broad_sponsorship_continuation_for_supported_grind(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=8)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"

        style = worker._classify_continuation_style(
            entry=entry,
            next_cycle_count=9,
            components={
                "liq_usd": 27_000.0,
                "volume_m5": 20_500.0,
                "volume_m15": 97_900.0,
                "price_change_m5": -0.9,
                "buy_pressure_ratio": 0.81,
                "buyer_breadth_ratio": 0.74,
                "new_buyers_ratio": 0.90,
                "maturity_score": 60.0,
                "maturity_delta": 0.0,
            },
        )

        assert style == "broad_sponsorship_continuation"

    def test_classifies_broad_sponsorship_continuation_for_earlier_supported_grind(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=5)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"

        style = worker._classify_continuation_style(
            entry=entry,
            next_cycle_count=6,
            components={
                "liq_usd": 24_500.0,
                "volume_m5": 23_000.0,
                "volume_m15": 42_000.0,
                "price_change_m5": 3.4,
                "buy_pressure_ratio": 0.73,
                "buyer_breadth_ratio": 0.63,
                "new_buyers_ratio": 0.75,
                "maturity_score": 45.0,
                "maturity_delta": -1.2,
            },
        )

        assert style == "broad_sponsorship_continuation"

    def test_late_continuation_floor_blocks_broad_continuation_below_flow_gate(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 60.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 45_000.0,
                "volume_m5": 13_000.0,
                "volume_m15": 35_000.0,
                "maturity_score": 62.0,
                "buy_pressure_ratio": 0.61,
                "buyer_breadth_ratio": 0.47,
                "momentum_score": 44.0,
                "structure_score": 58.0,
                "price_change_m5": 6.0,
                "continuation_style": "broad_continuation",
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_rejects_weak_momentum(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 52.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 45_000.0,
                "volume_m15": 35_000.0,
                "maturity_score": 58.0,
                "buy_pressure_ratio": 0.61,
                "buyer_breadth_ratio": 0.43,
                "momentum_score": 30.0,
                "price_change_m5": 6.0,
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_rejects_negative_m5_price(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 52.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 45_000.0,
                "volume_m15": 35_000.0,
                "maturity_score": 58.0,
                "buy_pressure_ratio": 0.61,
                "buyer_breadth_ratio": 0.43,
                "momentum_score": 42.0,
                "price_change_m5": -2.0,
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_rejects_weak_short_window_grad_shape(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 52.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 45_000.0,
                "volume_m5": 18_000.0,
                "volume_m15": 35_000.0,
                "maturity_score": 58.0,
                "buy_pressure_ratio": 0.61,
                "buyer_breadth_ratio": 0.52,
                "momentum_score": 39.0,
                "price_change_m5": 4.0,
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_rejects_grad_with_weak_buy_pressure(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 52.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=4,
            components={
                "liq_usd": 45_000.0,
                "volume_m5": 18_000.0,
                "volume_m15": 35_000.0,
                "maturity_score": 58.0,
                "buy_pressure_ratio": 0.57,
                "buyer_breadth_ratio": 0.52,
                "momentum_score": 48.0,
                "price_change_m5": 10.0,
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_rejects_bursty_early_grad_shape(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=4)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.latest_maturity_score = 52.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=5,
            components={
                "liq_usd": 45_000.0,
                "volume_m5": 30_000.0,
                "volume_m15": 32_000.0,
                "maturity_score": 58.0,
                "buy_pressure_ratio": 0.75,
                "buyer_breadth_ratio": 0.60,
                "momentum_score": 84.0,
                "price_change_m5": 108.0,
            },
        )
        assert floor == 0.0

    def test_late_continuation_floor_uses_base_floor_for_valid_direct_pumpswap(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=5)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.latest_maturity_score = 63.0
        floor = worker._late_continuation_floor(
            entry=entry,
            next_cycle_count=6,
            components={
                "liq_usd": 30_000.0,
                "volume_m5": 16_000.0,
                "volume_m15": 18_000.0,
                "maturity_score": 60.0,
                "buy_pressure_ratio": 0.60,
                "buyer_breadth_ratio": 0.62,
            },
        )
        assert floor == 0.0

    def test_graduated_before_screening_bootstrap_bonus_applies_for_first_three_cycles(self):
        worker, *_ = make_worker()
        boosted = make_entry(pre_boost=0.0, cycle_count=0)
        boosted.source_detail = "graduated_before_screening"
        plain = make_entry(pre_boost=0.0, cycle_count=0)
        plain.source_detail = "no_watchlist_context"
        boosted_result, boosted_components = worker._compute_conviction_detailed(boosted, GOOD_DEX)
        plain_result, plain_components = worker._compute_conviction_detailed(plain, GOOD_DEX)
        assert boosted_components["bootstrap_bonus"] == 7.0
        assert boosted_result == pytest.approx(plain_result + 7.0)

    def test_graduated_before_screening_bootstrap_bonus_stops_after_three_cycles(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0, cycle_count=3)
        entry.source_detail = "graduated_before_screening"
        _, components = worker._compute_conviction_detailed(entry, GOOD_DEX)
        assert components["bootstrap_bonus"] == 0.0

    def test_no_context_pump_grad_uses_alternate_scoring_mode(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        entry.source_detail = "no_watchlist_context"
        _, components = worker._compute_conviction_detailed(entry, GOOD_DEX)
        assert components["scoring_mode"] == "no_context_pump_grad"

    def test_no_context_quality_bonus_applies_when_breadth_volume_and_liquidity_are_strong(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        entry.source_detail = "no_watchlist_context"
        plain = make_entry(pre_boost=0.0)
        plain.source_detail = "watchlist_backed"
        metrics = {
            "liq_usd": 60_000.0,
            "price_change_m5": 12.0,
            "price_change_m15": 15.0,
            "m5_buys": 220,
            "m5_sells": 120,
            "m5_buyers": 160,
            "m5_sellers": 70,
            "volume_m5": 40_000.0,
            "volume_m15": 90_000.0,
            "volume_m30": 150_000.0,
        }
        default_conviction, _ = worker._compute_conviction_detailed(plain, metrics)
        conviction, components = worker._compute_conviction_detailed(entry, {
            **metrics,
        })
        assert components["quality_bonus"] == 5.0
        assert conviction > default_conviction

    def test_no_context_blowoff_penalty_applies_to_overextended_fast_pumps(self):
        worker, *_ = make_worker()
        blowoff = make_entry(pre_boost=0.0)
        blowoff.source_detail = "no_watchlist_context"
        healthy = make_entry(pre_boost=0.0)
        healthy.source_detail = "no_watchlist_context"

        blowoff_conviction, blowoff_components = worker._compute_conviction_detailed(
            blowoff,
            {
                "liq_usd": 380_000.0,
                "price_change_m5": 1_600.0,
                "price_change_m15": 1_600.0,
                "m5_buys": 880,
                "m5_sells": 561,
                "m5_buyers": 831,
                "m5_sellers": 561,
                "volume_m5": 208_000.0,
                "volume_m15": 208_000.0,
                "volume_m30": 300_000.0,
            },
        )
        healthy_conviction, healthy_components = worker._compute_conviction_detailed(
            healthy,
            {
                "liq_usd": 380_000.0,
                "price_change_m5": 250.0,
                "price_change_m15": 250.0,
                "m5_buys": 880,
                "m5_sells": 561,
                "m5_buyers": 831,
                "m5_sellers": 561,
                "volume_m5": 208_000.0,
                "volume_m15": 208_000.0,
                "volume_m30": 300_000.0,
            },
        )
        assert blowoff_components["blowoff_penalty"] > 0.0
        assert healthy_components["blowoff_penalty"] == 0.0
        assert blowoff_conviction < healthy_conviction

    def test_no_context_blowoff_penalty_does_not_apply_when_buy_pressure_and_breadth_are_dominant(self):
        worker, *_ = make_worker()
        entry = make_entry(pre_boost=0.0)
        entry.source_detail = "no_watchlist_context"
        conviction, components = worker._compute_conviction_detailed(
            entry,
            {
                "liq_usd": 380_000.0,
                "price_change_m5": 1_600.0,
                "price_change_m15": 1_600.0,
                "m5_buys": 950,
                "m5_sells": 150,
                "m5_buyers": 700,
                "m5_sellers": 120,
                "volume_m5": 208_000.0,
                "volume_m15": 208_000.0,
                "volume_m30": 300_000.0,
            },
        )
        assert conviction > 0.0
        assert components["blowoff_penalty"] == 0.0


def test_signal_current_tape_gate_blocks_recent_red_price_candle_when_m1_missing():
    worker, *_ = make_worker()
    entry = make_entry(mint="ray-red", source="organic_raydium", cycle_count=10)
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    now = time.time()
    entry.price_usd_history = [
        {"ts": now - 96.0, "price_usd": 0.0004978},
        {"ts": now - 68.0, "price_usd": 0.0005360},
    ]

    passes, context = worker._passes_signal_current_tape_gate(
        entry=entry,
        components={
            "liq_usd": 188_331.43,
            "price_usd": 0.0005154,
            "price_change_m1": None,
            "price_change_m5": 6.71,
            "volume_m5": 62_191.73,
            "volume_m15": 186_575.19,
            "volume_m30": 373_150.38,
            "m5_buys": 580,
            "m5_sells": 220,
            "m5_buyers": 580,
            "buy_pressure_ratio": 0.725,
            "buyer_identity_available": True,
            "buyer_breadth_ratio": 0.725,
            "volume_acceleration": 1.0,
            "maturity_delta": -0.4384,
            "momentum_score": 50.7143,
            "structure_score": 71.2675,
        },
    )

    assert passes is False
    assert context["rejection_reason"] == "weak_current_tape"
    assert "recent_price_red_candle" in context["current_tape_failures"]
    assert context["gate_recent_price_pullback_pct"] == pytest.approx(-3.8433, abs=0.001)


def test_buy_volume_dominance_uplifts_tradeable_conviction_top_level():
    worker, *_ = make_worker()
    entry = make_entry(pre_boost=0.0, cycle_count=3)
    entry.source = "organic_raydium"
    entry.source_detail = "organic_pool_amm_v4"
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    base_metrics = {
        "liq_usd": 95_000.0,
        "price_change_m1": 2.0,
        "price_change_m5": 8.0,
        "price_change_m15": 16.0,
        "m5_buys": 85,
        "m5_sells": 80,
        "m5_buyers": 0,
        "m5_sellers": 0,
        "volume_m5": 18_000.0,
        "volume_m15": 48_000.0,
        "volume_m30": 70_000.0,
        "buy_volume_m5_usd": 9_000.0,
        "sell_volume_m5_usd": 9_000.0,
        "buy_sell_volume_ratio": 1.0,
    }

    baseline_conviction, baseline_components = worker._compute_conviction_detailed(
        entry,
        base_metrics,
    )
    dominant_conviction, dominant_components = worker._compute_conviction_detailed(
        entry,
        {
            **base_metrics,
            "buy_volume_m5_usd": 15_000.0,
            "sell_volume_m5_usd": 3_000.0,
            "buy_sell_volume_ratio": 5.0,
        },
    )

    assert baseline_components["buy_volume_dominance_uplift"] == 0.0
    assert dominant_components["buy_sell_volume_ratio"] == pytest.approx(5.0)
    assert dominant_components["buy_volume_dominance_uplift"] > 0.0
    assert dominant_conviction > baseline_conviction


def test_buy_volume_dominance_does_not_uplift_broken_current_tape_top_level():
    worker, *_ = make_worker()
    entry = make_entry(pre_boost=0.0, cycle_count=3)
    entry.source = "organic_raydium"
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL

    conviction, components = worker._compute_conviction_detailed(
        entry,
        {
            "liq_usd": 95_000.0,
            "price_change_m1": -4.5,
            "price_change_m5": -6.0,
            "price_change_m15": 8.0,
            "m5_buys": 90,
            "m5_sells": 65,
            "volume_m5": 22_000.0,
            "volume_m15": 55_000.0,
            "volume_m30": 80_000.0,
            "buy_volume_m5_usd": 18_000.0,
            "sell_volume_m5_usd": 3_000.0,
            "buy_sell_volume_ratio": 6.0,
        },
    )

    assert conviction > 0.0
    assert components["buy_volume_dominance_uplift"] == 0.0
    assert "negative_price" in components["buy_volume_dominance_blockers"]


def test_market_metrics_prefers_flat_tape_snapshot_over_minimal_pair_top_level():
    worker, *_ = make_worker()
    entry = make_entry()
    entry.pool_address = "pool1"
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL

    metrics = worker._market_metrics(
        {
            "_market_data_source": "raydium_tape",
            "liq_usd": 80_000.0,
            "price_change_m5": 7.0,
            "price_change_m15": 12.0,
            "m5_buys": 12,
            "m5_sells": 2,
            "volume_m5": 9_000.0,
            "volume_m15": 15_000.0,
            "volume_m30": 18_000.0,
            "buy_volume_m5_usd": 7_500.0,
            "sell_volume_m5_usd": 1_500.0,
            "buy_sell_volume_ratio": 5.0,
            "pairs": [
                {
                    "pairAddress": "pool1",
                    "dexId": "raydium_tape",
                    "liquidity": {"usd": 80_000.0},
                }
            ],
        },
        entry=entry,
    )

    assert metrics["volume_m5"] == pytest.approx(9_000.0)
    assert metrics["m5_buys"] == 12
    assert metrics["buy_sell_volume_ratio"] == pytest.approx(5.0)


class TestRunCycle:
    def _parsed_token_account(self, raw_amount: str):
        return SimpleNamespace(
            data=SimpleNamespace(parsed={"info": {"tokenAmount": {"amount": raw_amount}}})
        )

    async def test_empty_hotlist_returns_early(self):
        worker, store, market, fallback, _ = make_worker(entries=[])
        await worker._run_cycle()
        market.batch_get_token_data.assert_not_called()

    async def test_fires_trade_signal_when_conviction_high(self):
        entry = make_entry(mint="hot1", source="organic", pre_boost=0.20)
        market_data = {"hot1": {
            "liq_usd": 100_000.0, "price_change_m5": 30.0,
            "m5_buys": 90, "m5_sells": 10, "volume_m5": 50_000.0,
        }}
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data=market_data)
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 100_000.0,
            "liq_known": True,
            "price_change_m5": 30.0,
            "volume_m5": 50_000.0,
            "volume_m15": 75_000.0,
            "volume_acceleration": 2.0,
            "m5_buys": 90,
            "m5_sells": 10,
            "m5_buyers": 50,
            "m5_sellers": 6,
            "buy_pressure_ratio": 0.86,
            "buyer_breadth_ratio": 0.50,
        })
        await worker._run_cycle()
        event_bus.publish.assert_called_once()
        store.mark_signaled.assert_not_called()

    async def test_does_not_signal_already_signaled_mint(self):
        entry = make_entry(mint="hot1", pre_boost=0.20)
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"hot1": GOOD_DEX},
            is_signaled=True,
        )
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {})
        await worker._run_cycle()
        store.mark_signaled.assert_not_called()
        event_bus.publish.assert_not_called()

    async def test_blocks_signal_when_liquidity_unknown(self):
        entry = make_entry(mint="hot1", pre_boost=0.20)
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 0.0,
            "liq_known": False,
            "price_change_m5": 30.0,
            "volume_m5": 50_000.0,
            "volume_m15": 75_000.0,
            "volume_acceleration": 2.0,
            "m5_buys": 90,
            "m5_sells": 10,
            "m5_buyers": 30,
            "m5_sellers": 6,
            "buy_pressure_ratio": 0.86,
            "buyer_breadth_ratio": 0.30,
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_skips_dead_liquidity_handling_during_fresh_zero_liq_grad_warmup(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=1)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time()
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (65.0, {
            "liq_usd": 0.0,
            "liq_known": False,
            "liquidity_warmup_active": True,
            "price_change_m5": 6.0,
            "volume_m5": 12_000.0,
            "volume_m15": 24_000.0,
            "volume_acceleration": 1.4,
            "m5_buys": 40,
            "m5_sells": 10,
            "m5_buyers": 20,
            "m5_sellers": 5,
            "buy_pressure_ratio": 0.8,
            "buyer_breadth_ratio": 0.4,
        })
        await worker._run_cycle()
        store.handle_dead_token_liquidity.assert_not_awaited()
        event_bus.publish.assert_not_called()

    async def test_zero_liquidity_with_live_activity_resets_dead_liquidity_tracking(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=12)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.cached_gecko_snapshot = {
            "liq_usd": 20_400.0,
            "m5_buys": 446,
            "m5_buyers": 273,
            "volume_m5": 45_892.0,
        }
        entry.cached_gecko_snapshot_updated_at = time.time()
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (65.0, {
            "liq_usd": 0.0,
            "liq_known": True,
            "price_change_m5": 100.0,
            "volume_m5": 45_892.0,
            "volume_m15": 97_598.0,
            "volume_acceleration": 1.4,
            "m5_buys": 446,
            "m5_sells": 340,
            "m5_buyers": 273,
            "m5_sellers": 210,
            "buy_pressure_ratio": 0.567,
            "buyer_breadth_ratio": 0.347,
        })
        await worker._run_cycle()
        store.reset_dead_token_liquidity_tracking.assert_awaited_once()
        store.handle_dead_token_liquidity.assert_not_awaited()
        event_bus.publish.assert_not_called()

    async def test_blocks_signal_when_liquidity_below_gate(self):
        entry = make_entry(mint="hot1", pre_boost=0.20)
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 15_000.0,
            "liq_known": True,
            "price_change_m5": 30.0,
            "volume_m5": 50_000.0,
            "volume_m15": 75_000.0,
            "volume_acceleration": 2.0,
            "m5_buys": 90,
            "m5_sells": 10,
            "m5_buyers": 30,
            "m5_sellers": 6,
            "buy_pressure_ratio": 0.86,
            "buyer_breadth_ratio": 0.30,
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_allows_signal_when_liquidity_meets_gate(self):
        entry = make_entry(mint="hot1", source="organic", pre_boost=0.20)
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 30.0,
            "volume_m5": 50_000.0,
            "volume_m15": 75_000.0,
            "volume_acceleration": 2.0,
            "m5_buys": 90,
            "m5_sells": 10,
            "m5_buyers": 50,
            "m5_sellers": 6,
            "buy_pressure_ratio": 0.86,
            "buyer_breadth_ratio": 0.50,
            "momentum_score": 79.0,
            "structure_score": 61.0,
            "maturity_score": 56.0,
            "maturity_delta": 8.0,
            "signal_profile": "early_sniper",
        })
        await worker._run_cycle()
        event_bus.publish.assert_called_once()

    async def test_blocks_signal_when_sample_size_too_small(self):
        entry = make_entry(mint="hot1", pre_boost=0.20)
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 30.0,
            "volume_m5": 800.0,
            "volume_m15": 1200.0,
            "volume_acceleration": 2.0,
            "m5_buys": 7,
            "m5_sells": 0,
            "m5_buyers": 7,
            "m5_sellers": 0,
            "buy_pressure_ratio": 1.0,
            "buyer_breadth_ratio": 1.0,
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_blocks_no_context_pump_grad_when_stricter_sample_gate_fails(self):
        entry = make_entry(mint="hot1", pre_boost=0.0)
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 30.0,
            "volume_m5": 1_200.0,
            "volume_m15": 1_800.0,
            "volume_acceleration": 2.0,
            "m5_buys": 10,
            "m5_sells": 0,
            "m5_buyers": 8,
            "m5_sellers": 0,
            "buy_pressure_ratio": 1.0,
            "buyer_breadth_ratio": 0.8,
            "momentum_score": 82.0,
            "maturity_score": 55.0,
            "maturity_delta": 9.0,
            "signal_profile": "early_sniper",
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_blocks_no_context_pumpswap_pump_grad_until_min_cycle_gate_passes(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=2)
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 30.0,
            "volume_m5": 5_000.0,
            "volume_m15": 7_500.0,
            "volume_acceleration": 2.0,
            "m5_buys": 20,
            "m5_sells": 5,
            "m5_buyers": 18,
            "m5_sellers": 4,
            "buy_pressure_ratio": 0.8,
            "buyer_breadth_ratio": 0.72,
            "momentum_score": 84.0,
            "maturity_score": 58.0,
            "maturity_delta": 10.0,
            "signal_profile": "early_sniper",
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_blocks_no_context_pumpswap_grad_when_blowoff_chase_shape_is_overextended(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3)
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (95.0, {
            "liq_usd": 80_000.0,
            "liq_known": True,
            "price_change_m5": 650.0,
            "volume_m5": 60_000.0,
            "volume_m15": 80_000.0,
            "volume_acceleration": 2.6,
            "m5_buys": 180,
            "m5_sells": 20,
            "m5_buyers": 140,
            "m5_sellers": 12,
            "buy_pressure_ratio": 0.90,
            "buyer_breadth_ratio": 0.70,
            "momentum_score": 90.0,
            "maturity_score": 62.0,
            "maturity_delta": 12.0,
            "signal_profile": "early_sniper",
            "maturity_phase": "ignition",
            "is_mature": False,
            "new_buyers_ratio": 0.88,
            "top_wallet_share_estimate": 0.22,
            "conviction_model": "unified_maturity",
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_no_context_pumpswap_grad_no_longer_fires_via_legacy_persistence_path(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3)
        entry.t_added = time.time() - 600.0
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 45_000.0,
            "liq_known": True,
            "price_change_m5": 20.0,
            "volume_m5": 16_000.0,
            "volume_m15": 28_000.0,
            "volume_acceleration": 1.8,
            "m5_buys": 42,
            "m5_sells": 10,
            "m5_buyers": 28,
            "m5_sellers": 8,
            "buy_pressure_ratio": 0.81,
            "buyer_breadth_ratio": 0.5385,
            "momentum_score": 78.0,
            "structure_score": 61.0,
            "maturity_score": 58.0,
            "maturity_delta": 8.0,
            "signal_profile": "early_sniper",
            "maturity_phase": "ignition",
            "is_mature": False,
            "new_buyers_ratio": 0.71,
            "top_wallet_share_estimate": 0.31,
            "conviction_model": "unified_maturity",
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_awaited()

    async def test_broad_continuation_can_fire_as_soon_as_threshold_is_met(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 180.0
        entry.latest_maturity_score = 60.0
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (74.5, {
            "liq_usd": 73_000.0,
            "liq_known": True,
            "price_change_m5": 11.0,
            "volume_m5": 5_200.0,
            "volume_m15": 89_800.0,
            "volume_acceleration": 0.91,
            "m5_buys": 60,
            "m5_sells": 35,
            "m5_buyers": 45,
            "m5_sellers": 25,
            "buy_pressure_ratio": 0.69,
            "buyer_breadth_ratio": 0.62,
            "momentum_score": 60.0,
            "structure_score": 72.0,
            "maturity_score": 70.0,
            "maturity_delta": 3.1,
            "signal_profile": "mature_continuation",
            "maturity_phase": "developing",
            "is_mature": True,
            "new_buyers_ratio": 0.88,
            "top_wallet_share_estimate": 0.12,
            "conviction_model": "unified_maturity",
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_pumpswap_broad_continuation_no_longer_fires_via_legacy_path(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=4)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 240.0
        entry.latest_maturity_score = 60.0
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (74.5, {
            "liq_usd": 73_000.0,
            "liq_known": True,
            "price_change_m5": 11.0,
            "price_change_m1": 0.8,
            "volume_m5": 5_200.0,
            "volume_m15": 89_800.0,
            "volume_acceleration": 0.91,
            "m5_buys": 120,
            "m5_sells": 60,
            "m5_buyers": 65,
            "m5_sellers": 31,
            "buy_pressure_ratio": 0.70,
            "buyer_breadth_ratio": 0.62,
            "momentum_score": 60.0,
            "structure_score": 72.0,
            "maturity_score": 70.0,
            "maturity_delta": 3.1,
            "signal_profile": "mature_continuation",
            "maturity_phase": "developing",
            "is_mature": True,
            "new_buyers_ratio": 0.88,
            "top_wallet_share_estimate": 0.12,
            "conviction_model": "unified_maturity",
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_broad_sponsorship_continuation_does_not_fire_on_light_reconfirmation(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=8)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 58.0
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (65.0, {
            "liq_usd": 27_000.0,
            "liq_known": True,
            "price_change_m5": 1.2,
            "price_change_m15": 43.0,
            "volume_m5": 20_500.0,
            "volume_m15": 97_900.0,
            "volume_acceleration": 0.63,
            "m5_buys": 611,
            "m5_sells": 138,
            "m5_buyers": 554,
            "m5_sellers": 107,
            "buy_pressure_ratio": 0.816,
            "buyer_breadth_ratio": 0.74,
            "momentum_score": 67.1,
            "structure_score": 58.9,
            "maturity_score": 60.3,
            "maturity_delta": 0.0,
            "signal_profile": "mature_continuation",
            "maturity_phase": "developing",
            "is_mature": True,
            "new_buyers_ratio": 0.91,
            "top_wallet_share_estimate": 0.09,
            "conviction_model": "unified_maturity",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    async def test_broad_sponsorship_continuation_does_not_fire_on_supported_grind_below_policy_floor(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=6)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 54.0
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (68.5, {
            "liq_usd": 28_000.0,
            "liq_known": True,
            "price_change_m5": 2.8,
            "price_change_m15": 26.0,
            "volume_m5": 24_000.0,
            "volume_m15": 68_000.0,
            "volume_acceleration": 0.62,
            "m5_buys": 420,
            "m5_sells": 118,
            "m5_buyers": 305,
            "m5_sellers": 82,
            "buy_pressure_ratio": 0.82,
            "buyer_breadth_ratio": 0.71,
            "momentum_score": 63.0,
            "structure_score": 56.0,
            "maturity_score": 56.0,
            "maturity_delta": 1.5,
            "signal_profile": "mature_continuation",
            "maturity_phase": "developing",
            "is_mature": False,
            "new_buyers_ratio": 0.82,
            "top_wallet_share_estimate": 0.10,
            "conviction_model": "unified_maturity",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    async def test_live_recovery_no_longer_bypasses_canonical_pumpswap_paths(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=11)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 300.0
        entry.tracking_liq_build_streak = 1
        entry.tracking_volume_build_streak = 1
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (66.8, {
            "continuation_style": "standard_continuation",
            "liq_usd": 37_700.0,
            "liq_known": True,
            "price_change_m1": 3.2,
            "price_change_m5": 18.5,
            "price_change_m15": 42.0,
            "volume_m5": 31_000.0,
            "volume_m15": 45_700.0,
            "volume_acceleration": 1.13,
            "m5_buys": 220,
            "m5_sells": 96,
            "m5_buyers": 160,
            "m5_sellers": 71,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.696,
            "buyer_breadth_ratio": 0.692,
            "momentum_score": 51.8,
            "structure_score": 58.5,
            "maturity_score": 60.0,
            "maturity_delta": 0.8,
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "is_mature": False,
            "new_buyers_ratio": 0.76,
            "top_wallet_share_estimate": 0.18,
            "conviction_model": "unified_maturity",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_awaited()

    async def test_live_recovery_broad_continuation_waits_for_shared_timing_gate(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 180.0
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (68.3, {
            "liq_usd": 22_900.0,
            "liq_known": True,
            "price_change_m1": 4.9,
            "price_change_m5": 70.8,
            "price_change_m15": 70.8,
            "volume_m5": 35_100.0,
            "volume_m15": 35_100.0,
            "volume_acceleration": 1.2,
            "m5_buys": 286,
            "m5_sells": 134,
            "m5_buyers": 258,
            "m5_sellers": 38,
            "buy_pressure_ratio": 0.757,
            "buyer_breadth_ratio": 0.872,
            "momentum_score": 71.0,
            "structure_score": 69.0,
            "maturity_score": 58.0,
            "maturity_delta": 2.0,
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "is_mature": False,
            "new_buyers_ratio": 0.80,
            "top_wallet_share_estimate": 0.20,
            "conviction_model": "unified_maturity",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    def test_live_recovery_gate_tightens_standard_continuation_without_build(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=4)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 240.0
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=62.5,
            components={
                "continuation_style": "standard_continuation",
                "liq_usd": 31_400.0,
                "volume_m5": 36_500.0,
                "volume_m15": 36_500.0,
                "volume_acceleration": 1.2,
                "m5_buys": 220,
                "m5_sells": 68,
                "m5_buyers": 188,
                "m5_sellers": 53,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.7756,
                "buyer_breadth_ratio": 0.7165,
                "momentum_score": 63.0,
                "structure_score": 72.0,
                "price_change_m5": 53.8,
                "price_change_m1": 4.9,
            },
        )

        assert passed is False
        assert "conviction" in context["live_recovery_failures"]
        assert "price_change_m5" in context["live_recovery_failures"]
        assert "building_vendor_flow" in context["live_recovery_failures"]

    def test_arming_tradeable_spike_promotion_blocks_dex_only_concentrated_grad(self):
        entry = make_entry(
            mint="J8cgajhHxzFtdUjPYygJMokan3G1QHibtchHZX9Vpump",
            source="pump_grad",
            pre_boost=0.0,
            cycle_count=8,
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "default_pumpswap_grad"
        entry.t_added = time.time() - 430.0
        entry.t_watch_started = time.time() - 430.0
        entry.signal_stage = "arming"
        entry.tracking_volume_build_streak = 1
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_arming_promotion_gate(
            entry=entry,
            conviction=66.9625,
            next_cycle_count=9,
            components={
                "signal_stage": "arming",
                "continuation_style": "standard_continuation",
                "signal_profile": "early_sniper",
                "liq_usd": 26_254.17,
                "price_change_m5": 13.73,
                "price_change_m1": 1.1,
                "price_change_m15": 24.0,
                "volume_m5": 77_907.59,
                "volume_m15": 179_681.79,
                "volume_acceleration": 1.3008,
                "m5_buys": 1_322,
                "m5_sells": 441,
                "m5_buyers": 536,
                "m5_sellers": 111,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.7813,
                "buyer_breadth_ratio": 0.8284,
                "new_buyers_ratio": 0.4054,
                "top_wallet_share_estimate": 0.5946,
                "buy_volume_m5_usd": 0.0,
                "sell_volume_m5_usd": 0.0,
                "momentum_score": 66.6589,
                "structure_score": 81.5694,
                "maturity_score": 46.1701,
                "maturity_delta": 14.6795,
                "pumpswap_grad_should_fire": True,
                "pumpswap_grad_trigger_path": "arming_tradeable_spike_promotion",
                "pumpswap_grad_recommended_lane": "early_tradeable_spike",
                "_market_data_source": "dexscreener",
            },
            tradeable_direct_signal_context={
                "direct_signal_action": "emit",
                "tradeable_signal_lane": "early_spike_tradeable",
            },
        )

        assert passed is False
        assert "dex_only_buyer_distribution" in context["promotion_failures"]
        assert "dex_only_buy_volume_unavailable" in context["promotion_failures"]

    async def test_arming_tradeable_spike_promotion_blocks_lane_mismatched_runner_shape(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=6)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 300.0
        entry.signal_stage = "arming"
        entry.tracking_liq_build_streak = 1
        entry.tracking_volume_build_streak = 1
        entry.tracking_buys_build_streak = 1
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (66.5, {
            "liq_usd": 31_500.0,
            "liq_known": True,
            "price_change_m5": 19.0,
            "price_change_m1": 1.8,
            "price_change_m15": 27.0,
            "volume_m5": 33_000.0,
            "volume_m15": 54_000.0,
            "volume_acceleration": 1.12,
            "m5_buys": 286,
            "m5_sells": 101,
            "m5_buyers": 178,
            "m5_sellers": 63,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.768,
            "buyer_breadth_ratio": 0.704,
            "momentum_score": 66.0,
            "structure_score": 71.0,
            "maturity_score": 52.0,
            "maturity_delta": 3.2,
            "signal_profile": "arming",
            "maturity_phase": "developing",
            "continuation_style": "standard_continuation",
            "new_buyers_ratio": 0.83,
            "top_wallet_share_estimate": 0.11,
            "conviction_model": "unified_maturity",
            "signal_stage": "arming",
            "_market_data_source": "dexscreener",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    def test_arming_tradeable_spike_promotion_blocks_mature_continuation_lane_mismatch(self):
        entry = make_entry(mint="hot-lane-mismatch", pre_boost=0.0, cycle_count=9)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 920.0
        entry.t_watch_started = time.time() - 600.0
        entry.signal_stage = "arming"
        entry.tracking_liq_build_streak = 1
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_arming_promotion_gate(
            entry=entry,
            conviction=65.2857,
            next_cycle_count=10,
            components={
                "signal_stage": "arming",
                "continuation_style": "broad_continuation",
                "signal_profile": "mature_continuation",
                "liq_usd": 25_649.99,
                "price_change_m5": 15.68,
                "price_change_m1": 1.1,
                "price_change_m15": 28.0,
                "volume_m5": 50_227.81,
                "volume_m15": 119_974.94,
                "volume_acceleration": 1.1834,
                "m5_buys": 301,
                "m5_sells": 95,
                "m5_buyers": 207,
                "m5_sellers": 72,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.7599,
                "buyer_breadth_ratio": 0.9139,
                "momentum_score": 62.4581,
                "structure_score": 82.2075,
                "maturity_score": 62.4122,
            },
            tradeable_direct_signal_context={
                "direct_signal_action": "demote_to_arming",
                "tradeable_signal_lane": "early_spike_tradeable",
            },
        )

        assert passed is False
        assert "lane_profile_mismatch" in context["promotion_failures"]

    def test_arming_tradeable_spike_promotion_blocks_stale_no_context_grad(self):
        entry = make_entry(mint="hot-late-spike", pre_boost=0.0, cycle_count=6)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 4000.0
        entry.t_watch_started = time.time() - 60.0
        entry.signal_stage = "arming"
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_arming_promotion_gate(
            entry=entry,
            conviction=66.5,
            next_cycle_count=7,
            components={
                "signal_stage": "arming",
                "continuation_style": "standard_continuation",
                "liq_usd": 31_500.0,
                "price_change_m5": 19.0,
                "price_change_m1": 1.8,
                "volume_m5": 33_000.0,
                "volume_m15": 54_000.0,
                "volume_acceleration": 1.12,
                "m5_buys": 286,
                "m5_sells": 101,
                "m5_buyers": 178,
                "m5_sellers": 63,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.768,
                "buyer_breadth_ratio": 0.704,
                "momentum_score": 66.0,
                "structure_score": 71.0,
            },
            tradeable_direct_signal_context={
                "direct_signal_action": "demote_to_arming",
                "tradeable_signal_lane": "early_spike_tradeable",
            },
        )

        assert passed is False
        assert "pumpswap_grad_age_seconds" in context["promotion_failures"]

    async def test_arming_runner_promotion_blocks_legacy_sponsorship_fixture_without_model_alignment(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=7)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 420.0
        entry.signal_stage = "arming"
        entry.tracking_liq_build_streak = 2
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._classify_continuation_style = lambda **_: "broad_sponsorship_continuation"
        worker._compute_conviction_detailed = lambda e, _d: (66.5, {
            "liq_usd": 48_000.0,
            "liq_known": True,
            "price_change_m5": 18.5,
            "price_change_m1": 1.3,
            "price_change_m15": 29.0,
            "volume_m5": 48_000.0,
            "volume_m15": 84_000.0,
            "volume_acceleration": 1.06,
            "m5_buys": 388,
            "m5_sells": 112,
            "m5_buyers": 262,
            "m5_sellers": 83,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.806,
            "buyer_breadth_ratio": 0.758,
            "momentum_score": 64.0,
            "structure_score": 74.0,
            "maturity_score": 60.0,
            "maturity_delta": 3.8,
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "continuation_style": "broad_sponsorship_continuation",
            "new_buyers_ratio": 0.82,
            "top_wallet_share_estimate": 0.11,
            "conviction_model": "unified_maturity",
            "signal_stage": "arming",
            "_market_data_source": "dexscreener",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    async def test_arming_runner_promotion_blocks_near_floor_weak_acceleration(self):
        entry = make_entry(mint="hot-weak-runner", pre_boost=0.0, cycle_count=83)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 420.0
        entry.signal_stage = "arming"
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"hot-weak-runner": {}},
        )
        worker._classify_continuation_style = lambda **_: "broad_sponsorship_continuation"
        worker._compute_conviction_detailed = lambda e, _d: (66.0, {
            "liq_usd": 18_592.25,
            "liq_known": True,
            "price_change_m5": 18.754,
            "price_change_m1": 3.90,
            "price_change_m15": 33.874,
            "volume_m5": 7_017.63,
            "volume_m15": 66_112.45,
            "volume_acceleration": 0.3184,
            "m5_buys": 379,
            "m5_sells": 106,
            "m5_buyers": 370,
            "m5_sellers": 105,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.7804,
            "buyer_breadth_ratio": 0.7789,
            "momentum_score": 62.0508,
            "structure_score": 90.8698,
            "maturity_score": 55.1236,
            "maturity_delta": 0.0,
            "signal_profile": "developing_breakout",
            "maturity_phase": "ignition",
            "continuation_style": "broad_sponsorship_continuation",
            "new_buyers_ratio": 0.9763,
            "top_wallet_share_estimate": 0.0237,
            "conviction_model": "unified_maturity",
            "signal_stage": "arming",
            "_market_data_source": "dexscreener",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    async def test_arming_developing_continuation_blocks_generic_earlier_reclaim(self):
        entry = make_entry(mint="hot-developing", pre_boost=0.0, cycle_count=9)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 900.0
        entry.t_watch_started = time.time() - 900.0
        entry.signal_stage = "arming"
        entry.tracking_liq_build_streak = 1
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"hot-developing": {}},
        )
        worker._compute_conviction_detailed = lambda e, _d: (63.5, {
            "liq_usd": 27_200.0,
            "liq_known": True,
            "price_change_m5": 4.2,
            "price_change_m1": 1.4,
            "price_change_m15": 18.0,
            "volume_m5": 14_800.0,
            "volume_m15": 52_400.0,
            "volume_acceleration": 0.72,
            "m5_buys": 236,
            "m5_sells": 74,
            "m5_buyers": 182,
            "m5_sellers": 69,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.761,
            "buyer_breadth_ratio": 0.725,
            "momentum_score": 60.5,
            "structure_score": 63.0,
            "maturity_score": 50.0,
            "maturity_delta": 1.8,
            "signal_profile": "developing_breakout",
            "maturity_phase": "ignition",
            "continuation_style": "broad_sponsorship_continuation",
            "new_buyers_ratio": 0.88,
            "top_wallet_share_estimate": 0.10,
            "conviction_model": "unified_maturity",
            "signal_stage": "arming",
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 77.0,
            "shadow_archetype_scores": {
                "breakout": 67.0,
                "developing_continuation": 77.0,
                "mature_pullback": 58.0,
            },
            "shadow_archetype_would_fire": True,
            "shadow_archetype_trigger": "persistence",
            "_market_data_source": "dexscreener",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    async def test_arming_developing_continuation_reacceleration_can_fire_before_maturity_floor(self):
        entry = make_entry(mint="hot-reaccel", pre_boost=0.0, cycle_count=14)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 900.0
        entry.t_watch_started = time.time() - 900.0
        entry.signal_stage = "arming"
        entry.tracking_liq_build_streak = 1
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"hot-reaccel": {}},
        )
        worker._compute_conviction_detailed = lambda e, _d: (67.0, {
            "liq_usd": 42_347.31,
            "liq_known": True,
            "price_change_m5": 19.138,
            "price_change_m1": 14.1368,
            "price_change_m15": 43.0,
            "volume_m5": 63_440.24,
            "volume_m15": 157_552.97,
            "volume_acceleration": 0.8524,
            "m5_buys": 918,
            "m5_sells": 117,
            "m5_buyers": 604,
            "m5_sellers": 102,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8868,
            "buyer_breadth_ratio": 0.8455,
            "momentum_score": 70.0,
            "structure_score": 74.0,
            "maturity_score": 43.9048,
            "maturity_delta": 0.9,
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "continuation_style": "standard_continuation",
            "new_buyers_ratio": 0.89,
            "top_wallet_share_estimate": 0.10,
            "conviction_model": "unified_maturity",
            "signal_stage": "arming",
            "pumpswap_grad_recommended_lane": "developing_continuation",
            "pumpswap_grad_recommended_stage": "confirmed",
            "pumpswap_grad_applied_stage": "arming",
            "pumpswap_grad_recommended_profile": "developing_breakout",
            "pumpswap_grad_should_fire": True,
            "pumpswap_grad_hard_fire_veto": False,
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 82.0,
            "shadow_archetype_scores": {
                "breakout": 76.0,
                "developing_continuation": 82.0,
                "mature_pullback": 60.0,
            },
            "shadow_archetype_would_fire": True,
            "shadow_archetype_trigger": "persistence",
            "_market_data_source": "dexscreener",
        })
        worker._finalize_conviction_and_components = lambda **kwargs: (
            kwargs["conviction"],
            kwargs["components"],
            kwargs["components"]["maturity_score"],
            kwargs["components"]["maturity_delta"],
        )

        await worker._run_cycle()

        event_bus.publish.assert_called_once()
        published_event = event_bus.publish.await_args.args[1]
        assert published_event.trigger_path == "arming_reacceleration_promotion"
        assert published_event.signal_stage_at_fire == "arming"
        assert published_event.tradeable_signal_lane == "developing_continuation"
        assert published_event.market_data_source == "dexscreener"

    async def test_arming_developing_continuation_fires_on_decisive_participation_reclaim(self):
        entry = make_entry(mint="hot-decisive-reclaim", pre_boost=0.0, cycle_count=118)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 900.0
        entry.t_watch_started = time.time() - 900.0
        entry.signal_stage = "arming"
        entry.tracking_liq_hold_streak = 42
        entry.tracking_liq_fade_streak = 0
        entry.tracking_lower_high_streak = 0
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"hot-decisive-reclaim": {}},
        )
        worker._compute_conviction_detailed = lambda e, _d: (64.0, {
            "liq_usd": 20_939.38,
            "liq_known": True,
            "price_change_m5": 8.31,
            "price_change_m1": 4.0268,
            "price_change_m15": 34.276,
            "volume_m5": 20_740.97,
            "volume_m15": 116_712.69,
            "volume_m30": 133_377.58,
            "volume_acceleration": 0.5331,
            "m5_buys": 1_560,
            "m5_sells": 222,
            "m5_buyers": 1_108,
            "m5_sellers": 306,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8387,
            "buyer_breadth_ratio": 0.7836,
            "new_buyers_ratio": 0.7103,
            "top_wallet_share_estimate": 0.2897,
            "momentum_score": 68.7074,
            "structure_score": 91.5928,
            "maturity_score": 55.7276,
            "maturity_delta": 0.0,
            "signal_profile": "developing_breakout",
            "maturity_phase": "ignition",
            "continuation_style": "broad_continuation",
            "conviction_model": "unified_maturity",
            "signal_stage": "arming",
            "pumpswap_grad_recommended_lane": "developing_continuation",
            "pumpswap_grad_recommended_stage": "confirmed",
            "pumpswap_grad_applied_stage": "arming",
            "pumpswap_grad_recommended_profile": "developing_breakout",
            "pumpswap_grad_should_fire": True,
            "pumpswap_grad_trigger_path": "arming_runner_promotion",
            "pumpswap_grad_hard_fire_veto": False,
            "pumpswap_grad_lane_scores": {
                "early_tradeable_spike": 69.998,
                "developing_continuation": 78.5846,
                "runner_continuation": 55.0764,
            },
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 89.1113,
            "shadow_archetype_scores": {
                "breakout": 74.4637,
                "developing_continuation": 89.1113,
                "mature_pullback": 61.7616,
            },
            "shadow_archetype_would_fire": True,
            "shadow_archetype_trigger": "persistence",
            "_market_data_source": "dexscreener",
        })
        worker._finalize_conviction_and_components = lambda **kwargs: (
            kwargs["conviction"],
            kwargs["components"],
            kwargs["components"]["maturity_score"],
            kwargs["components"]["maturity_delta"],
        )

        await worker._run_cycle()

        event_bus.publish.assert_called_once()
        published_event = event_bus.publish.await_args.args[1]
        assert published_event.trigger_path == "arming_decisive_participation_reclaim"
        assert published_event.signal_stage_at_fire == "arming"
        assert published_event.tradeable_signal_lane == "developing_continuation"
        assert published_event.market_data_source == "dexscreener"

    def test_decisive_participation_reclaim_requires_exceptional_breadth(self):
        entry = make_entry(mint="hot-weak-reclaim", pre_boost=0.0, cycle_count=118)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 1440.0
        entry.signal_stage = "arming"
        entry.tracking_liq_hold_streak = 42
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_decisive_pumpswap_participation_reclaim(
            entry=entry,
            components={
                "liq_usd": 21_500.0,
                "price_change_m5": 8.6,
                "price_change_m1": 2.4,
                "volume_m5": 19_000.0,
                "volume_m15": 94_000.0,
                "volume_acceleration": 0.54,
                "m5_buys": 1_120,
                "m5_buyers": 410,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.84,
                "buyer_breadth_ratio": 0.74,
                "momentum_score": 69.0,
                "structure_score": 90.0,
            },
        )

        assert passed is False
        assert context["gate_decisive_participation_reclaim"] is False

    def test_arming_developing_continuation_allows_early_broad_participation(self):
        entry = make_entry(mint="hot-early-broad", pre_boost=0.0, cycle_count=52)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "default_pumpswap_grad"
        entry.t_added = time.time() - 960.0
        entry.t_watch_started = time.time() - 960.0
        entry.signal_stage = "arming"
        entry.liq_usd_history = [23_928.26, 24_305.26]
        entry.tracking_peak_liq_usd = 24_305.26
        entry.tracking_liq_hold_streak = 30
        entry.tracking_liq_fade_streak = 0
        entry.tracking_lower_high_streak = 0
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_arming_promotion_gate(
            entry=entry,
            conviction=64.0,
            next_cycle_count=53,
            tradeable_direct_signal_context={
                "direct_signal_action": "demote_to_arming",
                "tradeable_signal_lane": "early_spike_tradeable",
            },
            components={
                "signal_stage": "arming",
                "continuation_style": "standard_continuation",
                "signal_profile": "developing_breakout",
                "liq_usd": 24_305.26,
                "price_change_m5": 10.35,
                "price_change_m1": 3.0546,
                "price_change_m15": 10.053,
                "volume_m5": 15_106.38,
                "volume_m15": 44_358.23,
                "volume_acceleration": 1.0217,
                "m5_buys": 671,
                "m5_sells": 134,
                "m5_buyers": 280,
                "m5_sellers": 51,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.8385,
                "buyer_breadth_ratio": 0.8459,
                "new_buyers_ratio": 0.4173,
                "top_wallet_share_estimate": 0.5827,
                "momentum_score": 69.0098,
                "structure_score": 91.3876,
                "maturity_score": 31.3751,
                "maturity_delta": 0.0,
                "shadow_archetype": "breakout",
                "shadow_archetype_scores": {
                    "breakout": 70.4621,
                    "developing_continuation": 66.9456,
                },
                "pumpswap_grad_should_fire": True,
                "pumpswap_grad_trigger_path": "arming_runner_promotion",
                "pumpswap_grad_recommended_lane": "developing_continuation",
            },
        )

        assert passed is True
        assert context["promotion_trigger_path"] == "arming_decisive_participation_reclaim"
        assert context["gate_decisive_participation_reclaim"] is True

    async def test_arming_dex_only_proxy_promotion_blocks_when_shared_model_does_not_align(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=6)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 300.0
        entry.signal_stage = "arming"
        entry.tracking_liq_build_streak = 1
        entry.tracking_volume_build_streak = 1
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (64.5, {
            "liq_usd": 29_500.0,
            "liq_known": True,
            "price_change_m5": 17.5,
            "price_change_m1": 1.6,
            "price_change_m15": 25.0,
            "volume_m5": 37_000.0,
            "volume_m15": 56_000.0,
            "volume_acceleration": 1.11,
            "m5_buys": 278,
            "m5_sells": 86,
            "m5_buyers": None,
            "m5_sellers": None,
            "buyer_identity_available": False,
            "buy_pressure_ratio": 0.781,
            "buyer_breadth_ratio": 0.0,
            "momentum_score": 63.0,
            "structure_score": 67.0,
            "maturity_score": 49.0,
            "maturity_delta": 2.6,
            "signal_profile": "arming",
            "maturity_phase": "developing",
            "continuation_style": "standard_continuation",
            "new_buyers_ratio": 0.0,
            "top_wallet_share_estimate": 0.0,
            "conviction_model": "unified_maturity",
            "signal_stage": "arming",
            "_market_data_source": "dexscreener",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    def test_tradeable_direct_signal_gate_demotes_extended_broad_continuation_without_runner_support(self):
        entry = make_entry(mint="hot-late-broad", pre_boost=0.0, cycle_count=6)
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 360.0
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_direct_signal_gate(
            entry=entry,
            conviction=68.5,
            components={
                "continuation_style": "broad_continuation",
                "signal_profile": "monitor",
                "liq_usd": 24_500.0,
                "volume_m5": 38_000.0,
                "volume_m15": 46_000.0,
                "volume_acceleration": 1.0,
                "m5_buys": 260,
                "m5_sells": 120,
                "m5_buyers": 180,
                "m5_sellers": 64,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.684,
                "buyer_breadth_ratio": 0.737,
                "momentum_score": 55.0,
                "structure_score": 61.0,
                "maturity_score": 57.0,
                "maturity_delta": 1.0,
                "price_change_m5": 52.0,
                "price_change_m1": 0.4,
                "new_buyers_ratio": 0.69,
                "top_wallet_share_estimate": 0.19,
            },
        )

        assert passed is False
        assert context["direct_signal_action"] == "demote_to_arming"
        assert context["tradeable_signal_lane"] == "early_spike_tradeable"
        assert "price_change_m5" in context["tradeability_failures"]

def test_tradeable_direct_signal_gate_allows_early_spike_with_reclaim_and_fresh_buyers():
    entry = make_entry(mint="hot-early-spike", pre_boost=0.0, cycle_count=5)
    entry.source = "pump_grad"
    entry.source_detail = "no_watchlist_context"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.t_added = time.time() - 240.0
    entry.tracking_liq_build_streak = 1
    worker, *_ = make_worker(entries=[entry])

    passed, context = worker._passes_tradeable_direct_signal_gate(
        entry=entry,
        conviction=71.0,
        components={
            "continuation_style": "standard_continuation",
            "signal_profile": "monitor",
            "liq_usd": 34_000.0,
            "volume_m5": 54_000.0,
            "volume_m15": 71_000.0,
            "volume_acceleration": 1.35,
            "m5_buys": 310,
            "m5_sells": 112,
            "m5_buyers": 228,
            "m5_sellers": 70,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.735,
            "buyer_breadth_ratio": 0.765,
            "momentum_score": 64.0,
            "structure_score": 69.0,
            "maturity_score": 49.0,
            "maturity_delta": 2.5,
            "price_change_m5": 23.0,
            "price_change_m1": 3.1,
            "new_buyers_ratio": 0.84,
            "top_wallet_share_estimate": 0.13,
        },
    )

    assert passed is True
    assert context["tradeable_signal_lane"] == "early_spike_tradeable"
    assert context["direct_signal_action"] == "emit"

def test_pre_spike_fast_pumpswap_gate_allows_strong_low_maturity_momentum():
    entry = make_entry(mint="hot-pre-spike", pre_boost=0.0, cycle_count=6)
    entry.source = "pump_grad"
    entry.source_detail = "default_pumpswap_grad"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.t_added = time.time() - 420.0
    entry.signal_stage = "arming"
    entry.tracking_liq_hold_streak = 12
    worker, *_ = make_worker(entries=[entry])

    passed, context = worker._passes_pre_spike_fast_pumpswap_gate(
        entry=entry,
        conviction=64.0,
        components={
            "continuation_style": "standard_continuation",
            "signal_profile": "developing_breakout",
            "liq_usd": 27_054.38,
            "volume_m5": 17_636.85,
            "volume_m15": 52_694.92,
            "volume_acceleration": 1.0041,
            "m5_buys": 1198,
            "m5_sells": 163,
            "m5_buyers": 323,
            "m5_sellers": 125,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.8165,
            "buyer_breadth_ratio": 0.721,
            "momentum_score": 66.2367,
            "structure_score": 92.8229,
            "maturity_score": 27.8189,
            "maturity_delta": 2.6355,
            "price_change_m5": 17.572,
            "price_change_m1": 3.9238,
            "price_change_m15": 7.062,
            "new_buyers_ratio": 0.5226,
            "top_wallet_share_estimate": 0.4774,
            "pumpswap_grad_recommended_stage": "confirmed",
            "pumpswap_grad_recommended_lane": "developing_continuation",
            "pumpswap_grad_recommended_profile": "developing_breakout",
            "pumpswap_grad_should_fire": True,
            "shadow_archetype": "breakout",
            "shadow_archetype_score": 80.2412,
            "shadow_archetype_scores": {
                "breakout": 80.2412,
                "developing_continuation": 67.3171,
                "mature_pullback": 44.4821,
            },
            "shadow_archetype_would_fire": True,
            "shadow_archetype_trigger": "direct",
        },
    )

    assert passed is True
    assert context["tradeable_signal_lane"] == "pre_spike_fast_momentum"
    assert context["direct_signal_action"] == "emit"


def test_pre_spike_fast_pumpswap_gate_rejects_weak_post_spike_reclaim():
    entry = make_entry(mint="hot-post-spike-weak", pre_boost=0.0, cycle_count=8)
    entry.source = "pump_grad"
    entry.source_detail = "default_pumpswap_grad"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.t_added = time.time() - 720.0
    entry.signal_stage = "arming"
    entry.tracking_liq_hold_streak = 4
    worker, *_ = make_worker(entries=[entry])

    passed, context = worker._passes_pre_spike_fast_pumpswap_gate(
        entry=entry,
        conviction=63.0,
        components={
            "continuation_style": "standard_continuation",
            "signal_profile": "developing_breakout",
            "liq_usd": 23_400.0,
            "volume_m5": 9_800.0,
            "volume_m15": 31_400.0,
            "volume_acceleration": 0.41,
            "m5_buys": 204,
            "m5_sells": 118,
            "m5_buyers": 109,
            "m5_sellers": 74,
            "buyer_identity_available": True,
            "buy_pressure_ratio": 0.6335,
            "buyer_breadth_ratio": 0.594,
            "momentum_score": 54.0,
            "structure_score": 63.0,
            "maturity_score": 36.0,
            "maturity_delta": 0.8,
            "price_change_m5": 8.6,
            "price_change_m1": 0.2,
            "price_change_m15": 41.5,
            "new_buyers_ratio": 0.31,
            "pumpswap_grad_recommended_stage": "confirmed",
            "pumpswap_grad_recommended_profile": "developing_breakout",
            "pumpswap_grad_should_fire": True,
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 68.0,
            "shadow_archetype_scores": {
                "breakout": 56.0,
                "developing_continuation": 68.0,
                "mature_pullback": 52.0,
            },
        },
    )

    assert passed is False
    assert "volume_acceleration" in context["pre_spike_fast_failures"]
    assert "price_change_m15" in context["pre_spike_fast_failures"]


def test_tradeable_direct_signal_gate_allows_pumpswap_second_leg_reclaim():
    entry = make_entry(mint="hot-second-leg", pre_boost=0.0, cycle_count=8)
    entry.source = "pump_grad"
    entry.source_detail = "default_pumpswap_grad"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.t_added = time.time() - 540.0
    entry.price_usd_history = [
        {"ts": time.time() - 80.0, "price_usd": 0.0000816},
        {"ts": time.time() - 40.0, "price_usd": 0.0001032},
    ]
    worker, *_ = make_worker(entries=[entry])

    passed, context = worker._passes_tradeable_direct_signal_gate(
        entry=entry,
        conviction=78.0,
        components={
            "continuation_style": "standard_continuation",
            "signal_profile": "early_sniper",
            "liq_usd": 26_952.44,
            "volume_m5": 64_835.19,
            "volume_m15": 64_835.19,
            "volume_acceleration": 0.0,
            "m5_buys": 652,
            "m5_sells": 610,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buyer_identity_available": False,
            "buy_pressure_ratio": 0.5906,
            "buyer_breadth_ratio": 0.0,
            "momentum_score": 35.35,
            "structure_score": 52.71,
            "maturity_score": 34.0,
            "maturity_delta": 0.0,
            "price_change_m5": 9.55,
            "price_change_m1": 30.54,
            "price_usd": 0.0001489,
        },
    )

    assert passed is True
    assert context["tradeable_signal_lane"] == "second_leg_reclaim"
    assert context["direct_trigger_path"] == "direct_second_leg_reclaim"


def test_tradeable_direct_signal_gate_allows_high_liq_second_leg_with_abs_volume():
    entry = make_entry(mint="hot-high-liq-second-leg", pre_boost=0.0, cycle_count=8)
    entry.source = "pump_grad"
    entry.source_detail = "default_pumpswap_grad"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.t_added = time.time() - 540.0
    entry.price_usd_history = [
        {"ts": time.time() - 80.0, "price_usd": 0.0006999},
        {"ts": time.time() - 40.0, "price_usd": 0.0007082},
    ]
    worker, *_ = make_worker(entries=[entry])

    passed, context = worker._passes_tradeable_direct_signal_gate(
        entry=entry,
        conviction=74.0,
        components={
            "continuation_style": "standard_continuation",
            "signal_profile": "arming",
            "liq_usd": 72_497.21,
            "volume_m5": 70_272.53,
            "volume_m15": 70_272.53,
            "volume_acceleration": 0.0,
            "m5_buys": 434,
            "m5_sells": 254,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buyer_identity_available": False,
            "buy_pressure_ratio": 0.6746,
            "buyer_breadth_ratio": 0.0,
            "momentum_score": 44.95,
            "structure_score": 51.43,
            "maturity_score": 41.55,
            "maturity_delta": 0.0,
            "price_change_m5": 5.78,
            "price_change_m1": 14.78,
            "price_usd": 0.0008034,
        },
    )

    assert passed is True
    assert context["tradeable_signal_lane"] == "second_leg_reclaim"
    assert context["gate_high_liquidity_second_leg"] is True


def test_second_leg_reclaim_promotion_gate_allows_current_tape_confirmation():
    entry = make_entry(mint="hot-second-leg-promotion", pre_boost=0.0, cycle_count=9)
    entry.source = "pump_grad"
    entry.source_detail = "default_pumpswap_grad"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.t_added = time.time() - 560.0
    entry.signal_stage = "arming"
    entry.price_usd_history = [
        {"ts": time.time() - 80.0, "price_usd": 0.0000816},
        {"ts": time.time() - 40.0, "price_usd": 0.0001032},
    ]
    worker, *_ = make_worker(entries=[entry])

    components = {
        "continuation_style": "standard_continuation",
        "signal_profile": "early_sniper",
        "liq_usd": 26_952.44,
        "volume_m5": 64_835.19,
        "volume_m15": 64_835.19,
        "volume_acceleration": 0.0,
        "m5_buys": 652,
        "m5_sells": 610,
        "m5_buyers": 0,
        "m5_sellers": 0,
        "buyer_identity_available": False,
        "buy_pressure_ratio": 0.5906,
        "buyer_breadth_ratio": 0.0,
        "momentum_score": 35.35,
        "structure_score": 52.71,
        "maturity_score": 34.0,
        "maturity_delta": 0.0,
        "price_change_m5": 9.55,
        "price_change_m1": 30.54,
        "price_usd": 0.0001489,
    }
    tradeable_pass, tradeable_context = worker._passes_tradeable_direct_signal_gate(
        entry=entry,
        conviction=78.0,
        components=components,
    )
    promotion_pass, promotion_context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=78.0,
        next_cycle_count=10,
        components=components,
        tradeable_direct_signal_context=tradeable_context,
    )

    assert tradeable_pass is True
    assert promotion_pass is True
    assert promotion_context["promotion_trigger_path"] == "arming_second_leg_reclaim_promotion"
    assert promotion_context["tradeable_signal_lane"] == "second_leg_reclaim"

    def test_tradeable_direct_signal_gate_allows_strong_runner_continuation(self):
        entry = make_entry(mint="hot-runner", pre_boost=0.0, cycle_count=8)
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 480.0
        entry.tracking_liq_build_streak = 2
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_direct_signal_gate(
            entry=entry,
            conviction=69.0,
            components={
                "continuation_style": "broad_sponsorship_continuation",
                "signal_profile": "monitor",
                "liq_usd": 58_000.0,
                "volume_m5": 128_000.0,
                "volume_m15": 170_000.0,
                "volume_acceleration": 1.6,
                "m5_buys": 980,
                "m5_sells": 370,
                "m5_buyers": 690,
                "m5_sellers": 210,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.726,
                "buyer_breadth_ratio": 0.767,
                "momentum_score": 70.0,
                "structure_score": 74.0,
                "maturity_score": 63.0,
                "maturity_delta": 4.0,
                "price_change_m5": 26.0,
                "price_change_m1": 2.4,
                "new_buyers_ratio": 0.81,
                "top_wallet_share_estimate": 0.12,
            },
        )

        assert passed is True
        assert context["tradeable_signal_lane"] == "runner_continuation"
        assert context["direct_signal_action"] == "emit"

    def test_tradeable_direct_signal_gate_allows_dex_only_proxy_early_spike(self):
        entry = make_entry(mint="hot-dex-only-spike", pre_boost=0.0, cycle_count=5)
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 240.0
        entry.tracking_liq_build_streak = 1
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_direct_signal_gate(
            entry=entry,
            conviction=66.5,
            components={
                "continuation_style": "standard_continuation",
                "signal_profile": "monitor",
                "liq_usd": 29_000.0,
                "volume_m5": 38_000.0,
                "volume_m15": 55_000.0,
                "volume_acceleration": 1.12,
                "m5_buys": 268,
                "m5_sells": 96,
                "m5_buyers": None,
                "m5_sellers": None,
                "buyer_identity_available": False,
                "buy_pressure_ratio": 0.774,
                "buyer_breadth_ratio": 0.0,
                "momentum_score": 61.0,
                "structure_score": 66.0,
                "maturity_score": 47.0,
                "maturity_delta": 2.2,
                "price_change_m5": 20.0,
                "price_change_m1": 1.7,
                "new_buyers_ratio": 0.0,
                "top_wallet_share_estimate": 0.0,
            },
        )

        assert passed is True
        assert context["tradeable_signal_lane"] == "dex_only_proxy_tradeable"
        assert context["direct_signal_action"] == "emit"

    def test_tradeable_direct_signal_gate_demotes_dex_only_spike_without_proxy_support(self):
        entry = make_entry(mint="hot-dex-only-weak", pre_boost=0.0, cycle_count=5)
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 240.0
        entry.tracking_liq_build_streak = 1
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_direct_signal_gate(
            entry=entry,
            conviction=68.0,
            components={
                "continuation_style": "standard_continuation",
                "signal_profile": "monitor",
                "liq_usd": 29_000.0,
                "volume_m5": 29_000.0,
                "volume_m15": 43_000.0,
                "volume_acceleration": 0.88,
                "m5_buys": 214,
                "m5_sells": 98,
                "m5_buyers": None,
                "m5_sellers": None,
                "buyer_identity_available": False,
                "buy_pressure_ratio": 0.714,
                "buyer_breadth_ratio": 0.0,
                "momentum_score": 59.0,
                "structure_score": 64.0,
                "maturity_score": 47.0,
                "maturity_delta": 2.2,
                "price_change_m5": 22.0,
                "price_change_m1": 1.3,
                "new_buyers_ratio": 0.0,
                "top_wallet_share_estimate": 0.0,
            },
        )

        assert passed is False
        assert context["direct_signal_action"] == "demote_to_arming"
        assert context["tradeable_signal_lane"] == "dex_only_proxy_tradeable"
        assert "proxy_volume_liquidity_ratio" in context["tradeability_failures"]

    def test_tradeable_direct_signal_gate_allows_runner_without_buyer_identity(self):
        entry = make_entry(mint="hot-dex-only-runner", pre_boost=0.0, cycle_count=7)
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 420.0
        entry.tracking_liq_build_streak = 2
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_direct_signal_gate(
            entry=entry,
            conviction=70.0,
            components={
                "continuation_style": "broad_continuation",
                "signal_profile": "monitor",
                "liq_usd": 44_000.0,
                "volume_m5": 86_000.0,
                "volume_m15": 121_000.0,
                "volume_acceleration": 1.32,
                "m5_buys": 420,
                "m5_sells": 168,
                "m5_buyers": None,
                "m5_sellers": None,
                "buyer_identity_available": False,
                "buy_pressure_ratio": 0.714,
                "buyer_breadth_ratio": 0.0,
                "momentum_score": 66.0,
                "structure_score": 68.0,
                "maturity_score": 59.0,
                "maturity_delta": 3.0,
                "price_change_m5": 24.0,
                "price_change_m1": 2.2,
                "new_buyers_ratio": 0.0,
                "top_wallet_share_estimate": 0.0,
            },
        )

        assert passed is True
        assert context["tradeable_signal_lane"] == "runner_continuation"
        assert context["direct_signal_action"] == "emit"

    def test_tradeable_direct_signal_gate_allows_developing_reacceleration_override(self):
        entry = make_entry(mint="hot-reaccel", pre_boost=0.0, cycle_count=11)
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 900.0
        entry.tracking_liq_build_streak = 1
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_tradeable_direct_signal_gate(
            entry=entry,
            conviction=67.0,
            components={
                "continuation_style": "standard_continuation",
                "signal_profile": "monitor",
                "liq_usd": 42_347.31,
                "volume_m5": 63_440.24,
                "volume_m15": 157_552.97,
                "volume_acceleration": 0.8524,
                "m5_buys": 918,
                "m5_sells": 117,
                "m5_buyers": 604,
                "m5_sellers": 102,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.8868,
                "buyer_breadth_ratio": 0.8455,
                "momentum_score": 70.0,
                "structure_score": 74.0,
                "maturity_score": 43.9048,
                "maturity_delta": 0.9,
                "price_change_m5": 19.138,
                "price_change_m1": 14.1368,
                "new_buyers_ratio": 0.89,
                "top_wallet_share_estimate": 0.10,
                "shadow_archetype": "developing_continuation",
                "shadow_archetype_score": 82.0,
                "shadow_archetype_scores": {
                    "breakout": 76.0,
                    "developing_continuation": 82.0,
                    "mature_pullback": 60.0,
                },
            },
        )

        assert passed is True
        assert context["tradeable_signal_lane"] == "developing_continuation"
        assert context["direct_signal_action"] == "emit"
        assert context["gate_reacceleration_override"] is True

@pytest.mark.asyncio
async def test_arming_pre_spike_fast_momentum_can_fire_before_maturity_floor():
    entry = make_entry(mint="hot-pre-spike-fire", pre_boost=0.0, cycle_count=7)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.t_added = time.time() - 540.0
    entry.t_watch_started = time.time() - 540.0
    entry.signal_stage = "arming"
    entry.tracking_liq_hold_streak = 14
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"hot-pre-spike-fire": {}},
    )
    worker._compute_conviction_detailed = lambda e, _d: (64.0, {
        "liq_usd": 27_054.38,
        "liq_known": True,
        "price_usd": 0.0001098,
        "price_change_m5": 17.572,
        "price_change_m1": 3.9238,
        "price_change_m15": 7.062,
        "volume_m5": 17_636.85,
        "volume_m15": 52_694.92,
        "volume_acceleration": 1.0041,
        "m5_buys": 1198,
        "m5_sells": 163,
        "m5_buyers": 323,
        "m5_sellers": 125,
        "buyer_identity_available": True,
        "buy_pressure_ratio": 0.8165,
        "buyer_breadth_ratio": 0.721,
        "momentum_score": 66.2367,
        "structure_score": 92.8229,
        "maturity_score": 27.8189,
        "maturity_delta": 2.6355,
        "signal_profile": "developing_breakout",
        "maturity_phase": "noise",
        "continuation_style": "standard_continuation",
        "new_buyers_ratio": 0.5226,
        "top_wallet_share_estimate": 0.4774,
        "conviction_model": "unified_maturity",
        "signal_stage": "arming",
        "pumpswap_grad_recommended_lane": "developing_continuation",
        "pumpswap_grad_recommended_stage": "confirmed",
        "pumpswap_grad_applied_stage": "arming",
        "pumpswap_grad_recommended_profile": "developing_breakout",
        "pumpswap_grad_should_fire": True,
        "shadow_archetype": "breakout",
        "shadow_archetype_score": 80.2412,
        "shadow_archetype_scores": {
            "breakout": 80.2412,
            "developing_continuation": 67.3171,
            "mature_pullback": 44.4821,
        },
        "shadow_archetype_would_fire": True,
        "shadow_archetype_trigger": "direct",
        "_market_data_source": "dexscreener",
    })

    tradeable_pass, tradeable_context = worker._passes_tradeable_direct_signal_gate(
        entry=entry,
        conviction=64.0,
        components=worker._compute_conviction_detailed(entry, {})[1],
    )
    promotion_pass, promotion_context = worker._passes_tradeable_arming_promotion_gate(
        entry=entry,
        conviction=64.0,
        next_cycle_count=entry.cycle_count + 1,
        components=worker._compute_conviction_detailed(entry, {})[1],
        tradeable_direct_signal_context=tradeable_context,
    )

    assert tradeable_pass is True
    assert tradeable_context["tradeable_signal_lane"] == "pre_spike_fast_momentum"
    assert promotion_pass is True
    assert promotion_context["promotion_trigger_path"] == "arming_pre_spike_fast_momentum"


@pytest.mark.asyncio
async def test_arming_pre_spike_fast_momentum_blocks_stale_concentrated_continuation_shape():
    entry = make_entry(mint="bad-pre-spike-fire", pre_boost=0.0, cycle_count=119)
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.t_added = time.time() - 1450.0
    entry.t_watch_started = time.time() - 1450.0
    entry.signal_stage = "arming"
    entry.tracking_liq_hold_streak = 3
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"bad-pre-spike-fire": {}},
    )
    worker._compute_conviction_detailed = lambda e, _d: (64.0, {
        "liq_usd": 24_995.1,
        "liq_known": True,
        "price_usd": 0.00009707,
        "price_change_m5": 17.641,
        "price_change_m1": 1.9412,
        "price_change_m15": 12.118,
        "volume_m5": 54_464.99,
        "volume_m15": 149_515.94,
        "volume_acceleration": 1.0928,
        "m5_buys": 1229,
        "m5_sells": 314,
        "m5_buyers": 280,
        "m5_sellers": 123,
        "buyer_identity_available": True,
        "buy_pressure_ratio": 0.7558,
        "buyer_breadth_ratio": 0.6948,
        "momentum_score": 60.6285,
        "structure_score": 87.5424,
        "maturity_score": 40.6476,
        "maturity_delta": -10.4058,
        "signal_profile": "developing_breakout",
        "maturity_phase": "developing",
        "continuation_style": "standard_continuation",
        "new_buyers_ratio": 0.2278,
        "top_wallet_share_estimate": 0.7722,
        "conviction_model": "unified_momentum_priority",
        "signal_stage": "arming",
        "pumpswap_grad_recommended_lane": "developing_continuation",
        "pumpswap_grad_recommended_stage": "confirmed",
        "pumpswap_grad_applied_stage": "arming",
        "pumpswap_grad_recommended_profile": "developing_breakout",
        "pumpswap_grad_should_fire": True,
        "shadow_archetype": "developing_continuation",
        "shadow_archetype_score": 70.2075,
        "shadow_archetype_scores": {
            "breakout": 67.4291,
            "developing_continuation": 70.2075,
            "mature_pullback": 53.8335,
        },
        "shadow_archetype_would_fire": False,
        "shadow_archetype_trigger": None,
        "_market_data_source": "dexscreener",
    })

    await worker._run_cycle()

    event_bus.publish.assert_not_called()

    async def test_direct_pumpswap_entries_are_scored_but_not_signaled_in_evaluation_only_mode(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=5)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (80.0, {
            "liq_usd": 80_000.0,
            "liq_known": True,
            "price_change_m5": 12.0,
            "price_change_m15": 20.0,
            "volume_m5": 45_000.0,
            "volume_m15": 90_000.0,
            "volume_m30": 130_000.0,
            "m5_buys": 120,
            "m5_sells": 25,
            "m5_buyers": 80,
            "m5_sellers": 16,
            "buy_pressure_ratio": 0.82,
            "buyer_breadth_ratio": 0.68,
            "momentum_score": 72.0,
            "structure_score": 70.0,
            "maturity_score": 66.0,
            "maturity_delta": 3.0,
            "signal_profile": "mature_continuation",
            "maturity_phase": "developing",
            "continuation_style": "broad_continuation",
            "source_detail": "direct_pool",
        })
        with patch("src.workers.hotlist_momentum_worker.logger.error") as log_error:
            await worker._run_cycle()
        event_bus.publish.assert_not_called()
        store.mark_expired.assert_not_called()
        store.update_conviction.assert_awaited()
        assert not any(
            call.args and call.args[0] == "hotlist_process_one_error"
            for call in log_error.call_args_list
        )

    async def test_direct_pool_signal_blocked_when_sellability_temporarily_unconfirmed(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=5)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        await worker._run_cycle()
        event_bus.publish.assert_not_called()
        store.mark_expired.assert_not_called()

    async def test_direct_pool_signal_blocked_and_expired_after_repeated_unsellable(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=5)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        entry.pool_base_token_account = "So11111111111111111111111111111111111111112"
        entry.pool_quote_token_account = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        entry.sellability_failures = 2
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        store.get.return_value = entry
        worker._check_direct_pool_sellability = AsyncMock(return_value={
            "status": "unsellable",
            "reason": "unsellable_zero_base",
            "base_reserve_raw": 0,
            "quote_reserve_raw": 1,
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()
        store.mark_expired.assert_called_once_with("hot1")

    def test_direct_pool_entry_expires_when_market_data_stays_stale(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=5)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool_lp_control_pending"
        entry.t_added = 1.0
        worker, *_ = make_worker()

        should_expire, context = worker._should_expire_stale_market_data(
            entry=entry,
            market_data={},
            now=181.0,
        )

        assert should_expire is True
        assert context["stale_market_has_cached_snapshot"] is False
        assert context["direct_pool_no_snapshot_expiry_seconds"] == 180.0

    def test_resolved_direct_pool_gets_small_safety_bonus(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=5)
        entry.source = "direct_pumpswap"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "direct_pool"
        worker, *_ = make_worker()

        conviction, components, _, _ = worker._finalize_conviction_and_components(
            entry=entry,
            conviction=60.0,
            components={
                "liq_usd": 32_000.0,
                "liq_known": True,
                "price_change_m5": 8.0,
                "price_change_m15": 16.0,
                "volume_m5": 12_000.0,
                "volume_m15": 24_000.0,
                "volume_m30": 40_000.0,
                "m5_buys": 110,
                "m5_sells": 30,
                "m5_buyers": 70,
                "m5_sellers": 14,
                "buy_pressure_ratio": 0.78,
                "buyer_breadth_ratio": 0.50,
                "momentum_score": 60.0,
                "structure_score": 62.0,
                "maturity_score": 58.0,
                "maturity_delta": 2.0,
                "maturity_phase": "developing",
                "signal_profile": "arming",
                "new_buyers_ratio": 0.70,
                "top_wallet_share_estimate": 0.20,
                "tradeability_score": 72.0,
            },
            next_cycle_count=6,
        )

        assert conviction == pytest.approx(63.0)
        assert components["pumpswap_direct_pool_resolved_safety_bonus"] == pytest.approx(3.0)

    async def test_allows_no_context_pumpswap_pump_grad_after_min_cycle_gate(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3)
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 24.0,
            "volume_m5": 5_000.0,
            "volume_m15": 7_500.0,
            "volume_acceleration": 2.0,
            "m5_buys": 20,
            "m5_sells": 5,
            "m5_buyers": 18,
            "m5_sellers": 4,
            "buy_pressure_ratio": 0.8,
            "buyer_breadth_ratio": 0.72,
            "momentum_score": 84.0,
            "maturity_score": 58.0,
            "maturity_delta": 10.0,
            "signal_profile": "early_sniper",
        })
        await worker._run_cycle()
        event_bus.publish.assert_called_once()

    async def test_blocks_pumpswap_signal_when_maturity_profile_is_only_monitor(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3)
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 10.0,
            "volume_m5": 5_000.0,
            "volume_m15": 7_500.0,
            "volume_acceleration": 1.4,
            "m5_buys": 20,
            "m5_sells": 5,
            "m5_buyers": 10,
            "m5_sellers": 4,
            "buy_pressure_ratio": 0.65,
            "buyer_breadth_ratio": 0.40,
            "momentum_score": 66.0,
            "maturity_score": 48.0,
            "maturity_delta": 2.0,
            "signal_profile": "monitor",
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_backfills_pool_address_from_market_data_before_signal(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3)
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {
            "pairs": [
                {
                    "pairAddress": "So11111111111111111111111111111111111111112",
                    "liquidity": {"usd": 25_000.0},
                }
            ],
        }})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 24.0,
            "volume_m5": 5_000.0,
            "volume_m15": 7_500.0,
            "volume_acceleration": 2.0,
            "m5_buys": 20,
            "m5_sells": 5,
            "m5_buyers": 18,
            "m5_sellers": 4,
            "buy_pressure_ratio": 0.8,
            "buyer_breadth_ratio": 0.72,
            "momentum_score": 84.0,
            "maturity_score": 58.0,
            "maturity_delta": 10.0,
            "signal_profile": "early_sniper",
        })

        await worker._run_cycle()

        store.update_pool_address.assert_awaited_once_with(
            "hot1",
            "So11111111111111111111111111111111111111112",
        )
        event = event_bus.publish.await_args.args[1]
        assert isinstance(event, TradeSignalEvent)
        assert event.pool_address == "So11111111111111111111111111111111111111112"

    async def test_allows_watchlist_backed_pump_grad_with_base_sample_gate(self):
        entry = make_entry(mint="hot1", pre_boost=0.10)
        entry.source_detail = "watchlist_backed"
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 30.0,
            "volume_m5": 1_200.0,
            "volume_m15": 1_800.0,
            "volume_acceleration": 2.0,
            "m5_buys": 10,
            "m5_sells": 0,
            "m5_buyers": 8,
            "m5_sellers": 0,
            "buy_pressure_ratio": 1.0,
            "buyer_breadth_ratio": 0.8,
            "momentum_score": 66.0,
            "structure_score": 61.0,
            "maturity_score": 55.0,
            "maturity_delta": 7.0,
            "signal_profile": "early_sniper",
        })
        await worker._run_cycle()
        event_bus.publish.assert_called_once()

    async def test_expires_on_trend_decline(self):
        entry = make_entry(mint="cold1", cycle_count=7, history=[80.0, 60.0, 40.0])
        worker, store, market, fallback, _ = make_worker(
            entries=[entry],
            market_data={"cold1": {}},
        )
        worker._compute_conviction_detailed = lambda e, _d: (30.0, {})
        await worker._run_cycle()
        store.mark_dormant.assert_called_with("cold1")

    async def test_colds_dormant_entry_after_timeout(self):
        entry = make_entry(mint="dorm1", cycle_count=20, history=[55.0, 52.0, 50.0])
        entry.status = HotlistStatus.DORMANT
        entry.t_dormant = 1000.0
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"dorm1": {}},
            dormant_cold_after_seconds=600.0,
        )
        worker._compute_conviction_detailed = lambda e, _d: (
            48.0,
            {
                "liq_usd": 14_000.0,
                "liq_known": True,
                "price_change_m5": 0.5,
                "price_change_m15": 1.2,
                "volume_m5": 2_000.0,
                "volume_m15": 6_000.0,
                "volume_acceleration": 0.5,
                "m5_buys": 25,
                "m5_sells": 22,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "buy_pressure_ratio": 0.53,
                "buyer_breadth_ratio": 0.53,
                "momentum_score": 44.0,
                "structure_score": 49.0,
                "maturity_score": 41.0,
                "maturity_delta": -1.0,
                "signal_stage": "screening",
                "signal_profile": "monitor",
                "maturity_phase": "developing",
                "conviction_model": "unified_maturity",
                "tradeability_score": 42.0,
            },
        )

        with patch("time.time", return_value=1701.0):
            await worker._run_cycle()

        store.mark_cold.assert_called_once_with("dorm1", "dormant_timeout")
        event_bus.publish.assert_not_called()

    async def test_colds_stale_raydium_direct_screening_entry(self):
        entry = make_entry(mint="raycold1", source="organic_raydium", cycle_count=89, history=[38.0, 39.0])
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source_detail = "organic_pool_clmm"
        entry.signal_stage = "screening"
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"raycold1": {}},
            raydium_direct_screening_max_cycles=90,
        )
        worker._compute_conviction_detailed = lambda e, _d: (
            41.0,
            {
                "liq_usd": 92_000.0,
                "liq_known": True,
                "price_change_m5": 1.0,
                "price_change_m15": 8.0,
                "volume_m5": 7_200.0,
                "volume_m15": 28_000.0,
                "volume_acceleration": 0.8,
                "m5_buys": 82,
                "m5_sells": 70,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "buy_pressure_ratio": 0.54,
                "buyer_breadth_ratio": 0.54,
                "momentum_score": 49.0,
                "structure_score": 56.0,
                "maturity_score": 36.0,
                "maturity_delta": 0.5,
                "signal_stage": "screening",
                "signal_profile": "monitor",
                "maturity_phase": "developing",
                "conviction_model": "unified_maturity",
                "tradeability_score": 58.0,
            },
        )

        await worker._run_cycle()

        store.mark_cold.assert_called_once_with("raycold1", "raydium_direct_screening_timeout")
        event_bus.publish.assert_not_called()

    async def test_marks_dead_flow_dormant_for_high_liquidity_flat_flow_across_mint_types(self):
        entry = make_entry(mint="flat1", cycle_count=8, history=[66.0, 67.0, 68.0])
        entry.source = "organic_raydium"
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.latest_maturity_score = 61.2
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"flat1": {}},
        )
        worker._compute_conviction_detailed = lambda e, _d: (
            69.2,
            {
                "liq_usd": 164_800.0,
                "liq_known": True,
                "price_change_m5": 0.286,
                "price_change_m15": 0.993,
                "volume_m5": 13_500.0,
                "volume_m15": 49_600.0,
                "volume_acceleration": 0.63,
                "m5_buys": 195,
                "m5_sells": 22,
                "m5_buyers": 186,
                "m5_sellers": 13,
                "buy_pressure_ratio": 0.913,
                "buyer_breadth_ratio": 0.857,
                "momentum_score": 63.0,
                "structure_score": 70.0,
                "maturity_score": 61.0,
                "maturity_delta": -0.0956,
                "signal_profile": "mature_continuation",
                "maturity_phase": "developing",
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.mark_dormant.assert_called_once_with("flat1")
        assert any(
            kwargs.get("lifecycle_state") == "screening"
            and str(kwargs.get("reason", "")) == "screening:dead_flow"
            for _, kwargs in store.set_lifecycle_state.await_args_list
        )
        event_bus.publish.assert_not_called()

    async def test_does_not_mark_dead_flow_when_broader_context_is_still_expanding(self):
        entry = make_entry(mint="alive1", cycle_count=8, history=[60.0, 61.0, 62.0])
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.latest_maturity_score = 60.3
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"alive1": {}},
        )
        worker._compute_conviction_detailed = lambda e, _d: (
            63.0,
            {
                "liq_usd": 27_000.0,
                "liq_known": True,
                "price_change_m5": 1.2,
                "price_change_m15": 43.0,
                "volume_m5": 20_500.0,
                "volume_m15": 97_900.0,
                "volume_acceleration": 0.63,
                "m5_buys": 611,
                "m5_sells": 138,
                "m5_buyers": 554,
                "m5_sellers": 107,
                "buy_pressure_ratio": 0.816,
                "buyer_breadth_ratio": 0.74,
                "momentum_score": 67.1,
                "structure_score": 58.9,
                "maturity_score": 60.3,
                "maturity_delta": 0.0,
                "signal_profile": "mature_continuation",
                "maturity_phase": "developing",
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.mark_dormant.assert_not_called()

    async def test_pumpswap_grad_goes_dormant_on_trend_reversal_without_min_watch_window(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=7,
            history=[80.0, 60.0, 40.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = 1000.0
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            20.0,
            {
                "liq_usd": 10_000.0,
                "liq_known": True,
                "volume_m15": 5_000.0,
                "m5_buys": 0,
                "m5_buyers": 0,
                "volume_m5": 0.0,
                "buyer_breadth_ratio": 0.0,
                "maturity_score": 20.0,
                "maturity_delta": -5.0,
            },
        )
        with patch("time.time", return_value=1200.0):
            await worker._run_cycle()
        store.mark_expired.assert_not_called()
        store.mark_dormant.assert_called_once_with("grad1")
        assert any(
            kwargs.get("lifecycle_state") == "screening"
            and str(kwargs.get("reason", "")).startswith("screening:trend_reversal:")
            for _, kwargs in store.set_lifecycle_state.await_args_list
        )

    async def test_pumpswap_grad_goes_dormant_on_trend_reversal_after_min_watch_window(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=7,
            history=[80.0, 60.0, 40.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = 1000.0
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            20.0,
            {
                "liq_usd": 10_000.0,
                "liq_known": True,
                "volume_m15": 5_000.0,
                "m5_buys": 0,
                "m5_buyers": 0,
                "volume_m5": 0.0,
                "buyer_breadth_ratio": 0.0,
                "maturity_score": 20.0,
                "maturity_delta": -5.0,
            },
        )
        with patch("time.time", return_value=5000.0):
            await worker._run_cycle()
        store.mark_dormant.assert_called_once_with("grad1")
        store.mark_expired.assert_not_called()

    async def test_reactivated_pumpswap_grad_can_go_dormant_without_min_watch_window(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=8,
            history=[80.0, 60.0, 40.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.status = HotlistStatus.ACTIVE
        entry.t_added = 1000.0
        entry.t_watch_started = 4900.0
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            20.0,
            {
                "liq_usd": 10_000.0,
                "liq_known": True,
                "volume_m15": 5_000.0,
                "m5_buys": 0,
                "m5_buyers": 0,
                "volume_m5": 0.0,
                "buyer_breadth_ratio": 0.0,
                "maturity_score": 20.0,
                "maturity_delta": -5.0,
            },
        )
        with patch("time.time", return_value=5000.0):
            await worker._run_cycle()
        store.mark_dormant.assert_called_once_with("grad1")
        store.mark_expired.assert_not_called()

    async def test_reactivated_pumpswap_grad_can_go_dormant_after_reactivation_watch_window_matures(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=8,
            history=[80.0, 60.0, 40.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.status = HotlistStatus.ACTIVE
        entry.t_added = 1000.0
        entry.t_watch_started = 1000.0
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            20.0,
            {
                "liq_usd": 10_000.0,
                "liq_known": True,
                "volume_m15": 5_000.0,
                "m5_buys": 0,
                "m5_buyers": 0,
                "volume_m5": 0.0,
                "buyer_breadth_ratio": 0.0,
                "maturity_score": 20.0,
                "maturity_delta": -5.0,
            },
        )
        with patch("time.time", return_value=5000.0):
            await worker._run_cycle()
        store.mark_dormant.assert_called_once_with("grad1")
        store.mark_expired.assert_not_called()

    async def test_pumpswap_grad_retains_arming_state_on_trend_reversal_when_flow_is_still_strong(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=8,
            history=[80.0, 60.0, 40.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            56.0,
            {
                "liq_usd": 28_700.0,
                "liq_known": True,
                "price_change_m5": 15.0,
                "volume_m5": 17_700.0,
                "volume_m15": 64_000.0,
                "volume_acceleration": 1.58,
                "m5_buys": 200,
                "m5_sells": 137,
                "m5_buyers": 117,
                "m5_sellers": 105,
                "buy_pressure_ratio": 0.65,
                "buyer_breadth_ratio": 0.45,
                "momentum_score": 52.0,
                "structure_score": 67.0,
                "maturity_score": 44.4,
                "maturity_delta": 0.0,
                "maturity_phase": "ignition",
                "signal_profile": "monitor",
                "is_mature": False,
                "new_buyers_ratio": 0.58,
                "top_wallet_share_estimate": 0.42,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.mark_dormant.assert_not_called()
        kwargs = store.update_conviction.await_args.kwargs
        assert kwargs["signal_stage"] == "arming"
        assert any(
            kwargs.get("lifecycle_state") == "armed"
            and str(kwargs.get("reason", "")).startswith("armed:")
            for _, kwargs in store.set_lifecycle_state.await_args_list
        )

    async def test_pumpswap_grad_does_not_go_dormant_with_live_market_keepalive(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=8,
            history=[80.0, 60.0, 40.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.price_usd_history = [{"ts": 1000.0, "price_usd": 1.00}]
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            44.0,
            {
                "liq_usd": 34_400.0,
                "liq_known": True,
                "price_usd": 1.10,
                "price_change_m5": 53.8,
                "price_change_m15": 176.7,
                "volume_m5": 72_400.0,
                "volume_m15": 204_300.0,
                "volume_acceleration": 1.08,
                "m5_buys": 434,
                "m5_sells": 231,
                "m5_buyers": 344,
                "m5_sellers": 65,
                "buy_pressure_ratio": 0.638,
                "buyer_breadth_ratio": 0.811,
                "momentum_score": 48.0,
                "structure_score": 56.0,
                "maturity_score": 73.0,
                "maturity_delta": 0.0,
                "signal_profile": "monitor",
                "maturity_phase": "developing",
                "conviction_model": "unified_maturity",
            },
        )

        with patch("time.time", return_value=1060.0):
            await worker._run_cycle()

        store.mark_dormant.assert_not_called()

    async def test_pumpswap_grad_does_not_go_dormant_with_high_liq_participation_cooldown(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=6,
            history=[52.7, 39.2, 33.1],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.signal_stage = "arming"
        entry.tracking_liq_hold_streak = 5
        entry.tracking_volume_build_streak = 1
        entry.tracking_buys_build_streak = 1
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            33.0,
            {
                "liq_usd": 40_551.7,
                "liq_known": True,
                "price_change_m1": -0.8,
                "price_change_m5": -2.0,
                "price_change_m15": 18.0,
                "volume_m5": 28_151.61,
                "volume_m15": 28_151.61,
                "volume_acceleration": 0.4,
                "m5_buys": 657,
                "m5_sells": 310,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "buyer_identity_available": False,
                "buy_pressure_ratio": 0.68,
                "buyer_breadth_ratio": 0.0,
                "tradeability_score": 86.5,
                "momentum_score": 55.7,
                "structure_score": 31.9,
                "maturity_score": 42.0,
                "maturity_delta": 0.0,
                "signal_profile": "monitor",
                "signal_stage": "arming",
                "maturity_phase": "ignition",
                "conviction_model": "unified_maturity",
            },
        )

        with patch("time.time", return_value=1060.0):
            await worker._run_cycle()

        store.mark_dormant.assert_not_called()

    async def test_pumpswap_grad_does_not_go_dormant_with_high_churn_breakout_observation(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=6,
            history=[54.0, 42.0, 34.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "default_pumpswap_grad"
        entry.signal_stage = "arming"
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            34.0,
            {
                "liq_usd": 33_200.0,
                "liq_known": True,
                "price_change_m1": 7.5,
                "price_change_m5": 85.0,
                "price_change_m15": 85.0,
                "volume_m5": 88_000.0,
                "volume_m15": 88_000.0,
                "volume_acceleration": 1.2,
                "m5_buys": 700,
                "m5_sells": 680,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "buyer_identity_available": False,
                "buy_pressure_ratio": 0.507,
                "buyer_breadth_ratio": 0.0,
                "tradeability_score": 82.0,
                "momentum_score": 62.0,
                "structure_score": 35.0,
                "maturity_score": 44.0,
                "maturity_delta": 0.0,
                "signal_profile": "monitor",
                "signal_stage": "arming",
                "maturity_phase": "ignition",
                "conviction_model": "unified_maturity",
            },
        )

        with patch("time.time", return_value=1060.0):
            await worker._run_cycle()

        store.mark_dormant.assert_not_called()

    async def test_pumpswap_grad_does_not_go_dormant_when_already_arming_with_survivor_tape(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=8,
            history=[80.0, 60.0, 40.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.signal_stage = "arming"
        entry.price_usd_history = [{"ts": 1000.0, "price_usd": 1.00}]
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            35.0,
            {
                "liq_usd": 18_200.0,
                "liq_known": True,
                "price_usd": 1.03,
                "price_change_m1": -0.3,
                "price_change_m5": 7.5,
                "price_change_m15": 31.0,
                "volume_m5": 14_800.0,
                "volume_m15": 57_200.0,
                "volume_acceleration": 0.58,
                "m5_buys": 181,
                "m5_sells": 94,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "buy_pressure_ratio": 0.61,
                "buyer_breadth_ratio": 0.40,
                "momentum_score": 47.0,
                "structure_score": 57.0,
                "maturity_score": 49.0,
                "maturity_delta": 0.0,
                "signal_profile": "monitor",
                "maturity_phase": "developing",
                "conviction_model": "unified_maturity",
            },
        )

        with patch("time.time", return_value=1060.0):
            await worker._run_cycle()

        store.mark_dormant.assert_not_called()

    async def test_pumpswap_grad_does_not_go_dormant_with_live_recovery_flow(self):
        entry = make_entry(
            mint="grad1",
            cycle_count=11,
            history=[82.0, 68.0, 52.0],
        )
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.t_added = time.time() - 300.0
        entry.tracking_liq_build_streak = 1
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            66.5,
            {
                "liq_usd": 28_500.0,
                "liq_known": True,
                "price_change_m1": 6.0,
                "price_change_m5": 58.0,
                "price_change_m15": 88.0,
                "volume_m5": 31_000.0,
                "volume_m15": 54_000.0,
                "volume_acceleration": 1.05,
                "m5_buys": 182,
                "m5_sells": 95,
                "m5_buyers": 102,
                "m5_sellers": 72,
                "buy_pressure_ratio": 0.657,
                "buyer_breadth_ratio": 0.586,
                "momentum_score": 49.0,
                "structure_score": 57.0,
                "maturity_score": 57.0,
                "maturity_delta": 0.0,
                "signal_profile": "monitor",
                "maturity_phase": "developing",
                "conviction_model": "unified_maturity",
            },
        )

        with patch("time.time", return_value=1060.0):
            await worker._run_cycle()

        store.mark_dormant.assert_not_called()

    async def test_dormant_pumpswap_grad_reactivates_on_late_continuation(self):
        entry = make_entry(mint="grad1", cycle_count=7, history=[20.0, 22.0, 25.0])
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.status = HotlistStatus.DORMANT
        entry.latest_maturity_score = 52.0
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            55.0,
            {
                "liq_usd": 35_000.0,
                "liq_known": True,
                "price_change_m5": 8.0,
                "volume_m5": 8_000.0,
                "volume_m15": 35_000.0,
                "volume_acceleration": 1.7,
                "m5_buys": 40,
                "m5_sells": 20,
                "m5_buyers": 28,
                "m5_sellers": 12,
                "buy_pressure_ratio": 0.62,
                "buyer_breadth_ratio": 0.46,
                "momentum_score": 62.0,
                "maturity_score": 58.0,
                "maturity_delta": 6.0,
                "signal_profile": "monitor",
                "maturity_phase": "ignition",
                "is_mature": False,
                "new_buyers_ratio": 0.62,
                "top_wallet_share_estimate": 0.38,
                "conviction_model": "unified_maturity",
            },
        )
        await worker._run_cycle()
        store.reactivate.assert_called_once_with("grad1")

    async def test_dormant_pumpswap_grad_reactivates_on_live_recovery_gate(self):
        entry = make_entry(mint="grad1", cycle_count=11, history=[18.0, 24.0, 28.0])
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.status = HotlistStatus.DORMANT
        entry.t_added = time.time() - 300.0
        entry.tracking_liq_build_streak = 1
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            66.0,
            {
                "liq_usd": 29_000.0,
                "liq_known": True,
                "price_change_m1": 4.5,
                "price_change_m5": 61.0,
                "volume_m5": 24_000.0,
                "volume_m15": 52_000.0,
                "volume_acceleration": 1.02,
                "m5_buys": 165,
                "m5_sells": 92,
                "m5_buyers": 94,
                "m5_sellers": 70,
                "buy_pressure_ratio": 0.642,
                "buyer_breadth_ratio": 0.573,
                "momentum_score": 48.0,
                "structure_score": 56.0,
                "maturity_score": 52.0,
                "maturity_delta": 0.0,
                "signal_profile": "monitor",
                "maturity_phase": "developing",
                "is_mature": False,
                "new_buyers_ratio": 0.67,
                "top_wallet_share_estimate": 0.33,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.reactivate.assert_called_once_with("grad1")

    async def test_dormant_pumpswap_grad_reactivates_on_momentum_arming_gate(self):
        entry = make_entry(mint="grad1", cycle_count=7, history=[20.0, 22.0, 25.0])
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.status = HotlistStatus.DORMANT
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            56.0,
            {
                "liq_usd": 29_000.0,
                "liq_known": True,
                "price_change_m5": 14.0,
                "volume_m5": 18_000.0,
                "volume_m15": 67_000.0,
                "volume_acceleration": 1.6,
                "m5_buys": 210,
                "m5_sells": 140,
                "m5_buyers": 130,
                "m5_sellers": 118,
                "buy_pressure_ratio": 0.64,
                "buyer_breadth_ratio": 0.46,
                "momentum_score": 53.0,
                "maturity_score": 44.5,
                "maturity_delta": 0.0,
                "maturity_phase": "ignition",
                "signal_profile": "monitor",
                "is_mature": False,
                "new_buyers_ratio": 0.59,
                "top_wallet_share_estimate": 0.41,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.reactivate.assert_called_once_with("grad1")

    async def test_dormant_pumpswap_grad_does_not_rearm_lifecycle_without_reactivation(self):
        entry = make_entry(mint="grad1", cycle_count=12, history=[48.0, 42.0, 39.0])
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source_detail = "no_watchlist_context"
        entry.status = HotlistStatus.DORMANT
        entry.signal_stage = "arming"
        entry.lifecycle_state = "screening"
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"grad1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            38.0,
            {
                "liq_usd": 21_000.0,
                "liq_known": True,
                "price_change_m5": -2.0,
                "price_change_m15": 4.0,
                "price_change_m1": -0.8,
                "volume_m5": 6_000.0,
                "volume_m15": 18_000.0,
                "volume_acceleration": 0.4,
                "m5_buys": 70,
                "m5_sells": 50,
                "m5_buyers": 55,
                "buy_pressure_ratio": 0.58,
                "buyer_breadth_ratio": 0.52,
                "momentum_score": 39.0,
                "structure_score": 49.0,
                "maturity_score": 44.0,
                "maturity_delta": -2.0,
                "signal_stage": "arming",
                "pumpswap_grad_recommended_lane": "early_tradeable_spike",
                "pumpswap_grad_recommended_stage": "screening",
                "pumpswap_grad_should_fire": False,
            },
        )

        await worker._run_cycle()

        store.reactivate.assert_not_called()
        assert not any(
            kwargs.get("lifecycle_state") == "armed"
            for _, kwargs in store.set_lifecycle_state.await_args_list
        )

    async def test_dormant_pumpswap_direct_pool_reactivates_on_participation_gate(self):
        entry = make_entry(mint="direct1", cycle_count=7, history=[20.0, 22.0, 25.0])
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source = "direct_pumpswap"
        entry.source_detail = "direct_pool_creator_controls_lp"
        entry.status = HotlistStatus.DORMANT
        worker, store, market, fallback, _ = make_worker(entries=[entry], market_data={"direct1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (
            58.0,
            {
                "liq_usd": 196_000.0,
                "liq_known": True,
                "price_change_m5": 3.2,
                "volume_m5": 114_000.0,
                "volume_m15": 621_000.0,
                "volume_acceleration": 1.6,
                "m5_buys": 355,
                "m5_sells": 251,
                "m5_buyers": 135,
                "m5_sellers": 31,
                "buy_pressure_ratio": 0.70,
                "buyer_breadth_ratio": 0.36,
                "momentum_score": 65.0,
                "structure_score": 56.0,
                "maturity_score": 76.0,
                "maturity_delta": 2.0,
                "maturity_phase": "mature",
                "signal_profile": "monitor",
                "is_mature": True,
                "new_buyers_ratio": 0.38,
                "top_signer_trade_share": 0.18,
                "top_wallet_share_estimate": 0.62,
                "unique_traders_m5": 135,
                "two_sided_signer_ratio": 0.05,
                "same_signer_flip_ratio": 0.02,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.reactivate.assert_called_once_with("direct1")

    async def test_expires_on_max_cycles(self):
        entry = make_entry(mint="old1", cycle_count=120)
        worker, store, market, fallback, _ = make_worker(
            entries=[entry],
            market_data={"old1": {}},
        )
        worker._compute_conviction_detailed = lambda e, _d: (50.0, {})
        await worker._run_cycle()
        store.mark_cold.assert_called_with("old1", "max_cycles_reached")

    async def test_calls_update_conviction_for_each_token(self):
        entries = [make_entry(mint="m1"), make_entry(mint="m2")]
        market_data = {"m1": {}, "m2": {}}
        worker, store, market, fallback, _ = make_worker(entries=entries, market_data=market_data)
        worker._compute_conviction_detailed = lambda e, _d: (50.0, {})
        await worker._run_cycle()
        assert store.update_conviction.call_count == 2

    async def test_low_liquidity_once_marks_suspect_and_retains_hotlist_token(self):
        entry = make_entry(mint="dead1", cycle_count=2)
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"dead1": {}},
        )
        store.evict_dead_token = AsyncMock()
        store.handle_dead_token_liquidity = AsyncMock(return_value=False)
        worker._compute_conviction_detailed = lambda e, _d: (
            40.0,
            {
                "liq_usd": 4_999.0,
                "liq_known": True,
                "volume_m5": 1_000.0,
                "volume_m15": 2_000.0,
                "m5_buys": 5,
                "m5_sells": 2,
                "m5_buyers": 4,
                "m5_sellers": 2,
                "buy_pressure_ratio": 0.71,
                "buyer_breadth_ratio": 0.57,
                "momentum_score": 40.0,
                "maturity_score": 35.0,
                "maturity_phase": "noise",
                "signal_profile": "monitor",
                "is_mature": False,
                "new_buyers_ratio": 0.4,
                "top_wallet_share_estimate": 0.5,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.handle_dead_token_liquidity.assert_awaited_once_with(
            "dead1",
            liquidity_usd=4_999.0,
            context="hotlist_momentum_refresh",
        )
        store.evict_dead_token.assert_not_awaited()
        store.update_conviction.assert_not_awaited()
        event_bus.publish.assert_not_called()

    async def test_zero_liquidity_once_marks_suspect_and_retains_hotlist_token(self):
        entry = make_entry(mint="dead0", cycle_count=2)
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"dead0": {}},
        )
        store.evict_dead_token = AsyncMock()
        store.handle_dead_token_liquidity = AsyncMock(return_value=False)
        worker._compute_conviction_detailed = lambda e, _d: (
            40.0,
            {
                "liq_usd": 0.0,
                "liq_known": True,
                "volume_m5": 0.0,
                "volume_m15": 2_000.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "buy_pressure_ratio": 0.0,
                "buyer_breadth_ratio": 0.0,
                "momentum_score": 0.0,
                "maturity_score": 0.0,
                "maturity_phase": "noise",
                "signal_profile": "monitor",
                "is_mature": False,
                "new_buyers_ratio": 0.0,
                "top_wallet_share_estimate": 1.0,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.handle_dead_token_liquidity.assert_awaited_once_with(
            "dead0",
            liquidity_usd=0.0,
            context="hotlist_momentum_refresh",
        )
        store.evict_dead_token.assert_not_awaited()
        store.update_conviction.assert_not_awaited()
        event_bus.publish.assert_not_called()

    async def test_repeated_low_liquidity_evicts_when_store_threshold_is_hit(self):
        entry = make_entry(mint="dead2", cycle_count=2)
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"dead2": {}},
        )
        store.evict_dead_token = AsyncMock()
        store.handle_dead_token_liquidity = AsyncMock(return_value=True)
        worker._compute_conviction_detailed = lambda e, _d: (
            40.0,
            {
                "liq_usd": 4_999.0,
                "liq_known": True,
                "volume_m5": 1_000.0,
                "volume_m15": 2_000.0,
                "m5_buys": 5,
                "m5_sells": 2,
                "m5_buyers": 4,
                "m5_sellers": 2,
                "buy_pressure_ratio": 0.71,
                "buyer_breadth_ratio": 0.57,
                "momentum_score": 40.0,
                "maturity_score": 35.0,
                "maturity_phase": "noise",
                "signal_profile": "monitor",
                "is_mature": False,
                "new_buyers_ratio": 0.4,
                "top_wallet_share_estimate": 0.5,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.handle_dead_token_liquidity.assert_awaited_once_with(
            "dead2",
            liquidity_usd=4_999.0,
            context="hotlist_momentum_refresh",
        )
        store.update_conviction.assert_not_awaited()
        event_bus.publish.assert_not_called()

    async def test_no_context_pumpswap_grad_gets_longer_dead_token_patience_window(self):
        entry = make_entry(mint="grad1", cycle_count=3)
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"grad1": {}},
        )
        store.handle_dead_token_liquidity = AsyncMock(return_value=False)
        worker._compute_conviction_detailed = lambda e, _d: (
            40.0,
            {
                "liq_usd": 4_999.0,
                "liq_known": True,
                "volume_m5": 1_000.0,
                "volume_m15": 2_000.0,
                "m5_buys": 5,
                "m5_sells": 2,
                "m5_buyers": 4,
                "m5_sellers": 2,
                "buy_pressure_ratio": 0.71,
                "buyer_breadth_ratio": 0.57,
                "momentum_score": 40.0,
                "maturity_score": 35.0,
                "maturity_phase": "noise",
                "signal_profile": "monitor",
                "is_mature": False,
                "new_buyers_ratio": 0.4,
                "top_wallet_share_estimate": 0.5,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.handle_dead_token_liquidity.assert_awaited_once_with(
            "grad1",
            liquidity_usd=4_999.0,
            context="hotlist_momentum_refresh",
        )
        store.update_conviction.assert_not_awaited()
        event_bus.publish.assert_not_called()

    async def test_keeps_hotlist_token_when_liquidity_is_5000(self):
        entry = make_entry(mint="alive1", cycle_count=2)
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"alive1": {}},
        )
        store.evict_dead_token = AsyncMock()
        store.handle_dead_token_liquidity = AsyncMock(return_value=False)
        worker._compute_conviction_detailed = lambda e, _d: (
            40.0,
            {
                "liq_usd": 5_000.0,
                "liq_known": True,
                "volume_m5": 1_000.0,
                "volume_m15": 2_000.0,
                "m5_buys": 5,
                "m5_sells": 2,
                "m5_buyers": 4,
                "m5_sellers": 2,
                "buy_pressure_ratio": 0.71,
                "buyer_breadth_ratio": 0.57,
                "momentum_score": 40.0,
                "maturity_score": 35.0,
                "maturity_phase": "noise",
                "signal_profile": "monitor",
                "is_mature": False,
                "new_buyers_ratio": 0.4,
                "top_wallet_share_estimate": 0.5,
                "conviction_model": "unified_maturity",
            },
        )

        await worker._run_cycle()

        store.evict_dead_token.assert_not_awaited()
        store.update_conviction.assert_awaited_once()
        event_bus.publish.assert_not_called()

    async def test_signal_event_uses_computed_metrics_not_raw_fields(self):
        entry = make_entry(mint="hot1", pre_boost=0.20, cycle_count=2)
        entry.source_detail = "watchlist_backed"
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {"liq_usd": 0.0}})
        worker._compute_conviction_detailed = lambda e, _d: (90.0, {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 18.5,
            "volume_m5": 6_789.0,
            "volume_m15": 9_000.0,
            "volume_acceleration": 2.26,
            "m5_buys": 12,
            "m5_sells": 3,
            "m5_buyers": 8,
            "m5_sellers": 2,
            "buy_pressure_ratio": 0.81,
            "buyer_breadth_ratio": 0.47,
            "momentum_score": 62.0,
            "structure_score": 60.0,
            "maturity_score": 55.0,
            "maturity_delta": 6.0,
            "signal_profile": "early_sniper",
            "pre_floor_conviction": 71.25,
            "late_continuation_uplift": 4.75,
            "tradeability_uplift": 14.0,
            "mature_tradeability_uplift": 0.0,
        })
        await worker._run_cycle()
        published_event = event_bus.publish.call_args[0][1]
        assert published_event.pre_boost == 0.20
        assert published_event.liq_usd == 25_000.0
        assert published_event.price_change_m5 == 18.5
        assert published_event.volume_m5 == 6_789.0
        assert published_event.volume_m15 == 9_000.0
        assert published_event.volume_acceleration == 2.26
        assert published_event.m5_buys == 12
        assert published_event.m5_sells == 3
        assert published_event.m5_buyers == 8
        assert published_event.m5_sellers == 2
        assert published_event.buy_pressure_ratio == 0.81
        assert published_event.buyer_breadth_ratio == 0.47
        assert published_event.momentum_score > 0.0
        assert published_event.maturity_score > 0.0
        assert published_event.trigger_path == "threshold"
        assert published_event.pre_floor_conviction == 90.0
        assert published_event.current_tape_gate == "supportive"
        assert published_event.current_tape_failures == []
        assert published_event.late_continuation_uplift == 0.0
        assert published_event.tradeability_uplift == 0.0
        assert published_event.mature_tradeability_uplift == 0.0
        assert published_event.shadow_archetype in {
            "breakout",
            "developing_continuation",
            "mature_pullback",
        }
        assert published_event.shadow_archetype_score > 0.0
        assert isinstance(published_event.shadow_archetype_scores, dict)
        assert set(published_event.shadow_archetype_scores) == {
            "breakout",
            "developing_continuation",
            "mature_pullback",
        }
        assert published_event.cycle_count == 3

    async def test_uses_fallback_client_when_primary_market_fetch_fails(self):
        entry = make_entry(mint="hot1", pre_boost=0.20)
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            fallback_data={"hot1": GOOD_DEX},
        )
        market.batch_get_token_data.side_effect = Exception("primary down")
        worker._compute_conviction_detailed = lambda e, _d: (50.0, {})
        await worker._run_cycle()
        fallback.batch_get_token_data.assert_called_once_with(["hot1"])

    async def test_priority_refresh_skips_cold_entries(self):
        entries = [make_entry(mint=f"m{i}", pre_boost=0.0, cycle_count=10) for i in range(8)]
        entries[0].latest_conviction = 72.0
        entries[1].latest_conviction = 71.0
        entries[2].latest_conviction = 70.0
        worker, store, market, fallback, _ = make_worker(entries=entries, market_data={})
        worker.priority_refresh_count = 2
        worker.background_refresh_count = 2
        worker.background_refresh_period = 2
        worker._compute_conviction_detailed = lambda e, _d: (10.0, {})
        await worker._run_cycle()
        refreshed_mints = market.batch_get_token_data.call_args[0][0]
        assert len(refreshed_mints) == 4
        assert "m0" in refreshed_mints and "m1" in refreshed_mints

    async def test_no_context_persistence_can_fire_below_global_threshold(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=1, history=[72.5])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (72.0, {
            "liq_usd": 30_000.0,
            "liq_known": True,
            "price_change_m5": 12.0,
            "volume_m5": 20_000.0,
            "volume_m15": 30_000.0,
            "volume_acceleration": 2.0,
            "m5_buys": 30,
            "m5_sells": 10,
            "m5_buyers": 20,
            "m5_sellers": 8,
            "buy_pressure_ratio": 0.7,
            "buyer_breadth_ratio": 0.5,
            "momentum_score": 82.0,
            "maturity_score": 55.0,
            "maturity_delta": 9.0,
            "maturity_phase": "developing",
            "signal_profile": "early_sniper",
            "scoring_mode": "no_context_pump_grad",
        })
        await worker._run_cycle()
        event_bus.publish.assert_not_called()

    async def test_no_context_persistence_can_fire_below_global_threshold_after_cycle_gate(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=5, history=[72.5])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (72.0, {
            "liq_usd": 30_000.0,
            "liq_known": True,
            "price_change_m5": 12.0,
            "volume_m5": 20_000.0,
            "volume_m15": 30_000.0,
            "volume_acceleration": 2.0,
            "m5_buys": 30,
            "m5_sells": 10,
            "m5_buyers": 20,
            "m5_sellers": 8,
            "buy_pressure_ratio": 0.7,
            "buyer_breadth_ratio": 0.5,
            "momentum_score": 82.0,
            "maturity_score": 55.0,
            "maturity_delta": 9.0,
            "maturity_phase": "developing",
            "signal_profile": "early_sniper",
            "scoring_mode": "no_context_pump_grad",
        })
        await worker._run_cycle()
        event_bus.publish.assert_called_once()

    async def test_no_context_persistence_blocks_monitor_ignition_names(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=5, history=[69.0])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (72.0, {
            "liq_usd": 30_000.0,
            "liq_known": True,
            "price_change_m5": 12.0,
            "volume_m5": 20_000.0,
            "volume_m15": 30_000.0,
            "volume_acceleration": 1.2,
            "m5_buys": 30,
            "m5_sells": 10,
            "m5_buyers": 20,
            "m5_sellers": 8,
            "buy_pressure_ratio": 0.7,
            "buyer_breadth_ratio": 0.5,
            "momentum_score": 72.0,
            "maturity_score": 55.0,
            "maturity_delta": 2.0,
            "maturity_phase": "ignition",
            "signal_profile": "monitor",
            "scoring_mode": "no_context_pump_grad",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_called()

    async def test_no_context_persistence_can_fire_early_once_maturity_is_strong_enough(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3, history=[72.5])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (72.0, {
            "liq_usd": 30_000.0,
            "liq_known": True,
            "price_change_m5": 12.0,
            "volume_m5": 20_000.0,
            "volume_m15": 30_000.0,
            "volume_acceleration": 2.0,
            "m5_buys": 30,
            "m5_sells": 10,
            "m5_buyers": 20,
            "m5_sellers": 8,
            "buy_pressure_ratio": 0.7,
            "buyer_breadth_ratio": 0.5,
            "momentum_score": 82.0,
            "maturity_score": 61.0,
            "maturity_delta": 9.0,
            "maturity_phase": "developing",
            "signal_profile": "mature_continuation",
            "scoring_mode": "no_context_pump_grad",
        })

        await worker._run_cycle()

        event_bus.publish.assert_called_once()

    def test_detects_ascending_m1_volume_persistence_on_closed_minute_buckets(self):
        worker, *_ = make_worker()
        buckets = [
            {"minute_start": 60, "volume_m5": 9_000.0},
            {"minute_start": 120, "volume_m5": 10_800.0},
            {"minute_start": 180, "volume_m5": 12_960.0},
        ]

        passes, context = worker._evaluate_ascending_m1_volume_persistence(
            components={},
            m1_volume_buckets=buckets,
            observed_at=241.0,
        )

        assert passes is True
        assert context["ascending_m1_volume_sequence"] == [9000.0, 10800.0, 12960.0]

    def test_rejects_ascending_m1_volume_persistence_when_minutes_are_not_consecutive(self):
        worker, *_ = make_worker()

        passes, _ = worker._evaluate_ascending_m1_volume_persistence(
            components={},
            m1_volume_buckets=[
                {"minute_start": 60, "volume_m5": 9_000.0},
                {"minute_start": 180, "volume_m5": 10_800.0},
                {"minute_start": 240, "volume_m5": 12_960.0},
            ],
            observed_at=301.0,
        )

        assert passes is False

    def test_detects_m1_volume_cliff_on_two_consecutive_closed_buckets(self):
        worker, *_ = make_worker()
        buckets = [
            {"minute_start": 60, "volume_m5": 10_000.0},
            {"minute_start": 120, "volume_m5": 12_000.0},
            {"minute_start": 180, "volume_m5": 1_100.0},
            {"minute_start": 240, "volume_m5": 900.0},
        ]

        passes, context = worker._detect_m1_volume_cliff(
            m1_volume_buckets=buckets,
            observed_at=301.0,
        )

        assert passes is True
        assert context["m1_volume_cliff"] is True
        assert context["m1_volume_cliff_sequence"] == [1100.0, 900.0]

    def test_rejects_m1_volume_cliff_when_baseline_peak_is_not_meaningful(self):
        worker, *_ = make_worker()
        buckets = [
            {"minute_start": 60, "volume_m5": 1_000.0},
            {"minute_start": 120, "volume_m5": 1_200.0},
            {"minute_start": 180, "volume_m5": 110.0},
            {"minute_start": 240, "volume_m5": 90.0},
        ]

        passes, context = worker._detect_m1_volume_cliff(
            m1_volume_buckets=buckets,
            observed_at=301.0,
        )

        assert passes is False
        assert context["m1_volume_cliff"] is False

    def test_build_m1_volume_buckets_uses_true_pumpswap_m1_volume(self):
        worker, *_ = make_worker()
        entry = make_entry()
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.m1_volume_buckets = [
            {"minute_start": 60, "volume_usd": 9_000.0, "true_m1": True},
            {"minute_start": 120, "volume_usd": 10_500.0, "true_m1": True},
        ]

        buckets = worker._build_m1_volume_buckets(
            entry=entry,
            observed_at=181.0,
            components={"volume_m1": 4_200.0, "_has_true_m1_volume": True},
        )

        assert buckets[-1]["minute_start"] == 180
        assert buckets[-1]["volume_usd"] == 4_200.0
        assert buckets[-1]["true_m1"] is True

    def test_build_m1_volume_buckets_does_not_fabricate_without_true_m1(self):
        worker, *_ = make_worker()
        entry = make_entry()
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.m1_volume_buckets = [
            {"minute_start": 60, "volume_usd": 9_000.0, "true_m1": True},
            {"minute_start": 120, "volume_usd": 10_500.0, "true_m1": True},
        ]

        buckets = worker._build_m1_volume_buckets(
            entry=entry,
            observed_at=181.0,
            components={"volume_m5": 25_000.0},
        )

        assert buckets == [
            {"minute_start": 60, "volume_usd": 9000.0, "true_m1": True},
            {"minute_start": 120, "volume_usd": 10500.0, "true_m1": True},
        ]

    def test_rejects_fast_track_when_participation_is_too_weak(self):
        worker, *_ = make_worker()
        entry = make_entry(mint="hot1", cycle_count=3, history=[67.5])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION

        passes = worker._passes_ascending_m1_volume_fast_track(
            entry=entry,
            conviction=69.0,
            ascending_m1_volume_persistence=True,
            components={
                "volume_m5": 20_000.0,
                "m5_buys": 70,
                "m5_buyers": 60,
                "buy_pressure_ratio": 0.68,
                "buyer_breadth_ratio": 0.52,
                "price_change_m5": 18.0,
            },
        )

        assert passes is False

    async def test_ascending_m1_volume_fast_track_can_fire_near_threshold_no_context_grad(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3, history=[66.5])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.m1_volume_buckets = [
            {"minute_start": 60, "volume_usd": 9_500.0, "true_m1": True},
            {"minute_start": 120, "volume_usd": 11_500.0, "true_m1": True},
            {"minute_start": 180, "volume_usd": 14_000.0, "true_m1": True},
        ]
        entry.cached_gecko_snapshot_updated_at = 241.0
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (68.5, {
            "liq_usd": 30_000.0,
            "liq_known": True,
            "price_change_m5": 18.0,
            "volume_m5": 20_000.0,
            "volume_m15": 30_000.0,
            "volume_acceleration": 1.5,
            "m5_buys": 120,
            "m5_sells": 30,
            "m5_buyers": 95,
            "m5_sellers": 20,
            "buy_pressure_ratio": 0.72,
            "buyer_breadth_ratio": 0.50,
            "momentum_score": 82.0,
            "structure_score": 62.0,
            "maturity_score": 55.0,
            "maturity_delta": 9.0,
            "maturity_phase": "developing",
            "signal_profile": "early_sniper",
            "scoring_mode": "no_context_pump_grad",
            "volume_m1": 17_500.0,
            "_has_true_m1_volume": True,
        })

        with patch("time.time", return_value=241.0):
            await worker._run_cycle()

        event_bus.publish.assert_called_once()
        published_event = event_bus.publish.await_args.args[1]
        assert published_event.trigger_path == "ascending_m1_volume_persistence"
        assert published_event.ascending_m1_volume_persistence is True
        assert published_event.ascending_m1_volume_fast_track is True

    async def test_early_breakout_can_fire_before_persistence_lag(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=48, history=[71.0, 72.0])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.m1_volume_buckets = [
            {"minute_start": 60, "volume_usd": 38_271.96, "true_m1": True},
            {"minute_start": 120, "volume_usd": 46_278.19, "true_m1": True},
            {"minute_start": 180, "volume_usd": 53_839.35, "true_m1": True},
        ]
        entry.cached_gecko_snapshot_updated_at = 241.0
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (73.0654, {
            "liq_usd": 37_696.37,
            "liq_known": True,
            "price_change_m5": 11.678,
            "price_change_m15": -9.079,
            "volume_m5": 13_552.04,
            "volume_m15": 120_053.24,
            "volume_m30": 497_737.73,
            "volume_acceleration": 0.3387,
            "m5_buys": 1235,
            "m5_sells": 197,
            "m5_buyers": 1180,
            "m5_sellers": 103,
            "buy_pressure_ratio": 0.8853,
            "buyer_breadth_ratio": 0.8240,
            "momentum_score": 70.0,
            "structure_score": 92.9195,
            "maturity_score": 74.0838,
            "maturity_delta": 0.5589,
            "maturity_phase": "developing",
            "signal_profile": "mature_continuation",
            "continuation_style": "standard_continuation",
            "is_mature": True,
            "new_buyers_ratio": 0.9555,
            "top_wallet_share_estimate": 0.0445,
            "conviction_model": "unified_maturity",
            "pre_floor_conviction": 73.0654,
            "tradeability_score": 100.0,
            "shadow_archetype": "breakout",
            "shadow_archetype_score": 78.5517,
            "shadow_archetype_scores": {
                "breakout": 78.5517,
                "developing_continuation": 78.2582,
                "mature_pullback": 68.6996,
            },
            "shadow_archetype_would_fire": True,
            "shadow_archetype_trigger": "direct",
            "volume_m1": 61_000.0,
            "_has_true_m1_volume": True,
        })
        worker._finalize_conviction_and_components = lambda **kwargs: (
            kwargs["conviction"],
            kwargs["components"],
            kwargs["components"]["maturity_score"],
            kwargs["components"]["maturity_delta"],
        )

        with patch("time.time", return_value=241.0):
            await worker._run_cycle()

        event_bus.publish.assert_called_once()
        published_event = event_bus.publish.await_args.args[1]
        assert published_event.trigger_path == "early_breakout"
        assert published_event.ascending_m1_volume_persistence is True

    async def test_fresh_early_breakout_can_fire_before_cycle_and_structure_gates(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=1, history=[70.5])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (72.5, {
            "liq_usd": 53_726.28,
            "liq_known": True,
            "price_change_m5": 327.423,
            "price_change_m15": 327.423,
            "volume_m5": 12_707.54,
            "volume_m15": 12_707.54,
            "volume_m30": 12_707.54,
            "volume_acceleration": 3.0,
            "m5_buys": 122,
            "m5_sells": 62,
            "m5_buyers": 88,
            "m5_sellers": 47,
            "buy_pressure_ratio": 0.6630,
            "buyer_breadth_ratio": 0.4783,
            "momentum_score": 75.9282,
            "structure_score": 35.2243,
            "maturity_score": 45.4098,
            "maturity_delta": 45.4098,
            "maturity_phase": "ignition",
            "signal_profile": "monitor",
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 71.0,
            "shadow_archetype_scores": {
                "breakout": 73.0,
                "developing_continuation": 74.0,
                "mature_pullback": 50.0,
            },
            "scoring_mode": "no_context_pump_grad",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_awaited()

    async def test_fresh_early_breakout_is_blocked_when_current_momentum_is_negative(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=1, history=[70.5])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (72.5, {
            "liq_usd": 53_726.28,
            "liq_known": True,
            "price_change_m1": -4.2,
            "price_change_m5": 14.0,
            "price_change_m15": 22.0,
            "volume_m5": 12_707.54,
            "volume_m15": 12_707.54,
            "volume_m30": 12_707.54,
            "volume_acceleration": 3.0,
            "m5_buys": 122,
            "m5_sells": 62,
            "m5_buyers": 88,
            "m5_sellers": 47,
            "buy_pressure_ratio": 0.6630,
            "buyer_breadth_ratio": 0.4783,
            "momentum_score": 75.9282,
            "structure_score": 62.0,
            "maturity_score": 55.0,
            "maturity_delta": 20.0,
            "maturity_phase": "developing",
            "signal_profile": "developing",
            "shadow_archetype": "breakout",
            "shadow_archetype_score": 82.0,
            "shadow_archetype_scores": {
                "breakout": 83.0,
                "developing_continuation": 74.0,
                "mature_pullback": 50.0,
            },
            "scoring_mode": "no_context_pump_grad",
        })

        await worker._run_cycle()

        event_bus.publish.assert_not_awaited()

    async def test_fresh_early_breakout_is_blocked_when_first_visible_snapshot_is_already_vertical(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=6, history=[71.0, 72.0])
        entry.source_detail = "default_pumpswap_grad"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        worker, *_ = make_worker(entries=[entry], market_data={"hot1": {}})

        passes, context = worker._passes_early_breakout_signal_gate(
            entry=entry,
            conviction=79.0488,
            next_cycle_count=6,
            components={
                "liq_usd": 21_899.71,
                "price_change_m5": 45.199,
                "price_change_m15": 45.199,
                "volume_m5": 18_589.09,
                "volume_m15": 18_589.09,
                "volume_acceleration": 3.0,
                "m5_buys": 146,
                "m5_sells": 48,
                "m5_buyers": 131,
                "m5_sellers": 17,
                "buy_pressure_ratio": 0.8056,
                "buyer_breadth_ratio": 0.8851,
                "momentum_score": 94.9258,
                "maturity_score": 50.4384,
                "shadow_archetype": "breakout",
                "shadow_archetype_score": 76.8964,
                "shadow_archetype_scores": {
                    "breakout": 76.8964,
                    "developing_continuation": 46.2258,
                    "mature_pullback": 44.1885,
                },
                "ascending_m1_volume_persistence": False,
                "buyer_identity_available": True,
            },
        )

        assert passes is False
        assert context["signal_strategy_fresh_breakout_passes"] is False
        assert "price_change_m5" in context["signal_strategy_fresh_breakout_failures"]
        assert "price_change_m15" in context["signal_strategy_fresh_breakout_failures"]

    async def test_extended_standard_continuation_is_blocked_when_persistence_would_fire_late(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=56, history=[69.5, 70.2])
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.m1_volume_buckets = [
            {"minute_start": 60, "volume_m5": 15_916.49},
            {"minute_start": 120, "volume_m5": 25_407.17},
            {"minute_start": 180, "volume_m5": 29_037.12},
        ]
        entry.cached_gecko_snapshot_updated_at = 241.0
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": {}})
        worker._compute_conviction_detailed = lambda e, _d: (74.3406, {
            "liq_usd": 40_762.01,
            "liq_known": True,
            "price_change_m5": 31.181,
            "price_change_m15": 6.8,
            "volume_m5": 44_269.61,
            "volume_m15": 150_770.81,
            "volume_m30": 528_455.3,
            "volume_acceleration": 0.8809,
            "m5_buys": 3886,
            "m5_sells": 626,
            "m5_buyers": 3694,
            "m5_sellers": 285,
            "buy_pressure_ratio": 0.8881,
            "buyer_breadth_ratio": 0.8187,
            "momentum_score": 70.0,
            "structure_score": 83.1497,
            "maturity_score": 74.7912,
            "maturity_delta": 1.0275,
            "maturity_phase": "developing",
            "signal_profile": "mature_continuation",
            "continuation_style": "standard_continuation",
            "is_mature": True,
            "new_buyers_ratio": 0.9506,
            "top_wallet_share_estimate": 0.0494,
            "conviction_model": "unified_maturity",
            "pre_floor_conviction": 74.3406,
            "tradeability_score": 100.0,
            "shadow_archetype": "developing_continuation",
            "shadow_archetype_score": 76.0723,
            "shadow_archetype_scores": {
                "breakout": 71.4749,
                "developing_continuation": 76.0723,
                "mature_pullback": 68.1237,
            },
            "shadow_archetype_would_fire": True,
            "shadow_archetype_trigger": "persistence",
        })
        worker._finalize_conviction_and_components = lambda **kwargs: (
            kwargs["conviction"],
            kwargs["components"],
            kwargs["components"]["maturity_score"],
            kwargs["components"]["maturity_delta"],
        )

        with patch("time.time", return_value=241.0):
            await worker._run_cycle()

        event_bus.publish.assert_not_awaited()

    async def test_run_cycle_reuses_fresh_cached_snapshot_without_gecko_fetch(self):
        entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3)
        entry.cached_gecko_snapshot = {
            "liq_usd": 25_000.0,
            "liq_known": True,
            "price_change_m5": 30.0,
            "price_change_m15": 35.0,
            "m5_buys": 30,
            "m5_sells": 10,
            "m5_buyers": 18,
            "m5_sellers": 6,
            "volume_m5": 8_000.0,
            "volume_m15": 18_000.0,
            "volume_m30": 30_000.0,
        }
        entry.cached_gecko_snapshot_updated_at = time.time()
        worker, store, market, fallback, event_bus = make_worker(entries=[entry], market_data={"hot1": GOOD_DEX})

        await worker._run_cycle()

        market.batch_get_token_data.assert_not_awaited()

    async def test_run_cycle_skips_blank_cached_snapshot_without_poisoning_hotlist(self):
        entry = make_entry(mint="rayblank", pre_boost=0.0, cycle_count=1)
        entry.trade_venue = TradeVenue.RAYDIUM
        entry.detection_mode = DetectionMode.DIRECT_POOL
        entry.source = "organic_raydium"
        entry.source_detail = "organic_pool_clmm"
        entry.t_added = time.time() - 30.0
        entry.cached_gecko_snapshot = {
            "liq_usd": 0.0,
            "liq_known": True,
            "price_usd": 0.0,
            "volume_m5": 0.0,
            "volume_m15": 0.0,
            "m5_buys": 0,
            "m5_sells": 0,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "pairs": [],
            "_market_unavailable_fields": [
                "volume_m5",
                "volume_m15",
                "m5_buys",
                "m5_sells",
                "m5_buyers",
                "m5_sellers",
            ],
        }
        entry.cached_gecko_snapshot_updated_at = time.time()
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"rayblank": {}},
        )

        await worker._run_cycle()

        store.update_conviction.assert_not_awaited()
        store.handle_dead_token_liquidity.assert_not_awaited()
        event_bus.publish.assert_not_called()

    async def test_run_cycle_skips_blank_cached_snapshot_for_pumpswap_grad_without_poisoning_hotlist(self):
        entry = make_entry(mint="pumpblank", pre_boost=0.0, cycle_count=1)
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.source = "pump_grad"
        entry.source_detail = "default_pumpswap_grad"
        entry.t_added = time.time() - 30.0
        entry.cached_gecko_snapshot = {
            "liq_usd": 0.0,
            "liq_known": True,
            "price_usd": 0.0,
            "volume_m5": 0.0,
            "volume_m15": 0.0,
            "m5_buys": 0,
            "m5_sells": 0,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "pairs": [],
            "_market_unavailable_fields": [
                "volume_m5",
                "volume_m15",
                "m5_buys",
                "m5_sells",
                "m5_buyers",
                "m5_sellers",
            ],
        }
        entry.cached_gecko_snapshot_updated_at = time.time()
        worker, store, market, fallback, event_bus = make_worker(
            entries=[entry],
            market_data={"pumpblank": {}},
        )

        await worker._run_cycle()

        store.update_conviction.assert_not_awaited()
        store.handle_dead_token_liquidity.assert_not_awaited()
        event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_dormant_pumpswap_grad_reactivates_on_dominant_live_market():
    entry = make_entry(mint="grad_dominant", cycle_count=28, history=[18.0, 22.0, 19.0])
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    entry.source_detail = "default_pumpswap_grad"
    entry.status = HotlistStatus.DORMANT
    entry.t_added = time.time() - 900.0
    entry.tracking_liq_hold_streak = 2
    entry.tracking_volume_hold_streak = 1
    entry.tracking_buys_hold_streak = 1
    worker, store, market, fallback, _ = make_worker(
        entries=[entry],
        market_data={"grad_dominant": {}},
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        58.0,
        {
            "liq_usd": 261_000.0,
            "liq_known": True,
            "price_change_m1": -1.4,
            "price_change_m5": 124.0,
            "price_change_m15": 220.0,
            "volume_m5": 220_000.0,
            "volume_m15": 420_000.0,
            "volume_acceleration": 1.1,
            "m5_buys": 1_420,
            "m5_sells": 830,
            "m5_buyers": 920,
            "m5_sellers": 510,
            "buy_pressure_ratio": 0.631,
            "buyer_breadth_ratio": 0.643,
            "momentum_score": 62.0,
            "structure_score": 66.0,
            "maturity_score": 49.0,
            "maturity_delta": 2.0,
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "is_mature": False,
            "new_buyers_ratio": 0.70,
            "top_wallet_share_estimate": 0.34,
            "conviction_model": "unified_maturity",
        },
    )

    await worker._run_cycle()

    store.reactivate.assert_called_once_with("grad_dominant")


@pytest.mark.asyncio
async def test_raydium_direct_screening_timeout_retains_developing_buy_heavy_pool():
    entry = make_entry(mint="raykeep1", source="organic_raydium", cycle_count=89, history=[39.0, 41.0])
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "screening"
    entry.tracking_liq_hold_streak = 89
    entry.tracking_volume_hold_streak = 13
    entry.tracking_buys_hold_streak = 89
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"raykeep1": {}},
        raydium_direct_screening_max_cycles=90,
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        41.7,
        {
            "liq_usd": 52_886.75,
            "liq_known": True,
            "price_change_m5": 0.0,
            "price_change_m15": 8.0,
            "volume_m5": 1_247.98,
            "volume_m15": 1_247.98,
            "volume_acceleration": 0.8,
            "m5_buys": 17,
            "m5_sells": 0,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 1.0,
            "buyer_breadth_ratio": 1.0,
            "momentum_score": 29.4,
            "structure_score": 57.4,
            "maturity_score": 40.2,
            "maturity_delta": 0.5,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "conviction_model": "unified_maturity",
            "tradeability_score": 48.3,
        },
    )

    await worker._run_cycle()

    store.mark_cold.assert_not_called()
    event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_raydium_direct_screening_timeout_retains_sustained_real_volume_runner():
    entry = make_entry(
        mint="raykeep2",
        source="organic_raydium",
        cycle_count=89,
        history=[43.0, 46.0, 52.0, 58.0],
    )
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "screening"
    entry.tracking_liq_hold_streak = 3
    entry.tracking_volume_hold_streak = 2
    entry.tracking_buys_hold_streak = 2
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.latest_tradeability_score = 68.0
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"raykeep2": {}},
        raydium_direct_screening_max_cycles=90,
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        52.9,
        {
            "liq_usd": 76_972.0,
            "liq_known": True,
            "price_change_m5": -1.17,
            "price_change_m15": -1.88,
            "volume_m5": 6_032.0,
            "volume_m15": 22_078.0,
            "volume_m30": 45_459.0,
            "volume_acceleration": 0.9,
            "m5_buys": 104,
            "m5_sells": 71,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.594,
            "buyer_breadth_ratio": 0.594,
            "momentum_score": 58.0,
            "structure_score": 57.0,
            "maturity_score": 38.0,
            "maturity_delta": 0.5,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "conviction_model": "unified_maturity",
            "tradeability_score": 68.0,
        },
    )

    await worker._run_cycle()

    store.mark_cold.assert_not_called()
    event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_raydium_direct_screening_timeout_retains_quiet_high_liq_hold_runner():
    entry = make_entry(
        mint="raykeep_quiet",
        source="organic_raydium",
        cycle_count=89,
        history=[47.9, 51.4, 50.1, 48.6],
    )
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "screening"
    entry.tracking_liq_hold_streak = 89
    entry.tracking_volume_hold_streak = 1
    entry.tracking_buys_hold_streak = 88
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.latest_tradeability_score = 73.7
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"raykeep_quiet": {}},
        raydium_direct_screening_max_cycles=90,
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        48.4,
        {
            "liq_usd": 52_926.34,
            "liq_known": True,
            "price_change_m5": 0.0,
            "price_change_m15": 0.0,
            "volume_m5": 308.27,
            "volume_m15": 1_100.0,
            "volume_m30": 2_100.0,
            "volume_acceleration": 0.9,
            "m5_buys": 7,
            "m5_sells": 2,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.777,
            "buyer_breadth_ratio": 0.777,
            "momentum_score": 41.7,
            "structure_score": 86.4,
            "maturity_score": 34.6,
            "maturity_delta": 0.03,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "noise",
            "conviction_model": "unified_maturity",
            "tradeability_score": 73.7,
        },
    )

    await worker._run_cycle()

    store.mark_cold.assert_not_called()
    event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_raydium_direct_screening_timeout_retains_late_high_liq_participation_reclaim():
    entry = make_entry(
        mint="raykeep_reclaim",
        source="organic_raydium",
        cycle_count=90,
        history=[47.9, 51.4, 50.1, 48.6],
    )
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "screening"
    entry.tracking_liq_hold_streak = 90
    entry.tracking_volume_hold_streak = 1
    entry.tracking_buys_hold_streak = 89
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.latest_tradeability_score = 84.6
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"raykeep_reclaim": {}},
        raydium_direct_min_liq_usd=60_000.0,
        raydium_direct_screening_max_cycles=90,
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        40.3,
        {
            "liq_usd": 55_909.1,
            "liq_known": True,
            "price_change_m5": 0.4,
            "price_change_m15": 0.0,
            "volume_m5": 5_275.45,
            "volume_m15": 0.0,
            "volume_m30": 0.0,
            "volume_acceleration": 0.8,
            "m5_buys": 131,
            "m5_sells": 38,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.775,
            "buyer_breadth_ratio": 0.775,
            "momentum_score": 58.0,
            "structure_score": 44.9,
            "maturity_score": 27.7,
            "maturity_delta": 0.03,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "noise",
            "conviction_model": "unified_maturity",
            "tradeability_score": 69.1,
        },
    )

    await worker._run_cycle()

    store.mark_cold.assert_not_called()
    event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_raydium_direct_screening_timeout_retains_strong_recent_history_hold():
    entry = make_entry(
        mint="raykeep_history",
        source="organic_raydium",
        cycle_count=93,
        history=[47.9, 51.4, 50.1, 48.6],
    )
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "screening"
    entry.tracking_liq_hold_streak = 92
    entry.tracking_volume_hold_streak = 3
    entry.tracking_buys_hold_streak = 91
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.latest_tradeability_score = 60.0
    entry.liq_usd_history = [52_926.34, 56_249.62, 56_302.15, 56_252.47, 56_461.37]
    entry.volume_m5_history = [308.27, 5_728.64, 5_987.23, 5_275.45, 5_057.04]
    entry.m5_buys_history = [7, 146, 141, 131, 129]
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"raykeep_history": {}},
        raydium_direct_min_liq_usd=60_000.0,
        raydium_direct_screening_max_cycles=90,
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        36.4,
        {
            "liq_usd": 56_461.37,
            "liq_known": True,
            "price_change_m5": 1.2,
            "price_change_m15": 0.0,
            "volume_m5": 2_000.0,
            "volume_m15": 0.0,
            "volume_m30": 0.0,
            "volume_acceleration": 0.4,
            "m5_buys": 60,
            "m5_sells": 55,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.522,
            "buyer_breadth_ratio": 0.522,
            "momentum_score": 42.0,
            "structure_score": 36.0,
            "maturity_score": 27.8,
            "maturity_delta": 0.03,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "noise",
            "conviction_model": "unified_maturity",
            "tradeability_score": 60.0,
        },
    )

    await worker._run_cycle()

    store.mark_cold.assert_not_called()
    event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_raydium_direct_sustained_runner_bypasses_generic_max_cycles():
    entry = make_entry(
        mint="raykeep3",
        source="organic_raydium",
        cycle_count=119,
        history=[43.0, 46.0, 52.0, 58.0],
    )
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "screening"
    entry.tracking_liq_hold_streak = 4
    entry.tracking_volume_hold_streak = 3
    entry.tracking_buys_hold_streak = 3
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.latest_tradeability_score = 68.0
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"raykeep3": {}},
        raydium_direct_screening_max_cycles=90,
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        52.9,
        {
            "liq_usd": 76_972.0,
            "liq_known": True,
            "price_change_m5": -1.17,
            "price_change_m15": -1.88,
            "volume_m5": 6_032.0,
            "volume_m15": 22_078.0,
            "volume_m30": 45_459.0,
            "volume_acceleration": 0.9,
            "m5_buys": 104,
            "m5_sells": 71,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.594,
            "buyer_breadth_ratio": 0.594,
            "momentum_score": 58.0,
            "structure_score": 57.0,
            "maturity_score": 38.0,
            "maturity_delta": 0.5,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "conviction_model": "unified_maturity",
            "tradeability_score": 68.0,
        },
    )

    await worker._run_cycle()

    store.mark_cold.assert_not_called()
    event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_raydium_direct_armed_stage_survives_degraded_high_interest_refresh():
    entry = make_entry(mint="rayarmed1", source="organic_raydium", cycle_count=2, history=[60.0, 62.0])
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "arming"
    entry.tracking_liq_hold_streak = 2
    entry.tracking_volume_hold_streak = 2
    entry.tracking_buys_hold_streak = 2
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.latest_tradeability_score = 92.0
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"rayarmed1": {}},
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        52.9,
        {
            "liq_usd": 67_000.0,
            "liq_known": True,
            "price_change_m5": 1.5,
            "price_change_m15": 4.4,
            "volume_m5": 8_052.0,
            "volume_m15": 24_008.0,
            "volume_m30": 47_191.0,
            "volume_acceleration": 0.9,
            "m5_buys": 69,
            "m5_sells": 91,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.431,
            "buyer_breadth_ratio": 0.431,
            "momentum_score": 80.0,
            "structure_score": 49.7,
            "maturity_score": 32.8,
            "maturity_delta": 0.5,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "conviction_model": "unified_maturity",
            "tradeability_score": 92.0,
        },
    )

    await worker._run_cycle()

    assert store.update_conviction.await_args.kwargs["signal_stage"] == "arming"
    store.mark_cold.assert_not_called()
    event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_raydium_direct_screening_timeout_retains_live_high_liq_participation_watch():
    entry = make_entry(
        mint="raykeep_live_participation",
        source="organic_raydium",
        cycle_count=89,
        history=[33.0, 36.0, 39.0],
    )
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "screening"
    entry.tracking_liq_hold_streak = 89
    entry.tracking_volume_hold_streak = 1
    entry.tracking_buys_hold_streak = 1
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.latest_tradeability_score = 56.0
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"raykeep_live_participation": {}},
        raydium_direct_min_liq_usd=60_000.0,
        raydium_direct_screening_max_cycles=90,
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        39.0,
        {
            "liq_usd": 50_246.0,
            "liq_known": True,
            "price_change_m5": 1.71,
            "price_change_m15": 0.0,
            "volume_m5": 6_181.65,
            "volume_m15": 0.0,
            "volume_m30": 0.0,
            "volume_acceleration": 0.8,
            "m5_buys": 117,
            "m5_sells": 69,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.629,
            "buyer_breadth_ratio": 0.629,
            "momentum_score": 39.6,
            "structure_score": 52.5,
            "maturity_score": 26.1,
            "maturity_delta": 0.03,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "noise",
            "conviction_model": "unified_maturity",
            "tradeability_score": 56.1,
        },
    )

    await worker._run_cycle()

    store.mark_cold.assert_not_called()
    event_bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_raydium_direct_persistence_allows_early_high_liq_tradeable_runner():
    entry = make_entry(
        mint="rayearly",
        source="organic_raydium",
        cycle_count=2,
        history=[64.0, 67.0],
    )
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "arming"
    entry.t_added = time.time() - 85.0
    entry.tracking_liq_hold_streak = 2
    entry.tracking_volume_hold_streak = 1
    entry.tracking_buys_hold_streak = 1
    entry.tracking_liq_fade_streak = 0
    entry.tracking_lower_high_streak = 0
    entry.tracking_peak_liq_usd = 119_000.0
    entry.liq_usd_history = [118_200.0, 118_600.0]
    worker, *_ = make_worker(entries=[entry], market_data={"rayearly": {}})

    passed, context = worker._passes_raydium_direct_pool_persistence_gate(
        entry=entry,
        next_cycle_count=3,
        components={
            "liq_usd": 118_600.0,
            "liq_known": True,
            "price_change_m1": 1.1,
            "price_change_m5": 9.2,
            "price_change_m15": 10.6,
            "volume_m5": 59_500.0,
            "volume_m15": 68_400.0,
            "volume_acceleration": 1.0,
            "m5_buys": 95,
            "m5_sells": 22,
            "buy_pressure_ratio": 0.812,
            "buyer_breadth_ratio": 0.812,
            "momentum_score": 55.0,
            "maturity_score": 38.0,
        },
    )

    assert passed is True
    assert context["maturity_requirement"] == "raydium_direct_early_tradeable_runner"


@pytest.mark.asyncio
async def test_raydium_direct_screening_timeout_colds_weak_two_sided_pool():
    entry = make_entry(mint="raycold1", source="organic_raydium", cycle_count=89, history=[38.0, 39.0])
    entry.trade_venue = TradeVenue.RAYDIUM
    entry.detection_mode = DetectionMode.DIRECT_POOL
    entry.source_detail = "organic_pool_clmm"
    entry.signal_stage = "screening"
    entry.tracking_liq_hold_streak = 89
    worker, store, market, fallback, event_bus = make_worker(
        entries=[entry],
        market_data={"raycold1": {}},
        raydium_direct_screening_max_cycles=90,
    )
    worker._compute_conviction_detailed = lambda e, _d: (
        41.0,
        {
            "liq_usd": 92_000.0,
            "liq_known": True,
            "price_change_m5": 1.0,
            "price_change_m15": 8.0,
            "volume_m5": 7_200.0,
            "volume_m15": 28_000.0,
            "volume_acceleration": 0.8,
            "m5_buys": 82,
            "m5_sells": 70,
            "m5_buyers": 0,
            "m5_sellers": 0,
            "buy_pressure_ratio": 0.54,
            "buyer_breadth_ratio": 0.54,
            "momentum_score": 49.0,
            "structure_score": 56.0,
            "maturity_score": 36.0,
            "maturity_delta": 0.5,
            "signal_stage": "screening",
            "signal_profile": "monitor",
            "maturity_phase": "developing",
            "conviction_model": "unified_maturity",
            "tradeability_score": 58.0,
        },
    )

    await worker._run_cycle()

    store.mark_cold.assert_called_once_with("raycold1", "raydium_direct_screening_timeout")
    event_bus.publish.assert_not_called()


def test_early_breakout_gate_rejects_negative_local_m5_tape():
    entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=3, history=[70.8, 71.4])
    entry.source_detail = "default_pumpswap_grad"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    worker, *_ = make_worker(entries=[entry], market_data={"hot1": {}})

    passes, context = worker._passes_early_breakout_signal_gate(
        entry=entry,
        conviction=80.0,
        next_cycle_count=3,
        components={
            "liq_usd": 24_800.0,
            "price_change_m1": 1.8,
            "price_change_m5": -6.349,
            "price_change_m15": 12.0,
            "volume_m5": 46_500.0,
            "volume_m15": 52_000.0,
            "volume_acceleration": 2.1,
            "m5_buys": 420,
            "m5_sells": 72,
            "m5_buyers": 301,
            "m5_sellers": 61,
            "buy_pressure_ratio": 0.8537,
            "buyer_breadth_ratio": 0.8315,
            "momentum_score": 79.4,
            "maturity_score": 68.0,
            "shadow_archetype": "breakout",
            "shadow_archetype_score": 82.0,
            "shadow_archetype_scores": {
                "breakout": 82.0,
                "developing_continuation": 58.0,
                "mature_pullback": 46.0,
            },
            "ascending_m1_volume_persistence": True,
            "buyer_identity_available": True,
            "pumpswap_grad_recommended_lane": "early_tradeable_spike",
        },
    )

    assert passes is False
    assert "price_change_m5" in context["signal_strategy_failures"]


def test_early_breakout_gate_rejects_continuation_lane_overlap():
    entry = make_entry(mint="hot1", pre_boost=0.0, cycle_count=4, history=[70.9, 71.7])
    entry.source_detail = "default_pumpswap_grad"
    entry.trade_venue = TradeVenue.PUMPSWAP
    entry.detection_mode = DetectionMode.GRADUATION
    worker, *_ = make_worker(entries=[entry], market_data={"hot1": {}})

    passes, context = worker._passes_early_breakout_signal_gate(
        entry=entry,
        conviction=81.0,
        next_cycle_count=4,
        components={
            "liq_usd": 26_200.0,
            "price_change_m1": 2.4,
            "price_change_m5": 8.2,
            "price_change_m15": 10.5,
            "volume_m5": 49_200.0,
            "volume_m15": 58_700.0,
            "volume_acceleration": 2.3,
            "m5_buys": 410,
            "m5_sells": 69,
            "m5_buyers": 288,
            "m5_sellers": 54,
            "buy_pressure_ratio": 0.8559,
            "buyer_breadth_ratio": 0.8421,
            "momentum_score": 81.0,
            "maturity_score": 69.0,
            "shadow_archetype": "breakout",
            "shadow_archetype_score": 84.0,
            "shadow_archetype_scores": {
                "breakout": 84.0,
                "developing_continuation": 79.0,
                "mature_pullback": 50.0,
            },
            "ascending_m1_volume_persistence": True,
            "buyer_identity_available": True,
            "pumpswap_grad_recommended_lane": "developing_continuation",
        },
    )

    assert passes is False
    assert "pumpswap_grad_recommended_lane" in context["signal_strategy_failures"]


class TestStartStop:
    async def test_start_calls_run_cycle_then_sleeps(self):
        worker, store, market, fallback, _ = make_worker(entries=[])
        worker.interval_seconds = 0.01
        run_count = {"n": 0}

        async def counting_cycle():
            run_count["n"] += 1
            if run_count["n"] >= 2:
                worker._running = False

        worker._run_cycle = counting_cycle
        await worker.start()
        assert run_count["n"] >= 2

    async def test_stop_sets_running_false(self):
        worker, *_ = make_worker()
        worker._running = True
        await worker.stop()
        assert worker._running is False


class TestRefreshSelection:
    def test_select_entries_prioritizes_arming_without_expanding_budget(self):
        worker, *_ = make_worker(entries=[])
        worker.priority_refresh_count = 2
        worker.background_refresh_count = 2
        worker.arming_refresh_slots = 2

        confirmed = make_entry(mint="confirmed", cycle_count=10)
        confirmed.latest_conviction = 82.0
        confirmed.latest_tradeability_score = 84.0
        confirmed.signal_stage = "confirmed"

        arming = make_entry(mint="arming", cycle_count=8)
        arming.latest_conviction = 68.0
        arming.latest_tradeability_score = 74.0
        arming.signal_stage = "arming"

        screening_a = make_entry(mint="screening-a", cycle_count=6)
        screening_a.latest_conviction = 40.0
        screening_a.latest_tradeability_score = 42.0
        screening_a.signal_stage = "screening"

        screening_b = make_entry(mint="screening-b", cycle_count=6)
        screening_b.latest_conviction = 38.0
        screening_b.latest_tradeability_score = 39.0
        screening_b.signal_stage = "screening"

        screening_c = make_entry(mint="screening-c", cycle_count=6)
        screening_c.latest_conviction = 30.0
        screening_c.latest_tradeability_score = 31.0
        screening_c.signal_stage = "screening"

        selected = worker._select_entries_for_refresh(
            [screening_a, arming, screening_b, confirmed, screening_c]
        )

        assert len(selected) == 4
        assert {entry.mint for entry in selected} >= {"confirmed", "arming"}


    async def test_compute_conviction_treats_missing_buyer_identity_as_unavailable(self):
        entry = make_entry(mint="hot-dex-missing-buyers")
        worker, *_ = make_worker(entries=[entry])
        conviction, components = worker._compute_conviction_detailed(
            entry,
            {
                "liq_usd": 22_000.0,
                "liq_known": True,
                "price_change_m5": 14.0,
                "price_change_m15": 22.0,
                "volume_m5": 28_000.0,
                "volume_m15": 60_000.0,
                "volume_m30": 90_000.0,
                "m5_buys": 180,
                "m5_sells": 70,
                "_market_unavailable_fields": ["m5_buyers", "m5_sellers", "buyer_breadth_ratio"],
            },
        )

        assert conviction > 0.0
        assert components["buyer_identity_available"] is False
        assert components["m5_buyers"] is None
        assert components["buyer_breadth_ratio"] > 0.0

    def test_live_market_keepalive_allows_degraded_vendor_flow_without_buyer_identity(self):
        entry = make_entry(mint="hot-live-keepalive")
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 240.0
        worker, *_ = make_worker(entries=[entry])

        passed = worker._passes_pumpswap_grad_live_market_keepalive(
            entry=entry,
            components={
                "liq_usd": 19_800.0,
                "volume_m5": 24_500.0,
                "volume_m15": 24_500.0,
                "volume_acceleration": 0.94,
                "m5_buys": 758,
                "m5_buyers": None,
                "buyer_identity_available": False,
                "buy_pressure_ratio": 0.718,
                "buyer_breadth_ratio": 0.0,
                "price_change_m5": 44.31,
                "price_change_m1": 5.78,
            },
        )

        assert passed is True

    def test_tradeable_window_keepalive_allows_degraded_vendor_flow_without_identity(self):
        entry = make_entry(mint="hot-tradeable-window")
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 480.0
        worker, *_ = make_worker(entries=[entry])

        passed = worker._passes_pumpswap_grad_tradeable_window_keepalive(
            entry=entry,
            components={
                "liq_usd": 19_300.0,
                "volume_m5": 33_985.0,
                "m5_buys": 407,
                "m5_sells": 309,
                "buy_pressure_ratio": 0.568,
                "price_change_m5": 20.31,
                "price_change_m1": 0.21,
            },
        )

        assert passed is True

    def test_strong_vendor_breakout_keepalive_allows_high_liq_high_volume_grad(self):
        entry = make_entry(mint="hot-strong-vendor-breakout")
        entry.source = "pump_grad"
        entry.source_detail = "no_watchlist_context"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 420.0
        worker, *_ = make_worker(entries=[entry])

        passed = worker._passes_pumpswap_grad_strong_vendor_breakout_keepalive(
            entry=entry,
            components={
                "liq_usd": 52_000.0,
                "volume_m5": 120_000.0,
                "volume_m15": 120_000.0,
                "m5_buys": 712,
                "m5_sells": 458,
                "buy_pressure_ratio": 0.608,
                "price_change_m5": 43.2,
                "price_change_m1": 9.4,
            },
        )

        assert passed is True

    def test_live_recovery_gate_does_not_require_buyer_identity_when_unavailable(self):
        entry = make_entry(mint="hot-live-recovery")
        entry.source = "pump_grad"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 300.0
        entry.latest_conviction = 65.0
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=66.0,
            components={
                "continuation_style": "broad_continuation",
                "liq_usd": 21_000.0,
                "volume_m5": 26_000.0,
                "volume_m15": 45_000.0,
                "volume_acceleration": 1.1,
                "m5_buys": 150,
                "m5_buyers": 0,
                "buyer_identity_available": False,
                "buy_pressure_ratio": 0.69,
                "buyer_breadth_ratio": 0.0,
                "momentum_score": 46.0,
                "price_change_m5": 18.0,
                "price_change_m1": 1.2,
                "tradeability_score": 80.0,
                "structure_score": 60.0,
            },
        )

        assert passed is True
        assert context["gate_buyer_identity_available"] is False

    def test_live_recovery_gate_allows_sustained_participation_before_20k_liq(self):
        entry = make_entry(mint="hot-sustained-participation")
        entry.source = "pump_grad"
        entry.source_detail = "default_pumpswap_grad"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 420.0
        entry.latest_conviction = 75.0
        entry.tracking_liq_hold_streak = 11
        entry.tracking_liq_fade_streak = 0
        entry.tracking_lower_high_streak = 0
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=75.3182,
            components={
                "continuation_style": "standard_continuation",
                "signal_profile": "developing_breakout",
                "liq_usd": 19_132.09,
                "volume_m5": 40_860.14,
                "volume_m15": 56_212.26,
                "volume_acceleration": 2.1807,
                "m5_buys": 1_287,
                "m5_buyers": 980,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.8427,
                "buyer_breadth_ratio": 0.8604,
                "momentum_score": 86.8731,
                "structure_score": 77.4655,
                "price_change_m5": 28.71,
                "price_change_m1": 27.2277,
            },
        )

        assert passed is True
        assert context["gate_sustained_participation_flow"] is True
        assert "liq_usd" not in context["live_recovery_failures"]
        assert "building_vendor_flow" not in context["live_recovery_failures"]

    def test_live_recovery_gate_sustained_participation_requires_green_m1(self):
        entry = make_entry(mint="hot-sustained-participation-red")
        entry.source = "pump_grad"
        entry.source_detail = "default_pumpswap_grad"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 420.0
        entry.latest_conviction = 75.0
        entry.tracking_liq_hold_streak = 11
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=75.3182,
            components={
                "continuation_style": "standard_continuation",
                "signal_profile": "developing_breakout",
                "liq_usd": 19_132.09,
                "volume_m5": 40_860.14,
                "volume_m15": 56_212.26,
                "volume_acceleration": 2.1807,
                "m5_buys": 1_287,
                "m5_buyers": 980,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.8427,
                "buyer_breadth_ratio": 0.8604,
                "momentum_score": 86.8731,
                "structure_score": 77.4655,
                "price_change_m5": 28.71,
                "price_change_m1": -0.1,
            },
        )

        assert passed is False
        assert context["gate_sustained_participation_flow"] is False
        assert "liq_usd" in context["live_recovery_failures"]

    def test_live_recovery_gate_blocks_mature_continuation_profile(self):
        entry = make_entry(mint="hot-live-recovery-mature")
        entry.source = "pump_grad"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 300.0
        entry.latest_conviction = 69.0
        entry.tracking_liq_build_streak = 2
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=69.0,
            components={
                "continuation_style": "broad_continuation",
                "signal_profile": "mature_continuation",
                "liq_usd": 47_000.0,
                "volume_m5": 72_000.0,
                "volume_m15": 94_000.0,
                "volume_acceleration": 1.15,
                "m5_buys": 340,
                "m5_buyers": 248,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.714,
                "buyer_breadth_ratio": 0.742,
                "momentum_score": 61.0,
                "structure_score": 70.0,
                "price_change_m5": 22.0,
                "price_change_m1": 1.6,
            },
        )

        assert passed is False
        assert "mature_continuation_profile" in context["live_recovery_failures"]

    def test_live_recovery_gate_blocks_high_extension_without_runner_confirmation(self):
        entry = make_entry(mint="hot-live-recovery-extended")
        entry.source = "pump_grad"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 300.0
        entry.latest_conviction = 68.5
        entry.tracking_liq_build_streak = 1
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=68.5,
            components={
                "continuation_style": "broad_continuation",
                "signal_profile": "monitor",
                "liq_usd": 27_000.0,
                "volume_m5": 41_000.0,
                "volume_m15": 51_000.0,
                "volume_acceleration": 1.05,
                "m5_buys": 230,
                "m5_buyers": 170,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.691,
                "buyer_breadth_ratio": 0.708,
                "momentum_score": 57.0,
                "structure_score": 61.0,
                "price_change_m5": 48.0,
                "price_change_m1": 0.9,
            },
        )

        assert passed is False
        assert "high_extension_runner_confirmation" in context["live_recovery_failures"]

    def test_live_recovery_gate_allows_high_extension_with_runner_confirmation(self):
        entry = make_entry(mint="hot-live-recovery-runner")
        entry.source = "pump_grad"
        entry.trade_venue = TradeVenue.PUMPSWAP
        entry.detection_mode = DetectionMode.GRADUATION
        entry.t_added = time.time() - 300.0
        entry.latest_conviction = 72.0
        entry.tracking_liq_build_streak = 2
        worker, *_ = make_worker(entries=[entry])

        passed, context = worker._passes_pumpswap_grad_live_recovery_gate(
            entry=entry,
            conviction=72.0,
            components={
                "continuation_style": "broad_sponsorship_continuation",
                "signal_profile": "monitor",
                "liq_usd": 46_000.0,
                "volume_m5": 88_000.0,
                "volume_m15": 126_000.0,
                "volume_acceleration": 1.38,
                "m5_buys": 420,
                "m5_buyers": 302,
                "buyer_identity_available": True,
                "buy_pressure_ratio": 0.731,
                "buyer_breadth_ratio": 0.719,
                "momentum_score": 66.0,
                "structure_score": 69.0,
                "price_change_m5": 47.0,
                "price_change_m1": 2.1,
            },
        )

        assert passed is True
        assert "high_extension_runner_confirmation" not in context["live_recovery_failures"]
