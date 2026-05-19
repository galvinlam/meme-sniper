"""Unit tests for the Triton-driven AggressiveSpikeWorker."""

import time
from unittest.mock import AsyncMock

import pytest

from src.domain.events import NewPumpSwapPoolEvent
from src.domain.models import DetectionMode, SourcePlatform, TradeVenue
from src.watchers.pumpswap_watcher import WSOL_MINT
from src.workers.aggressive_spike_worker import AggressiveSpikeWorker


def make_worker():
    helius = AsyncMock()
    state_store = AsyncMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    event_bus.subscribe = AsyncMock()
    event_bus.unsubscribe = AsyncMock()
    return AggressiveSpikeWorker(
        wss_url="wss://triton.test",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        enabled=True,
        trigger_after_seconds=90.0,
        max_watch_seconds=300.0,
        below_open_skip_after_seconds=60.0,
        price_run_multiple=1.40,
        min_buy_pressure_ratio=0.55,
        min_unique_buyers=15,
        max_single_sell_pct=0.12,
        max_mc_to_liq=25.0,
        momentum_60s_ratio=1.02,
    )


def make_pool_event() -> NewPumpSwapPoolEvent:
    now = time.time() - 120.0
    return NewPumpSwapPoolEvent(
        mint="mint1",
        pool_address="pool1",
        creator="creator1",
        lp_mint="lp1",
        base_mint="mint1",
        quote_mint=WSOL_MINT,
        initial_sol_reserve=10_000.0,
        initial_token_reserve=50_000_000.0,
        token_decimals=6,
        quote_decimals=9,
        migration_timestamp=now,
        source_platform=SourcePlatform.PUMPFUN,
        trade_venue=TradeVenue.PUMPSWAP,
        detection_mode=DetectionMode.GRADUATION,
    )


class TestAggressiveSpikeWorker:
    @pytest.mark.asyncio
    async def test_new_pool_initializes_stream_monitor(self):
        worker = make_worker()
        event = make_pool_event()

        await worker._on_new_pool(event)

        state = worker._monitors["pool1"]
        assert state.mint == "mint1"
        assert state.pool_sol_at_open == 10_000.0
        assert state.current_token_reserve == 50_000_000.0
        assert state.migration_price_usd == pytest.approx(0.02)

    @pytest.mark.asyncio
    async def test_confirmed_spike_publishes_dedicated_signal(self):
        worker = make_worker()
        event = make_pool_event()
        await worker._on_new_pool(event)
        state = worker._monitors["pool1"]
        now = time.time()
        state.migration_timestamp = now - 120.0
        state.buy_volume_sol = 90.0
        state.sell_volume_sol = 20.0
        state.buyer_addresses = {f"buyer{i}" for i in range(14)}
        state.largest_single_sell_sol = 5.0
        state.spike_high_usd = 0.036
        state.pullback_low_usd = 0.024
        state.price_history.append((now - 70.0, 0.03))

        await worker._update_state(
            state,
            signature="sig1",
            signer="buyer14",
            sol_delta=10.0,
            current_sol_reserve=16_500.0,
            current_token_reserve=45_000_000.0,
            now_ts=now,
        )

        worker.event_bus.publish.assert_awaited_once()
        topic, signal = worker.event_bus.publish.await_args.args
        assert topic == "aggressive_spike_signal"
        assert signal.signal_lane == "aggressive_spike_stream"
        assert signal.source_detail == "aggressive_spike_stream"
        assert signal.phase == "TRIGGERED"
        assert signal.unique_buyer_count == 15

    @pytest.mark.asyncio
    async def test_below_open_after_warmup_skips_monitor(self):
        worker = make_worker()
        event = make_pool_event()
        await worker._on_new_pool(event)
        state = worker._monitors["pool1"]
        now = time.time()
        state.migration_timestamp = now - 70.0

        await worker._update_state(
            state,
            signature="sig2",
            signer="seller1",
            sol_delta=-5.0,
            current_sol_reserve=9_000.0,
            current_token_reserve=50_000_000.0,
            now_ts=now,
        )

        assert "pool1" not in worker._monitors
        worker.event_bus.publish.assert_not_awaited()
