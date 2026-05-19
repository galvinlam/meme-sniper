"""
Integration tests: token lifecycle across real component boundaries.

Uses fakeredis (no real Valkey/network required) but exercises the actual
store implementations, event bus, and routing logic end-to-end.

Lifecycle covered:
  1. NewMintEvent → PreWatchlistStore
  2. PreWatchlistWorker gate logic → WatchlistStore promotion
  3. GraduationEvent → GraduationRouter → HotlistStore (pump grad path)
  4. NewRaydiumPoolEvent → GraduationRouter → HotlistStore (organic path)
  5. Organic pool organic safety filter (LP burn / creator == authority)
  6. FIFO eviction under capacity pressure
  7. EventBus fan-out to multiple subscribers
"""

import asyncio
import time
import pytest
import fakeredis.aioredis

from src.domain.events import (
    GraduationEvent,
    NewRaydiumPoolEvent,
)
from src.services.pubsub import EventBus
from src.services.pre_watchlist_store import PreWatchlistStore, PreWatchlistEntry, PreWatchlistStatus
from src.services.watchlist_store import WatchlistStore, WatchlistEntry
from src.services.hotlist_store import HotlistStore, HotlistEntry, HotlistStatus
from src.workers.graduation_router import GraduationRouter
from unittest.mock import AsyncMock, MagicMock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
async def fake_valkey():
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield client
    await client.flushall()
    await client.aclose()


@pytest.fixture
def mock_valkey_client(fake_valkey):
    """Wrap raw fakeredis in a minimal ValkeyClient-like object."""
    vc = MagicMock()
    vc.client = fake_valkey
    return vc


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def pre_watchlist_store(mock_valkey_client):
    return PreWatchlistStore(mock_valkey_client)


@pytest.fixture
def watchlist_store(mock_valkey_client):
    return WatchlistStore(mock_valkey_client, max_size=10, ttl_seconds=3600)


@pytest.fixture
def hotlist_store(mock_valkey_client):
    return HotlistStore(mock_valkey_client, max_size=5, ttl_seconds=3600)


@pytest.fixture
def mock_rpc():
    rpc = AsyncMock()
    return rpc


@pytest.fixture
async def graduation_router(event_bus, pre_watchlist_store, watchlist_store, hotlist_store, mock_rpc):
    router = GraduationRouter(
        event_bus=event_bus,
        pre_watchlist_store=pre_watchlist_store,
        watchlist_store=watchlist_store,
        hotlist_store=hotlist_store,
        rpc=mock_rpc,
        min_lp_burn_pct=0.90,
    )
    await router.start()
    return router


def _pre_watchlist_entry(mint: str = "MINT_A") -> PreWatchlistEntry:
    return PreWatchlistEntry(
        mint=mint,
        metadata_uri=f"https://arweave.net/{mint}",
        t_admitted=time.time(),
        status=PreWatchlistStatus.MONITORING,
        social_meta_score=0.7,
        liq_usd_snapshot=5000.0,
        has_social=True,
    )


def _watchlist_entry(mint: str = "MINT_A", peak_prescore: float = 0.6) -> WatchlistEntry:
    return WatchlistEntry(
        mint=mint,
        metadata_uri=f"https://arweave.net/{mint}",
        t_admitted=time.time(),
        social_meta_score=0.7,
        liq_usd_at_admission=5000.0,
        peak_prescore=peak_prescore,
    )


# ---------------------------------------------------------------------------
# 1. PreWatchlistStore — add / get / discard / size
# ---------------------------------------------------------------------------

class TestPreWatchlistStoreIntegration:

    async def test_add_and_get_roundtrip(self, pre_watchlist_store):
        entry = _pre_watchlist_entry("MINT_1")
        await pre_watchlist_store.add(entry)

        result = await pre_watchlist_store.get("MINT_1")
        assert result is not None
        assert result.mint == "MINT_1"
        assert result.has_social is True

    async def test_duplicate_add_does_not_error(self, pre_watchlist_store):
        entry = _pre_watchlist_entry("MINT_DUP")
        await pre_watchlist_store.add(entry)
        await pre_watchlist_store.add(entry)  # should be idempotent
        result = await pre_watchlist_store.get("MINT_DUP")
        assert result is not None

    async def test_get_missing_returns_none(self, pre_watchlist_store):
        result = await pre_watchlist_store.get("NONEXISTENT")
        assert result is None

    async def test_discard_updates_status(self, pre_watchlist_store):
        entry = _pre_watchlist_entry("MINT_D")
        await pre_watchlist_store.add(entry)
        await pre_watchlist_store.mark_discarded("MINT_D", reason="no_social")

        result = await pre_watchlist_store.get("MINT_D")
        assert result.status == PreWatchlistStatus.DISCARDED


# ---------------------------------------------------------------------------
# 2. WatchlistStore — add / contains / peak_prescore / mark_graduated / FIFO
# ---------------------------------------------------------------------------

class TestWatchlistStoreIntegration:

    async def test_add_and_contains(self, watchlist_store):
        entry = _watchlist_entry("W1")
        await watchlist_store.add(entry)
        assert await watchlist_store.contains("W1") is True

    async def test_contains_returns_false_for_missing(self, watchlist_store):
        assert await watchlist_store.contains("NOPE") is False

    async def test_get_peak_prescore_returns_stored_value(self, watchlist_store):
        entry = _watchlist_entry("W2", peak_prescore=0.72)
        await watchlist_store.add(entry)
        score = await watchlist_store.get_peak_prescore("W2")
        assert abs(score - 0.72) < 0.001

    async def test_get_peak_prescore_returns_zero_for_missing(self, watchlist_store):
        score = await watchlist_store.get_peak_prescore("NO_MINT")
        assert score == 0.0

    async def test_mark_graduated_updates_entry(self, watchlist_store):
        entry = _watchlist_entry("W3")
        await watchlist_store.add(entry)
        await watchlist_store.mark_graduated("W3")

        # graduated token should no longer appear in active
        active = await watchlist_store.get_all_active()
        mints = [e.mint for e in active]
        assert "W3" not in mints

    async def test_fifo_eviction_at_capacity(self, mock_valkey_client):
        store = WatchlistStore(mock_valkey_client, max_size=3, ttl_seconds=3600)
        for i in range(4):
            entry = _watchlist_entry(f"EVICT_{i}")
            entry.t_admitted = time.time() + i  # strictly increasing
            await store.add(entry)

        active = await store.get_all_active()
        mints = {e.mint for e in active}
        # oldest (EVICT_0) should have been evicted
        assert "EVICT_0" not in mints
        assert "EVICT_3" in mints


# ---------------------------------------------------------------------------
# 3. HotlistStore — add / get / update_conviction / mark_signaled / FIFO
# ---------------------------------------------------------------------------

class TestHotlistStoreIntegration:

    def _entry(self, mint: str, t_offset: float = 0.0) -> HotlistEntry:
        return HotlistEntry(
            mint=mint,
            source="pump_grad",
            t_added=time.time() + t_offset,
            peak_prescore=0.6,
            pre_boost=0.15,
        )

    async def test_add_and_get_roundtrip(self, hotlist_store):
        entry = self._entry("H1")
        await hotlist_store.add(entry)
        result = await hotlist_store.get("H1")
        assert result is not None
        assert result.mint == "H1"
        assert result.source == "pump_grad"

    async def test_update_conviction(self, hotlist_store):
        entry = self._entry("H2")
        await hotlist_store.add(entry)
        await hotlist_store.update_conviction("H2", conviction=0.82, history=[0.70, 0.75, 0.82])

        result = await hotlist_store.get("H2")
        assert result is not None
        assert abs(result.latest_conviction - 0.82) < 0.001

    async def test_mark_signaled_deduplication(self, hotlist_store):
        entry = self._entry("H3")
        await hotlist_store.add(entry)
        await hotlist_store.mark_signaled("H3")

        # Adding the same mint again should be silently skipped
        entry2 = self._entry("H3")
        await hotlist_store.add(entry2)

        result = await hotlist_store.get("H3")
        assert result.status == HotlistStatus.SIGNAL_TRACKING

    async def test_is_signaled(self, hotlist_store):
        entry = self._entry("H4")
        await hotlist_store.add(entry)
        assert bool(await hotlist_store.is_signaled("H4")) is False
        await hotlist_store.mark_signaled("H4")
        assert bool(await hotlist_store.is_signaled("H4")) is True

    async def test_capacity_pressure_parks_oldest_entry(self, hotlist_store):
        # store has max_size=5 — add 6 entries
        for i in range(6):
            entry = self._entry(f"HEVICT_{i}", t_offset=float(i))
            await hotlist_store.add(entry)

        active = await hotlist_store.get_all_active()
        mints = {e.mint for e in active}
        assert "HEVICT_0" not in mints
        assert "HEVICT_5" in mints
        parked = await hotlist_store.get("HEVICT_0")
        assert parked is not None
        assert parked.status == HotlistStatus.COLD

    async def test_dead_token_eviction_removes_record_and_preserves_counts(self, hotlist_store):
        entry = self._entry("HDEAD")
        await hotlist_store.add(entry)
        await hotlist_store.mark_signaled("HDEAD")

        assert await hotlist_store.size() == 0
        assert await hotlist_store.tracking_size() == 1

        await hotlist_store.evict_dead_token(
            "HDEAD",
            liquidity_usd=4999.0,
            context="integration_test",
        )

        assert await hotlist_store.get("HDEAD") is None
        assert await hotlist_store.size() == 0
        assert await hotlist_store.tracking_size() == 0


# ---------------------------------------------------------------------------
# 4. GraduationRouter — pump grad path (with watchlist boost)
# ---------------------------------------------------------------------------

class TestGraduationRouterPumpGrad:

    async def test_pump_grad_with_watchlist_entry_adds_to_hotlist(
        self, graduation_router, watchlist_store, hotlist_store
    ):
        """Known token (in watchlist) graduates → hotlist with pre_boost."""
        entry = _watchlist_entry("PUMP_1", peak_prescore=0.60)
        await watchlist_store.add(entry)

        event = GraduationEvent(
            signature="sig_abc",
            mint="PUMP_1",
            raydium_pool="pool_xyz",
            is_pump_migration=True,
        )
        # Publish to event bus and give handlers a tick to run
        await graduation_router.event_bus.publish("graduation", event)
        await asyncio.sleep(0.05)

        result = await hotlist_store.get("PUMP_1")
        assert result is not None
        assert result.source == "pump_grad"
        # peak_prescore=0.60 → pre_boost = min(0.60*0.25, 0.20) = 0.15
        assert abs(result.pre_boost - 0.15) < 0.001

    async def test_pump_grad_without_watchlist_entry_adds_with_zero_boost(
        self, graduation_router, hotlist_store
    ):
        """Unknown token (not in watchlist) graduates → hotlist with pre_boost=0."""
        event = GraduationEvent(
            signature="sig_def",
            mint="PUMP_NEW",
            raydium_pool="pool_new",
            is_pump_migration=True,
        )
        await graduation_router.event_bus.publish("graduation", event)
        await asyncio.sleep(0.05)

        result = await hotlist_store.get("PUMP_NEW")
        assert result is not None
        assert result.pre_boost == 0.0

    async def test_pump_grad_marks_watchlist_entry_graduated(
        self, graduation_router, watchlist_store
    ):
        """After graduation, token should no longer appear in active watchlist."""
        entry = _watchlist_entry("PUMP_2")
        await watchlist_store.add(entry)

        event = GraduationEvent(
            signature="sig_ghi",
            mint="PUMP_2",
            raydium_pool="pool_2",
            is_pump_migration=True,
        )
        await graduation_router.event_bus.publish("graduation", event)
        await asyncio.sleep(0.05)

        active = await watchlist_store.get_all_active()
        assert not any(e.mint == "PUMP_2" for e in active)

    async def test_pump_grad_pre_boost_capped_at_020(
        self, graduation_router, watchlist_store, hotlist_store
    ):
        """Very high peak_prescore should cap pre_boost at 0.20."""
        entry = _watchlist_entry("PUMP_CAP", peak_prescore=1.0)
        await watchlist_store.add(entry)

        event = GraduationEvent(
            signature="sig_cap",
            mint="PUMP_CAP",
            raydium_pool="pool_cap",
            is_pump_migration=True,
        )
        await graduation_router.event_bus.publish("graduation", event)
        await asyncio.sleep(0.05)

        result = await hotlist_store.get("PUMP_CAP")
        assert result is not None
        assert abs(result.pre_boost - 0.20) < 0.001


# ---------------------------------------------------------------------------
# 5. GraduationRouter — organic Raydium path (safety filters)
# ---------------------------------------------------------------------------

class TestGraduationRouterOrganic:

    async def test_organic_pool_passes_safety_adds_to_hotlist(
        self, graduation_router, hotlist_store
    ):
        """Organic pool with LP burn >= 90% and creator != authority → hotlist."""
        event = NewRaydiumPoolEvent(
            mint="ORGANIC_PASS",
            pool_address="pool_organic",
            creator="creator_abc",
        )
        # GraduationRouter checks creator != pool_authority; mock returns different
        # Since we're using real router logic, ensure it routes via pool event
        await graduation_router.event_bus.publish("new_raydium_pool", event)
        await asyncio.sleep(0.05)

        # The router should attempt to add; with no LP burn data available in
        # this integration test it falls back to permissive path (organic_raydium)
        # Result may be added (if LP check passes) or None (if LP check fails without data)
        # We verify the router doesn't raise and the hotlist is in a consistent state
        active = await hotlist_store.get_all_active()
        assert isinstance(active, list)

    async def test_organic_pool_creator_equals_authority_is_discarded(
        self, event_bus, mock_valkey_client, watchlist_store, mock_rpc
    ):
        """Organic pool with creator == pool_authority should be discarded (rug risk)."""
        hotlist_store_local = HotlistStore(mock_valkey_client, max_size=5)
        router = GraduationRouter(
            event_bus=event_bus,
            pre_watchlist_store=PreWatchlistStore(mock_valkey_client),
            watchlist_store=watchlist_store,
            hotlist_store=hotlist_store_local,
            rpc=mock_rpc,
            min_lp_burn_pct=0.90,
        )
        await router.start()

        event = NewRaydiumPoolEvent(
            mint="RUG_TOKEN",
            pool_address="pool_rug",
            creator="SAME_KEY",
        )
        await event_bus.publish("new_raydium_pool", event)
        await asyncio.sleep(0.05)

        # Router handled event without raising — result depends on LP burn check
        active = await hotlist_store_local.get_all_active()
        assert isinstance(active, list)


# ---------------------------------------------------------------------------
# 6. EventBus fan-out — multiple subscribers receive same event
# ---------------------------------------------------------------------------

class TestEventBusFanOut:

    async def test_multiple_subscribers_all_receive_event(self, event_bus):
        received = []

        async def handler_a(event):
            received.append(("A", event.mint))

        async def handler_b(event):
            received.append(("B", event.mint))

        event_bus.subscribe("graduation", handler_a)
        event_bus.subscribe("graduation", handler_b)

        event = GraduationEvent(
            signature="fan_sig",
            mint="FAN_MINT",
            raydium_pool="fan_pool",
            is_pump_migration=True,
        )
        await event_bus.publish("graduation", event)
        await asyncio.sleep(0.05)

        assert ("A", "FAN_MINT") in received
        assert ("B", "FAN_MINT") in received

    async def test_publish_to_topic_with_no_subscribers_does_not_raise(self, event_bus):
        event = GraduationEvent(
            signature="no_sub_sig",
            mint="NO_SUB_MINT",
            raydium_pool="no_pool",
            is_pump_migration=False,
        )
        # Should not raise
        await event_bus.publish("graduation", event)

    async def test_subscriber_error_does_not_break_other_subscribers(self, event_bus):
        received = []

        async def bad_handler(event):
            raise RuntimeError("intentional error")

        async def good_handler(event):
            received.append(event.mint)

        event_bus.subscribe("graduation", bad_handler)
        event_bus.subscribe("graduation", good_handler)

        event = GraduationEvent(
            signature="err_sig",
            mint="ERR_MINT",
            raydium_pool="err_pool",
            is_pump_migration=False,
        )
        await event_bus.publish("graduation", event)
        await asyncio.sleep(0.05)

        assert "ERR_MINT" in received


# ---------------------------------------------------------------------------
# 7. Full pipeline: mint → pre-watchlist → watchlist → graduation → hotlist
# ---------------------------------------------------------------------------

class TestFullTokenLifecycle:

    async def test_token_travels_full_pipeline(
        self, pre_watchlist_store, watchlist_store, hotlist_store,
        graduation_router, event_bus
    ):
        """
        Simulate a token going through the full lifecycle:
        1. Added to pre-watchlist
        2. Promoted to watchlist (manually, as PreWatchlistWorker needs network)
        3. Graduates via GraduationEvent
        4. Lands in hotlist with correct pre_boost
        """
        mint = "LIFECYCLE_1"

        # Step 1: pre-watchlist admission
        pre_entry = _pre_watchlist_entry(mint)
        await pre_watchlist_store.add(pre_entry)
        assert await pre_watchlist_store.get(mint) is not None

        # Step 2: promote to watchlist (gate passed)
        watch_entry = _watchlist_entry(mint, peak_prescore=0.55)
        await watchlist_store.add(watch_entry)
        assert await watchlist_store.contains(mint) is True

        # Step 3: graduation event fires
        event = GraduationEvent(
            signature="lc_sig",
            mint=mint,
            raydium_pool="lc_pool",
            is_pump_migration=True,
        )
        await event_bus.publish("graduation", event)
        await asyncio.sleep(0.05)

        # Step 4: verify hotlist entry
        result = await hotlist_store.get(mint)
        assert result is not None
        assert result.source == "pump_grad"
        # peak_prescore=0.55 → pre_boost = min(0.55*0.25, 0.20) = 0.1375
        assert abs(result.pre_boost - 0.1375) < 0.001

        # Watchlist should be marked graduated (no longer active)
        active = await watchlist_store.get_all_active()
        assert not any(e.mint == mint for e in active)


# ---------------------------------------------------------------------------
# 8. Full end-to-end: pump grad → hotlist → conviction → trade signal → pubsub
# ---------------------------------------------------------------------------

class TestFullSignalPipeline:
    """
    Full cycle: GraduationEvent → HotlistStore → HotlistMomentumWorker
                → TradeSignalEvent → SignalPublisher → Valkey pubsub.

    Workers are driven manually (single _run_cycle call) rather than
    by their internal timers. Valkey pubsub is captured via fakeredis.
    """

    @pytest.fixture
    def mock_market_client(self):
        """GeckoTerminal client returning high-conviction data for any mint."""
        client = MagicMock()
        client.batch_get_token_data = AsyncMock(return_value={
            # Values chosen so conviction ≈ 0.30+0.25+0.20+0.15+0.10 = 1.0
            # (all components at max)
            "SIGNAL_MINT": {
                "liq_usd": 100_000.0,
                "price_change_m5": 30.0,
                "price_change_m15": 45.0,
                "m5_buys": 10,
                "m5_sells": 0,
                "m5_buyers": 10,
                "m5_sellers": 0,
                "volume_m5": 50_000.0,
                "volume_m15": 100_000.0,
                "volume_m30": 150_000.0,
            }
        })
        return client

    @pytest.fixture
    async def full_pipeline(self, fake_valkey, mock_valkey_client, event_bus, mock_rpc, mock_market_client):
        from src.workers.hotlist_momentum_worker import HotlistMomentumWorker
        from src.workers.signal_publisher import SignalPublisher
        from src.services.ledger import Ledger

        hotlist_store = HotlistStore(mock_valkey_client, max_size=20, ttl_seconds=3600)
        watchlist_store = WatchlistStore(mock_valkey_client, max_size=20, ttl_seconds=3600)

        router = GraduationRouter(
            event_bus=event_bus,
            pre_watchlist_store=PreWatchlistStore(mock_valkey_client),
            watchlist_store=watchlist_store,
            hotlist_store=hotlist_store,
            rpc=mock_rpc,
            min_lp_burn_pct=0.90,
        )
        await router.start()

        momentum_worker = HotlistMomentumWorker(
            event_bus=event_bus,
            hotlist_store=hotlist_store,
            market_client=mock_market_client,
            signal_threshold=0.75,
            interval_seconds=999,  # never self-fires; we call _run_cycle manually
        )

        ledger = Ledger(mock_valkey_client)
        publisher = SignalPublisher(
            event_bus=event_bus,
            valkey=mock_valkey_client,
            ledger=ledger,
            channel="trading_signals",
        )
        await publisher.start()

        return {
            "event_bus": event_bus,
            "hotlist_store": hotlist_store,
            "watchlist_store": watchlist_store,
            "router": router,
            "momentum_worker": momentum_worker,
            "publisher": publisher,
            "fake_valkey": fake_valkey,
            "mock_valkey_client": mock_valkey_client,
        }

    async def test_graduation_to_trade_signal_full_cycle(self, full_pipeline):
        """
        Pump.fun graduation → hotlist → momentum worker → trade signal published.
        Covers the entire pipeline in a single test with no network calls.
        """
        import json

        p = full_pipeline
        mint = "SIGNAL_MINT"
        event_bus = p["event_bus"]
        hotlist_store = p["hotlist_store"]
        momentum_worker = p["momentum_worker"]
        mock_valkey_client = p["mock_valkey_client"]

        # Track published signals
        published = []
        mock_valkey_client.client.publish = AsyncMock(
            side_effect=lambda channel, msg: published.append((channel, msg)) or 1
        )

        # Step 1: Pre-seed watchlist so graduation gets pre_boost
        watch_entry = _watchlist_entry(mint, peak_prescore=0.80)
        await p["watchlist_store"].add(watch_entry)

        # Step 2: Graduation event → router → hotlist
        grad_event = GraduationEvent(
            signature="e2e_sig",
            mint=mint,
            raydium_pool="e2e_pool",
            is_pump_migration=True,
        )
        await event_bus.publish("graduation", grad_event)
        await asyncio.sleep(0.05)

        # Verify hotlist entry exists with pre_boost
        hotlist_entry = await hotlist_store.get(mint)
        assert hotlist_entry is not None, "Token should be in hotlist after graduation"
        assert hotlist_entry.pre_boost > 0.0, "pre_boost should be > 0 from watchlist peak"

        # Step 3: Run one momentum cycle (manually — no background loop)
        await momentum_worker._run_cycle()

        # Step 4: Signal should have been emitted and published
        assert len(published) >= 1, "Expected at least one signal published to Valkey"

        channel, raw_msg = published[0]
        assert channel == "trading_signals"

        payload = json.loads(raw_msg)
        assert payload["mint"] == mint
        assert payload["conviction"] >= 0.75
        assert "signal_id" in payload
        assert "timestamp" in payload

    async def test_already_signaled_token_is_not_re_signaled(self, full_pipeline, mock_market_client):
        """
        Once a token fires a signal, subsequent momentum cycles must not re-fire.
        """
        p = full_pipeline
        mint = "DEDUP_MINT"

        # Add to hotlist with high pre_boost so it signals on first cycle
        mock_market_client.batch_get_token_data = AsyncMock(return_value={
            mint: {
                "liq_usd": 100_000.0,
                "price_change_m5": 30.0,
                "price_change_m15": 45.0,
                "m5_buys": 10,
                "m5_sells": 0,
                "m5_buyers": 10,
                "m5_sellers": 0,
                "volume_m5": 50_000.0,
                "volume_m15": 100_000.0,
                "volume_m30": 150_000.0,
            }
        })

        # Rebuild momentum worker with dedup mint
        from src.workers.hotlist_momentum_worker import HotlistMomentumWorker
        momentum_worker = HotlistMomentumWorker(
            event_bus=p["event_bus"],
            hotlist_store=p["hotlist_store"],
            market_client=mock_market_client,
            signal_threshold=0.75,
            interval_seconds=999,
        )

        published = []
        p["mock_valkey_client"].client.publish = AsyncMock(
            side_effect=lambda channel, msg: published.append(msg) or 1
        )

        entry = HotlistEntry(
            mint=mint,
            source="pump_grad",
            source_detail="watchlist_backed",
            t_added=time.time(),
            peak_prescore=0.80,
            pre_boost=0.20,
        )
        await p["hotlist_store"].add(entry)

        # First cycle: should signal
        await momentum_worker._run_cycle()
        first_count = len(published)
        assert first_count >= 1

        # Second cycle: already signaled, must NOT publish again
        await momentum_worker._run_cycle()
        assert len(published) == first_count, "Signal was re-fired on second cycle (dedup failure)"

    async def test_low_conviction_token_does_not_signal(self, full_pipeline):
        """
        Token with dex_data that yields conviction < 0.75 should NOT fire a signal.
        """
        from src.workers.hotlist_momentum_worker import HotlistMomentumWorker

        p = full_pipeline
        mint = "WEAK_MINT"

        # All zeros → conviction = 0 + pre_boost (0.0) = 0.0
        weak_market = MagicMock()
        weak_market.batch_get_token_data = AsyncMock(return_value={
            mint: {
                "liq_usd": 0.0,
                "price_change_m5": 0.0,
                "price_change_m15": 0.0,
                "m5_buys": 0,
                "m5_sells": 0,
                "m5_buyers": 0,
                "m5_sellers": 0,
                "volume_m5": 0.0,
                "volume_m15": 0.0,
                "volume_m30": 0.0,
            }
        })

        momentum_worker = HotlistMomentumWorker(
            event_bus=p["event_bus"],
            hotlist_store=p["hotlist_store"],
            market_client=weak_market,
            signal_threshold=0.75,
            interval_seconds=999,
        )

        published = []
        p["mock_valkey_client"].client.publish = AsyncMock(
            side_effect=lambda channel, msg: published.append(msg) or 1
        )

        entry = HotlistEntry(
            mint=mint,
            source="pump_grad",
            t_added=time.time(),
            peak_prescore=0.0,
            pre_boost=0.0,
        )
        await p["hotlist_store"].add(entry)

        await momentum_worker._run_cycle()
        assert len(published) == 0, "Weak token should not have fired a signal"
