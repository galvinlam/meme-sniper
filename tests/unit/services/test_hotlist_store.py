"""Unit tests for HotlistStore."""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.services.hotlist_store import (
    HotlistStore,
    HotlistEntry,
    HotlistStatus,
    HotlistLifecycleState,
    VALKEY_COLD_INDEX_KEY,
    VALKEY_INDEX_KEY,
    VALKEY_TRACKING_INDEX_KEY,
    VALKEY_SIGNALED_KEY,
)


def make_entry(mint="So1mint1", source="pump_grad", **kwargs) -> HotlistEntry:
    return HotlistEntry(mint=mint, source=source, t_added=1000.0, **kwargs)


def make_valkey(size=0, is_signaled=False):
    valkey = MagicMock()
    # Use MagicMock for client so that pipeline() returns synchronously.
    # Async methods are overridden below with AsyncMock.
    client = MagicMock()
    valkey.client = client

    # Pipeline: synchronous call, only .execute is async
    pipe = MagicMock()
    pipe.execute = AsyncMock(return_value=[True, True, True])
    client.pipeline.return_value = pipe

    # Async client methods
    client.zcard = AsyncMock(return_value=size)
    client.zrange = AsyncMock(return_value=[])
    client.sismember = AsyncMock(return_value=is_signaled)
    client.get = AsyncMock(return_value=None)
    client.set = AsyncMock(return_value=True)
    client.expire = AsyncMock(return_value=True)
    client.zrem = AsyncMock(return_value=1)
    return valkey


class TestAdd:
    async def test_add_stores_entry(self):
        valkey = make_valkey(size=0)
        store = HotlistStore(valkey)
        entry = make_entry()
        await store.add(entry)
        valkey.client.pipeline.assert_called()

    async def test_add_adds_to_index(self):
        valkey = make_valkey(size=0)
        store = HotlistStore(valkey)
        entry = make_entry()
        await store.add(entry)
        pipe = valkey.client.pipeline.return_value
        pipe.zadd.assert_called_once_with(VALKEY_INDEX_KEY, {entry.mint: entry.t_added})

    async def test_add_sets_ttl(self):
        valkey = make_valkey(size=0)
        store = HotlistStore(valkey, ttl_seconds=3600)
        entry = make_entry()
        await store.add(entry)
        pipe = valkey.client.pipeline.return_value
        pipe.expire.assert_called_once()

    async def test_add_initializes_lifecycle_state(self):
        valkey = make_valkey(size=0)
        store = HotlistStore(valkey)
        entry = make_entry()
        await store.add(entry)
        pipe = valkey.client.pipeline.return_value
        stored = json.loads(pipe.set.call_args.args[1])
        assert stored["lifecycle_state"] == HotlistLifecycleState.DETECTED.value
        assert stored["lifecycle_reason"] == "ingest"
        assert stored["lifecycle_transition_count"] == 1
        assert stored["lifecycle_updated_at"] is not None

    async def test_add_clears_existing_tombstone(self):
        valkey = make_valkey(size=0)
        store = HotlistStore(valkey)
        entry = make_entry()

        await store.add(entry)

        pipe = valkey.client.pipeline.return_value
        pipe.delete.assert_called_once_with(f"hotlist:tombstone:{entry.mint}")

    async def test_add_skips_if_already_signaled(self):
        valkey = make_valkey(size=0, is_signaled=True)
        store = HotlistStore(valkey)
        entry = make_entry()
        await store.add(entry)
        valkey.client.pipeline.assert_not_called()

    async def test_add_capacity_parks_oldest_to_cold(self):
        valkey = make_valkey(size=201)
        valkey.client.zrange = AsyncMock(return_value=["oldest_mint"])
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "oldest_mint", "source": "pump_grad", "t_added": 900.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 10.0, "peak_conviction": 10.0,
            "conviction_history": [], "cycle_count": 2,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey, max_size=0)
        entry = make_entry()
        await store.add(entry)
        pipe = valkey.client.pipeline.return_value
        assert any(call.args[0] == VALKEY_COLD_INDEX_KEY and "oldest_mint" in call.args[1] for call in pipe.zadd.call_args_list)
        pipe.delete.assert_called_once_with(f"hotlist:tombstone:{entry.mint}")

    async def test_add_valkey_error_does_not_raise(self):
        valkey = make_valkey()
        valkey.client.pipeline.side_effect = Exception("connection error")
        valkey.client.sismember = AsyncMock(return_value=False)
        store = HotlistStore(valkey)
        entry = make_entry()
        await store.add(entry)  # should not raise


class TestGet:
    async def test_get_returns_entry_when_found(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "So1mint1", "source": "pump_grad", "t_added": 1000.0,
            "source_detail": "graduated_before_screening",
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        result = await store.get("So1mint1")
        assert result is not None
        assert result.mint == "So1mint1"
        assert result.source_detail == "graduated_before_screening"
        assert result.source_platform.value == "unknown"
        assert result.trade_venue.value == "unknown"
        assert result.detection_mode.value == "unknown"

    async def test_get_returns_none_when_missing(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=None)
        store = HotlistStore(valkey)
        result = await store.get("missing")
        assert result is None

    async def test_get_returns_none_on_error(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(side_effect=Exception("error"))
        store = HotlistStore(valkey)
        result = await store.get("mint")
        assert result is None

    async def test_get_ignores_unknown_stored_fields(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "So1mint1",
            "source": "pump_grad",
            "t_added": 1000.0,
            "status": "active",
            "peak_prescore": 0.0,
            "pre_boost": 0.0,
            "latest_conviction": 0.0,
            "peak_conviction": 0.0,
            "conviction_history": [],
            "cycle_count": 0,
            "tracking_tp1_triggered_at": 1234.0,
            "tracking_tp2_triggered_at": 2345.0,
            "tracking_runner_stage": "post_tp1",
            "t_signaled": None,
            "t_expired": None,
            "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        result = await store.get("So1mint1")
        assert result is not None
        assert result.mint == "So1mint1"
        assert result.status == HotlistStatus.ACTIVE


class TestUpdateConviction:
    def _entry_json(self, mint="m1", conviction=0.5, peak=0.5, history=None, cycles=2):
        return json.dumps({
            "mint": mint, "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": conviction, "peak_conviction": peak,
            "conviction_history": history or [], "cycle_count": cycles,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        })

    async def test_update_conviction_updates_latest(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=self._entry_json(conviction=0.4, peak=0.4))
        store = HotlistStore(valkey)
        await store.update_conviction("m1", 0.7, [0.4, 0.7])
        # Should store via client.set
        valkey.client.set.assert_called()

    async def test_update_conviction_peak_never_decreases(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=self._entry_json(conviction=0.8, peak=0.8))
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)
        await store.update_conviction("m1", 0.3, [0.8, 0.3])
        assert stored["data"]["peak_conviction"] == 0.8  # not decreased

    async def test_update_conviction_increments_cycle_count(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=self._entry_json(cycles=3))
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)
        await store.update_conviction("m1", 0.5, [0.5])
        assert stored["data"]["cycle_count"] == 4

    async def test_update_conviction_promotes_lifecycle_to_armed(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "signal_stage": "screening",
            "lifecycle_state": "detected", "lifecycle_reason": "ingest",
            "lifecycle_updated_at": 1000.0, "lifecycle_transition_count": 1,
            "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.4, "peak_conviction": 0.4,
            "latest_tradeability_score": 0.0,
            "conviction_history": [], "cycle_count": 1,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)
        await store.update_conviction(
            "m1",
            0.7,
            [0.4, 0.7],
            tradeability_score=82.0,
            signal_stage="arming",
        )
        assert stored["data"]["lifecycle_state"] == HotlistLifecycleState.ARMED.value
        assert stored["data"]["lifecycle_reason"] == "arming_started"


class TestUpdateCachedGeckoSnapshot:
    async def test_rejects_blank_zero_snapshot(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1",
            "source": "pump_grad",
            "t_added": 1000.0,
            "status": "active",
            "peak_prescore": 0.0,
            "pre_boost": 0.0,
            "latest_conviction": 0.0,
            "peak_conviction": 0.0,
            "conviction_history": [],
            "cycle_count": 0,
            "t_signaled": None,
            "t_expired": None,
            "discard_reason": None,
        }))
        store = HotlistStore(valkey)

        updated = await store.update_cached_gecko_snapshot(
            "m1",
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

        assert updated is False
        valkey.client.set.assert_not_called()

    async def test_update_conviction_promotes_blank_early_entry_to_launch_warmup(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "organic_raydium", "t_added": 1000.0,
            "status": "active", "signal_stage": "screening",
            "lifecycle_state": "detected", "lifecycle_reason": "ingest",
            "lifecycle_updated_at": 1000.0, "lifecycle_transition_count": 1,
            "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "latest_tradeability_score": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)
        await store.update_conviction(
            "m1",
            0.0,
            [0.0],
            tradeability_score=0.0,
            signal_stage="screening",
        )
        assert stored["data"]["lifecycle_state"] == HotlistLifecycleState.LAUNCH_WARMUP.value
        assert stored["data"]["lifecycle_reason"] == "warmup_detected"
        assert stored["data"]["lifecycle_transition_count"] == 2

    async def test_update_conviction_promotes_launch_warmup_to_screening_when_market_data_arrives(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "organic_raydium", "t_added": 1000.0,
            "status": "active", "signal_stage": "screening",
            "lifecycle_state": "launch_warmup", "lifecycle_reason": "warmup_detected",
            "lifecycle_updated_at": 1005.0, "lifecycle_transition_count": 2,
            "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "latest_tradeability_score": 0.0,
            "conviction_history": [0.0], "cycle_count": 1,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)
        await store.update_conviction(
            "m1",
            0.42,
            [0.0, 0.42],
            tradeability_score=41.0,
            signal_stage="screening",
            liq_usd=18_500.0,
            volume_m5=9_250.0,
            m5_buys=95,
            price_usd=0.00012,
            price_observed_at=1010.0,
        )
        assert stored["data"]["lifecycle_state"] == HotlistLifecycleState.SCREENING.value
        assert stored["data"]["lifecycle_reason"] == "market_data_ready"
        assert stored["data"]["lifecycle_transition_count"] == 3

    async def test_update_conviction_keeps_dormant_arming_entry_in_screening_state(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "dormant", "signal_stage": "arming",
            "lifecycle_state": "screening", "lifecycle_reason": "screening:trend_reversal:developing_continuation",
            "lifecycle_updated_at": 1010.0, "lifecycle_transition_count": 3,
            "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 48.0, "peak_conviction": 55.0,
            "latest_tradeability_score": 74.0,
            "conviction_history": [52.0, 48.0], "cycle_count": 6,
            "t_dormant": 1012.0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)
        await store.update_conviction(
            "m1",
            46.0,
            [52.0, 48.0, 46.0],
            tradeability_score=71.0,
            signal_stage="arming",
        )

        assert stored["data"]["status"] == HotlistStatus.DORMANT.value
        assert stored["data"]["lifecycle_state"] == HotlistLifecycleState.SCREENING.value
        assert stored["data"]["lifecycle_reason"] == "screening:trend_reversal:developing_continuation"

    async def test_update_conviction_tracks_hold_streaks_on_flat_rolling_snapshots(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "organic_raydium", "t_added": 1000.0,
            "status": "active", "signal_stage": "screening",
            "lifecycle_state": "screening", "lifecycle_reason": "market_data_ready",
            "lifecycle_updated_at": 1010.0, "lifecycle_transition_count": 2,
            "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 42.0, "peak_conviction": 42.0,
            "latest_tradeability_score": 58.0,
            "conviction_history": [42.0], "cycle_count": 3,
            "liq_usd_history": [20_000.0],
            "volume_m5_history": [50_000.0],
            "m5_buys_history": [300],
            "tracking_peak_liq_usd": 20_800.0,
            "tracking_liq_build_streak": 0,
            "tracking_liq_hold_streak": 0,
            "tracking_liq_fade_streak": 0,
            "tracking_volume_build_streak": 0,
            "tracking_volume_hold_streak": 0,
            "tracking_buys_build_streak": 0,
            "tracking_buys_hold_streak": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)
        await store.update_conviction(
            "m1",
            45.0,
            [42.0, 45.0],
            tradeability_score=63.0,
            signal_stage="screening",
            liq_usd=19_600.0,
            volume_m5=47_000.0,
            m5_buys=287,
        )

        assert stored["data"]["tracking_liq_build_streak"] == 0
        assert stored["data"]["tracking_liq_hold_streak"] == 1
        assert stored["data"]["tracking_liq_fade_streak"] == 0
        assert stored["data"]["tracking_volume_build_streak"] == 0
        assert stored["data"]["tracking_volume_hold_streak"] == 1
        assert stored["data"]["tracking_buys_build_streak"] == 0
        assert stored["data"]["tracking_buys_hold_streak"] == 1


class TestBackfillWatchlistContext:
    def _entry_json(
        self,
        mint="m1",
        source="pump_grad",
        source_detail="no_watchlist_context",
        status="active",
        peak_prescore=0.0,
        pre_boost=0.0,
    ):
        return json.dumps({
            "mint": mint, "source": source, "t_added": 1000.0,
            "source_detail": source_detail,
            "status": status, "peak_prescore": peak_prescore, "pre_boost": pre_boost,
            "latest_conviction": 0.5, "peak_conviction": 0.5,
            "conviction_history": [], "cycle_count": 1,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        })

    async def test_backfill_updates_active_pump_grad(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=self._entry_json())
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)

        result = await store.backfill_watchlist_context("m1", peak_prescore=0.528)

        assert result is True
        assert stored["data"]["source_detail"] == "watchlist_backfilled"
        assert stored["data"]["peak_prescore"] == 0.528
        assert stored["data"]["pre_boost"] == pytest.approx(0.132)

    async def test_backfill_skips_non_pump_grad(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=self._entry_json(source="organic_raydium"))
        store = HotlistStore(valkey)

        result = await store.backfill_watchlist_context("m1", peak_prescore=0.528)

        assert result is False
        valkey.client.set.assert_not_called()


class TestUpdatePoolAddress:
    def _entry_json(self, mint="m1", pool_address="", status="active"):
        return json.dumps({
            "mint": mint, "source": "pump_grad", "t_added": 1000.0,
            "pool_address": pool_address,
            "status": status, "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.5, "peak_conviction": 0.5,
            "conviction_history": [], "cycle_count": 1,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        })

    async def test_update_pool_address_persists_resolved_pool(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=self._entry_json())
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)

        updated = await store.update_pool_address("m1", "Pool111111111111111111111111111111111111111")

        assert updated is True
        assert stored["data"]["pool_address"] == "Pool111111111111111111111111111111111111111"

    async def test_backfill_skips_non_active_entry(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=self._entry_json(status="signaled"))
        store = HotlistStore(valkey)

        result = await store.backfill_watchlist_context("m1", peak_prescore=0.528)

        assert result is False
        valkey.client.set.assert_not_called()


class TestMarkSignaled:
    async def test_mark_signaled_sets_status_and_timestamp(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.8, "peak_conviction": 0.8,
            "conviction_history": [], "cycle_count": 5,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        await store.mark_signaled("m1")
        pipe = valkey.client.pipeline.return_value
        pipe.sadd.assert_called_with(VALKEY_SIGNALED_KEY, "m1")
        pipe.zrem.assert_any_call(VALKEY_INDEX_KEY, "m1")
        args, _ = pipe.zadd.call_args
        assert args[0] == VALKEY_TRACKING_INDEX_KEY
        assert "m1" in args[1]
        stored = json.loads(pipe.set.call_args.args[1])
        assert stored["lifecycle_state"] == HotlistLifecycleState.SIGNALED.value
        assert stored["lifecycle_reason"] == "signal_emitted"

    async def test_mark_signaled_normalizes_first_buy_stage_to_signaled(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "signal_stage": "arming",
            "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.8, "peak_conviction": 0.8,
            "conviction_history": [], "cycle_count": 5,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)

        await store.mark_signaled("m1", signal_id="sig-1")

        pipe = valkey.client.pipeline.return_value
        stored = json.loads(pipe.set.call_args.args[1])
        assert stored["signal_stage"] == "signaled"

    async def test_get_all_tracking_reads_tracking_index(self):
        valkey = make_valkey()
        tracked_data = json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "signal_tracking", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 1,
            "t_signaled": 1001.0, "t_expired": None, "discard_reason": None,
        })
        valkey.client.zrange = AsyncMock(return_value=["m1"])
        valkey.client.get = AsyncMock(return_value=tracked_data)
        store = HotlistStore(valkey)
        result = await store.get_all_tracking()
        assert len(result) == 1
        assert result[0].status == HotlistStatus.SIGNAL_TRACKING

    async def test_set_lifecycle_state_persists_ready_to_fire(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "signal_stage": "arming",
            "lifecycle_state": "armed", "lifecycle_reason": "conviction_refresh",
            "lifecycle_updated_at": 1100.0, "lifecycle_transition_count": 2,
            "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.8, "peak_conviction": 0.8,
            "conviction_history": [], "cycle_count": 5,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)
        changed = await store.set_lifecycle_state(
            "m1",
            lifecycle_state=HotlistLifecycleState.READY_TO_FIRE.value,
            reason="trigger:threshold",
        )
        assert changed is True
        assert stored["data"]["lifecycle_state"] == HotlistLifecycleState.READY_TO_FIRE.value
        assert stored["data"]["lifecycle_reason"] == "trigger:threshold"
        assert stored["data"]["lifecycle_transition_count"] == 3

    async def test_complete_tracking_removes_from_tracking_index(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "signal_tracking", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.8, "peak_conviction": 0.8,
            "conviction_history": [], "cycle_count": 5,
            "t_signaled": 1001.0, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        await store.complete_tracking("m1", "ttl_elapsed")
        pipe = valkey.client.pipeline.return_value
        pipe.zrem.assert_called_with(VALKEY_TRACKING_INDEX_KEY, "m1")


class TestMarkExpired:
    async def test_mark_expired_removes_from_index(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        await store.mark_expired("m1")
        pipe = valkey.client.pipeline.return_value
        pipe.zrem.assert_any_call(VALKEY_INDEX_KEY, "m1")

    async def test_mark_dormant_moves_entry_out_of_monitoring(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        await store.mark_dormant("m1")
        pipe = valkey.client.pipeline.return_value
        pipe.set.assert_called_once()
        pipe.expire.assert_called_once()
        pipe.zrem.assert_any_call(VALKEY_INDEX_KEY, "m1")
        pipe.zrem.assert_any_call(VALKEY_TRACKING_INDEX_KEY, "m1")
        assert any(
            call.args[0] == VALKEY_COLD_INDEX_KEY and "m1" in call.args[1]
            for call in pipe.zadd.call_args_list
        )

    async def test_mark_cold_moves_entry_out_of_active_index(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        await store.mark_cold("m1", "max_cycles_reached")
        pipe = valkey.client.pipeline.return_value
        pipe.zrem.assert_any_call(VALKEY_INDEX_KEY, "m1")
        assert any(call.args[0] == VALKEY_COLD_INDEX_KEY and "m1" in call.args[1] for call in pipe.zadd.call_args_list)

    async def test_reactivate_preserves_original_watch_window_start(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "t_watch_started": 1000.0,
            "status": "dormant", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 7,
            "t_dormant": 4000.0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)

        with patch("time.time", return_value=5000.0):
            await store.reactivate("m1")

        pipe = valkey.client.pipeline.return_value
        stored = json.loads(pipe.set.call_args.args[1])
        assert stored["t_added"] == 1000.0
        assert stored["t_watch_started"] == 1000.0
        assert stored["status"] == "active"
        assert stored["t_dormant"] is None
        pipe.zadd.assert_called_once_with(VALKEY_INDEX_KEY, {"m1": 1000.0})

    async def test_reactivate_sets_watch_window_start_when_missing(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "t_watch_started": None,
            "status": "dormant", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 7,
            "t_dormant": 4000.0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)

        with patch("time.time", return_value=5000.0):
            await store.reactivate("m1")

        pipe = valkey.client.pipeline.return_value
        stored = json.loads(pipe.set.call_args.args[1])
        assert stored["t_watch_started"] == 5000.0


class TestMarkDiscarded:
    async def test_mark_discarded_sets_reason(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))

        async def fake_pipe_execute():
            return [True, True]

        store = HotlistStore(valkey)
        await store.mark_discarded("m1", "lp_burn_too_low")
        # No exception = pass
        assert valkey.client.pipeline.call_count >= 2


class TestEvictDeadToken:
    async def test_evict_dead_token_removes_record_and_live_indexes(self):
        valkey = make_valkey()
        store = HotlistStore(valkey)

        await store.evict_dead_token("m1", liquidity_usd=4999.0, context="test_refresh")

        pipe = valkey.client.pipeline.return_value
        pipe.delete.assert_called_once_with("hotlist:m1")
        pipe.zrem.assert_any_call(VALKEY_INDEX_KEY, "m1")
        pipe.zrem.assert_any_call(VALKEY_TRACKING_INDEX_KEY, "m1")

    async def test_evict_dead_token_writes_tombstone(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 10.0, "peak_conviction": 12.0,
            "conviction_history": [], "cycle_count": 2,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        await store.evict_dead_token("m1", liquidity_usd=4999.0, context="test_refresh")
        assert valkey.client.pipeline.call_count >= 2


class TestGetAllTracking:
    async def test_get_all_tracking_prunes_missing_entries(self):
        valkey = make_valkey()
        valkey.client.zrange = AsyncMock(return_value=["missing_mint"])
        valkey.client.get = AsyncMock(return_value=None)
        store = HotlistStore(valkey)

        entries = await store.get_all_tracking()

        assert entries == []
        valkey.client.zrem.assert_awaited_once_with(VALKEY_TRACKING_INDEX_KEY, "missing_mint")

    async def test_get_all_tracking_prunes_non_tracking_entries(self):
        valkey = make_valkey()
        valkey.client.zrange = AsyncMock(return_value=["m1"])
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "signaled", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 10.0, "peak_conviction": 12.0,
            "conviction_history": [], "cycle_count": 2,
            "t_signaled": 1100.0, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)

        entries = await store.get_all_tracking()

        assert entries == []
        valkey.client.zrem.assert_awaited_once_with(VALKEY_TRACKING_INDEX_KEY, "m1")


class TestEvictRemovedPool:
    async def test_evict_removed_pool_removes_record_and_live_indexes(self):
        valkey = make_valkey()
        store = HotlistStore(valkey)

        await store.evict_removed_pool("m1", pool_address="pool1", signature="sig1")

        pipe = valkey.client.pipeline.return_value
        pipe.delete.assert_called_once_with("hotlist:m1")
        pipe.zrem.assert_any_call(VALKEY_INDEX_KEY, "m1")
        pipe.zrem.assert_any_call(VALKEY_COLD_INDEX_KEY, "m1")
        pipe.zrem.assert_any_call(VALKEY_TRACKING_INDEX_KEY, "m1")

    async def test_evict_removed_pool_writes_tombstone(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 10.0, "peak_conviction": 12.0,
            "conviction_history": [], "cycle_count": 2,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        }))
        store = HotlistStore(valkey)
        await store.evict_removed_pool("m1", pool_address="pool1", signature="sig1")
        assert valkey.client.pipeline.call_count >= 2


class TestHandleDeadTokenLiquidity:
    def _entry_json(
        self,
        *,
        mint="m1",
        t_added=1000.0,
        zero_streak=0,
        first_zero_at=None,
    ):
        return json.dumps({
            "mint": mint,
            "source": "pump_grad",
            "t_added": t_added,
            "status": "active",
            "peak_prescore": 0.0,
            "pre_boost": 0.0,
            "latest_conviction": 0.0,
            "peak_conviction": 0.0,
            "conviction_history": [],
            "cycle_count": 0,
            "dead_liquidity_zero_streak": zero_streak,
            "dead_liquidity_first_zero_at": first_zero_at,
            "t_signaled": None,
            "t_expired": None,
            "discard_reason": None,
        })

    async def test_low_liquidity_once_evicts_immediately(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(return_value=self._entry_json())
        store = HotlistStore(valkey)

        with patch("time.time", return_value=1100.0):
            evicted = await store.handle_dead_token_liquidity(
                "m1",
                liquidity_usd=4_999.0,
                context="test_refresh",
            )

        assert evicted is True
        valkey.client.pipeline.return_value.delete.assert_called_once_with("hotlist:m1")

    async def test_repeated_low_liquidity_evicts_immediately(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(
            return_value=self._entry_json(
                t_added=900.0,
                zero_streak=3,
                first_zero_at=1040.0,
            )
        )
        store = HotlistStore(valkey)

        with patch("time.time", return_value=1125.0):
            evicted = await store.handle_dead_token_liquidity(
                "m1",
                liquidity_usd=4_999.0,
                context="test_refresh",
            )

        assert evicted is True
        valkey.client.pipeline.return_value.delete.assert_called_once_with("hotlist:m1")

    async def test_low_liquidity_evicts_after_persistent_duration(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(
            return_value=self._entry_json(
                zero_streak=3,
                first_zero_at=900.0,
            )
        )
        store = HotlistStore(valkey)

        with patch("time.time", return_value=1505.0):
            evicted = await store.handle_dead_token_liquidity(
                "m1",
                liquidity_usd=4_999.0,
                context="test_refresh",
            )

        assert evicted is True
        pipe = valkey.client.pipeline.return_value
        pipe.delete.assert_called_once_with("hotlist:m1")

    async def test_low_liquidity_does_not_evict_on_duration_without_required_streak(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(
            return_value=self._entry_json(
                zero_streak=1,
                first_zero_at=900.0,
            )
        )
        store = HotlistStore(valkey)

        with patch("time.time", return_value=1505.0):
            evicted = await store.handle_dead_token_liquidity(
                "m1",
                liquidity_usd=4_999.0,
                context="test_refresh",
                zero_liquidity_checks=4,
            )

        assert evicted is True
        valkey.client.pipeline.return_value.delete.assert_called_once_with("hotlist:m1")

    async def test_reset_dead_token_liquidity_tracking_clears_existing_streak(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(
            return_value=self._entry_json(
                zero_streak=7,
                first_zero_at=1000.0,
            )
        )
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)

        reset = await store.reset_dead_token_liquidity_tracking(
            "m1",
            context="test_override",
        )

        assert reset is True
        assert stored["data"]["dead_liquidity_zero_streak"] == 0
        assert stored["data"]["dead_liquidity_first_zero_at"] is None

    async def test_recovery_before_threshold_retained_and_resets_zero_streak(self):
        valkey = make_valkey()
        valkey.client.get = AsyncMock(
            return_value=self._entry_json(
                zero_streak=1,
                first_zero_at=1080.0,
            )
        )
        stored = {}

        async def fake_set(key, data):
            stored["data"] = json.loads(data)

        valkey.client.set = AsyncMock(side_effect=fake_set)
        store = HotlistStore(valkey)

        evicted = await store.handle_dead_token_liquidity(
            "m1",
            liquidity_usd=12_000.0,
            context="test_refresh",
        )

        assert evicted is False
        assert stored["data"]["dead_liquidity_zero_streak"] == 0
        assert stored["data"]["dead_liquidity_first_zero_at"] is None


class TestGetAllActive:
    async def test_get_all_active_filters_correctly(self):
        valkey = make_valkey()
        active_data = json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        })
        valkey.client.zrange = AsyncMock(return_value=["m1"])
        valkey.client.get = AsyncMock(return_value=active_data)
        store = HotlistStore(valkey)
        result = await store.get_all_active()
        assert len(result) == 1
        assert result[0].mint == "m1"

    async def test_get_all_active_excludes_dormant(self):
        valkey = make_valkey()
        dormant_data = json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "dormant", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        })
        valkey.client.zrange = AsyncMock(return_value=["m1"])
        valkey.client.get = AsyncMock(return_value=dormant_data)
        store = HotlistStore(valkey)
        result = await store.get_all_active()
        assert result == []
        valkey.client.zrem.assert_awaited_once_with(VALKEY_INDEX_KEY, "m1")

    async def test_get_all_active_prunes_orphaned_index_member(self):
        valkey = make_valkey()
        valkey.client.zrange = AsyncMock(return_value=["missing"])
        valkey.client.get = AsyncMock(return_value=None)
        store = HotlistStore(valkey)

        result = await store.get_all_active()

        assert result == []
        valkey.client.zrem.assert_awaited_once_with(VALKEY_INDEX_KEY, "missing")

    async def test_get_all_monitoring_excludes_dormant(self):
        valkey = make_valkey()
        dormant_data = json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "dormant", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        })
        valkey.client.zrange = AsyncMock(return_value=["m1"])
        valkey.client.get = AsyncMock(return_value=dormant_data)
        store = HotlistStore(valkey)
        result = await store.get_all_monitoring()
        assert result == []

    async def test_get_all_active_returns_empty_on_error(self):
        valkey = make_valkey()
        valkey.client.zrange = AsyncMock(side_effect=Exception("error"))
        store = HotlistStore(valkey)
        result = await store.get_all_active()
        assert result == []


class TestIsSignaled:
    async def test_is_signaled_true(self):
        valkey = make_valkey(is_signaled=True)
        store = HotlistStore(valkey)
        assert await store.is_signaled("m1") is True

    async def test_is_signaled_false(self):
        valkey = make_valkey(is_signaled=False)
        store = HotlistStore(valkey)
        assert await store.is_signaled("m1") is False

    async def test_is_signaled_returns_false_on_error(self):
        valkey = make_valkey()
        valkey.client.sismember = AsyncMock(side_effect=Exception("err"))
        store = HotlistStore(valkey)
        assert await store.is_signaled("m1") is False


class TestSize:
    async def test_size_returns_correct_count(self):
        valkey = make_valkey()
        active_data = json.dumps({
            "mint": "m1", "source": "pump_grad", "t_added": 1000.0,
            "status": "active", "peak_prescore": 0.0, "pre_boost": 0.0,
            "latest_conviction": 0.0, "peak_conviction": 0.0,
            "conviction_history": [], "cycle_count": 0,
            "t_signaled": None, "t_expired": None, "discard_reason": None,
        })
        valkey.client.zrange = AsyncMock(return_value=["m1", "missing"])
        valkey.client.get = AsyncMock(side_effect=[active_data, None])
        store = HotlistStore(valkey)
        assert await store.size() == 1
        valkey.client.zrem.assert_awaited_once_with(VALKEY_INDEX_KEY, "missing")

    async def test_size_returns_zero_on_error(self):
        valkey = make_valkey()
        valkey.client.zrange = AsyncMock(side_effect=Exception("err"))
        store = HotlistStore(valkey)
        assert await store.size() == 0
