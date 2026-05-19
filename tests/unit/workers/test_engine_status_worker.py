"""Tests for EngineStatusWorker."""

import json
from unittest.mock import AsyncMock

from src.services.candidate_store import CandidateStatus
from src.services.hotlist_store import HotlistEntry, HotlistStatus
from src.workers.engine_status_worker import EngineStatusWorker


def make_worker():
    valkey = AsyncMock()
    valkey.client = AsyncMock()
    valkey.client.scard = AsyncMock(return_value=7)
    async def _zcount(_key, minimum, maximum):
        window = int(round(float(maximum) - float(minimum)))
        mapping = {
            300: 2,
            3600: 5,
            21600: 9,
            86400: 14,
        }
        return mapping.get(window, 0)
    valkey.client.zcount = AsyncMock(side_effect=_zcount)
    valkey.client.set = AsyncMock()

    health_monitor = AsyncMock()
    health_monitor.get_all = lambda: {
        "dexscreener": {
            "status": "healthy",
            "consecutive_failures": 0,
            "error_rate_pct": 0.0,
            "last_success_ago_s": 1.2,
        },
        "pumpportal": {
            "status": "degraded",
            "consecutive_failures": 2,
            "error_rate_pct": 5.0,
            "last_success_ago_s": 10.0,
        },
    }

    pre_store = AsyncMock()
    pre_store.get_all_monitoring = AsyncMock(return_value=[1, 2, 3])

    watchlist_store = AsyncMock()
    watchlist_store.size = AsyncMock(return_value=11)

    hotlist_store = AsyncMock()
    hotlist_store.get_all_active = AsyncMock(
        return_value=[
            HotlistEntry(mint="a1", source="pump_grad", t_added=1.0, status=HotlistStatus.ACTIVE),
            HotlistEntry(mint="a2", source="pump_grad", t_added=2.0, status=HotlistStatus.ACTIVE),
            HotlistEntry(mint="a3", source="pump_grad", t_added=3.0, status=HotlistStatus.ACTIVE),
        ]
    )
    hotlist_store.get_all_monitoring = AsyncMock(
        return_value=[
            HotlistEntry(mint="a1", source="pump_grad", t_added=1.0, status=HotlistStatus.ACTIVE),
            HotlistEntry(mint="a2", source="pump_grad", t_added=2.0, status=HotlistStatus.ACTIVE),
            HotlistEntry(mint="a3", source="pump_grad", t_added=3.0, status=HotlistStatus.ACTIVE),
            HotlistEntry(mint="d1", source="pump_grad", t_added=4.0, status=HotlistStatus.DORMANT),
            HotlistEntry(mint="d2", source="pump_grad", t_added=5.0, status=HotlistStatus.DORMANT),
        ]
    )
    hotlist_store.tracking_size = AsyncMock(return_value=2)

    ledger = AsyncMock()
    ledger.list_recent = AsyncMock(return_value=[AsyncMock(timestamp="2026-03-23T23:00:00Z")])

    activity_store = AsyncMock()
    async def _count_recent(event_type, window_seconds):
        mapping = {
            ("pumpportal_new_mint", 300): 9,
            ("pumpportal_new_mint", 900): 27,
            ("pre_watchlist_admitted", 300): 8,
            ("pre_watchlist_admitted", 900): 22,
            ("watchlist_promoted", 900): 4,
            ("pumpportal_graduation", 900): 6,
            ("candidate_detected", 300): 3,
            ("candidate_detected", 900): 11,
            ("pumpswap_unsupported_quote_pair", 300): 1,
            ("pumpswap_unsupported_quote_pair", 900): 2,
        }
        return mapping.get((event_type, window_seconds), 0)
    activity_store.count_recent = AsyncMock(side_effect=_count_recent)

    candidate_store = AsyncMock()
    async def _get_by_status(status):
        if status == CandidateStatus.DETECTED:
            return [1, 2]
        if status == CandidateStatus.HARD_FILTERED:
            return [1]
        if status == CandidateStatus.QUALITY_CHECKED:
            return [1, 2, 3, 4]
        if status == CandidateStatus.MOMENTUM_TRACKING:
            return [1, 2, 3, 4, 5]
        if status == CandidateStatus.WATCH_LOW_CADENCE:
            return [1, 2]
        if status == CandidateStatus.SIGNALED:
            return [1, 2, 3, 4, 5, 6]
        if status == CandidateStatus.DISCARDED:
            return [1, 2, 3]
        return []
    candidate_store.get_by_status = AsyncMock(side_effect=_get_by_status)

    worker = EngineStatusWorker(
        valkey=valkey,
        health_monitor=health_monitor,
        pre_watchlist_store=pre_store,
        watchlist_store=watchlist_store,
        hotlist_store=hotlist_store,
        ledger=ledger,
        activity_store=activity_store,
        candidate_store=candidate_store,
        feed_sources={
            "pumpportal": type(
                "Feed",
                (),
                {"get_feed_freshness": lambda self: {"last_message_ago_s": 12.5, "stale_feed_seconds": 600.0, "is_stale": False}},
            )(),
            "raydium": type(
                "Feed",
                (),
                {"get_feed_freshness": lambda self: {"last_message_ago_s": 45.0}},
            )(),
        },
        interval_seconds=60.0,
        status_key="SE:status:engine",
    )
    return worker, valkey


class TestEngineStatusWorker:
    async def test_publish_snapshot_writes_expected_payload(self):
        worker, valkey = make_worker()

        await worker._publish_snapshot()

        assert valkey.client.set.await_count == 1
        args, kwargs = valkey.client.set.await_args
        assert args[0] == "SE:status:engine"
        payload = json.loads(args[1])
        assert payload["counts"]["pre_watchlist_in_flight"] == 3
        assert payload["counts"]["watchlist_active"] == 11
        assert payload["counts"]["hotlist_active"] == 3
        assert payload["counts"]["hotlist_dormant"] == 2
        assert payload["counts"]["hotlist_monitoring"] == 5
        assert payload["counts"]["signaled_tracking_active"] == 2
        assert payload["counts"]["signaled_total"] == 7
        assert payload["counts"]["signals_fired_5m"] == 2
        assert payload["counts"]["signals_fired_1h"] == 5
        assert payload["counts"]["signals_fired_6h"] == 9
        assert payload["counts"]["signals_fired_24h"] == 14
        assert payload["counts"]["new_mints_5m"] == 9
        assert payload["counts"]["new_mints_15m"] == 27
        assert payload["counts"]["pre_admitted_5m"] == 8
        assert payload["counts"]["pre_admitted_15m"] == 22
        assert payload["counts"]["watch_promoted_15m"] == 4
        assert payload["counts"]["graduations_seen_15m"] == 6
        assert payload["counts"]["pumpswap_unsupported_quote_pairs_5m"] == 1
        assert payload["counts"]["pumpswap_unsupported_quote_pairs_15m"] == 2
        assert payload["counts"]["candidate_detected"] == 2
        assert payload["counts"]["candidate_detected_5m"] == 3
        assert payload["counts"]["candidate_detected_15m"] == 11
        assert payload["counts"]["candidate_hard_filtered"] == 1
        assert payload["counts"]["candidate_quality_checked"] == 4
        assert payload["counts"]["candidate_momentum_tracking"] == 5
        assert payload["counts"]["candidate_watch_low_cadence"] == 2
        assert payload["counts"]["candidate_signaled"] == 6
        assert payload["counts"]["candidate_discarded"] == 3
        assert payload["last_signal_at"] == "2026-03-23T23:00:00Z"
        assert payload["feed_freshness"]["pumpportal"]["last_message_ago_s"] == 12.5
        assert payload["feed_freshness"]["pumpportal"]["is_stale"] is False
        assert payload["feed_freshness"]["raydium"]["last_message_ago_s"] == 45.0
        assert payload["any_down"] == []
        assert payload["any_degraded"] == ["pumpportal"]
        assert kwargs["ex"] == 180

    async def test_stop_sets_event(self):
        worker, _ = make_worker()
        await worker.stop()
        assert worker._stop_event.is_set()
