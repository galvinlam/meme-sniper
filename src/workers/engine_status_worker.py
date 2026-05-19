"""Periodic engine status snapshot publisher."""

import asyncio
import json
import os
from datetime import datetime, timezone

import structlog

from src.infrastructure.valkey_client import ValkeyClient
from src.services.activity_store import ActivityStore
from src.services.candidate_store import CandidateStore, CandidateStatus
from src.services.hotlist_store import HotlistStore
from src.services.ledger import Ledger, VALKEY_INDEX_KEY as LEDGER_INDEX_KEY
from src.services.pre_watchlist_store import PreWatchlistStore
from src.services.watchlist_store import WatchlistStore
from src.utils.health import HealthMonitor

logger = structlog.get_logger(__name__)


class EngineStatusWorker:
    """Writes a compact engine-health/status snapshot into Valkey."""

    def __init__(
        self,
        valkey: ValkeyClient,
        health_monitor: HealthMonitor,
        pre_watchlist_store: PreWatchlistStore,
        watchlist_store: WatchlistStore,
        hotlist_store: HotlistStore,
        ledger: Ledger,
        activity_store: ActivityStore | None = None,
        candidate_store: CandidateStore | None = None,
        feed_sources: dict[str, object] | None = None,
        features: dict[str, bool] | None = None,
        interval_seconds: float = 60.0,
        status_key: str | None = None,
    ) -> None:
        self._valkey = valkey
        self._health_monitor = health_monitor
        self._pre_watchlist_store = pre_watchlist_store
        self._watchlist_store = watchlist_store
        self._hotlist_store = hotlist_store
        self._ledger = ledger
        self._activity_store = activity_store
        self._candidate_store = candidate_store
        self._feed_sources = feed_sources or {}
        self._features = features or {}
        self._interval = interval_seconds
        bot_id = os.environ.get("BOT_ID", "SE")
        self._status_key = status_key or f"{bot_id}:status:engine"
        self._stop_event = asyncio.Event()

    async def start(self) -> None:
        logger.info(
            "engine_status_worker_started",
            interval_seconds=self._interval,
            status_key=self._status_key,
        )
        while not self._stop_event.is_set():
            try:
                await self._publish_snapshot()
            except Exception as e:
                logger.warning("engine_status_snapshot_failed", error=str(e))

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval)
            except asyncio.TimeoutError:
                pass

        logger.info("engine_status_worker_stopped")

    async def stop(self) -> None:
        self._stop_event.set()

    async def _publish_snapshot(self) -> None:
        pre_watchlist_in_flight = len(await self._pre_watchlist_store.get_all_monitoring())
        watchlist_active = await self._watchlist_store.size()
        active_entries = await self._hotlist_store.get_all_active()
        monitoring_entries = await self._hotlist_store.get_all_monitoring()
        hotlist_active = len(active_entries)
        hotlist_dormant = sum(1 for entry in monitoring_entries if str(entry.status.value) == "dormant")
        hotlist_monitoring = len(monitoring_entries)
        signaled_tracking_active = await self._hotlist_store.tracking_size()
        signaled_total = await self._valkey.client.scard("signaled_tokens")
        candidate_detected = 0
        candidate_hard_filtered = 0
        candidate_quality_checked = 0
        candidate_momentum_tracking = 0
        candidate_watch_low_cadence = 0
        candidate_signaled = 0
        candidate_discarded = 0
        candidate_detected_5m = 0
        candidate_detected_15m = 0
        if self._candidate_store is not None:
            candidate_detected = len(
                await self._candidate_store.get_by_status(CandidateStatus.DETECTED)
            )
            candidate_hard_filtered = len(
                await self._candidate_store.get_by_status(CandidateStatus.HARD_FILTERED)
            )
            candidate_quality_checked = len(
                await self._candidate_store.get_by_status(CandidateStatus.QUALITY_CHECKED)
            )
            candidate_momentum_tracking = len(
                await self._candidate_store.get_by_status(CandidateStatus.MOMENTUM_TRACKING)
            )
            candidate_watch_low_cadence = len(
                await self._candidate_store.get_by_status(CandidateStatus.WATCH_LOW_CADENCE)
            )
            candidate_signaled = len(
                await self._candidate_store.get_by_status(CandidateStatus.SIGNALED)
            )
            candidate_discarded = len(
                await self._candidate_store.get_by_status(CandidateStatus.DISCARDED)
            )

        now = datetime.now(timezone.utc)
        now_epoch = now.timestamp()
        signals_fired_5m = await self._valkey.client.zcount(
            LEDGER_INDEX_KEY,
            now_epoch - 300,
            now_epoch,
        )
        signals_fired_1h = await self._valkey.client.zcount(
            LEDGER_INDEX_KEY,
            now_epoch - 3600,
            now_epoch,
        )
        signals_fired_6h = await self._valkey.client.zcount(
            LEDGER_INDEX_KEY,
            now_epoch - 21600,
            now_epoch,
        )
        signals_fired_24h = await self._valkey.client.zcount(
            LEDGER_INDEX_KEY,
            now_epoch - 86400,
            now_epoch,
        )
        new_mints_5m = 0
        new_mints_15m = 0
        pre_admitted_5m = 0
        pre_admitted_15m = 0
        watch_promoted_15m = 0
        graduations_seen_15m = 0
        pumpswap_direct_pools_5m = 0
        pumpswap_direct_pools_15m = 0
        pumpswap_unsupported_quote_pairs_5m = 0
        pumpswap_unsupported_quote_pairs_15m = 0
        raydium_direct_pools_5m = 0
        raydium_direct_pools_15m = 0
        raydium_graduations_15m = 0
        if self._activity_store is not None:
            new_mints_5m = await self._activity_store.count_recent("pumpportal_new_mint", 300)
            new_mints_15m = await self._activity_store.count_recent("pumpportal_new_mint", 900)
            pre_admitted_5m = await self._activity_store.count_recent("pre_watchlist_admitted", 300)
            pre_admitted_15m = await self._activity_store.count_recent("pre_watchlist_admitted", 900)
            watch_promoted_15m = await self._activity_store.count_recent("watchlist_promoted", 900)
            graduations_seen_15m = (
                await self._activity_store.count_recent("pumpportal_graduation", 900)
                + await self._activity_store.count_recent("pumpswap_migration", 900)
            )
            pumpswap_direct_pools_5m = await self._activity_store.count_recent("pumpswap_direct_pool", 300)
            pumpswap_direct_pools_15m = await self._activity_store.count_recent("pumpswap_direct_pool", 900)
            pumpswap_unsupported_quote_pairs_5m = await self._activity_store.count_recent(
                "pumpswap_unsupported_quote_pair",
                300,
            )
            pumpswap_unsupported_quote_pairs_15m = await self._activity_store.count_recent(
                "pumpswap_unsupported_quote_pair",
                900,
            )
            raydium_direct_pools_5m = await self._activity_store.count_recent("raydium_direct_pool", 300)
            raydium_direct_pools_15m = await self._activity_store.count_recent("raydium_direct_pool", 900)
            raydium_graduations_15m = await self._activity_store.count_recent("raydium_graduation", 900)
            candidate_detected_5m = await self._activity_store.count_recent("candidate_detected", 300)
            candidate_detected_15m = await self._activity_store.count_recent("candidate_detected", 900)

        if not bool(self._features.get("mint_watch_pipeline_enabled", True)):
            pre_watchlist_in_flight = 0
            watchlist_active = 0
            new_mints_5m = 0
            new_mints_15m = 0
            pre_admitted_5m = 0
            pre_admitted_15m = 0
            watch_promoted_15m = 0

        recent = await self._ledger.list_recent(limit=1)
        last_signal_at = recent[0].timestamp if recent else None

        providers = self._health_monitor.get_all()
        if not bool(self._features.get("pumpportal_enabled", True)):
            providers.pop("pumpportal", None)
        any_down = [name for name, status in providers.items() if status.get("status") == "down"]
        any_degraded = [
            name for name, status in providers.items() if status.get("status") == "degraded"
        ]
        feed_freshness = {}
        for name, source in self._feed_sources.items():
            getter = getattr(source, "get_feed_freshness", None)
            if not callable(getter):
                continue
            try:
                feed_freshness[name] = getter()
            except Exception as e:
                feed_freshness[name] = {"error": str(e)}
        if not bool(self._features.get("pumpportal_enabled", True)):
            feed_freshness.pop("pumpportal", None)

        snapshot = {
            "updated_at": now.isoformat().replace("+00:00", "Z"),
            "providers": providers,
            "feed_freshness": feed_freshness,
            "any_down": any_down,
            "any_degraded": any_degraded,
            "features": self._features,
            "counts": {
                "pre_watchlist_in_flight": pre_watchlist_in_flight,
                "watchlist_active": watchlist_active,
                "hotlist_active": hotlist_active,
                "hotlist_dormant": hotlist_dormant,
                "hotlist_monitoring": hotlist_monitoring,
                "signaled_tracking_active": signaled_tracking_active,
                "signaled_total": signaled_total,
                "signals_fired_5m": signals_fired_5m,
                "signals_fired_1h": signals_fired_1h,
                "signals_fired_6h": signals_fired_6h,
                "signals_fired_24h": signals_fired_24h,
                "new_mints_5m": new_mints_5m,
                "new_mints_15m": new_mints_15m,
                "pre_admitted_5m": pre_admitted_5m,
                "pre_admitted_15m": pre_admitted_15m,
                "watch_promoted_15m": watch_promoted_15m,
                "graduations_seen_15m": graduations_seen_15m,
                "pumpswap_direct_pools_5m": pumpswap_direct_pools_5m,
                "pumpswap_direct_pools_15m": pumpswap_direct_pools_15m,
                "pumpswap_unsupported_quote_pairs_5m": pumpswap_unsupported_quote_pairs_5m,
                "pumpswap_unsupported_quote_pairs_15m": pumpswap_unsupported_quote_pairs_15m,
                "raydium_direct_pools_5m": raydium_direct_pools_5m,
                "raydium_direct_pools_15m": raydium_direct_pools_15m,
                "raydium_graduations_15m": raydium_graduations_15m,
                "candidate_detected": candidate_detected,
                "candidate_detected_5m": candidate_detected_5m,
                "candidate_detected_15m": candidate_detected_15m,
                "candidate_hard_filtered": candidate_hard_filtered,
                "candidate_quality_checked": candidate_quality_checked,
                "candidate_momentum_tracking": candidate_momentum_tracking,
                "candidate_watch_low_cadence": candidate_watch_low_cadence,
                "candidate_signaled": candidate_signaled,
                "candidate_discarded": candidate_discarded,
            },
            "last_signal_at": last_signal_at,
        }

        await self._valkey.client.set(
            self._status_key,
            json.dumps(snapshot),
            ex=max(int(self._interval * 3), 60),
        )
        logger.info(
            "engine_status_snapshot",
            status_key=self._status_key,
            pre_watchlist_in_flight=pre_watchlist_in_flight,
            watchlist_active=watchlist_active,
            hotlist_active=hotlist_active,
            hotlist_dormant=hotlist_dormant,
            hotlist_monitoring=hotlist_monitoring,
            signaled_tracking_active=signaled_tracking_active,
            signaled_total=signaled_total,
            signals_fired_5m=signals_fired_5m,
            signals_fired_1h=signals_fired_1h,
            signals_fired_6h=signals_fired_6h,
            signals_fired_24h=signals_fired_24h,
            new_mints_5m=new_mints_5m,
            new_mints_15m=new_mints_15m,
            pre_admitted_5m=pre_admitted_5m,
            pre_admitted_15m=pre_admitted_15m,
            watch_promoted_15m=watch_promoted_15m,
            graduations_seen_15m=graduations_seen_15m,
            pumpswap_direct_pools_5m=pumpswap_direct_pools_5m,
            pumpswap_direct_pools_15m=pumpswap_direct_pools_15m,
            pumpswap_unsupported_quote_pairs_5m=pumpswap_unsupported_quote_pairs_5m,
            pumpswap_unsupported_quote_pairs_15m=pumpswap_unsupported_quote_pairs_15m,
            raydium_direct_pools_5m=raydium_direct_pools_5m,
            raydium_direct_pools_15m=raydium_direct_pools_15m,
            raydium_graduations_15m=raydium_graduations_15m,
            candidate_detected=candidate_detected,
            candidate_detected_5m=candidate_detected_5m,
            candidate_detected_15m=candidate_detected_15m,
            candidate_hard_filtered=candidate_hard_filtered,
            candidate_quality_checked=candidate_quality_checked,
            candidate_momentum_tracking=candidate_momentum_tracking,
            candidate_watch_low_cadence=candidate_watch_low_cadence,
            candidate_signaled=candidate_signaled,
            candidate_discarded=candidate_discarded,
            features=self._features,
            feed_freshness=feed_freshness,
            any_down=any_down,
            any_degraded=any_degraded,
        )
