"""Post-signal tracking worker for live market-state updates after first signal."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock

import structlog
from solders.pubkey import Pubkey

from src.domain.events import PumpSwapPoolRemovedEvent, SignalUpdateEvent, TradeSignalEvent
from src.domain.models import DetectionMode, TradeVenue
from src.services.market_snapshot_service import MarketSnapshotRequest, MarketSnapshotService
from src.services.hotlist_store import (
    HOTLIST_DEAD_TOKEN_LIQUIDITY_USD,
    HotlistStore,
    HotlistEntry,
    HotlistStatus,
)
from src.services.signal_quality_store import SignalQualityStore
from src.services.token_identity_policy import denylisted_market_identity_match
from src.utils.health import HealthMonitor
from src.utils.pumpswap_pool import decode_pumpswap_pool_account_response
from src.workers.hotlist_momentum_worker import HotlistMomentumWorker

logger = structlog.get_logger(__name__)

GECKO_CACHE_FRESHNESS_SECONDS = 90.0


def _component_int(components: dict, key: str, default: int = 0) -> int:
    value = components.get(key, default)
    if value is None:
        return default
    return int(value)


def _component_float(components: dict, key: str, default: float = 0.0) -> float:
    value = components.get(key, default)
    if value is None:
        return default
    return float(value)


class SignaledTrackingWorker:
    """Refresh signaled mints for a bounded window and publish `signal_update` snapshots."""

    def __init__(
        self,
        hotlist_store: HotlistStore,
        scorer: HotlistMomentumWorker,
        event_bus,
        health_monitor: HealthMonitor | None = None,
        quality_store: SignalQualityStore | None = None,
        market_snapshot_service: MarketSnapshotService | None = None,
        interval_seconds: float = 60.0,
        tracking_ttl_seconds: float = 4500.0,
        slow_runner_tracking_ttl_seconds: float = 10_800.0,
        min_liq_usd: float = 5_000.0,
        max_inactive_cycles: int = 3,
        market_cache_max_age_seconds: float = 45.0,
        reentry_extended_tracking_ttl_seconds: float = 14_400.0,
        reentry_min_peak_conviction: float = 75.0,
        reentry_min_peak_liq_usd: float = 70_000.0,
        reentry_min_peak_volume_m5: float = 100_000.0,
        reentry_min_liq_retention_ratio: float = 0.78,
        reentry_min_volume_retention_ratio: float = 0.35,
        reentry_min_pullback_ratio: float = 0.18,
        reentry_breakout_buffer_ratio: float = 0.03,
        reentry_min_buy_pressure_ratio: float = 0.72,
        reentry_min_buyer_breadth_ratio: float = 0.55,
        reentry_min_price_change_m1: float = 6.0,
        reentry_min_volume_reaccel_ratio: float = 1.5,
        reentry_min_liq_rebuild_ratio: float = 0.85,
    ) -> None:
        self.hotlist_store = hotlist_store
        self.scorer = scorer
        self.event_bus = event_bus
        self.health_monitor = health_monitor
        self.quality_store = quality_store
        self.market_snapshot_service = market_snapshot_service
        self.interval_seconds = interval_seconds
        self.tracking_ttl_seconds = tracking_ttl_seconds
        self.slow_runner_tracking_ttl_seconds = max(
            self.tracking_ttl_seconds, float(slow_runner_tracking_ttl_seconds)
        )
        self.min_liq_usd = min_liq_usd
        self.max_inactive_cycles = max(1, max_inactive_cycles)
        self.market_cache_max_age_seconds = max(1.0, float(market_cache_max_age_seconds))
        self.reentry_extended_tracking_ttl_seconds = max(
            self.tracking_ttl_seconds, float(reentry_extended_tracking_ttl_seconds)
        )
        self.reentry_min_peak_conviction = float(reentry_min_peak_conviction)
        self.reentry_min_peak_liq_usd = float(reentry_min_peak_liq_usd)
        self.reentry_min_peak_volume_m5 = float(reentry_min_peak_volume_m5)
        self.reentry_min_liq_retention_ratio = float(reentry_min_liq_retention_ratio)
        self.reentry_min_volume_retention_ratio = float(reentry_min_volume_retention_ratio)
        self.reentry_min_pullback_ratio = float(reentry_min_pullback_ratio)
        self.reentry_breakout_buffer_ratio = float(reentry_breakout_buffer_ratio)
        self.reentry_min_buy_pressure_ratio = float(reentry_min_buy_pressure_ratio)
        self.reentry_min_buyer_breadth_ratio = float(reentry_min_buyer_breadth_ratio)
        self.reentry_min_price_change_m1 = float(reentry_min_price_change_m1)
        self.reentry_min_volume_reaccel_ratio = float(reentry_min_volume_reaccel_ratio)
        self.reentry_min_liq_rebuild_ratio = float(reentry_min_liq_rebuild_ratio)
        self._running = False

    async def start(self) -> None:
        self._running = True
        self.event_bus.subscribe("pumpswap_pool_removed", self._on_pumpswap_pool_removed)
        logger.info(
            "signaled_tracking_worker_started",
            interval_seconds=self.interval_seconds,
            tracking_ttl_seconds=self.tracking_ttl_seconds,
            slow_runner_tracking_ttl_seconds=self.slow_runner_tracking_ttl_seconds,
            min_liq_usd=self.min_liq_usd,
            max_inactive_cycles=self.max_inactive_cycles,
            market_cache_max_age_seconds=self.market_cache_max_age_seconds,
        )
        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("signaled_tracking_cycle_error", error=str(e))
            await asyncio.sleep(self.interval_seconds)

    async def stop(self) -> None:
        self._running = False
        self.event_bus.unsubscribe("pumpswap_pool_removed", self._on_pumpswap_pool_removed)
        logger.info("signaled_tracking_worker_stopped")

    async def _run_cycle(self) -> None:
        entries = await self.hotlist_store.get_all_tracking()
        if not entries:
            logger.debug("signaled_tracking_cycle_empty")
            return

        market_data_map = await self.scorer._fetch_market_data(entries)
        market_data_map = await self._refresh_live_market_data(
            entries=entries,
            market_data_map=market_data_map,
        )
        updated = 0
        completed = 0

        for entry in entries:
            try:
                age_seconds = max(0.0, time.time() - float(entry.t_signaled or entry.t_added))
                if age_seconds >= self._tracking_ttl_seconds_for_entry(entry):
                    await self.hotlist_store.complete_tracking(entry.mint, "ttl_elapsed")
                    completed += 1
                    continue

                market_data = market_data_map.get(entry.mint, {})
                identity_match = self._denylisted_identity_match(entry, market_data)
                if identity_match is not None:
                    await self.hotlist_store.complete_tracking(
                        entry.mint,
                        identity_match.reason,
                    )
                    completed += 1
                    logger.info(
                        "signaled_tracking_completed_denylisted_identity",
                        mint=entry.mint,
                        trade_venue=entry.trade_venue.value,
                        detection_mode=entry.detection_mode.value,
                        matched_field=identity_match.field,
                        matched_value=identity_match.value,
                        market_data_source=market_data.get("_market_data_source"),
                    )
                    continue
                market_data_source = str(market_data.get("_market_data_source") or "")
                cached_gecko = entry.cached_gecko_snapshot or {}
                gecko_data = self._resolve_gecko_data(
                    entry=entry,
                    market_data=market_data,
                    market_data_source=market_data_source,
                )
                freshness_context = self._build_freshness_context(
                    entry=entry,
                    market_data=market_data,
                    market_data_source=market_data_source,
                    gecko_data=gecko_data,
                )
                await self.scorer._maybe_backfill_pool_address(entry, gecko_data)
                conviction, components = self.scorer._compute_conviction_detailed(entry, gecko_data)
                if not components and cached_gecko:
                    conviction, components = self.scorer._compute_conviction_detailed(entry, cached_gecko)
                if not components and market_data:
                    conviction, components = self.scorer._compute_conviction_detailed(entry, market_data)
                if not components and cached_gecko:
                    conviction, components = self.scorer._compute_conviction_detailed(entry, cached_gecko)
                if components and gecko_data:
                    await self.hotlist_store.update_cached_gecko_snapshot(entry.mint, gecko_data)
                new_history = entry.conviction_history + [conviction]
                next_cycle_count = entry.cycle_count + 1
                conviction, components, maturity_score, maturity_delta = (
                    self.scorer._finalize_conviction_and_components(
                        entry=entry,
                        conviction=conviction,
                        components=components,
                        next_cycle_count=next_cycle_count,
                    )
                )
                merge_fn = self._get_optional_scorer_callable(
                    "_merge_pumpswap_market_structure_components"
                )
                if callable(merge_fn):
                    components = merge_fn(
                        entry=entry,
                        market_data=market_data,
                        components=components,
                    )
                observed_at = float(
                    market_data.get("updated_at")
                    or entry.cached_gecko_snapshot_updated_at
                    or time.time()
                )
                build_buckets_fn = self._get_optional_scorer_callable(
                    "_build_m1_volume_buckets"
                )
                if callable(build_buckets_fn):
                    m1_volume_buckets = build_buckets_fn(
                        entry=entry,
                        observed_at=observed_at,
                        components=components,
                    )
                else:
                    m1_volume_buckets = list(entry.m1_volume_buckets or [])
                detect_cliff_fn = self._get_optional_scorer_callable(
                    "_detect_m1_volume_cliff"
                )
                if callable(detect_cliff_fn):
                    m1_volume_cliff, m1_volume_cliff_context = detect_cliff_fn(
                        m1_volume_buckets=m1_volume_buckets,
                        observed_at=observed_at,
                    )
                else:
                    m1_volume_cliff, m1_volume_cliff_context = False, {}
                components["m1_volume_cliff"] = m1_volume_cliff
                if m1_volume_cliff_context:
                    components.update(m1_volume_cliff_context)

                await self.hotlist_store.update_conviction(
                    entry.mint,
                    conviction,
                    new_history,
                    momentum_score=float(components.get("momentum_score", 0.0)),
                    structure_score=float(components.get("structure_score", 0.0)),
                    maturity_score=maturity_score,
                    maturity_delta=maturity_delta,
                    maturity_phase=str(components.get("maturity_phase", "noise")),
                    m1_volume_buckets=m1_volume_buckets,
                    new_buyers_ratio=float(components.get("new_buyers_ratio", 0.0)),
                    top_wallet_share_estimate=float(
                        components.get("top_wallet_share_estimate", 0.0)
                    ),
                    liq_usd=float(components.get("liq_usd", 0.0)),
                    volume_m5=float(components.get("volume_m5", 0.0)),
                    m5_buys=_component_int(components, "m5_buys"),
                    price_usd=float(components.get("price_usd", 0.0) or 0.0),
                    price_observed_at=observed_at,
                )

                liq_usd = float(components.get("liq_usd", 0.0))
                liq_known = components.get("liq_known")
                if liq_known is None:
                    liq_known = liq_usd > 0.0
                if liq_known and liq_usd < HOTLIST_DEAD_TOKEN_LIQUIDITY_USD:
                    if await self.hotlist_store.handle_dead_token_liquidity(
                        entry.mint,
                        liquidity_usd=liq_usd,
                        context="signaled_tracking_refresh",
                    ):
                        await self.event_bus.publish(
                            "signal_update",
                            self._build_terminal_signal_update(
                                entry=entry,
                                conviction=float(entry.latest_conviction or 0.0),
                                liq_usd=liq_usd,
                                tracking_reason="dead_liquidity",
                                posture_reasons=["critical_liquidity", "dead_liquidity"],
                                structure_warnings=["dead_liquidity"],
                            ),
                        )
                        completed += 1
                    continue
                volume_m5 = float(components.get("volume_m5", 0.0))
                m5_buyers = _component_int(components, "m5_buyers")
                m5_sellers = _component_int(components, "m5_sellers")
                inactive = liq_usd < self.min_liq_usd or volume_m5 <= 0.0
                next_inactive_cycles = (
                    entry.tracking_inactive_cycles + 1 if inactive else 0
                )
                reserve_context = await self._get_exit_liquidity_context(entry)
                await self.hotlist_store.update_pool_reserve_snapshot(
                    entry.mint,
                    pool_base_reserve_raw=int(reserve_context.get("pool_base_reserve_raw") or 0),
                    pool_quote_reserve_raw=int(reserve_context.get("pool_quote_reserve_raw") or 0),
                    exit_liquidity_status=reserve_context.get("exit_liquidity_status"),
                    exit_liquidity_reason=reserve_context.get("exit_liquidity_reason"),
                )
                await self.hotlist_store.update_tracking_market_peaks(
                    entry.mint,
                    volume_m5=volume_m5,
                    m5_buyers=m5_buyers,
                    liq_usd=liq_usd,
                    price_change_m5=float(components.get("price_change_m5", 0.0)),
                )
                await self.hotlist_store.mark_tracking_update(entry.mint, inactive=inactive)
                exit_context = self._classify_exit_state(
                    entry=entry,
                    conviction=conviction,
                    volume_m5=volume_m5,
                    m5_buyers=m5_buyers,
                    m5_sellers=m5_sellers,
                    buyer_identity_available=bool(components.get("buyer_identity_available", False)),
                    buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0)),
                    new_buyers_ratio=float(components.get("new_buyers_ratio", 0.0)),
                    maturity_score=maturity_score,
                    maturity_delta=maturity_delta,
                    exit_liquidity_status=reserve_context.get("exit_liquidity_status"),
                    tracking_status="inactive" if inactive else "active",
                )
                price_change_m5 = float(components.get("price_change_m5", 0.0))

                signal_price_usd = await self._get_signal_price_usd(entry)

                posture_context = self._classify_market_context(
                    entry=entry,
                    conviction=conviction,
                    liq_usd=liq_usd,
                    price_usd=components.get("price_usd"),
                    volume_m5=volume_m5,
                    volume_m15=float(components.get("volume_m15", 0.0)),
                    price_change_m5=price_change_m5,
                    price_change_m15=float(components.get("price_change_m15", 0.0)),
                    volume_acceleration=float(components.get("volume_acceleration", 0.0)),
                    m1_volume_cliff=bool(components.get("m1_volume_cliff", False)),
                    m5_buyers=m5_buyers,
                    buyer_identity_available=bool(components.get("buyer_identity_available", False)),
                    buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0)),
                    buyer_breadth_ratio=_component_float(components, "buyer_breadth_ratio"),
                    new_buyers_ratio=float(components.get("new_buyers_ratio", 0.0)),
                    top_wallet_share_estimate=float(
                        components.get("top_wallet_share_estimate", 0.0)
                    ),
                    unique_traders_m5=_component_int(components, "unique_traders_m5"),
                    two_sided_signer_ratio=float(
                        components.get("two_sided_signer_ratio", 0.0)
                    ),
                    same_signer_flip_ratio=float(
                        components.get("same_signer_flip_ratio", 0.0)
                    ),
                    momentum_score=float(components.get("momentum_score", 0.0)),
                    maturity_score=maturity_score,
                    maturity_delta=maturity_delta,
                    exit_state=exit_context["exit_state"],
                    exit_liquidity_status=reserve_context.get("exit_liquidity_status"),
                    tracking_status="inactive" if inactive else "active",
                    signal_price_usd=signal_price_usd,
                )
                reentry_decision = self._evaluate_reentry_lane(
                    entry=entry,
                    price_usd=float(components.get("price_usd", 0.0) or 0.0),
                    liq_usd=liq_usd,
                    volume_m5=volume_m5,
                    buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0)),
                    buyer_breadth_ratio=_component_float(components, "buyer_breadth_ratio"),
                    m5_buyers=m5_buyers,
                    m5_sellers=m5_sellers,
                    price_change_m1=float(components.get("price_change_m1", 0.0) or 0.0),
                    market_posture=posture_context["market_posture"],
                    tracking_status="inactive" if inactive else "active",
                    observed_at=observed_at,
                )
                await self.hotlist_store.update_tracking_posture(
                    entry.mint,
                    market_posture=posture_context["market_posture"],
                    posture_reasons=posture_context["posture_reasons"],
                )
                await self.hotlist_store.update_signal_stage(
                    entry.mint,
                    reentry_decision["stage"],
                )

                update = SignalUpdateEvent(
                    signal_id=entry.last_signal_id or "",
                    mint=entry.mint,
                    source=entry.source,
                    conviction=conviction,
                    pool_address=entry.pool_address or None,
                    price_usd=components.get("price_usd"),
                    liq_usd=liq_usd,
                    price_change_m5=float(components.get("price_change_m5", 0.0)),
                    volume_m5=volume_m5,
                    volume_m15=float(components.get("volume_m15", 0.0)),
                    volume_acceleration=float(components.get("volume_acceleration", 0.0)),
                    m5_buys=_component_int(components, "m5_buys"),
                    m5_sells=_component_int(components, "m5_sells"),
                    m5_buyers=m5_buyers,
                    m5_sellers=m5_sellers,
                    buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0)),
                    buyer_breadth_ratio=_component_float(components, "buyer_breadth_ratio"),
                    momentum_score=float(components.get("momentum_score", 0.0)),
                    structure_score=float(components.get("structure_score", 0.0)),
                    maturity_score=maturity_score,
                    maturity_delta=maturity_delta,
                    maturity_phase=components.get("maturity_phase"),
                    signal_profile=components.get("signal_profile"),
                    continuation_style=components.get("continuation_style"),
                    is_mature=components.get("is_mature"),
                    tradeable_signal_lane=entry.last_tradeable_signal_lane,
                    signal_time_horizon=entry.last_signal_time_horizon,
                    expected_development_window_seconds=entry.last_expected_development_window_seconds,
                    new_buyers_ratio=float(components.get("new_buyers_ratio", 0.0)),
                    top_wallet_share_estimate=float(
                        components.get("top_wallet_share_estimate", 0.0)
                    ),
                    conviction_model=components.get("conviction_model"),
                    cycle_count=next_cycle_count,
                    source_detail=entry.source_detail,
                    source_platform=entry.source_platform.value,
                    trade_venue=entry.trade_venue.value,
                    detection_mode=entry.detection_mode.value,
                    pool_base_reserve_raw=reserve_context.get("pool_base_reserve_raw"),
                    pool_quote_reserve_raw=reserve_context.get("pool_quote_reserve_raw"),
                    pool_base_reserve_delta_pct=reserve_context.get("pool_base_reserve_delta_pct"),
                    pool_quote_reserve_delta_pct=reserve_context.get("pool_quote_reserve_delta_pct"),
                    exit_liquidity_status=reserve_context.get("exit_liquidity_status"),
                    exit_liquidity_reason=reserve_context.get("exit_liquidity_reason"),
                    market_posture=posture_context["market_posture"],
                    posture_reasons=posture_context["posture_reasons"],
                    structure_warnings=posture_context["structure_warnings"],
                    participation=posture_context["participation"],
                    data_confidence=self._classify_data_confidence(freshness_context),
                    extension_state=posture_context["extension_state"],
                    se_degraded=freshness_context["se_degraded"],
                    provider_health=freshness_context["provider_health"],
                    provider_health_components=freshness_context["provider_health_components"],
                    provider_rate_limited=freshness_context["provider_rate_limited"],
                    provider_fallback=freshness_context["provider_fallback"],
                    market_data_source=freshness_context["market_data_source"],
                    realtime_structure_confidence=freshness_context["realtime_structure_confidence"],
                    realtime_structure_reason=freshness_context["realtime_structure_reason"],
                    price_extension_pct_from_signal=posture_context["price_extension_pct_from_signal"],
                    post_signal_peak_conviction=posture_context["post_signal_peak_conviction"],
                    post_signal_peak_volume_m5=posture_context["post_signal_peak_volume_m5"],
                    post_signal_peak_liq_usd=posture_context["post_signal_peak_liq_usd"],
                    post_signal_peak_price_change_m5=posture_context["post_signal_peak_price_change_m5"],
                    conviction_from_peak_pct=posture_context["conviction_from_peak_pct"],
                    volume_from_peak_pct=posture_context["volume_from_peak_pct"],
                    liq_from_peak_pct=posture_context["liq_from_peak_pct"],
                    price_from_peak_pct=posture_context["price_from_peak_pct"],
                    tracking_status="inactive" if inactive else "active",
                    tracking_reason=self._tracking_reason_for_posture(
                        posture_context["market_posture"]
                    ),
                )
                await self.event_bus.publish("signal_update", update)
                if self.quality_store and entry.last_signal_id:
                    await self.quality_store.update_latest_snapshot(
                        entry.last_signal_id,
                        self._build_quality_snapshot(
                            entry=entry,
                            components=components,
                            age_seconds=age_seconds,
                            conviction=conviction,
                            gecko_snapshot_stale=bool(
                                freshness_context.get("cached_gecko_snapshot_stale")
                            ),
                        ),
                    )
                if reentry_decision["fire"]:
                    await self.event_bus.publish(
                        "trade_signal",
                        self._build_reentry_trade_signal(
                            entry=entry,
                            conviction=conviction,
                            components=components,
                            market_data_source=freshness_context["market_data_source"],
                        ),
                    )
                updated += 1

                if next_inactive_cycles >= self.max_inactive_cycles:
                    await self.event_bus.publish(
                        "signal_update",
                        replace(
                            update,
                            market_posture="broken",
                            posture_reasons=list(
                                dict.fromkeys(list(update.posture_reasons or []) + ["inactive_market"])
                            ),
                            tracking_status="inactive",
                            tracking_reason="inactive_market",
                        ),
                    )
                    await self.hotlist_store.complete_tracking(entry.mint, "inactive_market")
                    completed += 1
            except Exception as e:
                logger.error("signaled_tracking_entry_error", mint=entry.mint, error=str(e))

        logger.info(
            "signaled_tracking_cycle_complete",
            total=len(entries),
            updated=updated,
            completed=completed,
        )

    async def _refresh_live_market_data(
        self,
        *,
        entries: list[HotlistEntry],
        market_data_map: dict[str, dict],
    ) -> dict[str, dict]:
        refreshed = dict(market_data_map)
        mints = [entry.mint for entry in entries]
        if not mints:
            if self.market_snapshot_service is not None:
                await self.market_snapshot_service.clear_interest("signaled_tracking")
            return refreshed

        if self.market_snapshot_service is not None:
            requests = [
                self._build_market_snapshot_request(
                    entry,
                    refreshed.get(entry.mint, {}),
                )
                for entry in entries
            ]
            await self.market_snapshot_service.replace_interest("signaled_tracking", requests)
            live_data = await self.market_snapshot_service.batch_get(requests)
            refreshed.update(live_data)
            return refreshed

        market_client = getattr(self.scorer, "market_client", None)
        if market_client is not None:
            try:
                live_data = await market_client.batch_get_token_data(mints)
            except Exception as e:
                logger.warning("signaled_tracking_live_gecko_refresh_failed", error=str(e))
            else:
                for mint, snapshot in live_data.items():
                    snapshot["_market_data_source"] = "gecko"
                    refreshed[mint] = self._overlay_live_market_snapshot(
                        entry=next((entry for entry in entries if entry.mint == mint), None),
                        live_snapshot=snapshot,
                        existing_snapshot=refreshed.get(mint, {}),
                    )

        missing = [mint for mint in mints if mint not in refreshed or not refreshed.get(mint)]
        fallback_client = getattr(self.scorer, "fallback_client", None)
        if missing and fallback_client is not None:
            try:
                fallback_data = await fallback_client.batch_get_token_data(missing)
            except Exception as e:
                logger.warning("signaled_tracking_live_fallback_refresh_failed", error=str(e))
            else:
                entry_map = {entry.mint: entry for entry in entries}
                for mint, snapshot in fallback_data.items():
                    if mint in refreshed and refreshed.get(mint):
                        continue
                    snapshot["_market_data_source"] = "dexscreener"
                    refreshed[mint] = self._overlay_live_market_snapshot(
                        entry=entry_map.get(mint),
                        live_snapshot=snapshot,
                        existing_snapshot=market_data_map.get(mint, {}),
                    )

        return refreshed

    def _overlay_live_market_snapshot(
        self,
        *,
        entry: HotlistEntry | None,
        live_snapshot: dict,
        existing_snapshot: dict,
    ) -> dict:
        merged = dict(live_snapshot)
        merge_direct_pool = self._get_optional_scorer_callable("_merge_direct_pool_market_snapshot")
        if (
            entry is not None
            and entry.trade_venue == TradeVenue.PUMPSWAP
            and entry.detection_mode == DetectionMode.DIRECT_POOL
            and callable(merge_direct_pool)
        ):
            return merge_direct_pool(
                base_snapshot=merged,
                tape_snapshot=existing_snapshot or None,
            )

        for key in (
            "volume_m1",
            "price_change_m1",
            "unique_traders_m5",
            "two_sided_signer_ratio",
            "same_signer_flip_ratio",
            "top_signer_trade_share",
            "pairs",
        ):
            if key in existing_snapshot and existing_snapshot.get(key) is not None:
                merged[key] = existing_snapshot.get(key)
        return merged

    def _is_reentry_elite_candidate(self, entry: HotlistEntry) -> bool:
        return (
            float(entry.peak_conviction or 0.0) >= self.reentry_min_peak_conviction
            and float(entry.tracking_peak_liq_usd or 0.0) >= self.reentry_min_peak_liq_usd
            and float(entry.tracking_peak_volume_m5 or 0.0) >= self.reentry_min_peak_volume_m5
            and int(entry.reentry_signal_count or 0) < 1
        )

    def _tracking_ttl_seconds_for_entry(self, entry: HotlistEntry) -> float:
        ttl_seconds = self.tracking_ttl_seconds
        if self._is_slow_runner_entry(entry):
            ttl_seconds = max(
                ttl_seconds,
                self.slow_runner_tracking_ttl_seconds,
                float(entry.last_expected_development_window_seconds or 0.0),
            )
        if self._is_reentry_elite_candidate(entry):
            ttl_seconds = max(ttl_seconds, self.reentry_extended_tracking_ttl_seconds)
        return ttl_seconds

    def _is_slow_runner_entry(self, entry: HotlistEntry) -> bool:
        return (
            str(entry.last_tradeable_signal_lane or "") == "raydium_direct_runner"
            or str(entry.last_signal_time_horizon or "") == "slow_runner"
        )

    def _build_market_snapshot_request(
        self,
        entry: HotlistEntry,
        cached_snapshot: dict | None,
    ) -> MarketSnapshotRequest:
        dex_only_reentry = self._is_reentry_elite_candidate(entry)
        market_tier = "low" if dex_only_reentry else "high"
        return MarketSnapshotRequest(
            mint=entry.mint,
            trade_venue=entry.trade_venue,
            market_tier=market_tier,
            allow_single_mint_gecko=not dex_only_reentry,
            gecko_materiality_required=not dex_only_reentry,
            use_tape=(entry.trade_venue == TradeVenue.PUMPSWAP),
            tape_as_primary=(
                entry.trade_venue == TradeVenue.PUMPSWAP
                and (
                    entry.detection_mode != DetectionMode.DIRECT_POOL
                    or dex_only_reentry
                )
            ),
            tape_max_age_seconds=(
                self.market_cache_max_age_seconds
                if entry.trade_venue == TradeVenue.PUMPSWAP
                else None
            ),
            cached_snapshot=cached_snapshot or {},
        )

    async def _on_pumpswap_pool_removed(self, event: PumpSwapPoolRemovedEvent) -> None:
        entry = await self.hotlist_store.get(event.mint)
        if entry is None or entry.status != HotlistStatus.SIGNAL_TRACKING:
            return
        update = self._build_terminal_signal_update(
            entry=entry,
            conviction=float(entry.latest_conviction or entry.peak_conviction or 0.0),
            liq_usd=0.0,
            tracking_reason="pool_removed",
            posture_reasons=["pool_removed", "critical_liquidity"],
            structure_warnings=["pool_removed", "dead_liquidity"],
        )
        await self.event_bus.publish("signal_update", update)
        await self.hotlist_store.complete_tracking(entry.mint, "pool_removed")

    def _build_terminal_signal_update(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        liq_usd: float,
        tracking_reason: str,
        posture_reasons: list[str],
        structure_warnings: list[str],
    ) -> SignalUpdateEvent:
        return SignalUpdateEvent(
            signal_id=str(entry.last_signal_id or ""),
            mint=entry.mint,
            source=entry.source,
            conviction=conviction,
            pool_address=entry.pool_address or None,
            liq_usd=liq_usd,
            market_posture="broken",
            posture_reasons=list(dict.fromkeys(posture_reasons)),
            structure_warnings=list(dict.fromkeys(structure_warnings)),
            tracking_status="inactive",
            tracking_reason=tracking_reason,
            cycle_count=int(entry.cycle_count or 0),
            source_detail=entry.source_detail,
            source_platform=entry.source_platform.value if entry.source_platform else None,
            trade_venue=entry.trade_venue.value if entry.trade_venue else None,
            detection_mode=entry.detection_mode.value if entry.detection_mode else None,
            conviction_model=str(getattr(entry, "latest_conviction_model", "") or "") or None,
        )

    def _resolve_gecko_data(
        self,
        *,
        entry: HotlistEntry,
        market_data: dict,
        market_data_source: str,
    ) -> dict:
        if market_data_source == "gecko" and self._has_meaningful_gecko_participation(market_data):
            return market_data
        cached_gecko = entry.cached_gecko_snapshot or {}
        if market_data:
            return self._merge_live_market_with_cached_buyer_identity(
                live_market=market_data,
                cached_snapshot=cached_gecko,
            )
        if self._has_meaningful_gecko_participation(cached_gecko):
            return cached_gecko
        if market_data_source == "gecko":
            return market_data
        return market_data

    def _denylisted_identity_match(self, entry: HotlistEntry, snapshot: dict):
        if not self._is_denylisted_identity_scope(entry):
            return None
        return denylisted_market_identity_match(snapshot, mint=entry.mint)

    def _is_denylisted_identity_scope(self, entry: HotlistEntry) -> bool:
        if entry.trade_venue == TradeVenue.RAYDIUM:
            return entry.detection_mode == DetectionMode.DIRECT_POOL
        return (
            entry.trade_venue == TradeVenue.PUMPSWAP
            and entry.detection_mode == DetectionMode.GRADUATION
        )

    def _merge_live_market_with_cached_buyer_identity(
        self,
        *,
        live_market: dict,
        cached_snapshot: dict,
    ) -> dict:
        if not live_market or not cached_snapshot:
            return live_market

        merged = dict(live_market)
        for key in (
            "m5_buyers",
            "m5_sellers",
            "buy_pressure_ratio",
            "buyer_breadth_ratio",
            "unique_traders_m5",
            "two_sided_signer_ratio",
            "same_signer_flip_ratio",
            "top_signer_trade_share",
        ):
            if merged.get(key) in (None, "", 0, 0.0) and cached_snapshot.get(key) not in (
                None,
                "",
            ):
                merged[key] = cached_snapshot.get(key)
        return merged

    def _get_optional_scorer_callable(self, name: str):
        instance_dict = getattr(self.scorer, "__dict__", {})
        instance_attr = instance_dict.get(name)
        if callable(instance_attr):
            return instance_attr
        class_attr = getattr(type(self.scorer), name, None)
        if callable(class_attr) and not isinstance(class_attr, Mock):
            return getattr(self.scorer, name)
        return None

    def _has_meaningful_gecko_participation(self, data: dict) -> bool:
        if not data:
            return False
        if float(data.get("m5_buyers", 0.0) or 0.0) > 0.0:
            return True
        if float(data.get("m5_buys", 0.0) or 0.0) > 0.0:
            return True
        if float(data.get("buy_pressure_ratio", 0.0) or 0.0) > 0.0:
            return True
        return False

    def _build_freshness_context(
        self,
        *,
        entry: HotlistEntry,
        market_data: dict,
        market_data_source: str,
        gecko_data: dict,
    ) -> dict:
        provider_components = self._provider_health_components()
        provider_rate_limited = any(status == "rate_limited" for status in provider_components.values())

        used_cached_gecko = bool(gecko_data) and gecko_data is not market_data
        cached_gecko_age_seconds = self._get_cached_gecko_snapshot_age_seconds(entry) if used_cached_gecko else None
        cached_gecko_is_fresh = (
            cached_gecko_age_seconds is not None
            and cached_gecko_age_seconds <= GECKO_CACHE_FRESHNESS_SECONDS
        )
        cached_gecko_snapshot_stale = used_cached_gecko and not cached_gecko_is_fresh
        effective_market_data_source = market_data_source or ("cached_gecko" if used_cached_gecko else None)

        provider_fallback = False
        structure_confidence = "full"
        structure_reason = "live_gecko"
        if used_cached_gecko:
            if cached_gecko_is_fresh:
                structure_reason = "cached_gecko_snapshot_fresh"
            else:
                provider_fallback = True
                structure_confidence = "stale"
                structure_reason = "cached_gecko_snapshot_stale"
        elif market_data_source == "dexscreener":
            provider_fallback = True
            structure_confidence = "fallback"
            structure_reason = "dexscreener_fallback"
        elif market_data_source != "gecko":
            provider_fallback = True
            structure_confidence = "fallback"
            structure_reason = "gecko_unavailable"
        elif not self._has_meaningful_gecko_participation(gecko_data):
            structure_confidence = "partial"
            structure_reason = "missing_gecko_participation"

        provider_health = "healthy"
        if provider_rate_limited:
            provider_health = "rate_limited"
        elif any(status == "down" for status in provider_components.values()):
            provider_health = "down"
        elif provider_fallback:
            provider_health = "fallback"
        elif any(status == "degraded" for status in provider_components.values()):
            provider_health = "degraded"
        elif any(status == "unknown" for status in provider_components.values()) and not provider_components.get("geckoterminal") == "healthy":
            provider_health = "unknown"

        se_degraded = (
            provider_health != "healthy"
            or structure_confidence != "full"
        )

        return {
            "se_degraded": se_degraded,
            "provider_health": provider_health,
            "provider_health_components": provider_components,
            "provider_rate_limited": provider_rate_limited,
            "provider_fallback": provider_fallback,
            "market_data_source": effective_market_data_source,
            "realtime_structure_confidence": structure_confidence,
            "realtime_structure_reason": structure_reason,
            "cached_gecko_age_seconds": cached_gecko_age_seconds,
            "cached_gecko_is_fresh": cached_gecko_is_fresh,
            "cached_gecko_snapshot_stale": cached_gecko_snapshot_stale,
        }

    def _get_cached_gecko_snapshot_age_seconds(self, entry: HotlistEntry) -> float | None:
        updated_at = entry.cached_gecko_snapshot_updated_at
        if updated_at is None:
            return None
        return max(0.0, time.time() - float(updated_at))

    def _provider_health_components(self) -> dict[str, str]:
        if self.health_monitor is None:
            return {}
        components: dict[str, str] = {}
        for provider in ("geckoterminal", "dexscreener", "helius", "triton"):
            status = self.health_monitor.get_status(provider)
            provider_status = str(status.get("status") or "unknown").strip().lower() or "unknown"
            last_error = str(status.get("last_error") or "").strip().lower()
            if "429" in last_error or "rate limit" in last_error or "rate_limited" in last_error:
                provider_status = "rate_limited"
            components[provider] = provider_status
        return components

    def _build_quality_snapshot(
        self,
        *,
        entry: HotlistEntry,
        components: dict,
        age_seconds: float,
        conviction: float,
        gecko_snapshot_stale: bool,
    ) -> dict:
        return {
            "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "age_seconds": age_seconds,
            "market_state": "holding" if float(components.get("liq_usd", 0.0)) >= self.min_liq_usd else "dead",
            "liq_usd": float(components.get("liq_usd", 0.0)),
            "price_change_m5": float(components.get("price_change_m5", 0.0)),
            "volume_m5": float(components.get("volume_m5", 0.0)),
            "m5_buys": _component_int(components, "m5_buys"),
            "m5_sells": _component_int(components, "m5_sells"),
            "m5_buyers": _component_int(components, "m5_buyers"),
            "m5_sellers": _component_int(components, "m5_sellers"),
            "pair_address": entry.pool_address or components.get("pool_address"),
            "dex_id": entry.trade_venue.value,
            "conviction": conviction,
            "momentum_score": float(components.get("momentum_score", 0.0)),
            "maturity_score": float(components.get("maturity_score", 0.0)),
            "maturity_delta": float(components.get("maturity_delta", 0.0)),
            "continuation_style": components.get("continuation_style"),
            "gecko_snapshot_stale": gecko_snapshot_stale,
        }

    def _classify_exit_state(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        volume_m5: float,
        m5_buyers: int,
        m5_sellers: int,
        buyer_identity_available: bool,
        buy_pressure_ratio: float,
        new_buyers_ratio: float,
        maturity_score: float,
        maturity_delta: float,
        exit_liquidity_status: str | None,
        tracking_status: str,
    ) -> dict:
        reasons: list[str] = []
        score = 0.0

        if tracking_status == "inactive":
            reasons.append("inactive_market")
            score += 45.0

        if exit_liquidity_status == "critical":
            reasons.append("reserve_deterioration")
            score += 60.0
        elif exit_liquidity_status == "deteriorating":
            reasons.append("reserve_deterioration")
            score += 30.0

        peak_volume_m5 = float(entry.tracking_peak_volume_m5 or 0.0)
        if peak_volume_m5 > 0.0 and volume_m5 <= peak_volume_m5 * 0.5:
            reasons.append("volume_velocity_drop")
            score += 35.0

        if (buyer_identity_available and m5_sellers > m5_buyers) or buy_pressure_ratio < 0.48:
            reasons.append("buy_sell_flip")
            score += 25.0

        peak_m5_buyers = int(entry.tracking_peak_m5_buyers or 0)
        buyer_floor = max(3, int(round(peak_m5_buyers * 0.4)))
        if (
            buyer_identity_available
            and peak_m5_buyers >= 5
            and m5_buyers <= buyer_floor
            and new_buyers_ratio < 0.6
        ):
            reasons.append("buyer_stall")
            score += 15.0

        peak_conviction = float(entry.peak_conviction or 0.0)
        if peak_conviction > 0.0 and conviction <= max(peak_conviction - 25.0, peak_conviction * 0.65):
            reasons.append("conviction_decay")
            score += 15.0

        if maturity_score < 45.0 and maturity_delta < -2.0:
            reasons.append("maturity_rollover")
            score += 10.0

        unique_reasons = list(dict.fromkeys(reasons))
        if (
            exit_liquidity_status == "critical"
            or tracking_status == "inactive"
            or score >= 70.0
        ):
            state = "exit"
        elif unique_reasons:
            state = "warning"
        else:
            state = "healthy"

        return {
            "exit_state": state,
        }

    def _classify_market_context(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        liq_usd: float,
        price_usd: float | None = None,
        volume_m5: float,
        volume_m15: float,
        price_change_m5: float,
        price_change_m15: float = 0.0,
        volume_acceleration: float = 0.0,
        m1_volume_cliff: bool = False,
        m5_buyers: int,
        buyer_identity_available: bool | None = None,
        buy_pressure_ratio: float = 0.0,
        buyer_breadth_ratio: float,
        new_buyers_ratio: float,
        top_wallet_share_estimate: float = 0.0,
        unique_traders_m5: int = 0,
        two_sided_signer_ratio: float = 0.0,
        same_signer_flip_ratio: float = 0.0,
        momentum_score: float,
        maturity_score: float,
        maturity_delta: float,
        exit_state: str,
        exit_liquidity_status: str | None = None,
        tracking_status: str = "active",
        signal_price_usd: float | None = None,
    ) -> dict:
        peak_conviction = float(entry.peak_conviction or 0.0)
        peak_volume_m5 = float(entry.tracking_peak_volume_m5 or 0.0)
        peak_liq_usd = float(entry.tracking_peak_liq_usd or 0.0)
        peak_price_change_m5 = float(entry.tracking_peak_price_change_m5 or 0.0)

        conviction_from_peak_pct = self._ratio_to_peak(peak_conviction, conviction)
        volume_from_peak_pct = self._ratio_to_peak(peak_volume_m5, volume_m5)
        liq_from_peak_pct = self._ratio_to_peak(peak_liq_usd, liq_usd)
        price_from_peak_pct = self._ratio_to_peak(peak_price_change_m5, price_change_m5)

        if buyer_identity_available is None:
            buyer_identity_available = bool(m5_buyers > 0)

        if buyer_identity_available and buyer_breadth_ratio >= 0.65 and m5_buyers >= 150:
            participation = "broad"
        elif buyer_identity_available and buyer_breadth_ratio >= 0.45 and m5_buyers >= 60:
            participation = "normal"
        elif buy_pressure_ratio >= 0.60:
            participation = "unknown"
        else:
            participation = "narrow"
        classify_continuation_style = self._get_optional_scorer_callable(
            "_classify_continuation_style"
        )
        if callable(classify_continuation_style):
            continuation_style = classify_continuation_style(
                entry=entry,
                components={
                    "liq_usd": liq_usd,
                    "volume_m5": volume_m5,
                    "volume_m15": volume_m15,
                    "price_change_m5": price_change_m5,
                    "buy_pressure_ratio": buy_pressure_ratio,
                    "buyer_breadth_ratio": buyer_breadth_ratio,
                    "new_buyers_ratio": new_buyers_ratio,
                    "maturity_score": maturity_score,
                    "maturity_delta": maturity_delta,
                },
                next_cycle_count=entry.cycle_count + 1,
            )
        else:
            continuation_style = "standard_continuation"

        if (
            price_change_m5 >= 20.0
            or (price_from_peak_pct is not None and peak_price_change_m5 >= 20.0 and price_from_peak_pct >= 0.80)
        ):
            extension_state = "extended"
        elif (
            price_change_m5 >= 10.0
            or (price_from_peak_pct is not None and peak_price_change_m5 >= 10.0 and price_from_peak_pct >= 0.60)
        ):
            extension_state = "moderate"
        elif (
            peak_price_change_m5 >= 12.0
            and price_from_peak_pct is not None
            and price_from_peak_pct <= 0.50
        ):
            extension_state = "giveback_risk"
        else:
            extension_state = "none"

        price_extension_pct_from_signal = self._price_extension_pct_from_signal(
            signal_price_usd=signal_price_usd,
            current_price_usd=float(price_usd) if price_usd is not None else None,
        )
        structure_warnings = self._derive_structure_warnings(
            entry=entry,
            top_wallet_share_estimate=top_wallet_share_estimate,
            unique_traders_m5=unique_traders_m5,
            two_sided_signer_ratio=two_sided_signer_ratio,
            same_signer_flip_ratio=same_signer_flip_ratio,
        )
        dead_flow_structure = self._is_dead_flow_structure(
            liq_usd=liq_usd,
            volume_m5=volume_m5,
            volume_m15=volume_m15,
            price_change_m5=price_change_m5,
            price_change_m15=price_change_m15,
            volume_acceleration=volume_acceleration,
            maturity_delta=maturity_delta,
            volume_from_peak_pct=volume_from_peak_pct,
            m1_volume_cliff=m1_volume_cliff,
        )
        if dead_flow_structure:
            structure_warnings.append("dead_flow")
        market_posture, posture_reasons = self._classify_market_posture(
            previous_market_posture=entry.market_posture,
            exit_state=exit_state,
            exit_liquidity_status=exit_liquidity_status,
            tracking_status=tracking_status,
            lower_high_streak=int(entry.tracking_lower_high_streak or 0),
            buy_pressure_ratio=buy_pressure_ratio,
            volume_from_peak_pct=volume_from_peak_pct,
            liq_from_peak_pct=liq_from_peak_pct,
            price_from_peak_pct=price_from_peak_pct,
            price_extension_pct_from_signal=price_extension_pct_from_signal,
            extension_state=extension_state,
            structure_warnings=structure_warnings,
        )

        return {
            "market_posture": market_posture,
            "posture_reasons": posture_reasons,
            "structure_warnings": structure_warnings,
            "participation": participation,
            "extension_state": extension_state,
            "price_extension_pct_from_signal": price_extension_pct_from_signal,
            "continuation_style": continuation_style,
            "post_signal_peak_conviction": round(peak_conviction, 4),
            "post_signal_peak_volume_m5": round(peak_volume_m5, 4),
            "post_signal_peak_liq_usd": round(peak_liq_usd, 4),
            "post_signal_peak_price_change_m5": round(peak_price_change_m5, 4),
            "conviction_from_peak_pct": conviction_from_peak_pct,
            "volume_from_peak_pct": volume_from_peak_pct,
            "liq_from_peak_pct": liq_from_peak_pct,
            "price_from_peak_pct": price_from_peak_pct,
        }

    def _ratio_to_peak(self, peak: float, current: float) -> float | None:
        if peak <= 0.0:
            return None
        return round(float(current) / float(peak), 4)

    def _is_dead_flow_structure(
        self,
        *,
        liq_usd: float,
        volume_m5: float,
        volume_m15: float,
        price_change_m5: float,
        price_change_m15: float,
        volume_acceleration: float,
        maturity_delta: float,
        volume_from_peak_pct: float | None,
        m1_volume_cliff: bool,
    ) -> bool:
        if liq_usd < HOTLIST_DEAD_TOKEN_LIQUIDITY_USD:
            return False
        if m1_volume_cliff:
            return True
        if volume_from_peak_pct is None or volume_from_peak_pct >= 0.25:
            return False

        def _scorer_float_attr(name: str, default: float) -> float:
            value = getattr(self.scorer, name, default)
            if isinstance(value, (int, float)):
                return float(value)
            return default

        max_price_change_m5 = _scorer_float_attr("dead_flow_max_price_change_m5", 1.5)
        max_price_change_m15 = _scorer_float_attr("dead_flow_max_price_change_m15", 5.0)
        max_volume_m5_over_liq_ratio = _scorer_float_attr(
            "dead_flow_max_volume_m5_over_liq_ratio", 0.10
        )
        max_volume_m15_over_liq_ratio = _scorer_float_attr(
            "dead_flow_max_volume_m15_over_liq_ratio", 0.40
        )
        max_volume_acceleration = _scorer_float_attr(
            "dead_flow_max_volume_acceleration", 0.85
        )
        max_maturity_delta = _scorer_float_attr("dead_flow_max_maturity_delta", 0.0)

        return (
            price_change_m5 <= max_price_change_m5
            and price_change_m15 <= max_price_change_m15
            and (volume_m5 / max(liq_usd, 1.0)) <= max_volume_m5_over_liq_ratio
            and (volume_m15 / max(liq_usd, 1.0)) <= max_volume_m15_over_liq_ratio
            and volume_acceleration <= max_volume_acceleration
            and maturity_delta <= max_maturity_delta
        )

    async def _get_signal_price_usd(self, entry: HotlistEntry) -> float | None:
        if not self.quality_store or not entry.last_signal_id:
            return None
        try:
            record = await self.quality_store.get(entry.last_signal_id)
            if not isinstance(record, dict):
                return None
            value = record.get("price_usd_at_signal")
            return float(value) if value is not None else None
        except Exception:
            return None

    def _price_extension_pct_from_signal(
        self,
        *,
        signal_price_usd: float | None,
        current_price_usd: float | None,
    ) -> float | None:
        if signal_price_usd is None or signal_price_usd <= 0.0 or current_price_usd is None:
            return None
        return round(((current_price_usd - signal_price_usd) / signal_price_usd) * 100.0, 4)

    def _tracking_reason_for_posture(self, market_posture: str | None) -> str | None:
        posture = str(market_posture or "").strip().lower()
        if posture in {"weakening", "broken"}:
            return f"market_posture_{posture}"
        return None

    def _evaluate_reentry_lane(
        self,
        *,
        entry: HotlistEntry,
        price_usd: float,
        liq_usd: float,
        volume_m5: float,
        buy_pressure_ratio: float,
        buyer_breadth_ratio: float,
        m5_buyers: int,
        m5_sellers: int,
        price_change_m1: float,
        market_posture: str,
        tracking_status: str,
        observed_at: float,
    ) -> dict:
        default_stage = "reentry_watch" if self._is_reentry_elite_candidate(entry) else str(entry.signal_stage or "signaled")
        if (
            not self._is_reentry_elite_candidate(entry)
            or tracking_status != "active"
            or market_posture == "broken"
            or price_usd <= 0.0
        ):
            return {"fire": False, "stage": default_stage}

        peak_price_usd = float(entry.tracking_peak_price_usd or 0.0)
        if peak_price_usd <= 0.0:
            peak_price_usd = max(
                [float(point.get("price_usd", 0.0) or 0.0) for point in list(entry.price_usd_history or [])]
                or [0.0]
            )
        peak_liq_usd = float(entry.tracking_peak_liq_usd or 0.0)
        peak_volume_m5 = float(entry.tracking_peak_volume_m5 or 0.0)
        if peak_price_usd <= 0.0 or peak_liq_usd <= 0.0 or peak_volume_m5 <= 0.0:
            return {"fire": False, "stage": default_stage}

        liq_retention = liq_usd / peak_liq_usd
        volume_retention = volume_m5 / peak_volume_m5
        if (
            liq_retention < self.reentry_min_liq_retention_ratio
            or volume_retention < self.reentry_min_volume_retention_ratio
        ):
            return {"fire": False, "stage": "reentry_watch"}

        history = []
        for point in list(entry.price_usd_history or []):
            if not isinstance(point, dict):
                continue
            ts = float(point.get("ts", 0.0) or 0.0)
            prior_price = float(point.get("price_usd", 0.0) or 0.0)
            if ts <= 0.0 or prior_price <= 0.0:
                continue
            history.append((ts, prior_price))
        history.append((float(observed_at or time.time()), float(price_usd)))
        history = history[-12:]
        prior_prices = [price for _ts, price in history[:-1]]
        if len(prior_prices) < 4:
            return {"fire": False, "stage": "reentry_watch"}

        pullback_low_price = min(prior_prices)
        pullback_ratio = 1.0 - (pullback_low_price / peak_price_usd)
        if pullback_ratio < self.reentry_min_pullback_ratio:
            return {"fire": False, "stage": "reentry_watch"}

        recent_base = prior_prices[-3:]
        breakout_threshold = peak_price_usd * (1.0 + self.reentry_breakout_buffer_ratio)
        baseline_volume = min([float(value or 0.0) for value in list(entry.volume_m5_history or []) if float(value or 0.0) > 0.0] or [0.0])
        liq_floor = peak_liq_usd * self.reentry_min_liq_rebuild_ratio
        breadth_ok = (
            buyer_breadth_ratio >= self.reentry_min_buyer_breadth_ratio
            if m5_buyers > 0 and m5_sellers >= 0
            else True
        )
        arming_ready = (
            min(recent_base) > pullback_low_price * 1.02
            and max(recent_base) >= peak_price_usd * 0.75
            and buy_pressure_ratio >= 0.58
            and breadth_ok
        )
        if not arming_ready:
            return {"fire": False, "stage": "reentry_watch"}

        breakout_confirmed = (
            prior_prices[-1] >= peak_price_usd * 0.995
            and price_usd >= breakout_threshold
            and price_change_m1 >= self.reentry_min_price_change_m1
            and buy_pressure_ratio >= self.reentry_min_buy_pressure_ratio
            and breadth_ok
            and volume_m5 >= max(baseline_volume * self.reentry_min_volume_reaccel_ratio, peak_volume_m5 * 0.55)
            and liq_usd >= liq_floor
        )
        return {
            "fire": breakout_confirmed,
            "stage": "reentry_arming",
        }

    def _build_reentry_trade_signal(
        self,
        *,
        entry: HotlistEntry,
        conviction: float,
        components: dict,
        market_data_source: str | None,
    ) -> TradeSignalEvent:
        return TradeSignalEvent(
            mint=entry.mint,
            conviction=conviction,
            source="signaled_tracking_reentry",
            peak_prescore=float(entry.peak_prescore or 0.0),
            pre_boost=float(entry.pre_boost or 0.0),
            liq_usd=float(components.get("liq_usd", 0.0)),
            price_change_m5=float(components.get("price_change_m5", 0.0)),
            pool_address=entry.pool_address or None,
            lp_mint=entry.lp_mint or None,
            price_usd_at_signal=float(components.get("price_usd", 0.0) or 0.0),
            volume_m5=float(components.get("volume_m5", 0.0)),
            volume_m15=float(components.get("volume_m15", 0.0)),
            volume_acceleration=float(components.get("volume_acceleration", 0.0)),
            m5_buys=_component_int(components, "m5_buys"),
            m5_sells=_component_int(components, "m5_sells"),
            m5_buyers=_component_int(components, "m5_buyers"),
            m5_sellers=_component_int(components, "m5_sellers"),
            buy_pressure_ratio=float(components.get("buy_pressure_ratio", 0.0)),
            buyer_breadth_ratio=_component_float(components, "buyer_breadth_ratio"),
            momentum_score=float(components.get("momentum_score", 0.0)),
            structure_score=float(components.get("structure_score", 0.0)),
            maturity_score=float(components.get("maturity_score", 0.0)),
            maturity_delta=float(components.get("maturity_delta", 0.0)),
            maturity_phase=components.get("maturity_phase"),
            signal_profile="rebreakout_runner",
            continuation_style="rebreakout_runner",
            is_mature=components.get("is_mature"),
            tradeable_signal_lane="rebreakout_runner",
            signal_stage_at_fire="reentry_arming",
            buyer_identity_available=components.get("buyer_identity_available"),
            market_data_source=market_data_source,
            new_buyers_ratio=float(components.get("new_buyers_ratio", 0.0)),
            top_wallet_share_estimate=float(components.get("top_wallet_share_estimate", 0.0)),
            conviction_model=components.get("conviction_model"),
            pre_floor_conviction=conviction,
            trigger_path="signaled_tracking_rebreakout",
            cycle_count=int(entry.cycle_count or 0) + 1,
            source_detail=entry.source_detail,
            source_platform=entry.source_platform.value if entry.source_platform else None,
            trade_venue=entry.trade_venue.value if entry.trade_venue else None,
            detection_mode=entry.detection_mode.value if entry.detection_mode else None,
            risk_flags=["reentry", "dex_only_monitoring"],
            structure_warnings=[],
        )

    def _classify_market_posture(
        self,
        *,
        previous_market_posture: str | None,
        exit_state: str,
        exit_liquidity_status: str | None,
        tracking_status: str,
        lower_high_streak: int,
        buy_pressure_ratio: float,
        volume_from_peak_pct: float | None,
        liq_from_peak_pct: float | None,
        price_from_peak_pct: float | None,
        price_extension_pct_from_signal: float | None,
        extension_state: str,
        structure_warnings: list[str],
    ) -> tuple[str, list[str]]:
        reasons: list[str] = list(structure_warnings or [])
        confirmed_structure_break = self._has_confirmed_structure_break(
            lower_high_streak=lower_high_streak,
            buy_pressure_ratio=buy_pressure_ratio,
            volume_from_peak_pct=volume_from_peak_pct,
            liq_from_peak_pct=liq_from_peak_pct,
            price_from_peak_pct=price_from_peak_pct,
            price_extension_pct_from_signal=price_extension_pct_from_signal,
        )

        if tracking_status == "inactive":
            reasons.append("inactive_market")
        if exit_liquidity_status == "critical":
            reasons.append("critical_liquidity")
        elif exit_liquidity_status == "deteriorating":
            reasons.append("liquidity_deteriorating")
        if confirmed_structure_break:
            reasons.append("confirmed_structure_break")
        elif lower_high_streak >= 1:
            reasons.append("structure_softening")
        if buy_pressure_ratio < 0.48:
            reasons.append("sell_pressure_dominant")
        elif buy_pressure_ratio < 0.55:
            reasons.append("buy_pressure_softening")
        if volume_from_peak_pct is not None and volume_from_peak_pct < 0.35:
            reasons.append("volume_collapsed")
        elif volume_from_peak_pct is not None and volume_from_peak_pct < 0.55:
            reasons.append("volume_fading")
        if liq_from_peak_pct is not None and liq_from_peak_pct < 0.70:
            reasons.append("liquidity_giveback")
        if price_from_peak_pct is not None and price_from_peak_pct < 0.50:
            reasons.append("momentum_giveback")
        if price_extension_pct_from_signal is not None and price_extension_pct_from_signal <= -10.0:
            reasons.append("price_giveback")
        if extension_state == "giveback_risk":
            reasons.append("extension_giveback")

        if (
            exit_state == "exit"
            or tracking_status == "inactive"
            or exit_liquidity_status == "critical"
            or "dead_flow" in structure_warnings
            or confirmed_structure_break
        ):
            return "broken", list(dict.fromkeys(reasons))

        if (
            exit_state == "warning"
            or extension_state == "giveback_risk"
            or lower_high_streak >= 1
            or buy_pressure_ratio < 0.55
            or (volume_from_peak_pct is not None and volume_from_peak_pct < 0.60)
            or (liq_from_peak_pct is not None and liq_from_peak_pct < 0.80)
            or bool(structure_warnings)
        ):
            return "weakening", list(dict.fromkeys(reasons))

        posture = "healthy"
        unique_reasons = ["broad_context_supportive"] if not reasons else list(dict.fromkeys(reasons))
        return self._apply_market_posture_hysteresis(
            previous_market_posture=previous_market_posture,
            current_market_posture=posture,
            reasons=unique_reasons,
            exit_state=exit_state,
            exit_liquidity_status=exit_liquidity_status,
            tracking_status=tracking_status,
            lower_high_streak=lower_high_streak,
            buy_pressure_ratio=buy_pressure_ratio,
            volume_from_peak_pct=volume_from_peak_pct,
            liq_from_peak_pct=liq_from_peak_pct,
            price_from_peak_pct=price_from_peak_pct,
        )

    def _has_confirmed_structure_break(
        self,
        *,
        lower_high_streak: int,
        buy_pressure_ratio: float,
        volume_from_peak_pct: float | None,
        liq_from_peak_pct: float | None,
        price_from_peak_pct: float | None,
        price_extension_pct_from_signal: float | None,
    ) -> bool:
        if lower_high_streak < 2:
            return False
        if buy_pressure_ratio < 0.50:
            return True
        if volume_from_peak_pct is not None and volume_from_peak_pct < 0.45:
            return True
        if liq_from_peak_pct is not None and liq_from_peak_pct < 0.70:
            return True
        if price_extension_pct_from_signal is not None and price_extension_pct_from_signal <= -10.0:
            return True
        return (
            price_from_peak_pct is not None
            and price_from_peak_pct < 0.15
            and volume_from_peak_pct is not None
            and volume_from_peak_pct < 0.70
        )

    def _derive_structure_warnings(
        self,
        *,
        entry: HotlistEntry,
        top_wallet_share_estimate: float,
        unique_traders_m5: int,
        two_sided_signer_ratio: float,
        same_signer_flip_ratio: float,
    ) -> list[str]:
        if entry.trade_venue != TradeVenue.PUMPSWAP:
            return []
        if entry.detection_mode != DetectionMode.DIRECT_POOL:
            return []
        warnings: list[str] = []
        if unique_traders_m5 > 0 and unique_traders_m5 < 12:
            warnings.append("thin_signer_participation")
        if two_sided_signer_ratio >= 0.25:
            warnings.append("two_sided_signer_churn")
        if same_signer_flip_ratio >= 0.12:
            warnings.append("same_signer_flip_churn")
        if top_wallet_share_estimate >= 0.25:
            warnings.append("signer_concentration")
        return list(dict.fromkeys(warnings))

    def _classify_data_confidence(self, freshness_context: dict) -> str:
        provider_health = str(freshness_context.get("provider_health") or "")
        structure_confidence = str(freshness_context.get("realtime_structure_confidence") or "")
        market_data_source = str(freshness_context.get("market_data_source") or "")
        cached_gecko_is_fresh = bool(freshness_context.get("cached_gecko_is_fresh"))
        if (
            freshness_context.get("provider_fallback")
            or structure_confidence == "fallback"
            or (provider_health in {"rate_limited", "down"} and not cached_gecko_is_fresh)
            or (market_data_source == "dexscreener" and not cached_gecko_is_fresh)
        ):
            return "fallback"
        if freshness_context.get("se_degraded") or provider_health in {"degraded", "unknown", "rate_limited", "down"} or structure_confidence in {"partial", "stale"}:
            return "degraded"
        return "full"


    async def _get_exit_liquidity_context(self, entry: HotlistEntry) -> dict:
        if entry.trade_venue.value != "pumpswap":
            return {}
        if not self.scorer.rpc or not entry.pool_address:
            return {
                "exit_liquidity_status": "unknown",
                "exit_liquidity_reason": "pool_reserve_unavailable",
            }
        try:
            base_account = entry.pool_base_token_account or ""
            quote_account = entry.pool_quote_token_account or ""
            lp_mint = entry.lp_mint or ""
            if not base_account or not quote_account:
                decoded_pool = await self._decode_pool_accounts(entry)
                base_account = decoded_pool.get("pool_base_token_account", "") or ""
                quote_account = decoded_pool.get("pool_quote_token_account", "") or ""
                lp_mint = decoded_pool.get("lp_mint", "") or lp_mint
                if decoded_pool:
                    await self.hotlist_store.update_pool_accounts(
                        entry.mint,
                        lp_mint=lp_mint or None,
                        pool_base_token_account=base_account or None,
                        pool_quote_token_account=quote_account or None,
                    )
            if not base_account or not quote_account:
                return {
                    "exit_liquidity_status": "unknown",
                    "exit_liquidity_reason": "pool_reserve_unavailable",
                }
            values = await self._fetch_reserve_accounts(base_account, quote_account)
            if values is None:
                return {
                    "exit_liquidity_status": "unknown",
                    "exit_liquidity_reason": "pool_reserve_unavailable",
                }
            base_raw = self._parsed_token_amount_raw(values[0])
            quote_raw = self._parsed_token_amount_raw(values[1])
            if base_raw is None or quote_raw is None:
                decoded_pool = await self._decode_pool_accounts(entry)
                decoded_base = decoded_pool.get("pool_base_token_account", "") or ""
                decoded_quote = decoded_pool.get("pool_quote_token_account", "") or ""
                decoded_lp_mint = decoded_pool.get("lp_mint", "") or lp_mint
                if (
                    decoded_base
                    and decoded_quote
                    and (decoded_base != base_account or decoded_quote != quote_account)
                ):
                    retry_values = await self._fetch_reserve_accounts(decoded_base, decoded_quote)
                    if retry_values is not None:
                        retry_base_raw = self._parsed_token_amount_raw(retry_values[0])
                        retry_quote_raw = self._parsed_token_amount_raw(retry_values[1])
                        if retry_base_raw is not None and retry_quote_raw is not None:
                            await self.hotlist_store.update_pool_accounts(
                                entry.mint,
                                lp_mint=decoded_lp_mint or None,
                                pool_base_token_account=decoded_base,
                                pool_quote_token_account=decoded_quote,
                            )
                            base_account = decoded_base
                            quote_account = decoded_quote
                            base_raw = retry_base_raw
                            quote_raw = retry_quote_raw
                if base_raw is None or quote_raw is None:
                    logger.warning(
                        "signaled_tracking_invalid_reserve_accounts",
                        mint=entry.mint,
                        base_account=base_account,
                        quote_account=quote_account,
                    )
                    return {
                        "exit_liquidity_status": "unknown",
                        "exit_liquidity_reason": "pool_reserve_invalid_accounts",
                    }
            previous_base = int(entry.pool_base_reserve_raw or 0)
            previous_quote = int(entry.pool_quote_reserve_raw or 0)
            base_delta_pct = self._delta_pct(previous_base, base_raw)
            quote_delta_pct = self._delta_pct(previous_quote, quote_raw)
            status, reason = self._classify_exit_liquidity(
                previous_status=entry.exit_liquidity_status,
                base_raw=base_raw,
                quote_raw=quote_raw,
                base_delta_pct=base_delta_pct,
                quote_delta_pct=quote_delta_pct,
            )
            return {
                "pool_base_reserve_raw": base_raw,
                "pool_quote_reserve_raw": quote_raw,
                "pool_base_reserve_delta_pct": base_delta_pct,
                "pool_quote_reserve_delta_pct": quote_delta_pct,
                "exit_liquidity_status": status,
                "exit_liquidity_reason": reason,
            }
        except Exception as e:
            logger.warning("signaled_tracking_exit_liquidity_check_failed", mint=entry.mint, error=str(e))
            return {
                "exit_liquidity_status": "unknown",
                "exit_liquidity_reason": "pool_reserve_check_failed",
            }

    async def _fetch_reserve_accounts(self, base_account: str, quote_account: str):
        resp = await self.scorer.rpc.get_multiple_accounts_json_parsed(
            [Pubkey.from_string(base_account), Pubkey.from_string(quote_account)]
        )
        values = list(getattr(resp, "value", []) or [])
        if len(values) < 2 or values[0] is None or values[1] is None:
            return None
        return values

    async def _decode_pool_accounts(self, entry: HotlistEntry) -> dict:
        if not self.scorer.rpc or not entry.pool_address:
            return {}
        try:
            resp = await self.scorer.rpc.get_account_info(
                Pubkey.from_string(entry.pool_address),
                encoding="base64",
            )
            return decode_pumpswap_pool_account_response(resp.value) or {}
        except Exception as e:
            logger.warning(
                "signaled_tracking_pool_account_decode_failed",
                mint=entry.mint,
                pool_address=entry.pool_address,
                error=str(e),
            )
            return {}

    def _parsed_token_amount_raw(self, account) -> int | None:
        data = getattr(account, "data", None)
        parsed = getattr(data, "parsed", None)
        if not isinstance(parsed, dict):
            return None
        info = parsed.get("info", {})
        token_amount = info.get("tokenAmount", {})
        amount = token_amount.get("amount")
        try:
            return int(amount)
        except Exception:
            return None

    def _delta_pct(self, previous: int, current: int) -> float | None:
        if previous <= 0:
            return None
        return round((float(current) - float(previous)) / float(previous), 4)

    def _classify_exit_liquidity(
        self,
        *,
        previous_status: str | None,
        base_raw: int,
        quote_raw: int,
        base_delta_pct: float | None,
        quote_delta_pct: float | None,
    ) -> tuple[str, str]:
        if base_raw <= 1:
            return "critical", "base_reserve_near_zero"
        if quote_raw <= 0:
            return "critical", "quote_reserve_near_zero"
        for delta, reason in (
            (base_delta_pct, "base_reserve_down_fast"),
            (quote_delta_pct, "quote_reserve_down_fast"),
        ):
            if delta is not None and delta <= -0.50:
                return "critical", reason
        for delta, reason in (
            (base_delta_pct, "base_reserve_deteriorating"),
            (quote_delta_pct, "quote_reserve_deteriorating"),
        ):
            if delta is not None and delta <= -0.25:
                return "deteriorating", reason
        current_status = "healthy"
        current_reason = "reserve_stable"
        if previous_status == "critical" and current_status == "healthy":
            if self._exit_liquidity_recovery_confirmed(base_delta_pct, quote_delta_pct, level="strong"):
                return "healthy", "reserve_recovered_from_critical"
            return "deteriorating", "critical_liquidity_recovery_unconfirmed"
        if previous_status == "deteriorating" and current_status == "healthy":
            if self._exit_liquidity_recovery_confirmed(base_delta_pct, quote_delta_pct, level="moderate"):
                return "healthy", "reserve_recovered"
            return "deteriorating", "reserve_stabilized_but_not_recovered"
        return current_status, current_reason

    def _exit_liquidity_recovery_confirmed(
        self,
        base_delta_pct: float | None,
        quote_delta_pct: float | None,
        *,
        level: str,
    ) -> bool:
        deltas = [delta for delta in (base_delta_pct, quote_delta_pct) if delta is not None]
        if not deltas:
            return False
        floor = 0.50 if level == "strong" else 0.15
        return all(delta >= floor for delta in deltas)

    def _apply_market_posture_hysteresis(
        self,
        *,
        previous_market_posture: str | None,
        current_market_posture: str,
        reasons: list[str],
        exit_state: str,
        exit_liquidity_status: str | None,
        tracking_status: str,
        lower_high_streak: int,
        buy_pressure_ratio: float,
        volume_from_peak_pct: float | None,
        liq_from_peak_pct: float | None,
        price_from_peak_pct: float | None,
    ) -> tuple[str, list[str]]:
        unique_reasons = list(dict.fromkeys(reasons))
        if current_market_posture != "healthy":
            return current_market_posture, unique_reasons

        recovery_level = self._market_posture_recovery_level(
            exit_state=exit_state,
            exit_liquidity_status=exit_liquidity_status,
            tracking_status=tracking_status,
            lower_high_streak=lower_high_streak,
            buy_pressure_ratio=buy_pressure_ratio,
            volume_from_peak_pct=volume_from_peak_pct,
            liq_from_peak_pct=liq_from_peak_pct,
            price_from_peak_pct=price_from_peak_pct,
        )
        if previous_market_posture == "broken" and recovery_level != "strong":
            unique_reasons.append("broken_posture_recovery_unconfirmed")
            return "weakening", list(dict.fromkeys(unique_reasons))
        if previous_market_posture == "weakening" and recovery_level == "none":
            unique_reasons.append("market_posture_recovery_unconfirmed")
            return "weakening", list(dict.fromkeys(unique_reasons))
        return current_market_posture, unique_reasons

    def _market_posture_recovery_level(
        self,
        *,
        exit_state: str,
        exit_liquidity_status: str | None,
        tracking_status: str,
        lower_high_streak: int,
        buy_pressure_ratio: float,
        volume_from_peak_pct: float | None,
        liq_from_peak_pct: float | None,
        price_from_peak_pct: float | None,
    ) -> str:
        if (
            exit_state != "healthy"
            or tracking_status != "active"
            or exit_liquidity_status not in {None, "healthy"}
            or lower_high_streak > 0
        ):
            return "none"
        if (
            buy_pressure_ratio >= 0.60
            and self._meets_optional_floor(volume_from_peak_pct, 0.75)
            and self._meets_optional_floor(liq_from_peak_pct, 0.90)
            and self._meets_optional_floor(price_from_peak_pct, 0.75)
        ):
            return "strong"
        if (
            buy_pressure_ratio >= 0.55
            and self._meets_optional_floor(volume_from_peak_pct, 0.60)
            and self._meets_optional_floor(liq_from_peak_pct, 0.80)
            and self._meets_optional_floor(price_from_peak_pct, 0.60)
        ):
            return "moderate"
        return "none"

    def _meets_optional_floor(self, value: float | None, floor: float) -> bool:
        return value is None or value >= floor
