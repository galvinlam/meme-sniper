"""Tests for SignaledTrackingWorker."""

import base64
import time
from unittest.mock import AsyncMock, MagicMock
from types import SimpleNamespace

import pytest
from solders.pubkey import Pubkey

from src.domain.events import PumpSwapPoolRemovedEvent, TradeSignalEvent
from src.domain.models import DetectionMode, SourcePlatform, TradeVenue
from src.services.hotlist_store import HotlistEntry, HotlistStatus
from src.utils.health import HealthMonitor
from src.utils.pumpswap_pool import PUMPSWAP_POOL_DISCRIMINATOR
from src.workers.signaled_tracking_worker import SignaledTrackingWorker


def make_entry(**overrides):
    now = time.time()
    entry = HotlistEntry(
        mint="mint-1",
        source="pump_grad",
        t_added=now - 5,
        pool_address="A45xBiA3uFwenvCN9vZJZYTx2SjCyBgRuWYUSmnLQDwa",
        pool_base_token_account="So11111111111111111111111111111111111111112",
        pool_quote_token_account="EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
        source_platform=SourcePlatform.PUMPFUN,
        trade_venue=TradeVenue.PUMPSWAP,
        detection_mode=DetectionMode.GRADUATION,
        status=HotlistStatus.SIGNAL_TRACKING,
        t_signaled=now - 5,
        last_signal_id="sig-1",
    )
    for key, value in overrides.items():
        setattr(entry, key, value)
    return entry


def _parsed_token_account(raw_amount: str):
    return SimpleNamespace(
        data=SimpleNamespace(parsed={"info": {"tokenAmount": {"amount": raw_amount}}})
    )


def _non_token_account():
    return SimpleNamespace(data=b"")


def _pumpswap_pool_account():
    def pk(fill: int) -> bytes:
        return bytes(Pubkey.from_bytes(bytes([fill]) * 32))

    raw = b"".join(
        [
            PUMPSWAP_POOL_DISCRIMINATOR,
            bytes([1]),
            (7).to_bytes(2, "little"),
            pk(1),
            pk(2),
            pk(3),
            pk(4),
            pk(5),
            pk(6),
            (9).to_bytes(8, "little"),
            pk(7),
            bytes([0]),
            bytes([1]),
        ]
    )
    return SimpleNamespace(
        owner="pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA",
        data=[base64.b64encode(raw).decode(), "base64"],
    )


@pytest.mark.asyncio
async def test_tracking_worker_publishes_signal_update():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(return_value=[make_entry()])
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(
            value=[_parsed_token_account("1000"), _parsed_token_account("2000")]
        )
    )
    base_components = {
        "liq_usd": 10_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 8.0,
        "volume_m5": 4_000.0,
        "volume_m15": 8_000.0,
        "volume_acceleration": 1.8,
        "m5_buys": 20,
        "m5_sells": 5,
        "m5_buyers": 15,
        "m5_sellers": 4,
        "buy_pressure_ratio": 0.8,
        "buyer_breadth_ratio": 0.6,
        "momentum_score": 84.0,
        "maturity_score": 58.0,
        "maturity_phase": "ignition",
        "signal_profile": "early_sniper",
        "is_mature": False,
        "new_buyers_ratio": 0.7,
        "top_wallet_share_estimate": 0.3,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(81.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            81.0,
            {**base_components, "maturity_delta": 8.0, "continuation_style": "broad_continuation"},
            58.0,
            8.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    quality_store = AsyncMock()
    quality_store.update_latest_snapshot = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
        quality_store=quality_store,
        interval_seconds=60.0,
        tracking_ttl_seconds=3600.0,
        min_liq_usd=5_000.0,
        max_inactive_cycles=3,
    )

    await worker._run_cycle()

    hotlist_store.update_conviction.assert_awaited()
    hotlist_store.mark_tracking_update.assert_awaited_once_with("mint-1", inactive=False)
    hotlist_store.complete_tracking.assert_not_awaited()
    event_bus.publish.assert_awaited()
    hotlist_store.update_pool_reserve_snapshot.assert_awaited_once()
    quality_store.update_latest_snapshot.assert_awaited_once()
    args, _ = event_bus.publish.await_args
    assert args[0] == "signal_update"
    assert args[1].signal_id == "sig-1"
    assert args[1].pool_base_reserve_raw == 1000
    assert args[1].pool_quote_reserve_raw == 2000
    assert args[1].exit_liquidity_status == "healthy"
    assert args[1].market_posture in {"healthy", "weakening", "broken"}
    assert isinstance(args[1].posture_reasons, list)
    assert args[1].participation in {"broad", "normal", "narrow", "unknown"}
    assert args[1].data_confidence in {"full", "degraded", "fallback"}
    assert args[1].extension_state in {"none", "moderate", "extended", "giveback_risk"}
    assert args[1].provider_health in {"healthy", "degraded", "down", "fallback", "rate_limited", "unknown"}
    assert isinstance(args[1].provider_health_components, dict)
    assert isinstance(args[1].provider_rate_limited, bool)
    assert isinstance(args[1].provider_fallback, bool)
    assert args[1].market_data_source in {"gecko", "dexscreener", None}
    assert args[1].realtime_structure_confidence in {"full", "partial", "stale", "fallback"}
    assert isinstance(args[1].se_degraded, bool)
    assert args[1].continuation_style in {
        "broad_continuation",
        "standard_continuation",
        "burst_continuation",
    }


@pytest.mark.asyncio
async def test_tracking_worker_completes_denylisted_hrp_without_update_publish():
    entry = make_entry(
        mint="rayhrp",
        source="organic_raydium",
        trade_venue=TradeVenue.RAYDIUM,
        detection_mode=DetectionMode.DIRECT_POOL,
    )
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(return_value=[entry])
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()

    scorer = MagicMock()
    scorer.market_client = None
    scorer.fallback_client = None
    scorer._fetch_market_data = AsyncMock(
        return_value={
            "rayhrp": {
                "token_name": "Hormuz Reserve Protocol",
                "token_symbol": "HRP",
                "liq_usd": 80_000.0,
                "liq_known": True,
            }
        }
    )
    scorer._compute_conviction_detailed = MagicMock(
        side_effect=AssertionError("denylisted tracked token should not be scored")
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        interval_seconds=60.0,
        tracking_ttl_seconds=3600.0,
    )

    await worker._run_cycle()

    hotlist_store.complete_tracking.assert_awaited_once_with(
        "rayhrp",
        "denylisted_token_identity",
    )
    scorer._compute_conviction_detailed.assert_not_called()
    event_bus.publish.assert_not_awaited()


@pytest.mark.asyncio
async def test_tracking_worker_handles_missing_buyer_identity_counts():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(
        return_value=[
            make_entry(
                mint="ray1",
                source="organic_raydium",
                source_platform=SourcePlatform.RAYDIUM_DIRECT,
                trade_venue=TradeVenue.RAYDIUM,
                detection_mode=DetectionMode.DIRECT_POOL,
                last_tradeable_signal_lane="raydium_direct_runner",
                last_signal_time_horizon="slow_runner",
            )
        ]
    )
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()
    hotlist_store.update_tracking_market_peaks = AsyncMock()
    hotlist_store.update_tracking_posture = AsyncMock()
    hotlist_store.update_signal_stage = AsyncMock()
    hotlist_store.handle_dead_token_liquidity = AsyncMock(return_value=False)

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"ray1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    components = {
        "liq_usd": 155_000.0,
        "liq_known": True,
        "price_usd": 0.00033,
        "price_change_m5": 8.0,
        "price_change_m15": 24.0,
        "volume_m5": 30_000.0,
        "volume_m15": 120_000.0,
        "volume_acceleration": 0.75,
        "m5_buys": 300,
        "m5_sells": 90,
        "m5_buyers": None,
        "m5_sellers": None,
        "buyer_identity_available": False,
        "buy_pressure_ratio": 0.77,
        "buyer_breadth_ratio": None,
        "momentum_score": 72.0,
        "maturity_score": 45.0,
        "maturity_phase": "developing",
        "signal_profile": "monitor",
        "is_mature": False,
        "new_buyers_ratio": 0.0,
        "top_wallet_share_estimate": 0.0,
        "conviction_model": "unified_maturity_raydium_steady_runner",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(77.0, components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(77.0, {**components, "maturity_delta": 4.0}, 45.0, 4.0)
    )
    scorer._merge_pumpswap_market_structure_components = MagicMock(
        side_effect=lambda entry, market_data, components: components
    )
    scorer._build_m1_volume_buckets = MagicMock(return_value=[])
    scorer._detect_m1_volume_cliff = MagicMock(return_value=(False, {}))

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    quality_store = AsyncMock()
    quality_store.update_latest_snapshot = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
        quality_store=quality_store,
        interval_seconds=60.0,
    )

    await worker._run_cycle()

    event_bus.publish.assert_awaited()
    quality_store.update_latest_snapshot.assert_awaited_once()


@pytest.mark.asyncio
async def test_tracking_worker_carries_slow_runner_horizon_in_signal_update():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(
        return_value=[
            make_entry(
                last_tradeable_signal_lane="raydium_direct_runner",
                last_signal_time_horizon="slow_runner",
                last_expected_development_window_seconds=10_800.0,
                trade_venue=TradeVenue.RAYDIUM,
                detection_mode=DetectionMode.DIRECT_POOL,
                source="organic_raydium",
            )
        ]
    )
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    base_components = {
        "liq_usd": 10_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 8.0,
        "volume_m5": 4_000.0,
        "volume_m15": 8_000.0,
        "volume_acceleration": 1.8,
        "m5_buys": 20,
        "m5_sells": 5,
        "m5_buyers": 15,
        "m5_sellers": 4,
        "buy_pressure_ratio": 0.8,
        "buyer_breadth_ratio": 0.6,
        "momentum_score": 84.0,
        "maturity_score": 58.0,
        "maturity_phase": "ignition",
        "signal_profile": "early_sniper",
        "is_mature": False,
        "new_buyers_ratio": 0.7,
        "top_wallet_share_estimate": 0.3,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(81.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            81.0,
            {**base_components, "maturity_delta": 8.0, "continuation_style": "broad_continuation"},
            58.0,
            8.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    quality_store = AsyncMock()
    quality_store.update_latest_snapshot = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
        quality_store=quality_store,
        interval_seconds=60.0,
        tracking_ttl_seconds=3600.0,
        min_liq_usd=5_000.0,
        max_inactive_cycles=3,
    )

    await worker._run_cycle()

    args, _ = event_bus.publish.await_args
    assert args[0] == "signal_update"
    assert args[1].tradeable_signal_lane == "raydium_direct_runner"
    assert args[1].signal_time_horizon == "slow_runner"
    assert args[1].expected_development_window_seconds == 10_800.0


@pytest.mark.asyncio
async def test_tracking_worker_refreshes_live_market_data_before_scoring():
    hotlist_store = AsyncMock()
    entry = make_entry(
        cached_gecko_snapshot={"liq_usd": 11_000.0, "volume_m5": 8_000.0, "m5_buyers": 8},
        cached_gecko_snapshot_updated_at=time.time() - 300,
    )
    hotlist_store.get_all_tracking = AsyncMock(return_value=[entry])
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(
        return_value={
            "mint-1": {
                "_market_data_source": "hotlist_cache_bootstrap",
                "liq_usd": 10_000.0,
                "volume_m5": 7_500.0,
                "m5_buyers": 0,
            }
        }
    )
    scorer.market_client = AsyncMock()
    scorer.market_client.batch_get_token_data = AsyncMock(
        return_value={
            "mint-1": {
                "liq_usd": 64_000.0,
                "price_usd": 0.0002,
                "price_change_m5": 7.0,
                "volume_m5": 45_000.0,
                "volume_m15": 90_000.0,
                "volume_acceleration": 1.3,
                "m5_buys": 120,
                "m5_sells": 45,
                "m5_buyers": 92,
                "m5_sellers": 33,
                "buy_pressure_ratio": 0.73,
                "buyer_breadth_ratio": 0.736,
            }
        }
    )
    scorer.fallback_client = AsyncMock()
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(
            value=[_parsed_token_account("1000"), _parsed_token_account("2000")]
        )
    )

    captured_market_data: list[dict] = []

    def _compute(entry_arg, market_data_arg):
        captured_market_data.append(dict(market_data_arg))
        return 81.0, {
            "liq_usd": float(market_data_arg.get("liq_usd", 0.0)),
            "price_usd": float(market_data_arg.get("price_usd", 0.0)),
            "price_change_m5": float(market_data_arg.get("price_change_m5", 0.0)),
            "volume_m5": float(market_data_arg.get("volume_m5", 0.0)),
            "volume_m15": float(market_data_arg.get("volume_m15", 0.0)),
            "volume_acceleration": float(market_data_arg.get("volume_acceleration", 0.0)),
            "m5_buys": int(market_data_arg.get("m5_buys", 0)),
            "m5_sells": int(market_data_arg.get("m5_sells", 0)),
            "m5_buyers": int(market_data_arg.get("m5_buyers", 0)),
            "m5_sellers": int(market_data_arg.get("m5_sellers", 0)),
            "buy_pressure_ratio": float(market_data_arg.get("buy_pressure_ratio", 0.0)),
            "buyer_breadth_ratio": float(market_data_arg.get("buyer_breadth_ratio", 0.0)),
            "momentum_score": 80.0,
            "structure_score": 70.0,
            "maturity_score": 62.0,
            "maturity_phase": "developing",
            "signal_profile": "mature_continuation",
            "is_mature": True,
            "new_buyers_ratio": 0.7,
            "top_wallet_share_estimate": 0.2,
            "conviction_model": "unified_maturity",
        }

    scorer._compute_conviction_detailed = MagicMock(side_effect=_compute)
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            81.0,
            {
                "liq_usd": 64_000.0,
                "price_usd": 0.0002,
                "price_change_m5": 7.0,
                "volume_m5": 45_000.0,
                "volume_m15": 90_000.0,
                "volume_acceleration": 1.3,
                "m5_buys": 120,
                "m5_sells": 45,
                "m5_buyers": 92,
                "m5_sellers": 33,
                "buy_pressure_ratio": 0.73,
                "buyer_breadth_ratio": 0.736,
                "momentum_score": 80.0,
                "structure_score": 70.0,
                "maturity_score": 62.0,
                "maturity_delta": 6.0,
                "maturity_phase": "developing",
                "signal_profile": "mature_continuation",
                "continuation_style": "broad_continuation",
                "is_mature": True,
                "new_buyers_ratio": 0.7,
                "top_wallet_share_estimate": 0.2,
                "conviction_model": "unified_maturity",
            },
            62.0,
            6.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
    )

    await worker._run_cycle()

    scorer.market_client.batch_get_token_data.assert_awaited_once_with(["mint-1"])
    assert captured_market_data
    assert captured_market_data[0]["liq_usd"] == 64_000.0
    assert captured_market_data[0]["m5_buyers"] == 92


def test_resolve_market_data_does_not_let_cached_snapshot_override_live_liquidity():
    entry = make_entry(
        cached_gecko_snapshot={
            "liq_usd": 90_197.03,
            "price_usd": 0.00004708,
            "volume_m5": 17_097.95,
            "m5_buys": 131,
            "m5_sells": 49,
        },
        cached_gecko_snapshot_updated_at=time.time(),
    )
    scorer = MagicMock()
    event_bus = AsyncMock()
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
    )

    resolved = worker._resolve_gecko_data(
        entry=entry,
        market_data={
            "_market_data_source": "dexscreener",
            "liq_usd": 115_135.93,
            "price_usd": 0.00007660,
            "volume_m5": 17_858.59,
            "m5_buys": 128,
            "m5_sells": 49,
        },
        market_data_source="dexscreener",
    )

    assert resolved["liq_usd"] == 115_135.93
    assert resolved["price_usd"] == 0.00007660
    assert resolved["volume_m5"] == 17_858.59
    assert resolved["m5_buys"] == 128


@pytest.mark.asyncio
async def test_tracking_worker_marks_low_liquidity_suspect_before_eviction():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(
        return_value=[make_entry(tracking_inactive_cycles=2)]
    )
    hotlist_store.evict_dead_token = AsyncMock()
    hotlist_store.handle_dead_token_liquidity = AsyncMock(return_value=False)
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(
            value=[_parsed_token_account("1"), _parsed_token_account("100")]
        )
    )
    base_components = {
        "liq_usd": 3_000.0,
        "price_usd": 0.00001,
        "price_change_m5": -5.0,
        "volume_m5": 0.0,
        "volume_m15": 100.0,
        "volume_acceleration": 0.2,
        "m5_buys": 0,
        "m5_sells": 0,
        "m5_buyers": 0,
        "m5_sellers": 0,
        "buy_pressure_ratio": 0.0,
        "buyer_breadth_ratio": 0.0,
        "momentum_score": 10.0,
        "maturity_score": 20.0,
        "maturity_phase": "noise",
        "signal_profile": "monitor",
        "is_mature": False,
        "new_buyers_ratio": 0.0,
        "top_wallet_share_estimate": 1.0,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(60.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            60.0,
            {**base_components, "maturity_delta": -20.0, "continuation_style": "standard_continuation"},
            20.0,
            -20.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
        max_inactive_cycles=3,
    )

    await worker._run_cycle()

    hotlist_store.handle_dead_token_liquidity.assert_awaited_once_with(
        "mint-1",
        liquidity_usd=3_000.0,
        context="signaled_tracking_refresh",
    )
    hotlist_store.evict_dead_token.assert_not_awaited()
    hotlist_store.update_pool_reserve_snapshot.assert_not_awaited()
    hotlist_store.mark_tracking_update.assert_not_awaited()
    hotlist_store.complete_tracking.assert_not_awaited()


@pytest.mark.asyncio
async def test_tracking_worker_publishes_terminal_broken_update_on_dead_liquidity_completion():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(return_value=[make_entry()])
    hotlist_store.handle_dead_token_liquidity = AsyncMock(return_value=True)
    hotlist_store.complete_tracking = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock()
    scorer._compute_conviction_detailed = MagicMock(return_value=(50.0, {"liq_usd": 3_000.0}))
    scorer._finalize_conviction_and_components = MagicMock(return_value=(50.0, {"liq_usd": 3_000.0}, 0.0, 0.0))

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
    )

    await worker._run_cycle()

    args, _ = event_bus.publish.await_args
    assert args[0] == "signal_update"
    assert args[1].market_posture == "broken"
    assert args[1].tracking_status == "inactive"
    assert "dead_liquidity" in args[1].structure_warnings


@pytest.mark.asyncio
async def test_tracking_worker_does_not_start_dead_token_clock_when_liquidity_unknown():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(return_value=[make_entry(tracking_inactive_cycles=0)])
    hotlist_store.handle_dead_token_liquidity = AsyncMock(return_value=False)
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()
    hotlist_store.update_tracking_market_peaks = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(
            value=[_parsed_token_account("1000"), _parsed_token_account("2000")]
        )
    )
    base_components = {
        "liq_usd": 0.0,
        "liq_known": False,
        "price_usd": 0.00001,
        "price_change_m5": -1.0,
        "volume_m5": 500.0,
        "volume_m15": 1000.0,
        "volume_acceleration": 0.5,
        "m5_buys": 2,
        "m5_sells": 1,
        "m5_buyers": 2,
        "m5_sellers": 1,
        "buy_pressure_ratio": 0.66,
        "buyer_breadth_ratio": 0.66,
        "momentum_score": 20.0,
        "maturity_score": 25.0,
        "maturity_phase": "noise",
        "signal_profile": "monitor",
        "is_mature": False,
        "new_buyers_ratio": 0.3,
        "top_wallet_share_estimate": 0.5,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(30.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            30.0,
            {**base_components, "maturity_delta": 1.0, "continuation_style": "standard_continuation"},
            25.0,
            1.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
        max_inactive_cycles=3,
    )

    await worker._run_cycle()

    hotlist_store.handle_dead_token_liquidity.assert_not_awaited()
    hotlist_store.update_pool_reserve_snapshot.assert_awaited_once()
    hotlist_store.mark_tracking_update.assert_awaited_once_with("mint-1", inactive=True)
    hotlist_store.complete_tracking.assert_not_awaited()


@pytest.mark.asyncio
async def test_tracking_worker_marks_stale_structure_when_using_cached_gecko_after_fallback():
    cached_snapshot = {
        "liq_usd": 10_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 8.0,
        "m5_buys": 20,
        "m5_sells": 5,
        "m5_buyers": 15,
        "m5_sellers": 4,
        "volume_m5": 4_000.0,
        "volume_m15": 8_000.0,
        "buy_pressure_ratio": 0.8,
        "buyer_breadth_ratio": 0.6,
    }
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(return_value=[make_entry(cached_gecko_snapshot=cached_snapshot)])
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_cached_gecko_snapshot = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(
        return_value={
            "mint-1": {
                "_market_data_source": "dexscreener",
                "liq_usd": 10_000.0,
                "price_usd": 0.0001,
            }
        }
    )
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(
            value=[_parsed_token_account("1000"), _parsed_token_account("2000")]
        )
    )
    base_components = {
        **cached_snapshot,
        "volume_acceleration": 1.8,
        "momentum_score": 84.0,
        "maturity_score": 58.0,
        "maturity_phase": "ignition",
        "signal_profile": "early_sniper",
        "is_mature": False,
        "new_buyers_ratio": 0.7,
        "top_wallet_share_estimate": 0.3,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(81.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            81.0,
            {**base_components, "maturity_delta": 8.0, "continuation_style": "broad_continuation"},
            58.0,
            8.0,
        )
    )

    health_monitor = HealthMonitor()
    await health_monitor.record_failure_async("geckoterminal", "429 rate limit")

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=health_monitor,
    )

    await worker._run_cycle()

    args, _ = event_bus.publish.await_args
    event = args[1]
    assert event.se_degraded is True
    assert event.provider_health == "rate_limited"
    assert event.provider_rate_limited is True
    assert event.provider_fallback is True
    assert event.market_data_source == "dexscreener"
    assert event.realtime_structure_confidence == "stale"
    assert event.realtime_structure_reason == "cached_gecko_snapshot_stale"


@pytest.mark.asyncio
async def test_tracking_worker_fetches_fresh_market_data_even_with_cached_gecko_snapshot():
    cached_snapshot = {
        "liq_usd": 10_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 8.0,
        "m5_buys": 20,
        "m5_sells": 5,
        "m5_buyers": 15,
        "m5_sellers": 4,
        "volume_m5": 4_000.0,
        "volume_m15": 8_000.0,
        "buy_pressure_ratio": 0.8,
        "buyer_breadth_ratio": 0.6,
    }
    fresh_market_data = {
        "_market_data_source": "gecko",
        "liq_usd": 3_800.0,
        "price_usd": 0.00004,
        "price_change_m5": -12.0,
        "m5_buys": 3,
        "m5_sells": 120,
        "m5_buyers": 3,
        "m5_sellers": 100,
        "volume_m5": 90.0,
        "volume_m15": 600.0,
        "buy_pressure_ratio": 0.08,
        "buyer_breadth_ratio": 0.05,
    }
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(
        return_value=[
            make_entry(
                cached_gecko_snapshot=cached_snapshot,
                cached_gecko_snapshot_updated_at=time.time() - 30,
            )
        ]
    )
    hotlist_store.handle_dead_token_liquidity = AsyncMock(return_value=False)
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_cached_gecko_snapshot = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()
    hotlist_store.update_tracking_market_peaks = AsyncMock()
    hotlist_store.update_tracking_posture = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": fresh_market_data})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer._classify_continuation_style = MagicMock(return_value="standard_continuation")
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(
            value=[_parsed_token_account("1000"), _parsed_token_account("2000")]
        )
    )
    base_components = {
        **fresh_market_data,
        "volume_acceleration": 0.2,
        "momentum_score": 12.0,
        "maturity_score": 18.0,
        "maturity_phase": "noise",
        "signal_profile": "monitor",
        "is_mature": False,
        "new_buyers_ratio": 0.1,
        "top_wallet_share_estimate": 0.9,
        "conviction_model": "unified_maturity",
        "continuation_style": "standard_continuation",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(25.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(25.0, {**base_components, "maturity_delta": -5.0}, 18.0, -5.0)
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    quality_store = AsyncMock()
    quality_store.update_latest_snapshot = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
        quality_store=quality_store,
        min_liq_usd=5_000.0,
        max_inactive_cycles=3,
    )

    await worker._run_cycle()

    scorer._fetch_market_data.assert_awaited_once()
    fetch_args, _ = scorer._fetch_market_data.await_args
    assert len(fetch_args[0]) == 1
    assert fetch_args[0][0].mint == "mint-1"
    scorer._compute_conviction_detailed.assert_called_with(fetch_args[0][0], fresh_market_data)
    hotlist_store.update_cached_gecko_snapshot.assert_awaited_once_with("mint-1", fresh_market_data)
    hotlist_store.handle_dead_token_liquidity.assert_awaited_once_with(
        "mint-1",
        liquidity_usd=3_800.0,
        context="signaled_tracking_refresh",
    )
    quality_store.update_latest_snapshot.assert_not_awaited()
    event_bus.publish.assert_not_awaited()


def test_freshness_context_classifies_live_gecko_as_full():
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=MagicMock(),
        event_bus=AsyncMock(),
    )
    entry = make_entry()
    market_data = {
        "_market_data_source": "gecko",
        "m5_buys": 20,
        "m5_buyers": 15,
        "buy_pressure_ratio": 0.8,
    }

    freshness = worker._build_freshness_context(
        entry=entry,
        market_data=market_data,
        market_data_source="gecko",
        gecko_data=market_data,
    )

    assert freshness["provider_fallback"] is False
    assert freshness["realtime_structure_confidence"] == "full"
    assert worker._classify_data_confidence(freshness) == "full"


def test_freshness_context_keeps_fresh_cached_gecko_out_of_fallback():
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=MagicMock(),
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        cached_gecko_snapshot={
            "m5_buys": 20,
            "m5_buyers": 15,
            "buy_pressure_ratio": 0.8,
        },
        cached_gecko_snapshot_updated_at=time.time() - 30,
    )

    freshness = worker._build_freshness_context(
        entry=entry,
        market_data={},
        market_data_source="",
        gecko_data=entry.cached_gecko_snapshot,
    )

    assert freshness["market_data_source"] == "cached_gecko"
    assert freshness["cached_gecko_is_fresh"] is True
    assert freshness["provider_fallback"] is False
    assert freshness["realtime_structure_confidence"] == "full"
    assert worker._classify_data_confidence(freshness) == "full"


def test_freshness_context_marks_stale_cached_gecko_as_fallback():
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=MagicMock(),
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        cached_gecko_snapshot={
            "m5_buys": 20,
            "m5_buyers": 15,
            "buy_pressure_ratio": 0.8,
        },
        cached_gecko_snapshot_updated_at=time.time() - 95,
    )

    freshness = worker._build_freshness_context(
        entry=entry,
        market_data={},
        market_data_source="",
        gecko_data=entry.cached_gecko_snapshot,
    )

    assert freshness["cached_gecko_is_fresh"] is False
    assert freshness["provider_fallback"] is True
    assert freshness["realtime_structure_confidence"] == "stale"
    assert worker._classify_data_confidence(freshness) == "fallback"


def test_freshness_context_keeps_dexscreener_without_gecko_as_fallback():
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=MagicMock(),
        event_bus=AsyncMock(),
    )
    entry = make_entry()
    market_data = {
        "_market_data_source": "dexscreener",
        "liq_usd": 10_000.0,
    }

    freshness = worker._build_freshness_context(
        entry=entry,
        market_data=market_data,
        market_data_source="dexscreener",
        gecko_data=market_data,
    )

    assert freshness["provider_fallback"] is True
    assert freshness["realtime_structure_confidence"] == "fallback"
    assert worker._classify_data_confidence(freshness) == "fallback"


def test_market_context_stays_healthy_for_broad_resets():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="broad_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        peak_conviction=80.0,
        tracking_peak_volume_m5=100_000.0,
        tracking_peak_liq_usd=50_000.0,
        tracking_peak_price_change_m5=30.0,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=58.0,
        liq_usd=45_000.0,
        volume_m5=55_000.0,
        volume_m15=220_000.0,
        price_change_m5=12.0,
        m5_buyers=180,
        buy_pressure_ratio=0.67,
        buyer_breadth_ratio=0.61,
        new_buyers_ratio=0.88,
        momentum_score=41.0,
        maturity_score=72.0,
        maturity_delta=1.5,
        exit_state="healthy",
    )

    assert posture["continuation_style"] == "broad_continuation"
    assert posture["market_posture"] == "weakening"
    assert posture["participation"] == "normal"
    assert posture["extension_state"] == "moderate"


def test_market_context_weakens_for_burst_continuation_fade():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="burst_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        peak_conviction=80.0,
        tracking_peak_volume_m5=100_000.0,
        tracking_peak_liq_usd=40_000.0,
        tracking_peak_price_change_m5=45.0,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=42.0,
        liq_usd=28_000.0,
        volume_m5=22_000.0,
        volume_m15=28_000.0,
        price_change_m5=9.0,
        m5_buyers=70,
        buy_pressure_ratio=0.58,
        buyer_breadth_ratio=0.47,
        new_buyers_ratio=0.81,
        momentum_score=39.0,
        maturity_score=54.0,
        maturity_delta=-0.5,
        exit_state="healthy",
    )

    assert posture["continuation_style"] == "burst_continuation"
    assert posture["market_posture"] == "weakening"


def test_market_context_flags_post_peak_local_wobble():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="standard_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        peak_conviction=78.0,
        tracking_peak_volume_m5=95_000.0,
        tracking_peak_liq_usd=42_000.0,
        tracking_peak_price_change_m5=28.0,
        tracking_lower_high_streak=1,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=47.0,
        liq_usd=33_000.0,
        volume_m5=18_000.0,
        volume_m15=24_000.0,
        price_change_m5=7.0,
        m5_buyers=68,
        buy_pressure_ratio=0.54,
        buyer_breadth_ratio=0.44,
        new_buyers_ratio=0.73,
        momentum_score=42.0,
        maturity_score=56.0,
        maturity_delta=-0.5,
        exit_state="healthy",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "weakening"
    assert "structure_softening" in posture["posture_reasons"]


def test_market_context_healthy_for_strong_continuation():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="broad_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        peak_conviction=82.0,
        tracking_peak_volume_m5=120_000.0,
        tracking_peak_liq_usd=60_000.0,
        tracking_peak_price_change_m5=34.0,
        tracking_lower_high_streak=1,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=68.0,
        liq_usd=55_000.0,
        volume_m5=48_000.0,
        volume_m15=180_000.0,
        price_change_m5=16.0,
        m5_buyers=160,
        buy_pressure_ratio=0.66,
        buyer_breadth_ratio=0.58,
        new_buyers_ratio=0.86,
        momentum_score=63.0,
        maturity_score=74.0,
        maturity_delta=1.0,
        exit_state="healthy",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "weakening"
    assert posture["participation"] == "normal"


@pytest.mark.asyncio
async def test_tracking_worker_treats_non_token_reserve_accounts_as_unknown():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(return_value=[make_entry()])
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_account_info = AsyncMock(return_value=SimpleNamespace(value=None))
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(value=[_non_token_account(), _parsed_token_account("2000")])
    )
    base_components = {
        "liq_usd": 10_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 8.0,
        "volume_m5": 4_000.0,
        "volume_m15": 8_000.0,
        "volume_acceleration": 1.8,
        "m5_buys": 20,
        "m5_sells": 5,
        "m5_buyers": 15,
        "m5_sellers": 4,
        "buy_pressure_ratio": 0.8,
        "buyer_breadth_ratio": 0.6,
        "momentum_score": 84.0,
        "maturity_score": 58.0,
        "maturity_phase": "ignition",
        "signal_profile": "early_sniper",
        "is_mature": False,
        "new_buyers_ratio": 0.7,
        "top_wallet_share_estimate": 0.3,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(81.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            81.0,
            {**base_components, "maturity_delta": 8.0, "continuation_style": "standard_continuation"},
            58.0,
            8.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    quality_store = AsyncMock()
    quality_store.update_latest_snapshot = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        quality_store=quality_store,
        interval_seconds=60.0,
        tracking_ttl_seconds=3600.0,
        min_liq_usd=5_000.0,
        max_inactive_cycles=3,
    )

    await worker._run_cycle()

    args, _ = event_bus.publish.await_args
    assert args[0] == "signal_update"
    assert args[1].exit_liquidity_status == "unknown"
    assert args[1].exit_liquidity_reason == "pool_reserve_invalid_accounts"
    assert args[1].market_posture in {"healthy", "weakening", "broken"}


@pytest.mark.asyncio
async def test_tracking_worker_repairs_pool_accounts_from_pool_decode():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(
        return_value=[make_entry(pool_base_token_account="", pool_quote_token_account="", lp_mint="")]
    )
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_accounts = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_account_info = AsyncMock(return_value=SimpleNamespace(value=_pumpswap_pool_account()))
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(
            value=[_parsed_token_account("1000"), _parsed_token_account("2000")]
        )
    )
    base_components = {
        "liq_usd": 10_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 8.0,
        "volume_m5": 4_000.0,
        "volume_m15": 8_000.0,
        "volume_acceleration": 1.8,
        "m5_buys": 20,
        "m5_sells": 5,
        "m5_buyers": 15,
        "m5_sellers": 4,
        "buy_pressure_ratio": 0.8,
        "buyer_breadth_ratio": 0.6,
        "momentum_score": 84.0,
        "maturity_score": 58.0,
        "maturity_phase": "ignition",
        "signal_profile": "early_sniper",
        "is_mature": False,
        "new_buyers_ratio": 0.7,
        "top_wallet_share_estimate": 0.3,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(81.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            81.0,
            {**base_components, "maturity_delta": 8.0, "continuation_style": "broad_continuation"},
            58.0,
            8.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
    )

    await worker._run_cycle()

    hotlist_store.update_pool_accounts.assert_awaited_once()
    kwargs = hotlist_store.update_pool_accounts.await_args.kwargs
    assert kwargs["lp_mint"] == str(Pubkey.from_bytes(bytes([4]) * 32))
    assert kwargs["pool_base_token_account"] == str(Pubkey.from_bytes(bytes([5]) * 32))
    assert kwargs["pool_quote_token_account"] == str(Pubkey.from_bytes(bytes([6]) * 32))


@pytest.mark.asyncio
async def test_tracking_worker_repairs_invalid_reserve_accounts_from_pool_decode():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(
        return_value=[
            make_entry(
                pool_base_token_account="So11111111111111111111111111111111111111112",
                pool_quote_token_account="EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
                lp_mint="",
            )
        ]
    )
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_accounts = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_account_info = AsyncMock(return_value=SimpleNamespace(value=_pumpswap_pool_account()))
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        side_effect=[
            SimpleNamespace(value=[_non_token_account(), _non_token_account()]),
            SimpleNamespace(value=[_parsed_token_account("700"), _parsed_token_account("900")]),
        ]
    )
    base_components = {
        "liq_usd": 10_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 8.0,
        "volume_m5": 4_000.0,
        "volume_m15": 8_000.0,
        "volume_acceleration": 1.8,
        "m5_buys": 20,
        "m5_sells": 5,
        "m5_buyers": 15,
        "m5_sellers": 4,
        "buy_pressure_ratio": 0.8,
        "buyer_breadth_ratio": 0.6,
        "momentum_score": 84.0,
        "maturity_score": 58.0,
        "maturity_phase": "ignition",
        "signal_profile": "early_sniper",
        "is_mature": False,
        "new_buyers_ratio": 0.7,
        "top_wallet_share_estimate": 0.3,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(81.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            81.0,
            {**base_components, "maturity_delta": 8.0, "continuation_style": "broad_continuation"},
            58.0,
            8.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
    )

    await worker._run_cycle()

    args, _ = event_bus.publish.await_args
    assert args[1].pool_base_reserve_raw == 700
    assert args[1].pool_quote_reserve_raw == 900
    hotlist_store.update_pool_accounts.assert_awaited_once()


@pytest.mark.asyncio
async def test_tracking_worker_sets_warning_exit_state_on_decay_signals():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(
        return_value=[
            make_entry(
                peak_conviction=76.0,
                tracking_peak_volume_m5=10000.0,
                tracking_peak_m5_buyers=50,
            )
        ]
    )
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()
    hotlist_store.update_tracking_market_peaks = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(value=[_parsed_token_account("1000"), _parsed_token_account("2000")])
    )
    base_components = {
        "liq_usd": 9_000.0,
        "price_usd": 0.0001,
        "price_change_m5": -12.0,
        "volume_m5": 3000.0,
        "volume_m15": 8000.0,
        "volume_acceleration": 0.5,
        "m5_buys": 10,
        "m5_sells": 18,
        "m5_buyers": 12,
        "m5_sellers": 19,
        "buy_pressure_ratio": 0.42,
        "buyer_breadth_ratio": 0.25,
        "momentum_score": 28.0,
        "maturity_score": 42.0,
        "maturity_phase": "developing",
        "signal_profile": "mature_continuation",
        "is_mature": False,
        "new_buyers_ratio": 0.4,
        "top_wallet_share_estimate": 0.6,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(40.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            40.0,
            {**base_components, "maturity_delta": -4.0, "continuation_style": "burst_continuation"},
            42.0,
            -4.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
    )

    await worker._run_cycle()

    args, _ = event_bus.publish.await_args
    assert args[1].market_posture == "broken"
    assert args[1].tracking_status == "active"
    assert args[1].tracking_reason == "market_posture_broken"
    assert "sell_pressure_dominant" in args[1].posture_reasons
    assert "volume_collapsed" in args[1].posture_reasons


@pytest.mark.asyncio
async def test_tracking_worker_does_not_reset_critical_liquidity_to_healthy_on_flat_snapshot():
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(
        return_value=[
            make_entry(
                exit_liquidity_status="critical",
                pool_base_reserve_raw=1_000,
                pool_quote_reserve_raw=2_000,
            )
        ]
    )
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()
    hotlist_store.update_tracking_market_peaks = AsyncMock()
    hotlist_store.update_tracking_posture = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(value=[_parsed_token_account("1000"), _parsed_token_account("2000")])
    )
    base_components = {
        "liq_usd": 12_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 6.0,
        "volume_m5": 4_500.0,
        "volume_m15": 8_000.0,
        "volume_acceleration": 1.1,
        "m5_buys": 16,
        "m5_sells": 8,
        "m5_buyers": 12,
        "m5_sellers": 7,
        "buy_pressure_ratio": 0.67,
        "buyer_breadth_ratio": 0.55,
        "momentum_score": 62.0,
        "maturity_score": 58.0,
        "maturity_phase": "developing",
        "signal_profile": "mature_continuation",
        "is_mature": True,
        "new_buyers_ratio": 0.58,
        "top_wallet_share_estimate": 0.24,
        "conviction_model": "unified_maturity",
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(73.0, base_components))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(
            73.0,
            {**base_components, "maturity_delta": 2.0, "continuation_style": "standard_continuation"},
            58.0,
            2.0,
        )
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
    )

    await worker._run_cycle()

    args, _ = event_bus.publish.await_args
    assert args[1].exit_liquidity_status == "deteriorating"
    assert args[1].exit_liquidity_reason == "critical_liquidity_recovery_unconfirmed"


@pytest.mark.asyncio
async def test_tracking_worker_uses_cached_gecko_snapshot_when_primary_is_unavailable():
    hotlist_store = AsyncMock()
    entry = make_entry()
    entry.cached_gecko_snapshot = {
        "liq_usd": 50_000.0,
        "liq_known": True,
        "pairs": [{"pairAddress": "pair-1"}],
        "price_change_m5": 12.0,
        "price_change_m15": 18.0,
        "m5_buys": 34,
        "m5_sells": 11,
        "m5_buyers": 19,
        "m5_sellers": 6,
        "volume_m5": 8_500.0,
        "volume_m15": 15_000.0,
        "volume_m30": 25_000.0,
    }
    hotlist_store.get_all_tracking = AsyncMock(return_value=[entry])
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()
    hotlist_store.update_tracking_market_peaks = AsyncMock()
    hotlist_store.update_cached_gecko_snapshot = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer._compute_conviction_detailed = MagicMock(return_value=(77.0, {
        "liq_usd": 50_000.0,
        "price_usd": 0.0001,
        "price_change_m5": 12.0,
        "volume_m5": 8_500.0,
        "volume_m15": 15_000.0,
        "volume_acceleration": 1.4,
        "m5_buys": 34,
        "m5_sells": 11,
        "m5_buyers": 19,
        "m5_sellers": 6,
        "buy_pressure_ratio": 0.76,
        "buyer_breadth_ratio": 0.58,
        "momentum_score": 60.0,
        "maturity_score": 66.0,
        "maturity_phase": "developing",
        "signal_profile": "mature_continuation",
        "is_mature": True,
        "new_buyers_ratio": 0.7,
        "top_wallet_share_estimate": 0.2,
        "conviction_model": "unified_maturity",
    }))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(77.0, {
            "liq_usd": 50_000.0,
            "price_usd": 0.0001,
            "price_change_m5": 12.0,
            "volume_m5": 8_500.0,
            "volume_m15": 15_000.0,
            "volume_acceleration": 1.4,
            "m5_buys": 34,
            "m5_sells": 11,
            "m5_buyers": 19,
            "m5_sellers": 6,
            "buy_pressure_ratio": 0.76,
            "buyer_breadth_ratio": 0.58,
            "momentum_score": 60.0,
            "maturity_score": 66.0,
            "maturity_phase": "developing",
            "signal_profile": "mature_continuation",
            "is_mature": True,
            "new_buyers_ratio": 0.7,
            "top_wallet_share_estimate": 0.2,
            "conviction_model": "unified_maturity",
            "maturity_delta": 6.0,
            "continuation_style": "standard_continuation",
        }, 66.0, 6.0)
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    quality_store = AsyncMock()
    quality_store.update_latest_snapshot = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        quality_store=quality_store,
    )

    await worker._run_cycle()

    scorer._fetch_market_data.assert_awaited_once()
    scorer._compute_conviction_detailed.assert_called_once()
    compute_args, _ = scorer._compute_conviction_detailed.call_args
    assert compute_args[1] == entry.cached_gecko_snapshot
    args, _ = event_bus.publish.await_args
    assert args[1].m5_buyers == 19
    assert args[1].buy_pressure_ratio == 0.76
    quality_store.update_latest_snapshot.assert_awaited_once()
    snapshot_args, _ = quality_store.update_latest_snapshot.await_args
    assert snapshot_args[1]["gecko_snapshot_stale"] is True


@pytest.mark.asyncio
async def test_tracking_worker_prefers_stale_gecko_snapshot_over_dex_fallback_when_participation_is_missing():
    hotlist_store = AsyncMock()
    entry = make_entry()
    entry.cached_gecko_snapshot = {
        "liq_usd": 46_000.0,
        "liq_known": True,
        "pairs": [{"pairAddress": "pair-2"}],
        "price_change_m5": 9.0,
        "price_change_m15": 13.0,
        "m5_buys": 28,
        "m5_sells": 10,
        "m5_buyers": 18,
        "m5_sellers": 6,
        "buy_pressure_ratio": 0.74,
        "volume_m5": 7_000.0,
        "volume_m15": 11_000.0,
        "volume_m30": 17_000.0,
    }
    hotlist_store.get_all_tracking = AsyncMock(return_value=[entry])
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()
    hotlist_store.update_tracking_market_peaks = AsyncMock()
    hotlist_store.update_cached_gecko_snapshot = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={
        "mint-1": {
            "_market_data_source": "dexscreener",
            "liq_usd": 46_000.0,
            "price_change_m5": 8.0,
            "volume_m5": 7_000.0,
            "m5_buys": 31,
            "m5_sells": 14,
            "m5_buyers": 0,
            "m5_sellers": 0,
        }
    })
    scorer._maybe_backfill_pool_address = AsyncMock()
    captured = {}

    def compute(_entry_arg, data_arg):
        captured["m5_buyers"] = data_arg.get("m5_buyers")
        captured["buy_pressure_ratio"] = data_arg.get("buy_pressure_ratio")
        return 74.0, {
            "liq_usd": 46_000.0,
            "price_usd": 0.0001,
            "price_change_m5": 9.0,
            "volume_m5": 7_000.0,
            "volume_m15": 11_000.0,
            "volume_acceleration": 1.5,
            "m5_buys": 28,
            "m5_sells": 10,
            "m5_buyers": 18,
            "m5_sellers": 6,
            "buy_pressure_ratio": 0.74,
            "buyer_breadth_ratio": 0.6,
            "momentum_score": 58.0,
            "maturity_score": 61.0,
            "maturity_phase": "developing",
            "signal_profile": "monitor",
            "is_mature": True,
            "new_buyers_ratio": 0.66,
            "top_wallet_share_estimate": 0.22,
            "conviction_model": "unified_maturity",
        }

    scorer._compute_conviction_detailed = MagicMock(side_effect=compute)
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(74.0, {
            "liq_usd": 46_000.0,
            "price_usd": 0.0001,
            "price_change_m5": 9.0,
            "volume_m5": 7_000.0,
            "volume_m15": 11_000.0,
            "volume_acceleration": 1.5,
            "m5_buys": 28,
            "m5_sells": 10,
            "m5_buyers": 18,
            "m5_sellers": 6,
            "buy_pressure_ratio": 0.74,
            "buyer_breadth_ratio": 0.6,
            "momentum_score": 58.0,
            "maturity_score": 61.0,
            "maturity_phase": "developing",
            "signal_profile": "monitor",
            "is_mature": True,
            "new_buyers_ratio": 0.66,
            "top_wallet_share_estimate": 0.22,
            "conviction_model": "unified_maturity",
            "maturity_delta": 3.0,
            "continuation_style": "standard_continuation",
        }, 61.0, 3.0)
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    quality_store = AsyncMock()
    quality_store.update_latest_snapshot = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        quality_store=quality_store,
    )

    await worker._run_cycle()

    assert captured["m5_buyers"] == 18
    assert captured["buy_pressure_ratio"] == 0.74
    quality_store.update_latest_snapshot.assert_awaited_once()
    snapshot = quality_store.update_latest_snapshot.await_args.args[1]
    assert snapshot["gecko_snapshot_stale"] is True


def test_market_context_healthy_on_large_extension_with_broad_participation():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="broad_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        peak_conviction=88.0,
        tracking_peak_volume_m5=150_000.0,
        tracking_peak_liq_usd=72_000.0,
        tracking_peak_price_change_m5=40.0,
        tracking_lower_high_streak=1,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=78.0,
        liq_usd=68_000.0,
        volume_m5=90_000.0,
        volume_m15=240_000.0,
        price_change_m5=26.0,
        m5_buyers=190,
        buy_pressure_ratio=0.70,
        buyer_breadth_ratio=0.64,
        new_buyers_ratio=0.87,
        momentum_score=67.0,
        maturity_score=76.0,
        maturity_delta=2.0,
        exit_state="healthy",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "weakening"
    assert posture["extension_state"] == "extended"
    assert posture["participation"] == "normal"


def test_market_context_broken_on_confirmed_deterioration():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="standard_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        peak_conviction=82.0,
        tracking_peak_volume_m5=120_000.0,
        tracking_peak_liq_usd=65_000.0,
        tracking_peak_price_change_m5=36.0,
        tracking_lower_high_streak=2,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=36.0,
        liq_usd=22_000.0,
        volume_m5=18_000.0,
        volume_m15=22_000.0,
        price_change_m5=8.0,
        m5_buyers=40,
        buy_pressure_ratio=0.46,
        buyer_breadth_ratio=0.22,
        new_buyers_ratio=0.42,
        momentum_score=26.0,
        maturity_score=41.0,
        maturity_delta=-5.0,
        exit_state="warning",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "broken"
    assert "confirmed_structure_break" in posture["posture_reasons"]


def test_market_context_does_not_break_on_supported_raydium_momentum_cooldown():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="standard_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        source="organic_raydium",
        trade_venue=TradeVenue.RAYDIUM,
        detection_mode=DetectionMode.DIRECT_POOL,
        peak_conviction=82.0,
        tracking_peak_volume_m5=20_300.0,
        tracking_peak_liq_usd=100_000.0,
        tracking_peak_price_change_m5=9.08,
        tracking_lower_high_streak=2,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=39.0,
        liq_usd=102_200.0,
        volume_m5=18_100.0,
        volume_m15=54_000.0,
        price_change_m5=2.45,
        m5_buyers=0,
        buy_pressure_ratio=0.735,
        buyer_breadth_ratio=0.735,
        new_buyers_ratio=0.50,
        momentum_score=52.0,
        maturity_score=37.0,
        maturity_delta=0.0,
        exit_state="healthy",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "weakening"
    assert "structure_softening" in posture["posture_reasons"]
    assert "confirmed_structure_break" not in posture["posture_reasons"]


def test_market_context_marks_dead_flow_as_broken_for_all_mint_types():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="standard_continuation")
    scorer.dead_flow_max_price_change_m5 = 1.5
    scorer.dead_flow_max_price_change_m15 = 5.0
    scorer.dead_flow_max_volume_m5_over_liq_ratio = 0.10
    scorer.dead_flow_max_volume_m15_over_liq_ratio = 0.40
    scorer.dead_flow_max_volume_acceleration = 0.85
    scorer.dead_flow_max_maturity_delta = 0.0
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        source="organic_raydium",
        trade_venue=TradeVenue.RAYDIUM,
        detection_mode=DetectionMode.DIRECT_POOL,
        peak_conviction=82.0,
        tracking_peak_volume_m5=120_000.0,
        tracking_peak_liq_usd=165_000.0,
        tracking_peak_price_change_m5=12.0,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=59.0,
        liq_usd=164_800.0,
        volume_m5=13_500.0,
        volume_m15=49_600.0,
        price_change_m5=0.286,
        price_change_m15=0.993,
        volume_acceleration=0.63,
        m5_buyers=186,
        buy_pressure_ratio=0.913,
        buyer_breadth_ratio=0.857,
        new_buyers_ratio=0.91,
        momentum_score=63.0,
        maturity_score=61.0,
        maturity_delta=-0.0956,
        exit_state="healthy",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "broken"
    assert "dead_flow" in posture["posture_reasons"]
    assert "dead_flow" in posture["structure_warnings"]


def test_market_context_marks_m1_volume_cliff_as_broken_immediately():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="standard_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        trade_venue=TradeVenue.RAYDIUM,
        detection_mode=DetectionMode.DIRECT_POOL,
        peak_conviction=82.0,
        tracking_peak_volume_m5=120_000.0,
        tracking_peak_liq_usd=165_000.0,
        tracking_peak_price_change_m5=12.0,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=65.0,
        liq_usd=164_800.0,
        volume_m5=20_000.0,
        volume_m15=60_000.0,
        price_change_m5=4.0,
        price_change_m15=6.0,
        volume_acceleration=1.0,
        m1_volume_cliff=True,
        m5_buyers=186,
        buy_pressure_ratio=0.70,
        buyer_breadth_ratio=0.60,
        new_buyers_ratio=0.91,
        momentum_score=63.0,
        maturity_score=61.0,
        maturity_delta=1.0,
        exit_state="healthy",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "broken"
    assert "dead_flow" in posture["posture_reasons"]


def test_market_context_does_not_reset_broken_posture_to_healthy_on_stable_snapshot():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="standard_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        market_posture="broken",
        peak_conviction=84.0,
        tracking_peak_volume_m5=100_000.0,
        tracking_peak_liq_usd=60_000.0,
        tracking_peak_price_change_m5=25.0,
        tracking_lower_high_streak=0,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=75.0,
        liq_usd=49_200.0,
        volume_m5=65_000.0,
        volume_m15=120_000.0,
        price_change_m5=15.5,
        m5_buyers=88,
        buy_pressure_ratio=0.58,
        buyer_breadth_ratio=0.54,
        new_buyers_ratio=0.66,
        momentum_score=61.0,
        maturity_score=69.0,
        maturity_delta=3.0,
        exit_state="healthy",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "weakening"
    assert "broken_posture_recovery_unconfirmed" in posture["posture_reasons"]


def test_market_context_allows_healthy_after_broken_when_recovery_is_strong():
    scorer = MagicMock()
    scorer._classify_continuation_style = MagicMock(return_value="broad_continuation")
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=scorer,
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        market_posture="broken",
        peak_conviction=84.0,
        tracking_peak_volume_m5=100_000.0,
        tracking_peak_liq_usd=60_000.0,
        tracking_peak_price_change_m5=25.0,
        tracking_lower_high_streak=0,
    )

    posture = worker._classify_market_context(
        entry=entry,
        conviction=80.0,
        liq_usd=57_000.0,
        volume_m5=82_000.0,
        volume_m15=160_000.0,
        price_change_m5=20.0,
        m5_buyers=160,
        buy_pressure_ratio=0.66,
        buyer_breadth_ratio=0.7,
        new_buyers_ratio=0.76,
        momentum_score=72.0,
        maturity_score=74.0,
        maturity_delta=5.0,
        exit_state="healthy",
        exit_liquidity_status="healthy",
        tracking_status="active",
    )

    assert posture["market_posture"] == "healthy"


@pytest.mark.asyncio
async def test_pool_removed_publishes_terminal_update_and_completes_tracking():
    entry = make_entry()
    hotlist_store = AsyncMock()
    hotlist_store.get = AsyncMock(return_value=entry)
    hotlist_store.complete_tracking = AsyncMock()

    scorer = MagicMock()
    event_bus = AsyncMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    event_bus.publish = AsyncMock()

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
    )

    await worker._on_pumpswap_pool_removed(
        PumpSwapPoolRemovedEvent(
            mint="mint-1",
            pool_address=entry.pool_address,
            signature="sig-remove",
        )
    )

    event_bus.publish.assert_awaited_once()
    args, _ = event_bus.publish.await_args
    assert args[0] == "signal_update"
    assert args[1].tracking_reason == "pool_removed"
    assert args[1].market_posture == "broken"
    assert "pool_removed" in args[1].structure_warnings
    hotlist_store.complete_tracking.assert_awaited_once_with("mint-1", "pool_removed")


def test_tracking_ttl_extends_for_elite_reentry_candidates():
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=MagicMock(),
        event_bus=AsyncMock(),
        tracking_ttl_seconds=3600.0,
    )
    entry = make_entry(
        peak_conviction=76.0,
        tracking_peak_liq_usd=82_000.0,
        tracking_peak_volume_m5=132_000.0,
        reentry_signal_count=0,
    )

    assert worker._tracking_ttl_seconds_for_entry(entry) == 14400.0


def test_tracking_ttl_extends_for_slow_runner_entries():
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=MagicMock(),
        event_bus=AsyncMock(),
        tracking_ttl_seconds=3600.0,
        slow_runner_tracking_ttl_seconds=10_800.0,
    )
    entry = make_entry(
        last_tradeable_signal_lane="raydium_direct_runner",
        last_signal_time_horizon="slow_runner",
        last_expected_development_window_seconds=10_800.0,
        trade_venue=TradeVenue.RAYDIUM,
        detection_mode=DetectionMode.DIRECT_POOL,
        source="organic_raydium",
    )

    assert worker._tracking_ttl_seconds_for_entry(entry) == 10_800.0


def test_market_snapshot_request_uses_dex_only_for_elite_reentry_candidates():
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=MagicMock(),
        event_bus=AsyncMock(),
    )
    entry = make_entry(
        peak_conviction=76.0,
        tracking_peak_liq_usd=82_000.0,
        tracking_peak_volume_m5=132_000.0,
        reentry_signal_count=0,
    )

    request = worker._build_market_snapshot_request(entry, {"liq_usd": 75_000.0})

    assert request.market_tier == "low"
    assert request.use_tape is True
    assert request.tape_as_primary is True


@pytest.mark.asyncio
async def test_tracking_worker_emits_trade_signal_for_confirmed_rebreakout_runner():
    now = time.time()
    entry = make_entry(
        t_added=now - 8_000,
        t_signaled=now - 7_000,
        peak_conviction=78.0,
        tracking_peak_liq_usd=90_000.0,
        tracking_peak_volume_m5=150_000.0,
        tracking_peak_price_usd=1.00,
        market_posture="weakening",
        reentry_signal_count=0,
        price_usd_history=[
            {"ts": now - 360, "price_usd": 0.92},
            {"ts": now - 300, "price_usd": 0.81},
            {"ts": now - 240, "price_usd": 0.69},
            {"ts": now - 180, "price_usd": 0.73},
            {"ts": now - 120, "price_usd": 0.78},
            {"ts": now - 60, "price_usd": 1.00},
        ],
        volume_m5_history=[48_000.0, 44_000.0, 46_000.0, 52_000.0, 55_000.0],
        liq_usd_history=[78_000.0, 75_000.0, 73_000.0, 76_000.0, 79_000.0],
        last_signal_id="sig-elite",
    )
    hotlist_store = AsyncMock()
    hotlist_store.get_all_tracking = AsyncMock(return_value=[entry])
    hotlist_store.update_conviction = AsyncMock()
    hotlist_store.update_signal_stage = AsyncMock()
    hotlist_store.mark_tracking_update = AsyncMock()
    hotlist_store.complete_tracking = AsyncMock()
    hotlist_store.update_pool_reserve_snapshot = AsyncMock()
    hotlist_store.update_tracking_market_peaks = AsyncMock()
    hotlist_store.update_tracking_posture = AsyncMock()

    scorer = MagicMock()
    scorer._fetch_market_data = AsyncMock(return_value={"mint-1": {}})
    scorer._maybe_backfill_pool_address = AsyncMock()
    scorer.rpc = AsyncMock()
    scorer.rpc.get_multiple_accounts_json_parsed = AsyncMock(
        return_value=SimpleNamespace(
            value=[_parsed_token_account("1000"), _parsed_token_account("2000")]
        )
    )
    base_components = {
        "liq_usd": 82_500.0,
        "price_usd": 1.05,
        "price_change_m1": 8.4,
        "price_change_m5": 22.0,
        "volume_m5": 96_000.0,
        "volume_m15": 230_000.0,
        "volume_acceleration": 1.9,
        "m5_buys": 420,
        "m5_sells": 170,
        "m5_buyers": 180,
        "m5_sellers": 72,
        "buy_pressure_ratio": 0.82,
        "buyer_breadth_ratio": 0.68,
        "momentum_score": 79.0,
        "structure_score": 74.0,
        "maturity_score": 71.0,
        "maturity_phase": "mature",
        "signal_profile": "mature_continuation",
        "continuation_style": "broad_continuation",
        "is_mature": True,
        "new_buyers_ratio": 0.72,
        "top_wallet_share_estimate": 0.22,
        "conviction_model": "unified_maturity",
        "buyer_identity_available": True,
    }
    scorer._compute_conviction_detailed = MagicMock(return_value=(80.0, dict(base_components)))
    scorer._finalize_conviction_and_components = MagicMock(
        return_value=(80.0, {**base_components, "maturity_delta": 4.0}, 71.0, 4.0)
    )

    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    quality_store = AsyncMock()
    quality_store.update_latest_snapshot = AsyncMock()
    quality_store.get = AsyncMock(return_value={"price_usd_at_signal": 0.2651})

    worker = SignaledTrackingWorker(
        hotlist_store=hotlist_store,
        scorer=scorer,
        event_bus=event_bus,
        health_monitor=HealthMonitor(),
        quality_store=quality_store,
        tracking_ttl_seconds=3600.0,
    )

    await worker._run_cycle()

    hotlist_store.complete_tracking.assert_not_awaited()
    published_topics = [call.args[0] for call in event_bus.publish.await_args_list]
    assert "trade_signal" in published_topics
    trade_signal = next(call.args[1] for call in event_bus.publish.await_args_list if call.args[0] == "trade_signal")
    assert isinstance(trade_signal, TradeSignalEvent)
    assert trade_signal.tradeable_signal_lane == "rebreakout_runner"
    assert trade_signal.trigger_path == "signaled_tracking_rebreakout"
    assert trade_signal.signal_stage_at_fire == "reentry_arming"


@pytest.mark.asyncio
async def test_tracking_worker_rejects_first_bounce_fakeout_for_reentry():
    now = time.time()
    entry = make_entry(
        t_added=now - 8_000,
        t_signaled=now - 7_000,
        peak_conviction=78.0,
        tracking_peak_liq_usd=90_000.0,
        tracking_peak_volume_m5=150_000.0,
        tracking_peak_price_usd=1.00,
        market_posture="weakening",
        reentry_signal_count=0,
        price_usd_history=[
            {"ts": now - 360, "price_usd": 0.92},
            {"ts": now - 300, "price_usd": 0.81},
            {"ts": now - 240, "price_usd": 0.69},
            {"ts": now - 180, "price_usd": 0.73},
            {"ts": now - 120, "price_usd": 0.78},
            {"ts": now - 60, "price_usd": 0.88},
        ],
        volume_m5_history=[48_000.0, 44_000.0, 46_000.0, 52_000.0, 55_000.0],
        liq_usd_history=[78_000.0, 75_000.0, 73_000.0, 76_000.0, 79_000.0],
        last_signal_id="sig-fakeout",
    )
    worker = SignaledTrackingWorker(
        hotlist_store=AsyncMock(),
        scorer=MagicMock(),
        event_bus=AsyncMock(),
        health_monitor=HealthMonitor(),
    )

    decision = worker._evaluate_reentry_lane(
        entry=entry,
        price_usd=1.04,
        liq_usd=82_500.0,
        volume_m5=96_000.0,
        buy_pressure_ratio=0.82,
        buyer_breadth_ratio=0.68,
        m5_buyers=180,
        m5_sellers=72,
        price_change_m1=8.4,
        market_posture="healthy",
        tracking_status="active",
        observed_at=now,
    )

    assert decision["fire"] is False
    assert decision["stage"] == "reentry_arming"
