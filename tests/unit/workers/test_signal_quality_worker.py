"""Unit tests for SignalQualityWorker."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.ledger import SignalRecord
from src.workers.signal_quality_worker import SignalQualityWorker


def make_signal(timestamp: str | None = None) -> SignalRecord:
    if timestamp is None:
        timestamp = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
    return SignalRecord(
        signal_id="sig-1",
        mint="mint-1",
        source="pump_grad",
        conviction=88.0,
        conviction_level="HIGH",
        peak_prescore=0.0,
        pre_boost=0.0,
        liq_usd=25000.0,
        price_change_m5=40.0,
        volume_m5=12000.0,
        volume_m15=24000.0,
        volume_acceleration=2.0,
        m5_buys=100,
        m5_sells=30,
        m5_buyers=80,
        m5_sellers=25,
        buy_pressure_ratio=0.77,
        buyer_breadth_ratio=0.72,
        momentum_score=86.0,
        structure_score=74.0,
        maturity_score=63.0,
        maturity_delta=9.0,
        new_buyers_ratio=0.8,
        top_wallet_share_estimate=0.2,
        cycle_count=5,
        bot_id="SE",
        timestamp=timestamp,
        source_detail="no_watchlist_context",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        maturity_phase="developing",
        signal_profile="early_sniper",
        continuation_style="broad_continuation",
        is_mature=True,
    )


@pytest.fixture
def ledger():
    ledger = MagicMock()
    ledger.list_recent = AsyncMock(return_value=[make_signal()])
    return ledger


@pytest.fixture
def quality_store():
    store = MagicMock()
    store.ensure_from_signal = AsyncMock(
        return_value={
            "signal_id": "sig-1",
            "mint": "mint-1",
            "score": 88.0,
            "trade_venue": "pumpswap",
            "source_detail": "no_watchlist_context",
            "signal_profile": "early_sniper",
            "continuation_style": "broad_continuation",
            "horizons": {},
            "latest": None,
        }
    )
    store.upsert = AsyncMock()
    store.list_recent = AsyncMock(return_value=[])
    store.write_summary = AsyncMock()
    return store


@pytest.fixture
def gecko_client():
    client = MagicMock()
    client.batch_get_token_data = AsyncMock(
        return_value={
            "mint-1": {
                "liq_usd": 30000.0,
                "price_change_m5": 5.0,
                "volume_m5": 6000.0,
                "m5_buys": 55,
                "m5_sells": 35,
                "m5_buyers": 50,
                "m5_sellers": 30,
                "pool_address": "pool-1",
            }
        }
    )
    return client


@pytest.fixture
def dex_client():
    client = MagicMock()
    client.batch_get_token_data = AsyncMock(
        return_value={
            "mint-1": {
                "liq_usd": 28000.0,
                "price_change_m5": 3.0,
                "volume_m5": 5000.0,
                "m5_buys": 60,
                "m5_sells": 40,
                "pairAddress": "pair-1",
                "dexId": "pumpswap",
            }
        }
    )
    return client


@pytest.fixture
def tape_store():
    store = MagicMock()
    store.get_snapshots = AsyncMock(return_value={})
    return store


class TestSignalQualityWorker:
    @pytest.mark.asyncio
    async def test_run_cycle_captures_due_horizons(
        self,
        ledger,
        quality_store,
        gecko_client,
        dex_client,
        tape_store,
    ):
        worker = SignalQualityWorker(
            ledger=ledger,
            quality_store=quality_store,
            market_client=gecko_client,
            fallback_client=dex_client,
            tape_store=tape_store,
            interval_seconds=300.0,
            lookback_seconds=25 * 3600,
            recent_limit=50,
        )

        await worker._run_cycle()

        quality_store.upsert.assert_awaited()
        record = quality_store.upsert.await_args.args[0]
        assert record["latest"] is None
        assert "m5" in record["horizons"]
        assert "m15" in record["horizons"]
        assert "h1" in record["horizons"]
        assert record["horizons"]["m5"]["market_state"] in {"holding", "fading", "dead"}
        assert record["horizons"]["m15"]["market_state"] in {"holding", "fading", "dead"}
        assert record["horizons"]["m5"]["snapshot_source"] == "fresh_fetch"
        assert record["horizons"]["m15"]["snapshot_source"] == "fresh_fetch"
        assert record["horizons"]["h1"]["snapshot_source"] == "fresh_fetch"
        quality_store.write_summary.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_run_cycle_fetches_early_horizons_even_with_recent_latest_snapshot(
        self,
        ledger,
        quality_store,
        gecko_client,
        dex_client,
        tape_store,
    ):
        signal_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
        ledger.list_recent = AsyncMock(return_value=[make_signal(timestamp=signal_ts)])
        quality_store.ensure_from_signal = AsyncMock(
            return_value={
                "signal_id": "sig-1",
                "mint": "mint-1",
                "score": 88.0,
                "trade_venue": "pumpswap",
                "source_detail": "no_watchlist_context",
                "signal_profile": "early_sniper",
                "continuation_style": "broad_continuation",
                "horizons": {},
                "latest": {
                    "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "age_seconds": 90.0,
                    "market_state": "holding",
                    "liq_usd": 30000.0,
                },
            }
        )
        worker = SignalQualityWorker(
            ledger=ledger,
            quality_store=quality_store,
            market_client=gecko_client,
            fallback_client=dex_client,
            tape_store=tape_store,
            interval_seconds=300.0,
            lookback_seconds=25 * 3600,
            recent_limit=50,
            latest_snapshot_max_age_seconds=180.0,
        )

        await worker._run_cycle()

        gecko_client.batch_get_token_data.assert_awaited_once()
        record = quality_store.upsert.await_args.args[0]
        assert record["horizons"]["m5"]["market_state"] in {"holding", "fading", "dead"}
        assert record["horizons"]["m15"]["market_state"] in {"holding", "fading", "dead"}
        assert record["horizons"]["m5"]["snapshot_source"] == "fresh_fetch"
        assert record["horizons"]["m15"]["snapshot_source"] == "fresh_fetch"
        assert record["horizons"]["h1"]["snapshot_source"] == "latest_reuse"
        assert record["horizons"]["h1"]["market_state"] == "holding"

    @pytest.mark.asyncio
    async def test_run_cycle_prefers_pumpswap_tape_for_pumpswap_signals(
        self,
        ledger,
        quality_store,
        gecko_client,
        dex_client,
        tape_store,
    ):
        tape_store.get_snapshots = AsyncMock(
            return_value={
                "mint-1": {
                    "liq_usd": 32000.0,
                    "price_change_m5": 7.5,
                    "volume_m5": 7200.0,
                    "m5_buys": 61,
                    "m5_sells": 22,
                    "m5_buyers": 54,
                    "m5_sellers": 19,
                    "pool_address": "pool-1",
                    "dex_id": "pumpswap_tape",
                }
            }
        )
        worker = SignalQualityWorker(
            ledger=ledger,
            quality_store=quality_store,
            market_client=gecko_client,
            fallback_client=dex_client,
            tape_store=tape_store,
            interval_seconds=300.0,
            lookback_seconds=25 * 3600,
            recent_limit=50,
            tape_snapshot_max_age_seconds=45.0,
        )

        await worker._run_cycle()

        gecko_client.batch_get_token_data.assert_not_awaited()
        dex_client.batch_get_token_data.assert_not_awaited()
        tape_store.get_snapshots.assert_awaited_once_with(
            ["mint-1"],
            max_age_seconds=45.0,
        )
        record = quality_store.upsert.await_args.args[0]
        assert record["horizons"]["m5"]["snapshot_source"] == "pumpswap_tape"
        assert record["horizons"]["m15"]["snapshot_source"] == "pumpswap_tape"
        assert record["horizons"]["h1"]["snapshot_source"] == "pumpswap_tape"
        assert record["horizons"]["m5"]["pair_address"] == "pool-1"
        assert record["horizons"]["m5"]["dex_id"] == "pumpswap_tape"
