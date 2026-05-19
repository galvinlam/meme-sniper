"""Unit tests for WatchlistMomentumWorker."""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.workers.watchlist_momentum_worker import WatchlistMomentumWorker, SOL_PRICE_VALKEY_KEY
from src.services.watchlist_store import WatchlistEntry, WatchlistStatus


# Module-level mocks for utils
@pytest.fixture(autouse=True)
def mock_utils():
    """Mock utility functions at module level."""
    with patch("src.workers.watchlist_momentum_worker.get_virtual_liq_usd") as mock_liq, \
         patch("src.workers.watchlist_momentum_worker.extract_trade_window_from_dexscreener") as mock_tw:
        
        mock_liq.return_value = 100000.0
        mock_tw_instance = MagicMock()
        mock_tw_instance.volume_usd = 50000.0
        mock_tw_instance.buy_sell_ratio = 4.0
        mock_tw_instance.unique_buyer_estimate = 30
        mock_tw.return_value = mock_tw_instance
        
        yield {
            "get_virtual_liq_usd": mock_liq,
            "extract_trade_window_from_dexscreener": mock_tw,
            "trade_window": mock_tw_instance,
        }


@pytest.fixture
def mock_watchlist_store():
    store = MagicMock()
    store.get_all_active = AsyncMock(return_value=[])
    store.update_prescore = AsyncMock()
    return store


@pytest.fixture
def mock_hotlist_store():
    store = MagicMock()
    store.backfill_watchlist_context = AsyncMock(return_value=False)
    return store


@pytest.fixture
def mock_dex_client():
    client = MagicMock()
    client.batch_get_token_data = AsyncMock(return_value={})
    return client


@pytest.fixture
def mock_valkey_client():
    valkey = MagicMock()
    valkey.client = MagicMock()
    valkey.client.get = AsyncMock(return_value=None)
    return valkey


@pytest.fixture
def mock_rpc():
    return MagicMock()


@pytest.fixture
def worker(mock_watchlist_store, mock_hotlist_store, mock_dex_client, mock_valkey_client, mock_rpc):
    return WatchlistMomentumWorker(
        watchlist_store=mock_watchlist_store,
        hotlist_store=mock_hotlist_store,
        dex_client=mock_dex_client,
        valkey=mock_valkey_client,
        rpc=mock_rpc,
        interval_seconds=30.0,
    )


def create_watchlist_entry(
    mint: str = "test_mint_123",
    latest_prescore: float = 0.0,
    peak_prescore: float = 0.0,
    social_meta_score: float = 0.5,
) -> WatchlistEntry:
    return WatchlistEntry(
        mint=mint,
        metadata_uri="https://example.com/metadata.json",
        t_admitted=1234567890.0,
        status=WatchlistStatus.ACTIVE,
        social_meta_score=social_meta_score,
        has_social=True,
        twitter="https://twitter.com/test",
        telegram=None,
        website=None,
        liq_usd_at_admission=50000.0,
        latest_prescore=latest_prescore,
        peak_prescore=peak_prescore,
        latest_prescore_at=None,
        prescore_history_count=0,
    )


class TestRunCycle:
    @pytest.mark.asyncio
    async def test_run_cycle_empty_watchlist_returns_early_no_dex_call(
        self, worker, mock_watchlist_store, mock_dex_client
    ):
        mock_watchlist_store.get_all_active.return_value = []
        await worker._run_cycle()
        mock_dex_client.batch_get_token_data.assert_not_called()
        mock_watchlist_store.update_prescore.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_cycle_two_entries_calls_batch_dex_once(
        self, worker, mock_watchlist_store, mock_dex_client, mock_valkey_client
    ):
        entry1 = create_watchlist_entry(mint="mint_1")
        entry2 = create_watchlist_entry(mint="mint_2")
        mock_watchlist_store.get_all_active.return_value = [entry1, entry2]
        
        mock_dex_data = {"mint_1": {"pairs": []}, "mint_2": {"pairs": []}}
        mock_dex_client.batch_get_token_data.return_value = mock_dex_data
        mock_valkey_client.client.get.return_value = "150.0"
        
        await worker._run_cycle()
        
        mock_dex_client.batch_get_token_data.assert_called_once()
        call_args = mock_dex_client.batch_get_token_data.call_args[0][0]
        assert set(call_args) == {"mint_1", "mint_2"}
        assert mock_watchlist_store.update_prescore.call_count == 2

    @pytest.mark.asyncio
    async def test_run_cycle_reads_sol_price_from_valkey(
        self, worker, mock_watchlist_store, mock_valkey_client, mock_utils
    ):
        entry = create_watchlist_entry()
        mock_watchlist_store.get_all_active.return_value = [entry]
        mock_valkey_client.client.get.return_value = "123.45"
        
        await worker._run_cycle()
        
        mock_valkey_client.client.get.assert_called_once_with(SOL_PRICE_VALKEY_KEY)
        mock_utils["get_virtual_liq_usd"].assert_called_once()
        assert mock_utils["get_virtual_liq_usd"].call_args[0][2] == 123.45

    @pytest.mark.asyncio
    async def test_run_cycle_backfills_hotlist_with_new_prescore(
        self, worker, mock_watchlist_store, mock_hotlist_store, mock_valkey_client
    ):
        entry = create_watchlist_entry(mint="mint_1", peak_prescore=0.2)
        mock_watchlist_store.get_all_active.return_value = [entry]
        mock_valkey_client.client.get.return_value = "150.0"

        await worker._run_cycle()

        mock_hotlist_store.backfill_watchlist_context.assert_called_once()
        assert mock_hotlist_store.backfill_watchlist_context.call_args.args[0] == "mint_1"
        assert mock_hotlist_store.backfill_watchlist_context.call_args.kwargs["peak_prescore"] > 0.2


class TestScoreOne:
    @pytest.mark.asyncio
    async def test_score_one_happy_path_returns_correct_prescore(self, worker, mock_utils):
        entry = create_watchlist_entry(mint="test_mint", social_meta_score=0.8)
        dex_data = {"pairs": []}
        sol_price = 150.0
        
        mock_utils["get_virtual_liq_usd"].return_value = 100000.0
        mock_utils["trade_window"].volume_usd = 40000.0
        mock_utils["trade_window"].buy_sell_ratio = 4.0
        mock_utils["trade_window"].unique_buyer_estimate = 25
        
        prescore = await worker._score_one(entry, dex_data, sol_price)
        
        # Expected: buyers=1.0, bp_norm=1.0, vol=1.0, social_proxy=1.0, social_score=0.92
        # liq_score=1.0, bp_score=1.0, prescore=0.4*1.0 + 0.3*0.92 + 0.3*1.0 = 0.976
        expected_prescore = 0.976
        assert abs(prescore - expected_prescore) < 0.01

    @pytest.mark.asyncio
    async def test_score_one_zero_liquidity_returns_low_prescore(self, worker, mock_utils):
        entry = create_watchlist_entry()
        dex_data = {"pairs": []}
        sol_price = 150.0
        
        # Also zero out social metrics to ensure low prescore
        mock_utils["get_virtual_liq_usd"].return_value = 0.0
        mock_utils["trade_window"].volume_usd = 0.0
        mock_utils["trade_window"].buy_sell_ratio = 1.0
        mock_utils["trade_window"].unique_buyer_estimate = 0
        
        prescore = await worker._score_one(entry, dex_data, sol_price)
        
        # With 0 liquidity, 0 volume, 1.0 buy ratio, 0 buyers:
        # virtual_liq_score = 0.0, buyers_score = 0.0, bp_norm = 0.0, vol_score = 0.0
        # social_proxy = 0.0, social_score = 0.2, buy_pressure_score = 0.33
        # prescore = 0.4*0 + 0.3*0.2 + 0.3*0.33 = 0.159
        assert prescore < 0.5
        assert prescore >= 0.0

    @pytest.mark.asyncio
    async def test_score_one_rpc_raises_returns_zero_logs_error(self, worker):
        entry = create_watchlist_entry()
        dex_data = {"pairs": []}
        sol_price = 150.0
        
        with patch("src.workers.watchlist_momentum_worker.get_virtual_liq_usd") as mock_liq:
            mock_liq.side_effect = Exception("RPC connection failed")
            prescore = await worker._score_one(entry, dex_data, sol_price)
            assert prescore == 0.0

    @pytest.mark.asyncio
    async def test_score_one_logs_delta_when_prescore_changes_significantly(self, worker, mock_utils):
        import structlog
        
        with structlog.testing.capture_logs() as cap_logs:
            entry = create_watchlist_entry(
                mint="test_mint_delta",
                latest_prescore=0.5,
                peak_prescore=0.6,
            )
            dex_data = {"pairs": []}
            sol_price = 150.0
            
            mock_utils["get_virtual_liq_usd"].return_value = 100000.0
            mock_utils["trade_window"].volume_usd = 50000.0
            mock_utils["trade_window"].buy_sell_ratio = 5.0
            mock_utils["trade_window"].unique_buyer_estimate = 30
            
            await worker._score_one(entry, dex_data, sol_price)
            
            delta_logs = [log for log in cap_logs if log.get("event") == "prescore_delta"]
            assert len(delta_logs) > 0
            assert delta_logs[0]["mint"] == "test_mint_delta"
            assert delta_logs[0]["old"] == 0.5


class TestGetSolPrice:
    @pytest.mark.asyncio
    async def test_get_sol_price_returns_float_from_valkey(self, worker, mock_valkey_client):
        mock_valkey_client.client.get.return_value = "150.75"
        price = await worker._get_sol_price()
        assert price == 150.75
        assert isinstance(price, float)
        mock_valkey_client.client.get.assert_called_once_with(SOL_PRICE_VALKEY_KEY)

    @pytest.mark.asyncio
    async def test_get_sol_price_returns_zero_when_key_missing(self, worker, mock_valkey_client):
        mock_valkey_client.client.get.return_value = None
        price = await worker._get_sol_price()
        assert price == 0.0

    @pytest.mark.asyncio
    async def test_get_sol_price_returns_zero_on_valkey_error(self, worker, mock_valkey_client):
        mock_valkey_client.client.get.side_effect = Exception("Connection failed")
        price = await worker._get_sol_price()
        assert price == 0.0


class TestStartStop:
    @pytest.mark.asyncio
    async def test_start_calls_run_cycle_then_sleeps_interval(self, worker, mock_watchlist_store):
        mock_watchlist_store.get_all_active.return_value = []
        worker.interval_seconds = 0.1
        
        async def delayed_stop():
            await asyncio.sleep(0.25)
            await worker.stop()
        
        start_task = asyncio.create_task(worker.start())
        await delayed_stop()
        
        try:
            await asyncio.wait_for(start_task, timeout=0.5)
        except asyncio.TimeoutError:
            pass
        
        assert mock_watchlist_store.get_all_active.call_count >= 2

    @pytest.mark.asyncio
    async def test_stop_sets_running_false_loop_exits_cleanly(self, worker):
        worker._running = True
        await worker.stop()
        assert worker._running is False


class TestIntegrationScenarios:
    @pytest.mark.asyncio
    async def test_prescore_update_with_different_thresholds(
        self, mock_watchlist_store, mock_dex_client, mock_valkey_client, mock_rpc, mock_utils
    ):
        worker = WatchlistMomentumWorker(
            watchlist_store=mock_watchlist_store,
            dex_client=mock_dex_client,
            valkey=mock_valkey_client,
            rpc=mock_rpc,
            interval_seconds=30.0,
            liq_threshold_usd=100_000.0,
            vol_threshold_usd=50_000.0,
            buyers_threshold=50,
            buy_pressure_threshold=5.0,
            qualified_threshold=0.8,
        )
        
        entry = create_watchlist_entry()
        dex_data = {"pairs": []}
        sol_price = 150.0
        
        with patch("src.workers.watchlist_momentum_worker.compute_prescore") as mock_compute:
            mock_result = MagicMock()
            mock_result.prescore = 0.75
            mock_compute.return_value = mock_result
            
            await worker._score_one(entry, dex_data, sol_price)
            
            call_kwargs = mock_compute.call_args[1]
            assert call_kwargs["liq_threshold_usd"] == 100_000.0
            assert call_kwargs["vol_threshold_usd"] == 50_000.0
            assert call_kwargs["buyers_threshold"] == 50
            assert call_kwargs["buy_pressure_threshold"] == 5.0
            assert call_kwargs["qualified_threshold"] == 0.8

    @pytest.mark.asyncio
    async def test_run_cycle_handles_dex_error_gracefully(self, worker, mock_watchlist_store, mock_dex_client):
        entry = create_watchlist_entry()
        mock_watchlist_store.get_all_active.return_value = [entry]
        mock_dex_client.batch_get_token_data.side_effect = Exception("DexScreener API error")
        
        await worker._run_cycle()
        
        mock_dex_client.batch_get_token_data.assert_called_once()


class TestPrescoreDeltaEdgeCases:
    @pytest.mark.asyncio
    async def test_no_delta_logged_when_change_small(self, worker, mock_utils):
        import structlog
        
        with structlog.testing.capture_logs() as cap_logs:
            # Set entry with prescore close to what will be calculated
            entry = create_watchlist_entry(
                mint="test_mint_small_delta",
                latest_prescore=0.97,  # Close to expected 0.976
                peak_prescore=0.97,
            )
            dex_data = {"pairs": []}
            sol_price = 150.0
            
            mock_utils["get_virtual_liq_usd"].return_value = 100000.0
            mock_utils["trade_window"].volume_usd = 40000.0
            mock_utils["trade_window"].buy_sell_ratio = 4.0
            mock_utils["trade_window"].unique_buyer_estimate = 25
            
            await worker._score_one(entry, dex_data, sol_price)
            
            delta_logs = [log for log in cap_logs if log.get("event") == "prescore_delta"]
            assert len(delta_logs) == 0  # Should not log delta for small changes
