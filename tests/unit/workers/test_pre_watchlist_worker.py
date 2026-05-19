"""Unit tests for PreWatchlistWorker (batch-poll architecture)."""

import pytest
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

from src.workers.pre_watchlist_worker import (
    PreWatchlistWorker,
    _MintState,
)
from src.services.pubsub import EventBus
from src.services.pre_watchlist_store import PreWatchlistStatus
from src.services.pre_watchlist_store import PreWatchlistEntry as ServicePreWatchlistEntry
from src.services.hotlist_store import HotlistEntry
from src.domain.events import NewMintEvent, TokenCandidateDetectedEvent
from src.domain.models import SourcePlatform, TradeVenue, DetectionMode
from src.infrastructure.dexscreener_client import DexScreenerClient


# ---------------------------------------------------------------------------
# Fake stores
# ---------------------------------------------------------------------------

class _FakePreWatchlistStore:
    def __init__(self):
        self._entries: dict = {}

    async def add(self, entry):
        self._entries[entry.mint] = entry

    async def get(self, mint):
        return self._entries.get(mint)

    def get_sync(self, mint):
        return self._entries.get(mint)

    async def mark_promoted(self, mint, t_promoted=None):
        if mint in self._entries:
            self._entries[mint].status = PreWatchlistStatus.PROMOTED

    async def mark_discarded(self, mint, reason, t_discarded=None):
        if mint in self._entries:
            self._entries[mint].status = PreWatchlistStatus.DISCARDED
            self._entries[mint].discard_reason = reason

    async def get_all_monitoring(self):
        return [e for e in self._entries.values()
                if e.status == PreWatchlistStatus.MONITORING]


class _FakeWatchlistStore:
    def __init__(self):
        self._entries: dict = {}

    async def add(self, entry):
        self._entries[entry.mint] = entry

    def get(self, mint):
        return self._entries.get(mint)


class _FakeHotlistStore:
    def __init__(self):
        self._entries: dict = {}
        self.backfill_calls: list[dict] = []

    async def add(self, entry: HotlistEntry):
        self._entries[entry.mint] = entry

    def get(self, mint):
        return self._entries.get(mint)

    async def backfill_watchlist_context(self, mint: str, peak_prescore: float, source_detail: str = "watchlist_backfilled"):
        self.backfill_calls.append({
            "mint": mint,
            "peak_prescore": peak_prescore,
            "source_detail": source_detail,
        })
        entry = self._entries.get(mint)
        if not entry:
            return False
        entry.peak_prescore = max(entry.peak_prescore, peak_prescore)
        entry.pre_boost = min(entry.peak_prescore * 0.25, 0.20)
        entry.source_detail = source_detail
        return True


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def pre_watchlist_store():
    return _FakePreWatchlistStore()


@pytest.fixture
def watchlist_store():
    return _FakeWatchlistStore()


@pytest.fixture
def hotlist_store():
    return _FakeHotlistStore()


@pytest.fixture
def mock_dex_client():
    client = MagicMock(spec=DexScreenerClient)
    client.batch_get_token_data = AsyncMock(return_value={})
    return client


@pytest.fixture
def worker(event_bus, pre_watchlist_store, watchlist_store, hotlist_store, mock_dex_client):
    activity_store = MagicMock()
    activity_store.record = AsyncMock()
    return PreWatchlistWorker(
        event_bus=event_bus,
        pre_watchlist_store=pre_watchlist_store,
        watchlist_store=watchlist_store,
        hotlist_store=hotlist_store,
        dex_client=mock_dex_client,
        activity_store=activity_store,
        check_schedule=[0.01, 0.05, 0.10],   # tiny delays for fast tests
        liq_gate_usd=3000.0,
        poll_interval=0.005,                 # very fast tick for tests
    )


def _make_mint_state(mint="test_mint", t_offset=-999, idx=0) -> _MintState:
    """Helper: return a _MintState whose next check is already due."""
    return _MintState(
        mint=mint,
        metadata_uri="",
        t_start=time.time() + t_offset,
        next_check_idx=idx,
    )


def _dex_result(
    has_raydium=False,
    pairs=None,
    liq_usd=0.0,
    liq_known=True,
    twitter=None,
    telegram=None,
    website=None,
):
    if pairs is None:
        pairs = [{"dexId": "pumpfun"}]
    return {
        "has_raydium_pair": has_raydium,
        "liq_usd": liq_usd,
        "liq_known": liq_known,
        "pairs": pairs,
        "twitter": twitter,
        "telegram": telegram,
        "website": website,
    }


# ---------------------------------------------------------------------------
# _on_new_mint
# ---------------------------------------------------------------------------

class TestOnNewMint:

    @pytest.mark.asyncio
    async def test_registers_mint_in_registry(self, worker):
        event = NewMintEvent(
            signature="sig1", mint="mint_abc", name="Foo", symbol="FOO",
            uri="https://example.com/meta", bonding_curve_key="bc",
            trader_public_key="trader", initial_buy=100.0, sol_amount=2.0,
            v_tokens_in_bonding_curve=1000.0, v_sol_in_bonding_curve=20.0,
            market_cap_sol=100.0, pool="pump",
        )
        await worker._on_new_mint(event)
        assert "mint_abc" in worker._registry
        assert worker._registry["mint_abc"].mint == "mint_abc"

    @pytest.mark.asyncio
    async def test_writes_service_entry_to_store(self, worker, pre_watchlist_store):
        event = NewMintEvent(
            signature="sig2", mint="mint_xyz", name="Bar", symbol="BAR",
            uri="https://example.com/meta2", bonding_curve_key="bc",
            trader_public_key="trader", initial_buy=50.0, sol_amount=1.0,
            v_tokens_in_bonding_curve=500.0, v_sol_in_bonding_curve=10.0,
            market_cap_sol=50.0, pool="pump",
        )
        await worker._on_new_mint(event)
        entry = pre_watchlist_store.get_sync("mint_xyz")
        assert entry is not None
        assert entry.mint == "mint_xyz"
        assert isinstance(entry, ServicePreWatchlistEntry)

    @pytest.mark.asyncio
    async def test_records_pre_watchlist_admission_activity(self, worker):
        event = NewMintEvent(
            signature="sig2", mint="mint_activity", name="Bar", symbol="BAR",
            uri="https://example.com/meta2", bonding_curve_key="bc",
            trader_public_key="trader", initial_buy=50.0, sol_amount=1.0,
            v_tokens_in_bonding_curve=500.0, v_sol_in_bonding_curve=10.0,
            market_cap_sol=50.0, pool="pump",
        )
        await worker._on_new_mint(event)
        worker.activity_store.record.assert_awaited_with("pre_watchlist_admitted", "mint_activity")

    @pytest.mark.asyncio
    async def test_publishes_normalized_candidate_event(self, worker, event_bus):
        seen: list[TokenCandidateDetectedEvent] = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("token_candidate_detected", handler)
        event = NewMintEvent(
            signature="sig3", mint="mint_norm", name="Baz", symbol="BAZ",
            uri="https://example.com/meta3", bonding_curve_key="bc",
            trader_public_key="trader", initial_buy=75.0, sol_amount=1.2,
            v_tokens_in_bonding_curve=750.0, v_sol_in_bonding_curve=12.0,
            market_cap_sol=70.0, pool="pump",
        )

        await worker._on_new_mint(event)

        assert len(seen) == 1
        candidate = seen[0].candidate
        assert candidate.mint == "mint_norm"
        assert candidate.source_platform == SourcePlatform.PUMPFUN
        assert candidate.trade_venue == TradeVenue.PUMPSWAP
        assert candidate.detection_mode == DetectionMode.BONDING


# ---------------------------------------------------------------------------
# _evaluate — gate logic
# ---------------------------------------------------------------------------

class TestEvaluate:

    @pytest.mark.asyncio
    async def test_raydium_pair_discards(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state, _dex_result(has_raydium=True, liq_usd=9000.0), check_num=1
        )
        assert result == "discard:graduated_before_screening"

    @pytest.mark.asyncio
    async def test_no_pairs_discards(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state, _dex_result(pairs=[], liq_usd=0.0, liq_known=False), check_num=1
        )
        assert result == "discard:no_dex_pair"

    @pytest.mark.asyncio
    async def test_pair_with_zero_liquidity_discards_as_no_dex_pair(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state,
            _dex_result(
                pairs=[{"dexId": "pumpfun"}],
                liq_usd=0.0,
                liq_known=True,
                twitter="https://x.com/test",
            ),
            check_num=1,
        )
        assert result == "discard:no_dex_pair"

    @pytest.mark.asyncio
    async def test_no_social_no_liq_non_final_discards_no_dex_pair(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state, _dex_result(liq_usd=0.0, liq_known=True), check_num=1
        )
        assert result == "discard:no_dex_pair"

    @pytest.mark.asyncio
    async def test_pair_with_unknown_liquidity_non_final_returns_continue(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state,
            _dex_result(
                pairs=[{"dexId": "pumpfun"}],
                liq_usd=0.0,
                liq_known=False,
                twitter="https://x.com/test",
            ),
            check_num=1,
        )
        assert result == "continue"

    @pytest.mark.asyncio
    async def test_pair_with_unknown_liquidity_final_discards_unknown_liquidity(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state,
            _dex_result(
                pairs=[{"dexId": "pumpfun"}],
                liq_usd=0.0,
                liq_known=False,
                twitter="https://x.com/test",
            ),
            check_num=3,
        )
        assert result == "discard:dex_liquidity_unknown"

    @pytest.mark.asyncio
    async def test_has_social_liq_below_gate_non_final_returns_continue(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state, _dex_result(liq_usd=100.0, twitter="https://x.com/test"), check_num=1
        )
        assert result == "continue"

    @pytest.mark.asyncio
    async def test_no_social_final_discards_no_social(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state, _dex_result(liq_usd=9000.0), check_num=3   # final
        )
        assert result == "discard:no_social"

    @pytest.mark.asyncio
    async def test_has_social_liq_below_gate_final_discards_liq(self, worker):
        state = _make_mint_state()
        result = await worker._evaluate(
            state,
            _dex_result(liq_usd=100.0, twitter="https://x.com/test"),
            check_num=3,
        )
        assert result == "discard:liq_below_gate"

    @pytest.mark.asyncio
    async def test_social_and_liq_pass_promotes(self, worker, pre_watchlist_store, watchlist_store):
        state = _make_mint_state(mint="mint_promote")
        # Seed a store entry so _promote_to_watchlist can read it back
        await pre_watchlist_store.add(ServicePreWatchlistEntry(mint="mint_promote"))

        result = await worker._evaluate(
            state,
            _dex_result(liq_usd=5000.0, twitter="https://x.com/test"),
            check_num=1,
        )
        assert result == "promoted"
        assert watchlist_store.get("mint_promote") is not None

    @pytest.mark.asyncio
    async def test_social_and_liq_pass_promotes_at_final_check(
        self, worker, pre_watchlist_store, watchlist_store
    ):
        state = _make_mint_state(mint="mint_promote_final")
        await pre_watchlist_store.add(ServicePreWatchlistEntry(mint="mint_promote_final"))

        result = await worker._evaluate(
            state,
            _dex_result(liq_usd=5000.0, twitter="https://x.com/test"),
            check_num=3,
        )
        assert result == "promoted"
        assert watchlist_store.get("mint_promote_final") is not None

    @pytest.mark.asyncio
    async def test_promotion_backfills_existing_hotlist_context(
        self, worker, pre_watchlist_store, watchlist_store, hotlist_store
    ):
        mint = "mint_backfill"
        state = _make_mint_state(mint=mint)
        await pre_watchlist_store.add(ServicePreWatchlistEntry(mint=mint))
        await hotlist_store.add(
            HotlistEntry(
                mint=mint,
                source="pump_grad",
                source_detail="no_watchlist_context",
                t_added=time.time(),
            )
        )

        result = await worker._evaluate(
            state,
            _dex_result(liq_usd=5000.0, twitter="https://x.com/test"),
            check_num=1,
        )

        assert result == "promoted"
        assert watchlist_store.get(mint) is not None
        assert hotlist_store.backfill_calls
        assert hotlist_store.get(mint).source_detail == "watchlist_backfilled"
        assert hotlist_store.get(mint).pre_boost == 0.0


# ---------------------------------------------------------------------------
# _tick — batch behaviour
# ---------------------------------------------------------------------------

class TestTick:

    @pytest.mark.asyncio
    async def test_fires_single_batch_call_for_multiple_due_mints(
        self, worker, mock_dex_client, pre_watchlist_store
    ):
        """All due mints must be fetched in ONE DexScreener call."""
        mints = ["mint_A", "mint_B", "mint_C"]
        for m in mints:
            worker._registry[m] = _make_mint_state(mint=m)
            await pre_watchlist_store.add(ServicePreWatchlistEntry(mint=m))

        mock_dex_client.batch_get_token_data.return_value = {
            m: _dex_result(pairs=[], liq_usd=0.0) for m in mints
        }

        await worker._tick()

        # Exactly one DexScreener call containing all three mints
        assert mock_dex_client.batch_get_token_data.call_count == 1
        called_with = set(mock_dex_client.batch_get_token_data.call_args[0][0])
        assert called_with == set(mints)

    @pytest.mark.asyncio
    async def test_not_due_mints_are_skipped(self, worker, mock_dex_client):
        """Mints whose next check time is in the future must not be included."""
        # Due
        worker._registry["due_mint"] = _make_mint_state(mint="due_mint", t_offset=-999)
        # Not due (next check 1 hour from now)
        worker._registry["future_mint"] = _MintState(
            mint="future_mint",
            metadata_uri="",
            t_start=time.time() + 3600,
            next_check_idx=0,
        )

        mock_dex_client.batch_get_token_data.return_value = {
            "due_mint": _dex_result(pairs=[])
        }

        await worker._tick()

        called_with = mock_dex_client.batch_get_token_data.call_args[0][0]
        assert "due_mint" in called_with
        assert "future_mint" not in called_with

    @pytest.mark.asyncio
    async def test_nothing_called_when_no_due_mints(self, worker, mock_dex_client):
        """If no mints are due, DexScreener must NOT be called."""
        worker._registry["future"] = _MintState(
            mint="future",
            metadata_uri="",
            t_start=time.time() + 3600,
            next_check_idx=0,
        )

        await worker._tick()

        mock_dex_client.batch_get_token_data.assert_not_called()

    @pytest.mark.asyncio
    async def test_discard_removes_from_registry(
        self, worker, mock_dex_client, pre_watchlist_store
    ):
        """Discarded tokens must be removed from the registry after _tick."""
        worker._registry["disc_mint"] = _make_mint_state(mint="disc_mint")
        await pre_watchlist_store.add(ServicePreWatchlistEntry(mint="disc_mint"))

        mock_dex_client.batch_get_token_data.return_value = {
            "disc_mint": _dex_result(pairs=[], liq_usd=0.0)   # no_dex_pair
        }

        await worker._tick()

        assert "disc_mint" not in worker._registry

    @pytest.mark.asyncio
    async def test_zero_liquidity_pair_discards_and_removes_from_registry(
        self, worker, mock_dex_client, pre_watchlist_store
    ):
        """A zero-liquidity pair is treated as no usable pair data and discarded."""
        worker._registry["cont_mint"] = _make_mint_state(mint="cont_mint")
        await pre_watchlist_store.add(ServicePreWatchlistEntry(mint="cont_mint"))

        mock_dex_client.batch_get_token_data.return_value = {
            "cont_mint": _dex_result(liq_usd=0.0)   # no social, no liq → continue
        }

        await worker._tick()

        assert "cont_mint" not in worker._registry

    @pytest.mark.asyncio
    async def test_dex_error_retries_at_next_checkpoint(
        self, worker, mock_dex_client, pre_watchlist_store
    ):
        """On DexScreener batch error, advance check index (retry next cycle)."""
        worker._registry["err_mint"] = _make_mint_state(mint="err_mint")
        await pre_watchlist_store.add(ServicePreWatchlistEntry(mint="err_mint"))

        mock_dex_client.batch_get_token_data.side_effect = Exception("network error")

        await worker._tick()

        # Still in registry, index advanced
        assert "err_mint" in worker._registry
        assert worker._registry["err_mint"].next_check_idx == 1

    @pytest.mark.asyncio
    async def test_promoted_token_removed_from_registry(
        self, worker, mock_dex_client, pre_watchlist_store, watchlist_store
    ):
        """Promoted tokens must be removed from the registry."""
        worker._registry["promo_mint"] = _make_mint_state(mint="promo_mint")
        await pre_watchlist_store.add(ServicePreWatchlistEntry(mint="promo_mint"))

        mock_dex_client.batch_get_token_data.return_value = {
            "promo_mint": _dex_result(liq_usd=9000.0, twitter="https://x.com/tok")
        }

        await worker._tick()

        assert "promo_mint" not in worker._registry
        assert watchlist_store.get("promo_mint") is not None


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

class TestLifecycle:

    @pytest.mark.asyncio
    async def test_start_creates_poll_task(self, worker):
        await worker.start()
        assert worker._poll_task is not None
        assert not worker._poll_task.done()
        await worker.stop()

    @pytest.mark.asyncio
    async def test_stop_cancels_poll_task(self, worker):
        await worker.start()
        poll_task = worker._poll_task
        await worker.stop()
        assert poll_task.done()

    @pytest.mark.asyncio
    async def test_full_lifecycle_promotes_via_poll(
        self, worker, mock_dex_client, pre_watchlist_store, watchlist_store
    ):
        """End-to-end: admit a mint, let the poll loop promote it."""
        mock_dex_client.batch_get_token_data.return_value = {
            "e2e_mint": _dex_result(liq_usd=9000.0, twitter="https://x.com/e2e")
        }

        await worker.start()

        event = NewMintEvent(
            signature="e2e_sig", mint="e2e_mint", name="E2E", symbol="E2E",
            uri="", bonding_curve_key="bc", trader_public_key="trader",
            initial_buy=100.0, sol_amount=2.0,
            v_tokens_in_bonding_curve=1000.0, v_sol_in_bonding_curve=20.0,
            market_cap_sol=100.0, pool="pump",
        )
        await worker._on_new_mint(event)

        # Force first check to be immediately due
        worker._registry["e2e_mint"].t_start = time.time() - 9999

        # Give the poll loop a couple of ticks
        await asyncio.sleep(0.05)
        await worker.stop()

        assert watchlist_store.get("e2e_mint") is not None
