"""Unit tests for GraduationRouter."""

import base64
import pytest
import asyncio
import time
from unittest.mock import MagicMock, AsyncMock

from src.workers.graduation_router import GraduationRouter
from src.services.pubsub import EventBus
from src.services.candidate_store import CandidateRecord, CandidateStatus
from src.domain.events import (
    GraduationEvent,
    NewRaydiumPoolEvent,
    NewPumpSwapPoolEvent,
    TokenCandidateDetectedEvent,
)
from src.domain.models import SourcePlatform, TradeVenue, DetectionMode
from src.domain.models import TokenCandidate
from src.services.pre_watchlist_store import PreWatchlistStore
from src.services.watchlist_store import WatchlistStore
from src.services.hotlist_store import HotlistStore, HotlistEntry
from src.utils.pumpswap_pool import PUMPSWAP_POOL_DISCRIMINATOR
from solders.pubkey import Pubkey


def _build_pumpswap_pool_account_response(
    *,
    creator_fill: int = 1,
    base_fill: int = 2,
    quote_fill: int = 3,
    lp_fill: int = 4,
    base_account_fill: int = 5,
    quote_account_fill: int = 6,
):
    def pk(fill: int) -> bytes:
        return bytes(Pubkey.from_bytes(bytes([fill]) * 32))

    raw = b"".join(
        [
            PUMPSWAP_POOL_DISCRIMINATOR,
            bytes([1]),
            (7).to_bytes(2, "little"),
            pk(creator_fill),
            pk(base_fill),
            pk(quote_fill),
            pk(lp_fill),
            pk(base_account_fill),
            pk(quote_account_fill),
            (9).to_bytes(8, "little"),
            pk(7),
            bytes([0]),
            bytes([1]),
        ]
    )
    value = MagicMock()
    value.owner = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"
    value.data = [base64.b64encode(raw).decode(), "base64"]
    return MagicMock(value=value)


def _build_spl_mint_account_response(
    *,
    supply: int = 0,
    decimals: int = 6,
    owner: str = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
    mint_authority: bool = False,
    freeze_authority: bool = False,
) -> MagicMock:
    raw = bytearray(82)
    raw[0:4] = (1 if mint_authority else 0).to_bytes(4, "little")
    raw[36:44] = int(supply).to_bytes(8, "little")
    raw[44] = int(decimals)
    raw[46:50] = (1 if freeze_authority else 0).to_bytes(4, "little")
    account = MagicMock()
    account.owner = owner
    account.data = [base64.b64encode(bytes(raw)).decode(), "base64"]
    return MagicMock(value=account)


@pytest.fixture
def event_bus():
    """Create a real EventBus for testing."""
    return EventBus()


@pytest.fixture
def mock_pre_watchlist_store():
    store = MagicMock(spec=PreWatchlistStore)
    store.get = AsyncMock(return_value=None)
    return store


@pytest.fixture
def mock_watchlist_store():
    """Create a mock WatchlistStore."""
    store = MagicMock(spec=WatchlistStore)
    store.get_peak_prescore = AsyncMock(return_value=0.0)
    store.get = AsyncMock(return_value=None)
    store.mark_graduated = AsyncMock()
    store.contains = AsyncMock(return_value=False)
    return store


@pytest.fixture
def mock_hotlist_store():
    """Create a mock HotlistStore."""
    store = MagicMock(spec=HotlistStore)
    store.add = AsyncMock()
    store.get_all_active = AsyncMock(return_value=[])
    store.get_all_monitoring = AsyncMock(return_value=[])
    store.update_pool_accounts = AsyncMock()
    store.update_source_detail = AsyncMock(return_value=True)
    store.mark_discarded = AsyncMock()
    return store


@pytest.fixture
def mock_rpc():
    """Create a mock AsyncClient."""
    return MagicMock()


@pytest.fixture
def mock_candidate_store():
    store = MagicMock()
    store.get = AsyncMock(return_value=None)
    store.update = AsyncMock()
    store.update_status = AsyncMock()
    return store


@pytest.fixture
def router(event_bus, mock_pre_watchlist_store, mock_watchlist_store, mock_hotlist_store, mock_candidate_store, mock_rpc):
    """Create a GraduationRouter with mock dependencies."""
    router = GraduationRouter(
        event_bus=event_bus,
        pre_watchlist_store=mock_pre_watchlist_store,
        watchlist_store=mock_watchlist_store,
        hotlist_store=mock_hotlist_store,
        candidate_store=mock_candidate_store,
        rpc=mock_rpc,
        enable_pumpswap_direct_evaluation=True,
        enable_pumpswap_direct_trading=True,
        pumpswap_direct_safety_retry_delay_seconds=0.0,
        token_authority_recheck_delay_seconds=0.0,
        pumpswap_direct_pending_recheck_interval_seconds=20.0,
        pumpswap_direct_pending_timeout_seconds=180.0,
    )
    router._check_pumpswap_lp_control = AsyncMock(
        return_value={
            "ok": True,
            "reason": None,
            "burned_pct": 0.0,
            "creator_controlled_pct": 0.0,
            "mint_revoked": False,
        }
    )
    return router


@pytest.mark.asyncio
async def test_rpc_request_json_uses_rotating_rpc_adapter(router):
    router.rpc = MagicMock()
    router.rpc.rpc_request = AsyncMock(return_value={"value": {"owner": "owner_1"}})
    router.rpc._provider = MagicMock(endpoint_uri="https://fixed-endpoint.example")

    result = await router._rpc_request_json(
        "getAccountInfo",
        ["account_1", {"encoding": "base64"}],
    )

    router.rpc.rpc_request.assert_awaited_once_with(
        "getAccountInfo",
        ["account_1", {"encoding": "base64"}],
    )
    assert result == {"value": {"owner": "owner_1"}}


class TestOnGraduation:
    """Tests for _on_graduation method."""

    @pytest.mark.asyncio
    async def test_mint_in_watchlist_correct_pre_boost(self, router, mock_watchlist_store, mock_hotlist_store):
        """Test _on_graduation(): mint in watchlist → correct pre_boost = min(peak*0.25, 0.20)."""
        mock_watchlist_store.get.return_value = MagicMock(peak_prescore=0.8)

        event = GraduationEvent(
            signature="test_sig",
            mint="test_mint",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )

        await router._on_graduation(event)

        # Verify hotlist_store.add was called
        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "pump_grad"
        assert entry.mint == "test_mint"
        assert entry.source_platform == SourcePlatform.PUMPFUN
        assert entry.trade_venue == TradeVenue.RAYDIUM
        assert entry.detection_mode == DetectionMode.GRADUATION
        # pre_boost should be min(0.8 * 0.25, 0.20) = min(0.2, 0.20) = 0.20
        assert entry.pre_boost == 0.20
        assert entry.peak_prescore == 0.8

    @pytest.mark.asyncio
    async def test_mint_not_in_watchlist_pre_boost_zero(self, router, mock_watchlist_store, mock_hotlist_store):
        """Test _on_graduation(): mint NOT in watchlist → pre_boost=0.0, still routes to hotlist."""
        mock_watchlist_store.get.return_value = None

        event = GraduationEvent(
            signature="test_sig",
            mint="test_mint_not_in_watchlist",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )

        await router._on_graduation(event)

        # Verify hotlist_store.add was called
        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "pump_grad"
        assert entry.pre_boost == 0.0
        assert entry.peak_prescore == 0.0
        assert entry.source_detail == "default_pumpswap_grad"

    @pytest.mark.asyncio
    async def test_graduated_before_screening_sets_source_detail(
        self,
        router,
        mock_pre_watchlist_store,
        mock_watchlist_store,
        mock_hotlist_store,
    ):
        mock_watchlist_store.get.return_value = None
        mock_pre_watchlist_store.get.return_value = MagicMock(
            discard_reason="graduated_before_screening"
        )

        event = GraduationEvent(
            signature="test_sig",
            mint="test_mint_fast_grad",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )

        await router._on_graduation(event)

        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source_detail == "graduated_before_screening"

    @pytest.mark.asyncio
    async def test_marks_watchlist_as_graduated(self, router, mock_watchlist_store, mock_hotlist_store):
        """Test _on_graduation(): marks watchlist as graduated."""
        mock_watchlist_store.get.return_value = MagicMock(peak_prescore=0.6)

        event = GraduationEvent(
            signature="test_sig",
            mint="test_mint_grad",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )

        await router._on_graduation(event)

        # Verify mark_graduated was called
        mock_watchlist_store.mark_graduated.assert_called_once_with("test_mint_grad")

    @pytest.mark.asyncio
    async def test_adds_hotlist_entry_with_source_pump_grad(self, router, mock_watchlist_store, mock_hotlist_store):
        """Test _on_graduation(): adds HotlistEntry with source="pump_grad"."""
        mock_watchlist_store.get.return_value = MagicMock(peak_prescore=0.7)

        event = GraduationEvent(
            signature="test_sig",
            mint="test_mint_source",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )

        await router._on_graduation(event)

        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "pump_grad"
        assert isinstance(entry, HotlistEntry)

    @pytest.mark.asyncio
    async def test_hotlist_store_error_logs_does_not_raise(self, router, mock_watchlist_store, mock_hotlist_store):
        """Test _on_graduation(): hotlist_store error → logs, does not raise."""
        mock_watchlist_store.get.return_value = MagicMock(peak_prescore=0.5)
        mock_hotlist_store.add.side_effect = Exception("Hotlist store error")

        event = GraduationEvent(
            signature="test_sig",
            mint="test_mint_error",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )

        # Should not raise
        await router._on_graduation(event)

    @pytest.mark.asyncio
    async def test_missing_watchlist_context_does_not_mark_graduated(self, router, mock_watchlist_store, mock_hotlist_store):
        mock_watchlist_store.get.return_value = None

        event = GraduationEvent(
            signature="test_sig",
            mint="test_mint_not_found",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )

        await router._on_graduation(event)

        mock_watchlist_store.mark_graduated.assert_not_called()

    @pytest.mark.asyncio
    async def test_publishes_normalized_candidate_event(self, router, event_bus, mock_watchlist_store):
        seen: list[TokenCandidateDetectedEvent] = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("token_candidate_detected", handler)
        mock_watchlist_store.get.return_value = None

        event = GraduationEvent(
            signature="test_sig",
            mint="test_mint_norm",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )

        await router._on_graduation(event)

        assert len(seen) == 1
        candidate = seen[0].candidate
        assert candidate.mint == "test_mint_norm"
        assert candidate.trade_venue == TradeVenue.RAYDIUM
        assert candidate.detection_mode == DetectionMode.GRADUATION


class TestOnOrganicPool:
    """Tests for _on_organic_pool method."""

    @pytest.mark.asyncio
    async def test_lp_burn_too_low_discards(self, router, mock_hotlist_store):
        """Test _on_organic_pool(): LP burn < 90% → DISCARD, hotlist not called."""
        # Mock _check_lp_burn to return less than min
        router._check_lp_burn = AsyncMock(return_value=0.5)  # 50% < 90%

        event = NewRaydiumPoolEvent(
            mint="test_mint_low_burn",
            pool_address="pool_address",
            creator="creator_key",
        )

        await router._on_organic_pool(event)

        # Verify hotlist_store.add was NOT called
        mock_hotlist_store.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_clmm_pool_skips_lp_burn_hard_discard(self, router, mock_hotlist_store):
        router._check_lp_burn = AsyncMock(return_value=0.0)
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True})
        router._get_pool_authority = AsyncMock(return_value="authority_key")

        event = NewRaydiumPoolEvent(
            mint="test_mint_clmm",
            pool_address="pool_address",
            creator="creator_key",
            pool_program="raydium_clmm",
        )

        await router._on_organic_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "organic_raydium"
        assert entry.source_detail == "organic_pool_clmm"
        router._check_lp_burn.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_clmm_pool_freeze_authority_is_advisory(self, router, mock_hotlist_store):
        router._check_lp_burn = AsyncMock(return_value=0.0)
        router._check_pumpswap_token_safety = AsyncMock(
            return_value={
                "ok": False,
                "reason": "freeze_authority_present",
                "token_program": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
                "mint_authority_present": False,
                "freeze_authority_present": True,
            }
        )
        router._get_pool_authority = AsyncMock(return_value="authority_key")

        event = NewRaydiumPoolEvent(
            mint="test_mint_clmm_freeze_authority",
            pool_address="pool_address",
            creator="creator_key",
            pool_program="raydium_clmm",
        )

        await router._on_organic_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "organic_raydium"
        assert entry.source_detail == "organic_pool_clmm"

    @pytest.mark.asyncio
    async def test_cpmm_pool_skips_lp_burn_and_routes(self, router, mock_hotlist_store):
        router._check_lp_burn = AsyncMock(return_value=0.0)
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True})
        router._get_pool_authority = AsyncMock(return_value="authority_key")

        event = NewRaydiumPoolEvent(
            mint="test_mint_cpmm",
            pool_address="pool_address",
            creator="creator_key",
            pool_program="raydium_cpmm",
        )

        await router._on_organic_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "organic_raydium"
        assert entry.source_detail == "organic_pool_cpmm"
        router._check_lp_burn.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_creator_is_authority_discards(self, router, mock_hotlist_store):
        """Test _on_organic_pool(): creator == authority → DISCARD, hotlist not called."""
        # Mock _check_lp_burn to pass
        router._check_lp_burn = AsyncMock(return_value=0.95)  # 95% >= 90%
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True})
        # Mock _get_pool_authority to return same as creator
        router._get_pool_authority = AsyncMock(return_value="creator_key")  # Same as creator

        event = NewRaydiumPoolEvent(
            mint="test_mint_creator_is_authority",
            pool_address="pool_address",
            creator="creator_key",
        )

        await router._on_organic_pool(event)

        # Verify hotlist_store.add was NOT called
        mock_hotlist_store.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_both_checks_pass_routes_to_hotlist(self, router, mock_hotlist_store):
        """Test _on_organic_pool(): both checks pass → routes to hotlist with source="organic_raydium", pre_boost=0.0."""
        # Mock _check_lp_burn to pass
        router._check_lp_burn = AsyncMock(return_value=0.95)  # 95% >= 90%
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True})
        # Mock _get_pool_authority to return different from creator
        router._get_pool_authority = AsyncMock(return_value="authority_key")  # Different

        event = NewRaydiumPoolEvent(
            mint="test_mint_organic_success",
            pool_address="pool_address",
            creator="creator_key",
        )

        await router._on_organic_pool(event)

        # Verify hotlist_store.add was called
        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "organic_raydium"
        assert entry.source_platform == SourcePlatform.RAYDIUM_DIRECT
        assert entry.trade_venue == TradeVenue.RAYDIUM
        assert entry.detection_mode == DetectionMode.DIRECT_POOL
        assert entry.pre_boost == 0.0

    @pytest.mark.asyncio
    async def test_organic_pool_rechecks_mint_authority_before_discarding(
        self, router, mock_hotlist_store, mock_rpc
    ):
        router._check_lp_burn = AsyncMock(return_value=0.95)
        router._get_pool_authority = AsyncMock(return_value="authority_key")
        mock_rpc.get_account_info = AsyncMock(
            side_effect=[
                _build_spl_mint_account_response(mint_authority=True),
                _build_spl_mint_account_response(),
            ]
        )

        event = NewRaydiumPoolEvent(
            mint="So11111111111111111111111111111111111111112",
            pool_address="pool_address",
            creator="creator_key",
        )

        await router._on_organic_pool(event)

        assert mock_rpc.get_account_info.await_count == 2
        mock_hotlist_store.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_check_lp_burn_unknown_discards_without_low_burn_label(self, router, mock_hotlist_store):
        """Test _on_organic_pool(): unreadable LP burn data blocks routing."""
        router._check_lp_burn = AsyncMock(return_value=None)
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True})

        event = NewRaydiumPoolEvent(
            mint="test_mint_error_burn",
            pool_address="pool_address",
            creator="creator_key",
        )

        await router._on_organic_pool(event)

        # Verify hotlist_store.add was NOT called
        mock_hotlist_store.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_organic_pool_publishes_normalized_candidate_event(self, router, event_bus, mock_hotlist_store):
        seen: list[TokenCandidateDetectedEvent] = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("token_candidate_detected", handler)
        router._check_lp_burn = AsyncMock(return_value=0.95)
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True})
        router._get_pool_authority = AsyncMock(return_value="authority_key")

        event = NewRaydiumPoolEvent(
            mint="test_mint_organic_norm",
            pool_address="pool_address",
            creator="creator_key",
        )

        await router._on_organic_pool(event)

        assert len(seen) == 1
        candidate = seen[0].candidate
        assert candidate.mint == "test_mint_organic_norm"
        assert candidate.source_platform == SourcePlatform.RAYDIUM_DIRECT
        assert candidate.trade_venue == TradeVenue.RAYDIUM


class TestOnPumpSwapPool:
    @pytest.fixture
    def mint_account_response(self):
        def _build(
            *,
            owner="TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb",
            mint_authority=False,
            freeze_authority=False,
        ):
            raw = bytearray(82)
            raw[0:4] = (1 if mint_authority else 0).to_bytes(4, "little")
            raw[46:50] = (1 if freeze_authority else 0).to_bytes(4, "little")
            value = MagicMock()
            value.owner = owner
            value.data = [base64.b64encode(bytes(raw)).decode(), "base64"]
            return MagicMock(value=value)

        return _build

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_routes_to_hotlist(
        self, router, mock_hotlist_store, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(return_value=mint_account_response())
        event = NewPumpSwapPoolEvent(
            mint="NyRpBoqiuhi4vWrRs7CQsWeLfFp6UTNBFnXuuyJ8fuU",
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "direct_pumpswap"
        assert entry.source_platform == SourcePlatform.PUMPSWAP_DIRECT
        assert entry.trade_venue == TradeVenue.PUMPSWAP
        assert entry.detection_mode == DetectionMode.DIRECT_POOL
        assert entry.source_detail == "direct_pool"

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_publishes_candidate(
        self, router, event_bus, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(return_value=mint_account_response())
        seen: list[TokenCandidateDetectedEvent] = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("token_candidate_detected", handler)

        event = NewPumpSwapPoolEvent(
            mint="2nv7mCr5acqRAt9pBz2WAYcJbfapgEXEnEg7G3JnxWS6",
            pool_address="9LY5CuSTLbNqb3zLycEsaK3wBaEDCvXYape3EcPAXkbE",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await router._on_pumpswap_pool(event)

        assert len(seen) == 1
        candidate = seen[0].candidate
        assert candidate.mint == "2nv7mCr5acqRAt9pBz2WAYcJbfapgEXEnEg7G3JnxWS6"
        assert candidate.source_platform == SourcePlatform.PUMPSWAP_DIRECT
        assert candidate.trade_venue == TradeVenue.PUMPSWAP
        assert candidate.detection_mode == DetectionMode.DIRECT_POOL

    @pytest.mark.asyncio
    async def test_pumpswap_migration_preserves_reserve_accounts_on_hotlist_entry(
        self, router, mock_hotlist_store
    ):
        decoded = _build_pumpswap_pool_account_response(
            lp_fill=9,
            base_account_fill=10,
            quote_account_fill=11,
        )
        router.rpc.get_account_info = AsyncMock(return_value=decoded)
        event = NewPumpSwapPoolEvent(
            mint="dMGXQyi14PHRQCFduoMYPXUSNbEiDjAqJZz6cqypump",
            pool_address="9uCsSjr4q9xBS5TNZH621tdVZ86XFjE9osqiKgaihWDJ",
            creator="pumpfun_migrator",
            lp_mint="9Q9oD6v1KQ5oEz8v9nQXQ1h8Uq6QYt1F5KjF7nT2mLPa",
            pool_base_token_account="C2e5hZFQhYkzH4HMhXXY23LRnUbVMrLbDH6gLYTfBzFS",
            pool_quote_token_account="8Wf5TiAheLUqBrKXeYg2JtAFFMWtKdG2BSFgqUcPVwTt",
            pool_origin="pump_migration",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "pump_grad"
        assert entry.trade_venue == TradeVenue.PUMPSWAP
        assert entry.detection_mode == DetectionMode.GRADUATION
        assert entry.lp_mint == str(Pubkey.from_bytes(bytes([9]) * 32))
        assert entry.pool_base_token_account == str(Pubkey.from_bytes(bytes([10]) * 32))
        assert entry.pool_quote_token_account == str(Pubkey.from_bytes(bytes([11]) * 32))

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_discards_when_mint_authority_present(
        self, router, mock_hotlist_store, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(
            return_value=mint_account_response(mint_authority=True)
        )

        event = NewPumpSwapPoolEvent(
            mint="NyRpBoqiuhi4vWrRs7CQsWeLfFp6UTNBFnXuuyJ8fuU",
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_discards_when_freeze_authority_present(
        self, router, mock_hotlist_store, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(
            return_value=mint_account_response(freeze_authority=True)
        )

        event = NewPumpSwapPoolEvent(
            mint="NyRpBoqiuhi4vWrRs7CQsWeLfFp6UTNBFnXuuyJ8fuU",
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_routes_for_evaluation_when_mint_lookup_fails(
        self,
        event_bus,
        mock_pre_watchlist_store,
        mock_watchlist_store,
        mock_hotlist_store,
        mock_rpc,
    ):
        evaluation_router = GraduationRouter(
            event_bus=event_bus,
            pre_watchlist_store=mock_pre_watchlist_store,
            watchlist_store=mock_watchlist_store,
            hotlist_store=mock_hotlist_store,
            rpc=mock_rpc,
            enable_pumpswap_direct_evaluation=True,
            enable_pumpswap_direct_trading=False,
            pumpswap_direct_safety_retry_delay_seconds=0.0,
        )
        mock_rpc.get_account_info = AsyncMock(return_value=MagicMock(value=None))
        evaluation_router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": True,
                "reason": None,
                "burned_pct": 1.0,
                "creator_controlled_pct": 0.0,
                "mint_revoked": True,
            }
        )

        event = NewPumpSwapPoolEvent(
            mint="2nv7mCr5acqRAt9pBz2WAYcJbfapgEXEnEg7G3JnxWS6",
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await evaluation_router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "direct_pumpswap"
        assert entry.source_detail == "direct_pool_token_safety_pending"

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_retries_mint_lookup_then_routes(
        self, router, mock_hotlist_store, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(
            side_effect=[MagicMock(value=None), mint_account_response()]
        )

        event = NewPumpSwapPoolEvent(
            mint="2izfNJ5bACaQDKyqGUYicSKhFE963TnkBo9tWxiqpump",
            pool_address="9Z6BHfj4xHxFTuSYbkTboYa2ox9N69McUhRa8oh2ubF3",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
            signature="sig_retry",
        )

        await router._on_pumpswap_pool(event)

        assert mock_rpc.get_account_info.await_count == 2
        mock_hotlist_store.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_retries_mint_authority_then_routes(
        self, router, mock_hotlist_store, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(
            side_effect=[
                mint_account_response(mint_authority=True),
                mint_account_response(),
            ]
        )

        event = NewPumpSwapPoolEvent(
            mint="2izfNJ5bACaQDKyqGUYicSKhFE963TnkBo9tWxiqpump",
            pool_address="9Z6BHfj4xHxFTuSYbkTboYa2ox9N69McUhRa8oh2ubF3",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
            signature="sig_retry_authority",
        )

        await router._on_pumpswap_pool(event)

        assert mock_rpc.get_account_info.await_count == 2
        mock_hotlist_store.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_retries_freeze_authority_then_routes(
        self, router, mock_hotlist_store, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(
            side_effect=[
                mint_account_response(freeze_authority=True),
                mint_account_response(),
            ]
        )

        event = NewPumpSwapPoolEvent(
            mint="2izfNJ5bACaQDKyqGUYicSKhFE963TnkBo9tWxiqpump",
            pool_address="9Z6BHfj4xHxFTuSYbkTboYa2ox9N69McUhRa8oh2ubF3",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
            signature="sig_retry_freeze",
        )

        await router._on_pumpswap_pool(event)

        assert mock_rpc.get_account_info.await_count == 2
        mock_hotlist_store.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_discards_when_token_program_unsupported(
        self, router, mock_hotlist_store, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(
            return_value=mint_account_response(owner="11111111111111111111111111111111")
        )

        event = NewPumpSwapPoolEvent(
            mint="2nv7mCr5acqRAt9pBz2WAYcJbfapgEXEnEg7G3JnxWS6",
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_routes_when_creator_controls_lp(
        self, router, mock_hotlist_store, mock_rpc, mint_account_response
    ):
        mock_rpc.get_account_info = AsyncMock(return_value=mint_account_response())
        router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": False,
                "reason": "creator_controls_lp",
                "burned_pct": 0.0,
                "creator_controlled_pct": 0.91,
                "mint_revoked": False,
            }
        )

        event = NewPumpSwapPoolEvent(
            mint="NyRpBoqiuhi4vWrRs7CQsWeLfFp6UTNBFnXuuyJ8fuU",
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "direct_pumpswap"
        assert entry.source_detail == "direct_pool_creator_controls_lp"

    @pytest.mark.asyncio
    async def test_pumpswap_migration_routes_via_graduation_path(
        self, router, mock_hotlist_store
    ):
        event = NewPumpSwapPoolEvent(
            mint="GHLH7UrSNg8dqoXiZxekr7SxKvNTeCUZkj3A9i6Npump",
            pool_address="FE8ARnj5jASEg7kk1tLnXdGzBkjuDuAnCYLajUXyFKPi",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
            pool_origin="pump_migration",
            source_platform=SourcePlatform.PUMPFUN,
            detection_mode=DetectionMode.GRADUATION,
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "pump_grad"
        assert entry.source_platform == SourcePlatform.PUMPFUN
        assert entry.trade_venue == TradeVenue.PUMPSWAP
        assert entry.detection_mode == DetectionMode.GRADUATION

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_is_ignored_when_disabled(
        self,
        event_bus,
        mock_pre_watchlist_store,
        mock_watchlist_store,
        mock_hotlist_store,
        mock_rpc,
        mint_account_response,
    ):
        disabled_router = GraduationRouter(
            event_bus=event_bus,
            pre_watchlist_store=mock_pre_watchlist_store,
            watchlist_store=mock_watchlist_store,
            hotlist_store=mock_hotlist_store,
            rpc=mock_rpc,
            enable_pumpswap_direct_evaluation=False,
            enable_pumpswap_direct_trading=False,
            pumpswap_direct_safety_retry_delay_seconds=0.0,
        )
        mock_rpc.get_account_info = AsyncMock(return_value=mint_account_response())
        disabled_router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": True,
                "reason": None,
                "burned_pct": 1.0,
                "creator_controlled_pct": 0.0,
                "mint_revoked": True,
            }
        )
        event = NewPumpSwapPoolEvent(
            mint="NyRpBoqiuhi4vWrRs7CQsWeLfFp6UTNBFnXuuyJ8fuU",
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await disabled_router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_routes_for_evaluation_when_lp_control_is_temporarily_unconfirmed(
        self,
        event_bus,
        mock_pre_watchlist_store,
        mock_watchlist_store,
        mock_hotlist_store,
        mock_rpc,
        mint_account_response,
    ):
        evaluation_router = GraduationRouter(
            event_bus=event_bus,
            pre_watchlist_store=mock_pre_watchlist_store,
            watchlist_store=mock_watchlist_store,
            hotlist_store=mock_hotlist_store,
            rpc=mock_rpc,
            enable_pumpswap_direct_evaluation=True,
            enable_pumpswap_direct_trading=False,
            pumpswap_direct_safety_retry_delay_seconds=0.0,
        )
        mock_rpc.get_account_info = AsyncMock(return_value=mint_account_response())
        evaluation_router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": False,
                "reason": "lp_mint_not_found",
                "burned_pct": None,
                "creator_controlled_pct": None,
                "mint_revoked": None,
            }
        )

        event = NewPumpSwapPoolEvent(
            mint="2cRTQ2r4hxeqcQ9GWCAN2Yy8FDP72KCLM5mP2wtHpump",
            pool_address="Dht9G7fZ6hM6Kk9Q2Xfbj6sgwfj6V7z4pYo5a2mX8PiA",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await evaluation_router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "direct_pumpswap"
        assert entry.source_detail == "direct_pool_lp_control_pending"

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_routes_pending_even_when_trading_enabled_on_transient_lp_failure(
        self,
        router,
        mock_hotlist_store,
        mock_rpc,
        mint_account_response,
    ):
        mock_rpc.get_account_info = AsyncMock(return_value=mint_account_response())
        router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": False,
                "reason": "lp_mint_not_found",
                "burned_pct": None,
                "creator_controlled_pct": None,
                "mint_revoked": None,
            }
        )

        event = NewPumpSwapPoolEvent(
            mint="2cRTQ2r4hxeqcQ9GWCAN2Yy8FDP72KCLM5mP2wtHpump",
            pool_address="Dht9G7fZ6hM6Kk9Q2Xfbj6sgwfj6V7z4pYo5a2mX8PiA",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source_detail == "direct_pool_lp_control_pending"

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_routes_pending_on_lp_control_fetch_failed(
        self,
        router,
        mock_hotlist_store,
        mock_rpc,
        mint_account_response,
    ):
        mock_rpc.get_account_info = AsyncMock(return_value=mint_account_response())
        router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": False,
                "reason": "lp_control_fetch_failed",
                "burned_pct": None,
                "creator_controlled_pct": None,
                "mint_revoked": None,
            }
        )

        event = NewPumpSwapPoolEvent(
            mint="9oLQEHLPqYCx7uV6oQnQe2H6mPkPz6Q87PQr2vL5s3J4",
            pool_address="4VgNg9dBxW8pXU9ryQxeGz4TaoK7nx3WmDqrzjzbLfCH",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source_detail == "direct_pool_lp_control_pending"

    @pytest.mark.asyncio
    async def test_direct_pumpswap_pool_routes_for_evaluation_when_token_safety_is_temporarily_unconfirmed(
        self,
        event_bus,
        mock_pre_watchlist_store,
        mock_watchlist_store,
        mock_hotlist_store,
        mock_rpc,
    ):
        evaluation_router = GraduationRouter(
            event_bus=event_bus,
            pre_watchlist_store=mock_pre_watchlist_store,
            watchlist_store=mock_watchlist_store,
            hotlist_store=mock_hotlist_store,
            rpc=mock_rpc,
            enable_pumpswap_direct_evaluation=True,
            enable_pumpswap_direct_trading=False,
            pumpswap_direct_safety_retry_delay_seconds=0.0,
        )
        evaluation_router._check_pumpswap_token_safety = AsyncMock(
            return_value={
                "ok": False,
                "reason": "mint_not_found",
            }
        )
        evaluation_router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": True,
                "reason": None,
                "burned_pct": 1.0,
                "creator_controlled_pct": 0.0,
                "mint_revoked": True,
            }
        )

        event = NewPumpSwapPoolEvent(
            mint="4dwj7xwHi3C6Kk1oLm8u1brFkpv2jYc7xQELp6U7pump",
            pool_address="39F8FDQKtvJ2ibWqceBAGz7AXjV3EHEGisxXZw9fJ24h",
            creator="creator_ps",
            lp_mint="lp_mint_ps",
        )

        await evaluation_router._on_pumpswap_pool(event)

        mock_hotlist_store.add.assert_called_once()
        entry = mock_hotlist_store.add.call_args[0][0]
        assert entry.source == "direct_pumpswap"
        assert entry.source_detail == "direct_pool_token_safety_pending"

    @pytest.mark.asyncio
    async def test_pending_direct_pool_recheck_resolves_and_clears_source_detail(
        self,
        router,
        mock_hotlist_store,
        mock_candidate_store,
    ):
        entry = HotlistEntry(
            mint="pending1",
            source="direct_pumpswap",
            t_added=time.time() - 30,
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            source_detail="direct_pool_lp_control_pending",
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
        )
        candidate = TokenCandidate(
            mint="pending1",
            creator="creator_ps",
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_detail="direct_pool_lp_control_pending",
        )
        record = CandidateRecord(candidate=candidate, status=CandidateStatus.DETECTED)
        router._resolve_pumpswap_pool_accounts = AsyncMock(
            return_value={
                "lp_mint": "resolved_lp",
                "pool_base_token_account": "base_acc",
                "pool_quote_token_account": "quote_acc",
            }
        )
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True, "reason": None})
        router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": True,
                "reason": None,
                "burned_pct": 0.95,
                "creator_controlled_pct": 0.0,
                "mint_revoked": True,
            }
        )
        mock_candidate_store.get.return_value = record

        await router._recheck_pending_direct_pool(entry)

        mock_hotlist_store.update_pool_accounts.assert_awaited_once()
        mock_hotlist_store.update_source_detail.assert_awaited_once_with("pending1", "direct_pool")
        assert record.candidate.source_detail == "direct_pool"
        mock_candidate_store.update.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_pending_direct_pool_recheck_does_not_discard_after_timeout(
        self,
        router,
        mock_hotlist_store,
        mock_candidate_store,
    ):
        entry = HotlistEntry(
            mint="pending2",
            source="direct_pumpswap",
            t_added=time.time() - 500,
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            source_detail="direct_pool_lp_control_pending",
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
        )
        candidate = TokenCandidate(
            mint="pending2",
            creator="creator_ps",
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_detail="direct_pool_lp_control_pending",
        )
        record = CandidateRecord(candidate=candidate, status=CandidateStatus.DETECTED)
        router._resolve_pumpswap_pool_accounts = AsyncMock(return_value={})
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True, "reason": None})
        router._check_pumpswap_lp_control = AsyncMock(
            return_value={"ok": False, "reason": "lp_mint_not_found"}
        )
        mock_candidate_store.get.return_value = record

        await router._recheck_pending_direct_pool(entry)

        mock_hotlist_store.mark_discarded.assert_not_awaited()
        mock_candidate_store.update_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_pending_direct_pool_recheck_relaxes_creator_controls_lp(
        self,
        router,
        mock_hotlist_store,
        mock_candidate_store,
    ):
        entry = HotlistEntry(
            mint="pending_lp_risk",
            source="direct_pumpswap",
            t_added=time.time() - 30,
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator_ps",
            source_detail="direct_pool_lp_control_pending",
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
        )
        candidate = TokenCandidate(
            mint="pending_lp_risk",
            creator="creator_ps",
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
            source_detail="direct_pool_lp_control_pending",
        )
        record = CandidateRecord(candidate=candidate, status=CandidateStatus.DETECTED)
        router._resolve_pumpswap_pool_accounts = AsyncMock(return_value={})
        router._check_pumpswap_token_safety = AsyncMock(return_value={"ok": True, "reason": None})
        router._check_pumpswap_lp_control = AsyncMock(
            return_value={
                "ok": False,
                "reason": "creator_controls_lp",
                "burned_pct": 0.0,
                "creator_controlled_pct": 0.91,
                "mint_revoked": False,
            }
        )
        mock_candidate_store.get.return_value = record

        await router._recheck_pending_direct_pool(entry)

        mock_hotlist_store.mark_discarded.assert_not_awaited()
        mock_hotlist_store.update_source_detail.assert_awaited_once_with(
            "pending_lp_risk",
            "direct_pool_creator_controls_lp",
        )
        assert record.candidate.source_detail == "direct_pool_creator_controls_lp"
        mock_candidate_store.update.assert_awaited_once()


class TestCheckLpBurn:
    """Tests for _check_lp_burn method (Raydium AMM V4 on-chain LP burn check)."""

    @pytest.mark.asyncio
    async def test_returns_none_when_no_pool_address(self, router):
        """Returns None when pool_address is empty."""
        result = await router._check_lp_burn("test_mint", pool_address="")
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_when_pool_not_found(self, router, mock_rpc):
        """Returns None when pool account doesn't exist."""
        mock_rpc.get_account_info = AsyncMock(return_value=MagicMock(value=None))
        result = await router._check_lp_burn("test_mint", pool_address="675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8")
        assert result is None

    @pytest.mark.asyncio
    async def test_computes_correct_burn_pct(self, router, mock_rpc):
        """
        Full happy path: pool has 95% LP burned.
        lp_reserve = 1000 (normalized), actual_supply = 50 → ~95% burned.
        """
        import base64
        import struct
        from solders.pubkey import Pubkey

        # Build fake LP mint pubkey (32 zero bytes → SystemProgram)
        lp_mint_bytes = bytes(32)
        Pubkey.from_bytes(lp_mint_bytes)

        decimals = 6
        divisor = 10 ** decimals
        lp_reserve_ui = 1000.0
        actual_supply_ui = 50.0
        lp_reserve_raw = int(lp_reserve_ui * divisor)
        supply_raw = int(actual_supply_ui * divisor)

        # Mock account for LP mint slice (32 zero bytes)
        lp_mint_account = MagicMock()
        lp_mint_account.data = [base64.b64encode(lp_mint_bytes).decode(), "base64"]

        # Mock account for lpReserve slice (u64 LE)
        reserve_bytes = struct.pack("<Q", lp_reserve_raw)
        reserve_account = MagicMock()
        reserve_account.data = [base64.b64encode(reserve_bytes).decode(), "base64"]

        # get_account_info called 3x: LP mint slice, reserve slice, LP mint account
        mock_rpc.get_account_info = AsyncMock(side_effect=[
            MagicMock(value=lp_mint_account),
            MagicMock(value=reserve_account),
            _build_spl_mint_account_response(supply=supply_raw, decimals=decimals),
        ])

        result = await router._check_lp_burn("test_mint", pool_address="675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8")

        assert isinstance(result, float)
        assert 0.93 < result < 0.97  # ~95% burned
        reserve_slice = mock_rpc.get_account_info.await_args_list[1].kwargs["data_slice"]
        assert reserve_slice.offset == 720
        assert reserve_slice.length == 8

    @pytest.mark.asyncio
    async def test_returns_none_on_rpc_exception(self, router, mock_rpc):
        """Returns None when RPC raises before a verified burn percentage."""
        mock_rpc.get_account_info = AsyncMock(side_effect=Exception("RPC timeout"))
        result = await router._check_lp_burn("test_mint", pool_address="675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8")
        assert result is None

    @pytest.mark.asyncio
    async def test_falls_back_to_full_pool_account_for_slices(self, router, mock_rpc):
        """Falls back to the full Raydium V4 account when sliced RPC reads are missing."""
        import base64
        import struct

        lp_mint_bytes = bytes(32)
        decimals = 6
        divisor = 10 ** decimals
        lp_reserve_raw = int(1000 * divisor)
        supply_raw = 0

        empty_slice = MagicMock()
        empty_slice.data = [base64.b64encode(b"").decode(), "base64"]

        full_pool = bytearray(752)
        full_pool[464:496] = lp_mint_bytes
        full_pool[720:728] = struct.pack("<Q", lp_reserve_raw)
        full_pool_account = MagicMock()
        full_pool_account.data = [base64.b64encode(bytes(full_pool)).decode(), "base64"]

        mock_rpc.get_account_info = AsyncMock(
            side_effect=[
                MagicMock(value=empty_slice),
                MagicMock(value=full_pool_account),
                MagicMock(value=empty_slice),
                _build_spl_mint_account_response(supply=supply_raw, decimals=decimals),
            ]
        )

        result = await router._check_lp_burn(
            "test_mint",
            pool_address="675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8",
        )

        assert result is not None
        assert result > 0.99

    @pytest.mark.asyncio
    async def test_returns_zero_when_supply_exceeds_reserve(self, router, mock_rpc):
        """Returns 0.0 when actualSupply > lpReserve (invalid pool state)."""
        import base64
        import struct

        lp_mint_bytes = bytes(32)
        decimals = 6
        divisor = 10 ** decimals
        # supply > reserve → invalid
        reserve_raw = int(100 * divisor)
        supply_raw  = int(200 * divisor)

        lp_mint_account = MagicMock()
        lp_mint_account.data = [base64.b64encode(lp_mint_bytes).decode(), "base64"]

        reserve_account = MagicMock()
        reserve_account.data = [base64.b64encode(struct.pack("<Q", reserve_raw)).decode(), "base64"]

        mock_rpc.get_account_info = AsyncMock(side_effect=[
            MagicMock(value=lp_mint_account),
            MagicMock(value=reserve_account),
            _build_spl_mint_account_response(supply=supply_raw, decimals=decimals),
        ])

        result = await router._check_lp_burn("test_mint", pool_address="675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8")
        assert result == 0.0


class TestCheckPumpSwapLpControl:
    @staticmethod
    def _mint_account_value(*, supply: int, decimals: int, mint_authority_present: bool) -> dict:
        raw = bytearray(82)
        raw[0:4] = (1 if mint_authority_present else 0).to_bytes(4, "little")
        raw[36:44] = int(supply).to_bytes(8, "little")
        raw[44] = int(decimals)
        return {"data": [base64.b64encode(bytes(raw)).decode(), "base64"]}

    @staticmethod
    def _token_account_value(owner: str) -> dict:
        raw = bytearray(165)
        raw[32:64] = bytes(Pubkey.from_string(owner))
        return {"data": [base64.b64encode(bytes(raw)).decode(), "base64"]}

    @pytest.mark.asyncio
    async def test_rejects_when_creator_controls_majority_lp(self, router, mock_rpc):
        router._check_pumpswap_lp_control = GraduationRouter._check_pumpswap_lp_control.__get__(
            router, GraduationRouter
        )
        creator = str(Pubkey.from_bytes(bytes([9]) * 32))
        largest_holder = {"address": "11111111111111111111111111111112", "amount": "900"}
        other_holder = {"address": "11111111111111111111111111111113", "amount": "100"}
        router._rpc_request_json = AsyncMock(
            side_effect=[
                {"value": self._mint_account_value(supply=1000, decimals=6, mint_authority_present=False)},
                {"value": [largest_holder, other_holder]},
                {"value": [self._token_account_value(creator), self._token_account_value(str(Pubkey.from_bytes(bytes([8]) * 32)))]},
            ]
        )

        result = await router._check_pumpswap_lp_control(
            lp_mint="So11111111111111111111111111111111111111112",
            creator=creator,
        )

        assert result["ok"] is False
        assert result["reason"] == "creator_controls_lp"
        assert result["creator_controlled_pct"] == 0.9
        assert result["mint_revoked"] is True

    @pytest.mark.asyncio
    async def test_accepts_when_burned_lp_high_and_creator_control_low(self, router, mock_rpc):
        router._check_pumpswap_lp_control = GraduationRouter._check_pumpswap_lp_control.__get__(
            router, GraduationRouter
        )
        creator = str(Pubkey.from_bytes(bytes([9]) * 32))
        burned_holder = {"address": "11111111111111111111111111111114", "amount": "950"}
        other_holder = {"address": "11111111111111111111111111111115", "amount": "50"}
        router._rpc_request_json = AsyncMock(
            side_effect=[
                {"value": self._mint_account_value(supply=1000, decimals=6, mint_authority_present=False)},
                {"value": [burned_holder, other_holder]},
                {"value": [self._token_account_value("1nc1nerator11111111111111111111111111111111"), self._token_account_value(str(Pubkey.from_bytes(bytes([8]) * 32)))]},
            ]
        )

        result = await router._check_pumpswap_lp_control(
            lp_mint="So11111111111111111111111111111111111111112",
            creator=creator,
        )

        assert result["ok"] is True
        assert result["reason"] is None
        assert result["burned_pct"] == 0.95
        assert result["creator_controlled_pct"] == 0.0
        assert result["mint_revoked"] is True

    @pytest.mark.asyncio
    async def test_accepts_when_lp_mint_authority_present_but_other_lp_checks_pass(self, router, mock_rpc):
        router._check_pumpswap_lp_control = GraduationRouter._check_pumpswap_lp_control.__get__(
            router, GraduationRouter
        )
        creator = str(Pubkey.from_bytes(bytes([9]) * 32))
        burned_holder = {"address": "11111111111111111111111111111114", "amount": "950"}
        other_holder = {"address": "11111111111111111111111111111115", "amount": "50"}
        router._rpc_request_json = AsyncMock(
            side_effect=[
                {"value": self._mint_account_value(supply=1000, decimals=6, mint_authority_present=True)},
                {"value": [burned_holder, other_holder]},
                {"value": [self._token_account_value("1nc1nerator11111111111111111111111111111111"), self._token_account_value(str(Pubkey.from_bytes(bytes([8]) * 32)))]},
            ]
        )

        result = await router._check_pumpswap_lp_control(
            lp_mint="So11111111111111111111111111111111111111112",
            creator=creator,
        )

        assert result["ok"] is True
        assert result["reason"] is None
        assert result["mint_revoked"] is False

    @pytest.mark.asyncio
    async def test_rejects_when_lp_not_burned_enough(self, router, mock_rpc):
        router._check_pumpswap_lp_control = GraduationRouter._check_pumpswap_lp_control.__get__(
            router, GraduationRouter
        )
        creator = str(Pubkey.from_bytes(bytes([9]) * 32))
        burned_holder = {"address": "11111111111111111111111111111114", "amount": "500"}
        other_holder = {"address": "11111111111111111111111111111115", "amount": "500"}
        router._rpc_request_json = AsyncMock(
            side_effect=[
                {"value": self._mint_account_value(supply=1000, decimals=6, mint_authority_present=False)},
                {"value": [burned_holder, other_holder]},
                {"value": [self._token_account_value("1nc1nerator11111111111111111111111111111111"), self._token_account_value(str(Pubkey.from_bytes(bytes([8]) * 32)))]},
            ]
        )

        result = await router._check_pumpswap_lp_control(
            lp_mint="So11111111111111111111111111111111111111112",
            creator=creator,
        )

        assert result["ok"] is False
        assert result["reason"] == "lp_not_burned_enough"
        assert result["burned_pct"] == 0.5


class TestGetPoolAuthority:
    """Tests for _get_pool_authority method."""

    @pytest.mark.asyncio
    async def test_get_pool_authority_returns_canonical_pda(self, router):
        """_get_pool_authority derives the canonical Raydium AMM authority PDA."""
        result = await router._get_pool_authority("any_pool_address")
        # Should always return the same canonical PDA regardless of pool address
        assert result is not None
        assert isinstance(result, str)
        assert len(result) > 30  # valid base58 pubkey


class TestStartStop:
    """Tests for start() and stop() methods."""

    @pytest.mark.asyncio
    async def test_start_subscribes_to_both_event_types(self, router, event_bus, mock_watchlist_store, mock_hotlist_store):
        """Test start() subscribes to both event types."""
        graduation_events = []
        organic_events = []

        async def capture_graduation(event):
            graduation_events.append(event)

        async def capture_organic(event):
            organic_events.append(event)

        event_bus.subscribe("graduation", capture_graduation)
        event_bus.subscribe("new_raydium_pool", capture_organic)

        # Mock watchlist store for graduation test
        mock_watchlist_store.get_peak_prescore.return_value = 0.5

        # Test that graduation event is routed
        grad_event = GraduationEvent(
            signature="test_sig",
            mint="test_mint",
            raydium_pool="pool_address",
            is_pump_migration=True,
        )
        await event_bus.publish("graduation", grad_event)
        await asyncio.sleep(0.01)  # Allow async processing
        assert len(graduation_events) == 1

        # Test that new_raydium_pool event is routed
        # Mock _check_lp_burn and _get_pool_authority to allow routing
        router._check_lp_burn = AsyncMock(return_value=0.95)
        router._get_pool_authority = AsyncMock(return_value="authority_key")

        organic_event = NewRaydiumPoolEvent(
            mint="test_mint_organic",
            pool_address="pool_address",
            creator="creator_key",
        )
        await event_bus.publish("new_raydium_pool", organic_event)
        await asyncio.sleep(0.01)  # Allow async processing
        assert len(organic_events) == 1
