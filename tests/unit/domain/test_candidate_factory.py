"""Tests for candidate normalization helpers."""

from src.domain.candidate_factory import (
    canonical_pool_address,
    from_new_mint_event,
    from_graduation_event,
    from_raydium_pool_event,
    from_pumpswap_pool_event,
)
from src.domain.events import (
    NewMintEvent,
    GraduationEvent,
    NewRaydiumPoolEvent,
    NewPumpSwapPoolEvent,
)
from src.domain.models import SourcePlatform, TradeVenue, DetectionMode


class TestCandidateFactory:
    def test_canonical_pool_address_filters_invalid_labels(self):
        assert canonical_pool_address("pump-amm") == ""

    def test_from_new_mint_event(self):
        event = NewMintEvent(
            signature="sig123",
            mint="mint123",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            bonding_curve_key="bc_key",
            trader_public_key="trader123",
            initial_buy=1000.0,
            sol_amount=1.5,
            v_tokens_in_bonding_curve=1000000.0,
            v_sol_in_bonding_curve=20.0,
            market_cap_sol=5000.0,
            pool="pump",
            received_at=1234.0,
        )

        candidate = from_new_mint_event(event)

        assert candidate.mint == "mint123"
        assert candidate.name == "Test Token"
        assert candidate.symbol == "TEST"
        assert candidate.source_platform == SourcePlatform.PUMPFUN
        assert candidate.trade_venue == TradeVenue.PUMPSWAP
        assert candidate.detection_mode == DetectionMode.BONDING
        assert candidate.detected_at == 1234.0
        assert candidate.initial_liquidity_sol == 20.0

    def test_from_graduation_event(self):
        event = GraduationEvent(
            signature="sig456",
            mint="mint456",
            raydium_pool="DvJWZGGWtkem4UJGhQoT5unwV88sK6cpNNrC9yuFfAYS",
            is_pump_migration=True,
            received_at=2345.0,
            initial_sol_reserve=61.0,
            initial_token_reserve=200_000_000.0,
            migration_timestamp=2300.0,
        )

        candidate = from_graduation_event(event)

        assert candidate.mint == "mint456"
        assert candidate.pool_address == "DvJWZGGWtkem4UJGhQoT5unwV88sK6cpNNrC9yuFfAYS"
        assert candidate.source_platform == SourcePlatform.PUMPFUN
        assert candidate.trade_venue == TradeVenue.RAYDIUM
        assert candidate.detection_mode == DetectionMode.GRADUATION
        assert candidate.detected_at == 2345.0
        assert candidate.initial_liquidity_sol == 122.0
        assert candidate.initial_pool_sol_reserve == 61.0
        assert candidate.initial_pool_sol_reserve_source == "event"
        assert candidate.initial_pool_sol_reserve_exact is True
        assert candidate.initial_token_reserve == 200_000_000.0
        assert candidate.migration_timestamp == 2300.0

    def test_from_pumpswap_graduation_event(self):
        event = GraduationEvent(
            signature="sig789",
            mint="mint789",
            raydium_pool="pump-amm",
            is_pump_migration=True,
            received_at=3456.0,
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.GRADUATION,
        )

        candidate = from_graduation_event(event)

        assert candidate.mint == "mint789"
        assert candidate.pool_address == ""
        assert candidate.source_platform == SourcePlatform.PUMPFUN
        assert candidate.trade_venue == TradeVenue.PUMPSWAP
        assert candidate.detection_mode == DetectionMode.GRADUATION
        assert candidate.detected_at == 3456.0

    def test_from_raydium_pool_event(self):
        event = NewRaydiumPoolEvent(
            mint="mint999",
            pool_address="DvJWZGGWtkem4UJGhQoT5unwV88sK6cpNNrC9yuFfAYS",
            creator="creator456",
            timestamp=3456.0,
        )

        candidate = from_raydium_pool_event(event)

        assert candidate.mint == "mint999"
        assert candidate.pool_address == "DvJWZGGWtkem4UJGhQoT5unwV88sK6cpNNrC9yuFfAYS"
        assert candidate.source_platform == SourcePlatform.RAYDIUM_DIRECT
        assert candidate.trade_venue == TradeVenue.RAYDIUM
        assert candidate.detection_mode == DetectionMode.DIRECT_POOL
        assert candidate.detected_at == 3456.0

    def test_from_pumpswap_pool_event(self):
        event = NewPumpSwapPoolEvent(
            mint="mint_ps",
            pool_address="EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1",
            creator="creator789",
            lp_mint="lp_mint_789",
            base_mint="base_mint_ps",
            quote_mint="So11111111111111111111111111111111111111112",
            pool_base_token_account="base_vault_789",
            pool_quote_token_account="quote_vault_789",
            timestamp=4567.0,
            initial_sol_reserve=75.0,
            initial_token_reserve=190_000_000.0,
            token_decimals=6,
            quote_decimals=9,
            migration_timestamp=4550.0,
        )

        candidate = from_pumpswap_pool_event(event)

        assert candidate.mint == "mint_ps"
        assert candidate.pool_address == "EUj5pmj8uha2EynRkGHjbpWzh2nNRD7RBsSTYcFYb9R1"
        assert candidate.lp_mint == "lp_mint_789"
        assert candidate.base_mint == "base_mint_ps"
        assert candidate.quote_mint == "So11111111111111111111111111111111111111112"
        assert candidate.pool_base_token_account == "base_vault_789"
        assert candidate.pool_quote_token_account == "quote_vault_789"
        assert candidate.token_decimals == 6
        assert candidate.quote_decimals == 9
        assert candidate.source_platform == SourcePlatform.PUMPSWAP_DIRECT
        assert candidate.trade_venue == TradeVenue.PUMPSWAP
        assert candidate.detection_mode == DetectionMode.DIRECT_POOL
        assert candidate.detected_at == 4567.0
        assert candidate.initial_liquidity_sol == 150.0
        assert candidate.initial_pool_sol_reserve == 75.0
        assert candidate.initial_pool_sol_reserve_source == "event"
        assert candidate.initial_pool_sol_reserve_exact is True
        assert candidate.initial_token_reserve == 190_000_000.0
        assert candidate.migration_timestamp == 4550.0
