"""Helpers for normalizing source-specific events into TokenCandidate objects."""

from solders.pubkey import Pubkey

from src.domain.events import (
    NewMintEvent,
    GraduationEvent,
    NewRaydiumPoolEvent,
    NewPumpSwapPoolEvent,
)
from src.domain.models import TokenCandidate, SourcePlatform, TradeVenue, DetectionMode


def canonical_pool_address(value: str) -> str:
    """Return a canonical on-chain pool address or an empty string if unavailable."""
    if not value:
        return ""
    try:
        Pubkey.from_string(value)
        return value
    except Exception:
        return ""


def from_new_mint_event(event: NewMintEvent) -> TokenCandidate:
    """Normalize a Pump.fun bonding-stream detection into a TokenCandidate."""
    return TokenCandidate(
        mint=event.mint,
        name=event.name,
        symbol=event.symbol,
        source_platform=SourcePlatform.PUMPFUN,
        trade_venue=TradeVenue.PUMPSWAP,
        detection_mode=DetectionMode.BONDING,
        detected_at=event.received_at,
        initial_liquidity_sol=float(event.v_sol_in_bonding_curve or 0.0),
    )


def from_graduation_event(event: GraduationEvent) -> TokenCandidate:
    """Normalize a graduation detection into a TokenCandidate."""
    initial_sol_reserve = float(event.initial_sol_reserve or 0.0)
    return TokenCandidate(
        mint=event.mint,
        source_platform=event.source_platform,
        trade_venue=event.trade_venue,
        detection_mode=event.detection_mode,
        detected_at=event.received_at,
        pool_address=canonical_pool_address(event.raydium_pool),
        initial_liquidity_sol=initial_sol_reserve * 2.0 if initial_sol_reserve > 0 else 0.0,
        initial_pool_sol_reserve=initial_sol_reserve,
        initial_pool_sol_reserve_source=("event" if initial_sol_reserve > 0 else ""),
        initial_pool_sol_reserve_exact=(initial_sol_reserve > 0),
        initial_token_reserve=float(event.initial_token_reserve or 0.0),
        migration_timestamp=float(event.migration_timestamp or 0.0),
    )


def from_raydium_pool_event(event: NewRaydiumPoolEvent) -> TokenCandidate:
    """Normalize an organic Raydium pool creation into a TokenCandidate."""
    pool_program = str(event.pool_program or "raydium_amm_v4")
    return TokenCandidate(
        mint=event.mint,
        source_platform=event.source_platform,
        trade_venue=event.trade_venue,
        detection_mode=event.detection_mode,
        source_detail=(
            "organic_pool_clmm"
            if pool_program == "raydium_clmm"
            else "organic_pool_cpmm"
            if pool_program == "raydium_cpmm"
            else "organic_pool"
        ),
        detected_at=event.timestamp,
        pool_address=canonical_pool_address(event.pool_address),
    )


def from_pumpswap_pool_event(event: NewPumpSwapPoolEvent) -> TokenCandidate:
    """Normalize a direct PumpSwap pool creation into a TokenCandidate."""
    initial_sol_reserve = float(event.initial_sol_reserve or 0.0)
    return TokenCandidate(
        mint=event.mint,
        source_platform=event.source_platform,
        trade_venue=event.trade_venue,
        detection_mode=event.detection_mode,
        detected_at=event.timestamp,
        pool_address=canonical_pool_address(event.pool_address),
        lp_mint=str(event.lp_mint or ""),
        base_mint=str(event.base_mint or event.mint or ""),
        quote_mint=str(event.quote_mint or ""),
        pool_base_token_account=str(event.pool_base_token_account or ""),
        pool_quote_token_account=str(event.pool_quote_token_account or ""),
        token_decimals=event.token_decimals,
        quote_decimals=event.quote_decimals,
        creator=str(event.creator or ""),
        initial_liquidity_sol=initial_sol_reserve * 2.0 if initial_sol_reserve > 0 else 0.0,
        initial_pool_sol_reserve=initial_sol_reserve,
        initial_pool_sol_reserve_source=("event" if initial_sol_reserve > 0 else ""),
        initial_pool_sol_reserve_exact=(initial_sol_reserve > 0),
        initial_token_reserve=float(event.initial_token_reserve or 0.0),
        migration_timestamp=float(event.migration_timestamp or 0.0),
    )
