"""Shared Raydium swap extraction helpers for RPC-fed tape workers."""

from __future__ import annotations

import time
from typing import Any

from src.utils.pumpswap_swap import (
    KNOWN_QUOTE_MINTS,
    extract_account_keys,
    extract_pool_token_balance_rows,
    extract_token_balance_map,
)

USD1_MINT = "USD1ttGY1N17NEEHLmELoaybftRBUSErhqYiQzvEmuB"
RAYDIUM_USDT_MINT = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"
RAYDIUM_KNOWN_QUOTE_MINTS = KNOWN_QUOTE_MINTS | {USD1_MINT, RAYDIUM_USDT_MINT}


def extract_raydium_swap_context_with_reason(
    tx: dict,
    *,
    pool_address: str,
    token_mint: str,
    known_quote_mint: str | None = None,
    known_pool_base_token_account: str | None = None,
    known_pool_quote_token_account: str | None = None,
    fallback_current_token_reserve: float | None = None,
    fallback_current_quote_reserve: float | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    account_keys = extract_account_keys(tx)
    if not account_keys:
        return None, "account_keys_missing"

    balance_map = extract_token_balance_map(tx, account_keys)
    token_balance = balance_map.get(str(known_pool_base_token_account or ""))
    quote_balance = balance_map.get(str(known_pool_quote_token_account or ""))
    if not token_balance or not quote_balance:
        pool_rows = extract_pool_token_balance_rows(
            tx,
            pool_address=pool_address,
            token_mint=token_mint,
            known_quote_mint=known_quote_mint,
        )
        token_balance = token_balance or pool_rows.get("base")
        quote_balance = quote_balance or pool_rows.get("quote")

    if not token_balance and float(fallback_current_token_reserve or 0.0) > 0.0:
        token_balance = {
            "mint": token_mint,
            "pre_amount": 0.0,
            "post_amount": float(fallback_current_token_reserve or 0.0),
            "delta": 0.0,
        }
    if not quote_balance and float(fallback_current_quote_reserve or 0.0) > 0.0:
        quote_balance = {
            "mint": known_quote_mint or "",
            "pre_amount": 0.0,
            "post_amount": float(fallback_current_quote_reserve or 0.0),
            "delta": 0.0,
        }
    if not token_balance or not quote_balance:
        return None, "pool_balance_rows_missing"

    balances = [token_balance, quote_balance]
    quote_balance_row = next(
        (
            row
            for row in balances
            if row.get("mint") == known_quote_mint
            or row.get("mint") in RAYDIUM_KNOWN_QUOTE_MINTS
        ),
        None,
    )
    token_balance_row = next((row for row in balances if row is not quote_balance_row), None)
    if token_balance_row is None or quote_balance_row is None:
        return None, "token_or_quote_balance_missing"

    quote_delta = float(quote_balance_row.get("delta") or 0.0)
    current_quote_reserve = float(quote_balance_row.get("post_amount") or 0.0)
    current_token_reserve = float(token_balance_row.get("post_amount") or 0.0)
    if current_quote_reserve <= 0.0:
        current_quote_reserve = float(fallback_current_quote_reserve or 0.0)
    if current_token_reserve <= 0.0:
        current_token_reserve = float(fallback_current_token_reserve or 0.0)
    if quote_delta == 0.0 or current_quote_reserve <= 0.0 or current_token_reserve <= 0.0:
        return None, "reserve_or_delta_invalid"

    block_time = tx.get("blockTime")
    timestamp = float(block_time) if block_time else time.time()
    return (
        {
            "signer": account_keys[0] if account_keys else "",
            "quote_delta": quote_delta,
            "quote_mint": str(quote_balance_row.get("mint") or known_quote_mint or ""),
            "current_quote_reserve": current_quote_reserve,
            "current_token_reserve": current_token_reserve,
            "timestamp": timestamp,
        },
        None,
    )
