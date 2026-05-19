"""Helpers for extracting fresh PumpSwap migration state from transactions."""

from __future__ import annotations

import base64
import struct
import time
from typing import Any

from solders.pubkey import Pubkey

from src.utils.pumpswap_swap import (
    PUMPSWAP_PROGRAM_ID,
    extract_account_keys,
    extract_token_balance_map,
    instruction_program_id,
    resolve_instruction_accounts,
)

WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT_MINT = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"
KNOWN_QUOTE_MINTS = {WSOL_MINT, USDC_MINT, USDT_MINT}
CREATE_POOL_EVENT_DISC = bytes([180, 135, 211, 12, 6, 106, 139, 254])


def select_token_mint(base_mint: str, quote_mint: str) -> str | None:
    if base_mint in KNOWN_QUOTE_MINTS and quote_mint not in KNOWN_QUOTE_MINTS:
        return quote_mint
    if quote_mint in KNOWN_QUOTE_MINTS and base_mint not in KNOWN_QUOTE_MINTS:
        return base_mint
    if base_mint == quote_mint:
        return base_mint
    base_is_pump = base_mint.lower().endswith("pump")
    quote_is_pump = quote_mint.lower().endswith("pump")
    if base_is_pump ^ quote_is_pump:
        return base_mint if base_is_pump else quote_mint
    return None


def decode_create_pool_event(data: bytes) -> dict[str, Any]:
    offset = 8
    event = {
        "timestamp": struct.unpack_from("<q", data, offset)[0],
    }
    offset += 8
    event["index"] = struct.unpack_from("<H", data, offset)[0]
    offset += 2
    event["creator"] = str(Pubkey.from_bytes(data[offset : offset + 32]))
    offset += 32
    event["base_mint"] = str(Pubkey.from_bytes(data[offset : offset + 32]))
    offset += 32
    event["quote_mint"] = str(Pubkey.from_bytes(data[offset : offset + 32]))
    offset += 32
    event["base_mint_decimals"] = data[offset]
    offset += 1
    event["quote_mint_decimals"] = data[offset]
    offset += 1
    numeric_fields = (
        "base_amount_in",
        "quote_amount_in",
        "pool_base_amount",
        "pool_quote_amount",
        "minimum_liquidity",
        "initial_lp_supply",
        "user_base_amount",
        "user_quote_amount",
        "lp_token_amount_out",
        "user_quote_reserves",
        "user_base_reserves",
        "pool_quote_reserves",
        "pool_base_reserves",
        "lp_mint_supply",
    )
    for field_name in numeric_fields:
        event[field_name] = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
    event["pool"] = str(Pubkey.from_bytes(data[offset : offset + 32]))
    offset += 32
    event["lp_mint"] = str(Pubkey.from_bytes(data[offset : offset + 32]))
    return event


def extract_create_pool_event(logs: list[str]) -> dict[str, Any] | None:
    for log in logs:
        if not isinstance(log, str) or "Program data:" not in log:
            continue
        encoded = log.split("Program data: ", 1)[-1].strip()
        try:
            raw = base64.b64decode(encoded)
        except Exception:
            continue
        if not raw.startswith(CREATE_POOL_EVENT_DISC):
            continue
        try:
            return decode_create_pool_event(raw)
        except Exception:
            return None
    return None


def normalize_quote_reserve(quote_mint: str, reserve_raw: int, decimals: int) -> float:
    if reserve_raw <= 0:
        return 0.0
    if quote_mint == WSOL_MINT:
        return reserve_raw / 1_000_000_000.0
    if decimals < 0:
        return 0.0
    return reserve_raw / float(10**decimals)


def extract_initial_pool_state(event: dict[str, Any] | None, token_mint: str | None) -> dict[str, Any]:
    if not event or not token_mint:
        return {}

    base_mint = str(event.get("base_mint") or "")
    quote_mint = str(event.get("quote_mint") or "")
    base_decimals = int(event.get("base_mint_decimals") or 0)
    quote_decimals = int(event.get("quote_mint_decimals") or 0)
    pool_base_reserves = int(event.get("pool_base_reserves") or 0)
    pool_quote_reserves = int(event.get("pool_quote_reserves") or 0)
    if base_mint == token_mint:
        token_decimals = base_decimals
        token_reserve = pool_base_reserves / float(10**base_decimals) if base_decimals >= 0 else 0.0
        sol_reserve = normalize_quote_reserve(quote_mint, pool_quote_reserves, quote_decimals)
    elif quote_mint == token_mint:
        token_decimals = quote_decimals
        token_reserve = pool_quote_reserves / float(10**quote_decimals) if quote_decimals >= 0 else 0.0
        sol_reserve = normalize_quote_reserve(base_mint, pool_base_reserves, base_decimals)
    else:
        return {}

    return {
        "base_mint": base_mint or None,
        "quote_mint": quote_mint or None,
        "initial_sol_reserve": sol_reserve if sol_reserve > 0 else None,
        "initial_token_reserve": token_reserve if token_reserve > 0 else None,
        "token_decimals": token_decimals,
        "quote_decimals": quote_decimals,
        "migration_timestamp": float(event.get("timestamp") or time.time()),
    }


def extract_initial_pool_state_from_transaction(tx: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(tx, dict):
        return {}
    meta = tx.get("meta") or {}
    logs = meta.get("logMessages") or []
    if not isinstance(logs, list):
        logs = []
    event = extract_create_pool_event(logs)
    if event:
        token_mint = select_token_mint(
            str(event.get("base_mint") or ""),
            str(event.get("quote_mint") or ""),
        )
        extracted = extract_initial_pool_state(event, token_mint)
        if extracted:
            return extracted
    return extract_initial_pool_state_from_instruction_balances(tx)


def extract_initial_pool_state_from_instruction_balances(tx: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(tx, dict):
        return {}

    instruction_state = extract_pumpswap_instruction_state(tx)
    if not instruction_state:
        return {}

    token_mint = str(instruction_state.get("token_mint") or "")
    base_mint = str(instruction_state.get("base_mint") or "")
    quote_mint = str(instruction_state.get("quote_mint") or "")
    pool_base_token_account = str(instruction_state.get("pool_base_token_account") or "")
    pool_quote_token_account = str(instruction_state.get("pool_quote_token_account") or "")
    if not token_mint or not pool_base_token_account or not pool_quote_token_account:
        return {}

    account_keys = extract_account_keys(tx)
    balance_map = extract_token_balance_map(tx, account_keys)
    base_balance = balance_map.get(pool_base_token_account)
    quote_balance = balance_map.get(pool_quote_token_account)
    if not base_balance or not quote_balance:
        return {}

    if str(base_balance.get("mint") or "") == token_mint:
        token_balance = base_balance
        quote_balance_row = quote_balance
    elif str(quote_balance.get("mint") or "") == token_mint:
        token_balance = quote_balance
        quote_balance_row = base_balance
    else:
        return {}

    quote_mint = str(quote_balance_row.get("mint") or quote_mint or "")
    if quote_mint not in KNOWN_QUOTE_MINTS:
        return {}

    token_reserve = float(token_balance.get("post_amount") or 0.0)
    sol_reserve = float(quote_balance_row.get("post_amount") or 0.0)
    if token_reserve <= 0.0 or sol_reserve <= 0.0:
        return {}

    timestamp = tx.get("blockTime")
    migration_timestamp = float(timestamp) if timestamp else time.time()
    token_decimals = int(token_balance.get("decimals") or 0)
    quote_decimals = int(quote_balance_row.get("decimals") or 0)
    return {
        "base_mint": base_mint or None,
        "quote_mint": quote_mint or None,
        "token_mint": token_mint,
        "pool_address": instruction_state.get("pool_address"),
        "creator": instruction_state.get("creator"),
        "lp_mint": instruction_state.get("lp_mint"),
        "pool_base_token_account": pool_base_token_account or None,
        "pool_quote_token_account": pool_quote_token_account or None,
        "initial_sol_reserve": sol_reserve,
        "initial_token_reserve": token_reserve,
        "token_decimals": token_decimals,
        "quote_decimals": quote_decimals,
        "migration_timestamp": migration_timestamp,
    }


def extract_pumpswap_instruction_state(tx: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(tx, dict):
        return {}

    account_keys = extract_account_keys(tx)
    if not account_keys:
        return {}

    instruction = _find_pumpswap_instruction(tx, account_keys)
    if instruction is None:
        return {}

    accounts = resolve_instruction_accounts(instruction, account_keys)
    if len(accounts) <= 10:
        return {}

    pool_address = accounts[0]
    creator = accounts[2]
    base_mint = accounts[3]
    quote_mint = accounts[4]
    lp_mint = accounts[5] if len(accounts) > 5 else None
    pool_base_token_account = accounts[9] if len(accounts) > 9 else None
    pool_quote_token_account = accounts[10] if len(accounts) > 10 else None
    token_mint = select_token_mint(base_mint, quote_mint)
    if not token_mint:
        return {}

    return {
        "pool_address": pool_address,
        "creator": creator,
        "base_mint": base_mint,
        "quote_mint": quote_mint,
        "token_mint": token_mint,
        "lp_mint": lp_mint,
        "pool_base_token_account": pool_base_token_account,
        "pool_quote_token_account": pool_quote_token_account,
    }


def _find_pumpswap_instruction(tx: dict[str, Any], account_keys: list[str]) -> dict[str, Any] | None:
    message = (tx.get("transaction") or {}).get("message") or {}
    for instruction in message.get("instructions") or []:
        if instruction_program_id(instruction, account_keys) == PUMPSWAP_PROGRAM_ID:
            return instruction

    meta = tx.get("meta") or {}
    for block in meta.get("innerInstructions") or []:
        for instruction in block.get("instructions") or []:
            if instruction_program_id(instruction, account_keys) == PUMPSWAP_PROGRAM_ID:
                return instruction
    return None
