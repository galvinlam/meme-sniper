"""Shared PumpSwap swap extraction helpers for RPC-fed workers."""

from __future__ import annotations

import struct
import time
from typing import Any

PUMPSWAP_PROGRAM_ID = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"
SPL_TOKEN_PROGRAM_ID = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT_MINT = "Es9vMFrzaCERh3uH6b68A2YjS5nCTpuj949iFDUFxu3"
KNOWN_QUOTE_MINTS = {WSOL_MINT, USDC_MINT, USDT_MINT}
BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
BASE58_INDEX = {char: index for index, char in enumerate(BASE58_ALPHABET)}


def extract_pumpswap_swap_context(
    tx: dict,
    *,
    pool_address: str,
    token_mint: str,
    known_quote_mint: str | None = None,
    known_pool_base_token_account: str | None = None,
    known_pool_quote_token_account: str | None = None,
    fallback_current_token_reserve: float | None = None,
    fallback_current_quote_reserve: float | None = None,
) -> dict[str, Any] | None:
    context, _reason = extract_pumpswap_swap_context_with_reason(
        tx,
        pool_address=pool_address,
        token_mint=token_mint,
        known_quote_mint=known_quote_mint,
        known_pool_base_token_account=known_pool_base_token_account,
        known_pool_quote_token_account=known_pool_quote_token_account,
        fallback_current_token_reserve=fallback_current_token_reserve,
        fallback_current_quote_reserve=fallback_current_quote_reserve,
    )
    return context


def extract_pumpswap_swap_context_with_reason(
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
    """Extract a normalized PumpSwap swap context from a transaction payload."""
    account_keys = extract_account_keys(tx)
    if not account_keys:
        return None, "account_keys_missing"

    base_token_account = str(known_pool_base_token_account or "")
    quote_token_account = str(known_pool_quote_token_account or "")
    if not base_token_account or not quote_token_account:
        base_token_account, quote_token_account = find_pool_token_accounts(tx, pool_address)
    if not base_token_account or not quote_token_account:
        return None, "pool_token_accounts_missing"

    balance_map = extract_token_balance_map(tx, account_keys)
    base_balance = balance_map.get(base_token_account)
    quote_balance = balance_map.get(quote_token_account)
    transfer_fallback = extract_transfer_fallback(
        tx,
        account_keys=account_keys,
        base_token_account=base_token_account,
        quote_token_account=quote_token_account,
    )
    if not base_balance or not quote_balance:
        pool_rows = extract_pool_token_balance_rows(
            tx,
            pool_address=pool_address,
            token_mint=token_mint,
            known_quote_mint=known_quote_mint,
        )
        base_balance = base_balance or pool_rows.get("base")
        quote_balance = quote_balance or pool_rows.get("quote")
    if not base_balance and (
        transfer_fallback.get("base_delta") is not None
        or float(fallback_current_token_reserve or 0.0) > 0.0
    ):
        base_balance = {
            "mint": token_mint,
            "pre_amount": 0.0,
            "post_amount": float(fallback_current_token_reserve or 0.0),
            "delta": float(transfer_fallback.get("base_delta") or 0.0),
        }
    if not quote_balance and (
        transfer_fallback.get("quote_delta") is not None
        or float(fallback_current_quote_reserve or 0.0) > 0.0
    ):
        quote_balance = {
            "mint": known_quote_mint or transfer_fallback.get("quote_mint") or "",
            "pre_amount": 0.0,
            "post_amount": float(fallback_current_quote_reserve or 0.0),
            "delta": float(transfer_fallback.get("quote_delta") or 0.0),
        }
    if not base_balance or not quote_balance:
        return None, "pool_balance_rows_missing"

    balances = [base_balance, quote_balance]
    token_balance = next((row for row in balances if row.get("mint") == token_mint), None)
    quote_balance_row = next(
        (
            row
            for row in balances
            if row.get("mint") == known_quote_mint
            or row.get("mint") in KNOWN_QUOTE_MINTS
        ),
        None,
    )
    if token_balance is None:
        token_balance = next((row for row in balances if row is not quote_balance_row), None)
    if quote_balance_row is None:
        quote_balance_row = next((row for row in balances if row is not token_balance), None)
    if token_balance is None or quote_balance_row is None:
        return None, "token_or_quote_balance_missing"

    quote_delta = float(quote_balance_row.get("delta") or 0.0)
    if quote_delta == 0.0 and transfer_fallback.get("quote_delta") is not None:
        quote_delta = float(transfer_fallback.get("quote_delta") or 0.0)
    current_quote_reserve = float(quote_balance_row.get("post_amount") or 0.0)
    if current_quote_reserve <= 0.0:
        current_quote_reserve = float(fallback_current_quote_reserve or 0.0)
    current_token_reserve = float(token_balance.get("post_amount") or 0.0)
    if current_token_reserve <= 0.0:
        current_token_reserve = float(fallback_current_token_reserve or 0.0)
    if quote_delta == 0.0 or current_quote_reserve <= 0.0 or current_token_reserve <= 0.0:
        return None, "reserve_or_delta_invalid"

    signer = account_keys[0] if account_keys else ""
    block_time = tx.get("blockTime")
    timestamp = float(block_time) if block_time else time.time()
    return (
        {
            "signer": signer,
            "quote_delta": quote_delta,
            "quote_mint": str(quote_balance_row.get("mint") or ""),
            "current_quote_reserve": current_quote_reserve,
            "current_token_reserve": current_token_reserve,
            "timestamp": timestamp,
        },
        None,
    )


def find_pool_token_accounts(tx: dict, pool_address: str) -> tuple[str | None, str | None]:
    transaction = tx.get("transaction") or {}
    message = transaction.get("message") or {}
    instructions = message.get("instructions") or []
    account_keys = extract_account_keys(tx)
    for instruction in instructions:
        accounts = pool_token_accounts_from_instruction(instruction, account_keys, pool_address)
        if accounts is not None:
            return accounts
    meta = tx.get("meta") or {}
    for block in meta.get("innerInstructions") or []:
        for instruction in block.get("instructions") or []:
            accounts = pool_token_accounts_from_instruction(instruction, account_keys, pool_address)
            if accounts is not None:
                return accounts
    return None, None


def extract_transfer_fallback(
    tx: dict,
    *,
    account_keys: list[str],
    base_token_account: str,
    quote_token_account: str,
) -> dict[str, Any]:
    base_delta_raw = 0
    quote_delta_raw = 0
    base_decimals: int | None = None
    quote_decimals: int | None = None

    for instruction in iter_token_instructions(tx, account_keys):
        parsed = decode_token_transfer_instruction(instruction, account_keys)
        if parsed is None:
            continue
        source = str(parsed.get("source") or "")
        destination = str(parsed.get("destination") or "")
        amount_raw = int(parsed.get("amount_raw") or 0)
        decimals = parsed.get("decimals")
        if source == base_token_account:
            base_delta_raw -= amount_raw
            if decimals is not None:
                base_decimals = int(decimals)
        if destination == base_token_account:
            base_delta_raw += amount_raw
            if decimals is not None:
                base_decimals = int(decimals)
        if source == quote_token_account:
            quote_delta_raw -= amount_raw
            if decimals is not None:
                quote_decimals = int(decimals)
        if destination == quote_token_account:
            quote_delta_raw += amount_raw
            if decimals is not None:
                quote_decimals = int(decimals)

    result: dict[str, Any] = {}
    if base_delta_raw != 0:
        result["base_delta"] = normalize_raw_amount(base_delta_raw, base_decimals)
    if quote_delta_raw != 0:
        result["quote_delta"] = normalize_raw_amount(quote_delta_raw, quote_decimals)
    return result


def pool_token_accounts_from_instruction(
    instruction: dict,
    account_keys: list[str],
    pool_address: str,
) -> tuple[str, str] | None:
    if instruction_program_id(instruction, account_keys) != PUMPSWAP_PROGRAM_ID:
        return None
    accounts = resolve_instruction_accounts(instruction, account_keys)
    if len(accounts) <= 10 or accounts[0] != pool_address:
        return None
    return accounts[9], accounts[10]


def instruction_program_id(instruction: dict, account_keys: list[str]) -> str | None:
    if not isinstance(instruction, dict):
        return None
    program_id = instruction.get("programId")
    if isinstance(program_id, str):
        return program_id
    if isinstance(program_id, dict):
        pubkey = program_id.get("pubkey") or program_id.get("toString")
        if isinstance(pubkey, str):
            return pubkey
    program_id_index = instruction.get("programIdIndex")
    if isinstance(program_id_index, int) and 0 <= program_id_index < len(account_keys):
        return account_keys[program_id_index]
    return None


def iter_token_instructions(tx: dict, account_keys: list[str]) -> list[dict]:
    instructions: list[dict] = []
    message = (tx.get("transaction") or {}).get("message") or {}
    for instruction in message.get("instructions") or []:
        if instruction_program_id(instruction, account_keys) == SPL_TOKEN_PROGRAM_ID:
            instructions.append(instruction)
    meta = tx.get("meta") or {}
    for block in meta.get("innerInstructions") or []:
        for instruction in block.get("instructions") or []:
            if instruction_program_id(instruction, account_keys) == SPL_TOKEN_PROGRAM_ID:
                instructions.append(instruction)
    return instructions


def decode_token_transfer_instruction(
    instruction: dict,
    account_keys: list[str],
) -> dict[str, Any] | None:
    accounts = resolve_instruction_accounts(instruction, account_keys)
    if not accounts:
        return None
    data = decode_base58_payload(str(instruction.get("data") or ""))
    if not data:
        return None
    tag = data[0]
    if tag == 3 and len(data) >= 9:
        if len(accounts) < 2:
            return None
        amount_raw = struct.unpack_from("<Q", data, 1)[0]
        return {
            "source": accounts[0],
            "destination": accounts[1],
            "amount_raw": amount_raw,
            "decimals": None,
        }
    if tag == 12 and len(data) >= 10:
        if len(accounts) < 3:
            return None
        amount_raw = struct.unpack_from("<Q", data, 1)[0]
        decimals = int(data[9])
        return {
            "source": accounts[0],
            "destination": accounts[2],
            "amount_raw": amount_raw,
            "decimals": decimals,
        }
    return None


def extract_account_keys(tx: dict) -> list[str]:
    tx_data = tx.get("transaction") or {}
    message = tx_data.get("message") or {}
    keys = message.get("accountKeys") or tx_data.get("accountKeys") or []
    resolved = [value for key in keys if (value := account_key_to_str(key))]
    meta = tx.get("meta") or {}
    loaded = meta.get("loadedAddresses") or {}
    resolved.extend(
        [value for key in loaded.get("writable") or [] if (value := account_key_to_str(key))]
    )
    resolved.extend(
        [value for key in loaded.get("readonly") or [] if (value := account_key_to_str(key))]
    )
    return resolved


def resolve_instruction_accounts(instruction: dict, account_keys: list[str]) -> list[str]:
    raw_accounts = instruction.get("accounts") or []
    resolved: list[str] = []
    for account in raw_accounts:
        if isinstance(account, int) and 0 <= account < len(account_keys):
            resolved.append(account_keys[account])
        elif isinstance(account, str):
            resolved.append(account)
    return resolved


def account_key_to_str(key: Any) -> str | None:
    if isinstance(key, str):
        return key
    if isinstance(key, dict):
        pubkey = key.get("pubkey")
        if isinstance(pubkey, str):
            return pubkey
    return None


def decode_base58_payload(value: str) -> bytes:
    if not value:
        return b""
    number = 0
    for char in value:
        digit = BASE58_INDEX.get(char)
        if digit is None:
            return b""
        number = number * 58 + digit
    decoded = bytearray()
    while number > 0:
        number, remainder = divmod(number, 256)
        decoded.append(remainder)
    decoded.reverse()
    leading_zeroes = len(value) - len(value.lstrip("1"))
    if leading_zeroes:
        decoded = bytearray(b"\x00" * leading_zeroes) + decoded
    return bytes(decoded)


def normalize_raw_amount(amount_raw: int, decimals: int | None) -> float:
    if decimals is None:
        return float(amount_raw)
    try:
        return float(amount_raw) / float(10**int(decimals))
    except Exception:
        return float(amount_raw)


def extract_token_balance_map(tx: dict, account_keys: list[str]) -> dict[str, dict[str, Any]]:
    meta = tx.get("meta") or {}
    pre = meta.get("preTokenBalances") or []
    post = meta.get("postTokenBalances") or []
    balances: dict[str, dict[str, Any]] = {}

    for row in pre:
        account = token_balance_account(row, account_keys)
        if not account:
            continue
        balances.setdefault(
            account,
            {
                "mint": row.get("mint"),
                "pre_amount": 0.0,
                "post_amount": 0.0,
                "delta": 0.0,
                "decimals": int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0),
            },
        )
        balances[account]["pre_amount"] = ui_token_amount(row)
        balances[account]["decimals"] = int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0)

    for row in post:
        account = token_balance_account(row, account_keys)
        if not account:
            continue
        balances.setdefault(
            account,
            {
                "mint": row.get("mint"),
                "pre_amount": 0.0,
                "post_amount": 0.0,
                "delta": 0.0,
                "decimals": int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0),
            },
        )
        balances[account]["post_amount"] = ui_token_amount(row)
        balances[account]["mint"] = row.get("mint") or balances[account]["mint"]
        balances[account]["decimals"] = int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0)

    for payload in balances.values():
        payload["delta"] = float(payload["post_amount"]) - float(payload["pre_amount"])

    return balances


def extract_pool_token_balance_rows(
    tx: dict,
    *,
    pool_address: str,
    token_mint: str,
    known_quote_mint: str | None = None,
) -> dict[str, dict[str, Any]]:
    meta = tx.get("meta") or {}
    pre_rows = meta.get("preTokenBalances") or []
    post_rows = meta.get("postTokenBalances") or []
    by_mint: dict[str, dict[str, Any]] = {}

    for row in pre_rows:
        if str(row.get("owner") or "") != pool_address:
            continue
        mint = str(row.get("mint") or "")
        payload = by_mint.setdefault(
            mint,
            {
                "mint": mint,
                "pre_amount": 0.0,
                "post_amount": 0.0,
                "delta": 0.0,
                "decimals": int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0),
            },
        )
        payload["pre_amount"] = ui_token_amount(row)
        payload["decimals"] = int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0)

    for row in post_rows:
        if str(row.get("owner") or "") != pool_address:
            continue
        mint = str(row.get("mint") or "")
        payload = by_mint.setdefault(
            mint,
            {
                "mint": mint,
                "pre_amount": 0.0,
                "post_amount": 0.0,
                "delta": 0.0,
                "decimals": int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0),
            },
        )
        payload["post_amount"] = ui_token_amount(row)
        payload["decimals"] = int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0)

    for payload in by_mint.values():
        payload["delta"] = float(payload["post_amount"]) - float(payload["pre_amount"])

    token_balance = by_mint.get(token_mint)
    quote_balance = None
    if known_quote_mint:
        quote_balance = by_mint.get(known_quote_mint)
    if quote_balance is None:
        for mint in KNOWN_QUOTE_MINTS:
            if mint == token_mint:
                continue
            quote_balance = by_mint.get(mint)
            if quote_balance is not None:
                break
    if token_balance is None and len(by_mint) == 2 and quote_balance is not None:
        token_balance = next((row for mint, row in by_mint.items() if mint != quote_balance.get("mint")), None)
    if quote_balance is None and len(by_mint) == 2 and token_balance is not None:
        quote_balance = next((row for mint, row in by_mint.items() if mint != token_balance.get("mint")), None)

    return {"base": token_balance or {}, "quote": quote_balance or {}}


def token_balance_account(row: dict, account_keys: list[str]) -> str | None:
    index = row.get("accountIndex")
    if isinstance(index, int) and 0 <= index < len(account_keys):
        return account_keys[index]
    return None


def ui_token_amount(row: dict) -> float:
    ui_amount = (row.get("uiTokenAmount") or {}).get("uiAmount")
    if isinstance(ui_amount, (int, float)):
        return float(ui_amount)
    amount = (row.get("uiTokenAmount") or {}).get("amount")
    decimals = int(((row.get("uiTokenAmount") or {}).get("decimals")) or 0)
    if amount is None:
        return 0.0
    try:
        return float(amount) / float(10**decimals)
    except Exception:
        return 0.0
