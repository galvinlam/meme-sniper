"""Helpers for decoding PumpSwap pool accounts."""

from __future__ import annotations

import base64
import struct
from typing import Any

from solders.pubkey import Pubkey

PUMPSWAP_PROGRAM_ID = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"
PUMPSWAP_POOL_DISCRIMINATOR = bytes([241, 154, 109, 4, 17, 177, 109, 188])


def decode_pumpswap_pool_account_bytes(data: bytes) -> dict[str, Any] | None:
    """Decode the canonical PumpSwap `Pool` account layout from the official IDL."""
    if len(data) < 8 or data[:8] != PUMPSWAP_POOL_DISCRIMINATOR:
        return None

    offset = 8
    pool_bump = data[offset]
    offset += 1
    index = struct.unpack_from("<H", data, offset)[0]
    offset += 2

    def read_pubkey() -> str:
        nonlocal offset
        value = str(Pubkey.from_bytes(data[offset : offset + 32]))
        offset += 32
        return value

    creator = read_pubkey()
    base_mint = read_pubkey()
    quote_mint = read_pubkey()
    lp_mint = read_pubkey()
    pool_base_token_account = read_pubkey()
    pool_quote_token_account = read_pubkey()
    lp_supply = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    coin_creator = read_pubkey()
    is_mayhem_mode = bool(data[offset])
    offset += 1
    is_cashback_coin = bool(data[offset])

    return {
        "pool_bump": pool_bump,
        "index": index,
        "creator": creator,
        "base_mint": base_mint,
        "quote_mint": quote_mint,
        "lp_mint": lp_mint,
        "pool_base_token_account": pool_base_token_account,
        "pool_quote_token_account": pool_quote_token_account,
        "lp_supply": lp_supply,
        "coin_creator": coin_creator,
        "is_mayhem_mode": is_mayhem_mode,
        "is_cashback_coin": is_cashback_coin,
    }


def decode_pumpswap_pool_account_response(account_value: Any) -> dict[str, Any] | None:
    """Decode a PumpSwap pool account from an RPC getAccountInfo response value."""
    if account_value is None:
        return None

    owner = getattr(account_value, "owner", None)
    if owner is not None and str(owner) != PUMPSWAP_PROGRAM_ID:
        return None

    raw = getattr(account_value, "data", None)
    if raw is None:
        return None

    if isinstance(raw, bytes):
        decoded = raw
    else:
        if isinstance(raw, (list, tuple)):
            encoded = raw[0]
        else:
            encoded = raw

        if isinstance(encoded, bytes):
            decoded = encoded
        elif isinstance(encoded, str):
            try:
                decoded = base64.b64decode(encoded)
            except Exception:
                return None
        else:
            return None

    return decode_pumpswap_pool_account_bytes(decoded)
