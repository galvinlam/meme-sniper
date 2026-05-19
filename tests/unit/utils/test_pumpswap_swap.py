import struct

import pytest

import src.utils.pumpswap_swap as pumpswap_swap
from src.utils.pumpswap_swap import extract_pumpswap_swap_context_with_reason


def test_extract_pumpswap_swap_context_prefers_known_pool_token_accounts():
    tx = {
        "blockTime": 1710000000,
        "transaction": {
            "message": {
                "accountKeys": [
                    "signer1111111111111111111111111111111111",
                    "some_pool_address",
                    "base_vault_known",
                    "quote_vault_known",
                ],
                "instructions": [],
            }
        },
        "meta": {
            "preTokenBalances": [
                {
                    "accountIndex": 2,
                    "mint": "TokenMint111111111111111111111111111111111",
                    "uiTokenAmount": {"amount": "1000000", "decimals": 6, "uiAmount": 1.0},
                },
                {
                    "accountIndex": 3,
                    "mint": "So11111111111111111111111111111111111111112",
                    "uiTokenAmount": {"amount": "500000000", "decimals": 9, "uiAmount": 0.5},
                },
            ],
            "postTokenBalances": [
                {
                    "accountIndex": 2,
                    "mint": "TokenMint111111111111111111111111111111111",
                    "uiTokenAmount": {"amount": "800000", "decimals": 6, "uiAmount": 0.8},
                },
                {
                    "accountIndex": 3,
                    "mint": "So11111111111111111111111111111111111111112",
                    "uiTokenAmount": {"amount": "700000000", "decimals": 9, "uiAmount": 0.7},
                },
            ],
        },
    }

    context, reason = extract_pumpswap_swap_context_with_reason(
        tx,
        pool_address="some_pool_address",
        token_mint="TokenMint111111111111111111111111111111111",
        known_quote_mint="So11111111111111111111111111111111111111112",
        known_pool_base_token_account="base_vault_known",
        known_pool_quote_token_account="quote_vault_known",
    )

    assert reason is None
    assert context is not None
    assert context["signer"] == "signer1111111111111111111111111111111111"
    assert context["quote_mint"] == "So11111111111111111111111111111111111111112"
    assert context["quote_delta"] == pytest.approx(0.2)
    assert context["current_quote_reserve"] == pytest.approx(0.7)
    assert context["current_token_reserve"] == pytest.approx(0.8)


def test_extract_pumpswap_swap_context_falls_back_to_pool_owner_balance_rows():
    tx = {
        "blockTime": 1710000010,
        "transaction": {
            "message": {
                "accountKeys": [
                    "signer1111111111111111111111111111111111",
                    "pool1111111111111111111111111111111111111",
                ],
                "instructions": [],
            }
        },
        "meta": {
            "preTokenBalances": [
                {
                    "accountIndex": 6,
                    "mint": "TokenMint111111111111111111111111111111111",
                    "owner": "pool1111111111111111111111111111111111111",
                    "uiTokenAmount": {"amount": "1000000", "decimals": 6, "uiAmount": 1.0},
                },
                {
                    "accountIndex": 7,
                    "mint": "So11111111111111111111111111111111111111112",
                    "owner": "pool1111111111111111111111111111111111111",
                    "uiTokenAmount": {"amount": "500000000", "decimals": 9, "uiAmount": 0.5},
                },
            ],
            "postTokenBalances": [
                {
                    "accountIndex": 6,
                    "mint": "TokenMint111111111111111111111111111111111",
                    "owner": "pool1111111111111111111111111111111111111",
                    "uiTokenAmount": {"amount": "800000", "decimals": 6, "uiAmount": 0.8},
                },
                {
                    "accountIndex": 7,
                    "mint": "So11111111111111111111111111111111111111112",
                    "owner": "pool1111111111111111111111111111111111111",
                    "uiTokenAmount": {"amount": "700000000", "decimals": 9, "uiAmount": 0.7},
                },
            ],
        },
    }

    context, reason = extract_pumpswap_swap_context_with_reason(
        tx,
        pool_address="pool1111111111111111111111111111111111111",
        token_mint="TokenMint111111111111111111111111111111111",
        known_quote_mint="So11111111111111111111111111111111111111112",
        known_pool_base_token_account="missing_base_account",
        known_pool_quote_token_account="missing_quote_account",
    )

    assert reason is None
    assert context is not None
    assert context["quote_delta"] == pytest.approx(0.2)
    assert context["current_quote_reserve"] == pytest.approx(0.7)
    assert context["current_token_reserve"] == pytest.approx(0.8)


def test_extract_pumpswap_swap_context_falls_back_to_token_transfer_instructions(monkeypatch):
    monkeypatch.setattr(
        pumpswap_swap,
        "decode_base58_payload",
        lambda _value: bytes([12]) + struct.pack("<Q", 200_000_000) + bytes([9]),
    )

    tx = {
        "blockTime": 1710000020,
        "transaction": {
            "message": {
                "accountKeys": [
                    "signer1111111111111111111111111111111111",
                    "pool1111111111111111111111111111111111111",
                    "base_vault_known",
                    "quote_vault_known",
                    "mint1111111111111111111111111111111111111",
                    "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
                ],
                "instructions": [],
            }
        },
        "meta": {
            "preTokenBalances": [],
            "postTokenBalances": [],
            "innerInstructions": [
                {
                    "instructions": [
                        {
                            "programIdIndex": 5,
                            "accounts": [0, 4, 3, 1],
                            "data": "ignored-by-monkeypatch",
                        }
                    ]
                }
            ],
        },
    }

    context, reason = extract_pumpswap_swap_context_with_reason(
        tx,
        pool_address="pool1111111111111111111111111111111111111",
        token_mint="TokenMint111111111111111111111111111111111",
        known_quote_mint="So11111111111111111111111111111111111111112",
        known_pool_base_token_account="base_vault_known",
        known_pool_quote_token_account="quote_vault_known",
        fallback_current_token_reserve=0.8,
        fallback_current_quote_reserve=0.7,
    )

    assert reason is None
    assert context is not None
    assert context["quote_delta"] == pytest.approx(0.2)
    assert context["current_quote_reserve"] == pytest.approx(0.7)
    assert context["current_token_reserve"] == pytest.approx(0.8)
