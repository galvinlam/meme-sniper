import pytest

from src.utils.raydium_swap import extract_raydium_swap_context_with_reason


WSOL_MINT = "So11111111111111111111111111111111111111112"


def _balance(account_index: int, mint: str, owner: str, amount: str, decimals: int = 6):
    return {
        "accountIndex": account_index,
        "mint": mint,
        "owner": owner,
        "uiTokenAmount": {
            "amount": amount,
            "decimals": decimals,
        },
    }


def test_extract_raydium_swap_context_prefers_known_vault_accounts():
    tx = {
        "blockTime": 1_000,
        "transaction": {
            "message": {
                "accountKeys": [
                    "signer",
                    "pool_state",
                    "token_vault",
                    "quote_vault",
                ]
            }
        },
        "meta": {
            "preTokenBalances": [
                _balance(2, "token_mint", "pool_state", "1000000000000"),
                _balance(3, WSOL_MINT, "pool_state", "50000000000", decimals=9),
            ],
            "postTokenBalances": [
                _balance(2, "token_mint", "pool_state", "900000000000"),
                _balance(3, WSOL_MINT, "pool_state", "52000000000", decimals=9),
            ],
        },
    }

    context, reason = extract_raydium_swap_context_with_reason(
        tx,
        pool_address="pool_state",
        token_mint="token_mint",
        known_quote_mint=WSOL_MINT,
        known_pool_base_token_account="token_vault",
        known_pool_quote_token_account="quote_vault",
    )

    assert reason is None
    assert context is not None
    assert context["signer"] == "signer"
    assert context["quote_delta"] == pytest.approx(2.0)
    assert context["quote_mint"] == WSOL_MINT
    assert context["current_quote_reserve"] == pytest.approx(52.0)
    assert context["current_token_reserve"] == pytest.approx(900_000.0)
    assert context["timestamp"] == 1_000.0
