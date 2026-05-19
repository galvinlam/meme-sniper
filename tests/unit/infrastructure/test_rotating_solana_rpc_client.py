"""Unit tests for rotating Solana RPC adapter."""

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.infrastructure.rotating_solana_rpc_client import RotatingSolanaRpcClient


@pytest.mark.asyncio
async def test_get_account_info_delegates_to_rotating_helius_rpc():
    helius = SimpleNamespace(
        rpc_request=AsyncMock(
            return_value={
                "value": {
                    "owner": "owner_1",
                    "data": ["AAAA", "base64"],
                }
            }
        )
    )
    client = RotatingSolanaRpcClient(helius, endpoint_uri="https://helius.example")

    response = await client.get_account_info(
        "mint_1",
        encoding="base64",
        data_slice={"offset": 36, "length": 8},
    )

    helius.rpc_request.assert_awaited_once_with(
        "getAccountInfo",
        ["mint_1", {"encoding": "base64", "dataSlice": {"offset": 36, "length": 8}}],
    )
    assert response.value.owner == "owner_1"
    assert response.value.data == ["AAAA", "base64"]


@pytest.mark.asyncio
async def test_get_account_info_without_encoding_decodes_base64_data():
    raw = bytes(range(32))
    helius = SimpleNamespace(
        rpc_request=AsyncMock(
            return_value={
                "value": {
                    "owner": "owner_1",
                    "data": [base64.b64encode(raw).decode(), "base64"],
                }
            }
        )
    )
    client = RotatingSolanaRpcClient(helius)

    response = await client.get_account_info("bonding_curve_pda")

    helius.rpc_request.assert_awaited_once_with("getAccountInfo", ["bonding_curve_pda", {}])
    assert response.value.data == raw


@pytest.mark.asyncio
async def test_get_multiple_accounts_json_parsed_delegates_to_rotating_helius_rpc():
    helius = SimpleNamespace(
        rpc_request=AsyncMock(return_value={"value": [{"pubkey": "account_1"}]})
    )
    client = RotatingSolanaRpcClient(helius)

    response = await client.get_multiple_accounts_json_parsed(["account_1", "account_2"])

    helius.rpc_request.assert_awaited_once_with(
        "getMultipleAccounts",
        [["account_1", "account_2"], {"encoding": "jsonParsed"}],
    )
    assert response.value[0].pubkey == "account_1"
