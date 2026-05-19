"""Solana RPC adapter backed by the rotating Helius client."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

from src.infrastructure.helius_client import HeliusClient


def _namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


def _data_slice_payload(data_slice: Any) -> dict | None:
    if data_slice is None:
        return None
    offset = getattr(data_slice, "offset", None)
    length = getattr(data_slice, "length", None)
    if offset is None and isinstance(data_slice, dict):
        offset = data_slice.get("offset")
        length = data_slice.get("length")
    if offset is None or length is None:
        return None
    return {"offset": int(offset), "length": int(length)}


def _decode_default_account_data(result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    value = result.get("value")
    if not isinstance(value, dict):
        return result
    data = value.get("data")
    if (
        isinstance(data, list)
        and len(data) >= 2
        and isinstance(data[0], str)
        and str(data[1]).lower() == "base64"
    ):
        value = dict(value)
        try:
            value["data"] = base64.b64decode(data[0])
        except Exception:
            value["data"] = b""
        result = dict(result)
        result["value"] = value
    return result


class RotatingSolanaRpcClient:
    """Subset of solana-py AsyncClient methods using Helius key rotation."""

    def __init__(self, helius: HeliusClient, *, endpoint_uri: str = "") -> None:
        self._helius = helius
        self._provider = SimpleNamespace(endpoint_uri=endpoint_uri)

    async def rpc_request(self, method: str, params: list | dict | None = None) -> Any:
        return await self._helius.rpc_request(method, params)

    async def get_account_info(
        self,
        pubkey: Any,
        *,
        encoding: str | None = None,
        data_slice: Any = None,
        **_kwargs,
    ):
        config: dict[str, Any] = {}
        if encoding is not None:
            config["encoding"] = encoding
        slice_payload = _data_slice_payload(data_slice)
        if slice_payload is not None:
            config["dataSlice"] = slice_payload
        result = await self._helius.rpc_request("getAccountInfo", [str(pubkey), config])
        if encoding is None:
            result = _decode_default_account_data(result)
        return _namespace(result)

    async def get_multiple_accounts_json_parsed(self, pubkeys: list[Any]):
        result = await self._helius.rpc_request(
            "getMultipleAccounts",
            [[str(pubkey) for pubkey in pubkeys], {"encoding": "jsonParsed"}],
        )
        return _namespace(result)

    async def close(self) -> None:
        return None
