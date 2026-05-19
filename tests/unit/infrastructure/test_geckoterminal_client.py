"""Tests for GeckoTerminal client."""

import sys
from types import SimpleNamespace

import pytest
from unittest.mock import AsyncMock

from aioresponses import aioresponses

import src.infrastructure.geckoterminal_client as gecko_module
from src.infrastructure.geckoterminal_client import (
    GeckoTerminalClient,
    GeckoTerminalRateLimitError,
)


@pytest.fixture
def mock_config():
    config = AsyncMock()

    async def get_value(key, default=None):
        if key == "geckoterminal_network":
            return "solana"
        if key == "geckoterminal_base_url":
            return None
        return default

    config.get = AsyncMock(side_effect=get_value)
    return config


class TestBatchGetTokenData:
    @pytest.mark.asyncio
    async def test_defaults_target_headroom_under_provider_limit(self, mock_config):
        client = GeckoTerminalClient(config=mock_config)

        assert client.BATCH_SIZE == 30
        assert client._rate_limiter.rpm == 12
        assert client._min_interval_seconds == 6.0

        await client.close()

    @pytest.mark.asyncio
    async def test_uses_proxy_connector_when_proxy_url_configured(self, mock_config, monkeypatch):
        captured = {}

        class FakeSession:
            def __init__(self, **kwargs):
                self.closed = False
                self.kwargs = kwargs

            async def close(self):
                self.closed = True

        def fake_from_url(url):
            captured["proxy_url"] = url
            return "proxy-connector"

        monkeypatch.setitem(
            sys.modules,
            "aiohttp_socks",
            SimpleNamespace(ProxyConnector=SimpleNamespace(from_url=staticmethod(fake_from_url))),
        )
        monkeypatch.setattr(gecko_module.aiohttp, "ClientSession", FakeSession)

        client = GeckoTerminalClient(config=mock_config, proxy_url="socks5://127.0.0.1:1080")
        session = await client._get_session()

        assert captured["proxy_url"] == "socks5://127.0.0.1:1080"
        assert session.kwargs["connector"] == "proxy-connector"
        await client.close()

    @pytest.mark.asyncio
    async def test_parses_token_multi_response(self, mock_config):
        client = GeckoTerminalClient(config=mock_config)
        payload = {
            "data": [
                {
                    "id": "token_solana_mint1",
                    "type": "token",
                    "attributes": {
                        "address": "mint1",
                        "name": "Hormuz Reserve Protocol",
                        "symbol": "HRP",
                        "total_reserve_in_usd": "12345.6",
                    },
                    "relationships": {
                        "top_pools": {
                            "data": [{"id": "pool_solana_pool1", "type": "pool"}]
                        }
                    },
                }
            ],
            "included": [
                {
                    "id": "pool_solana_pool1",
                    "type": "pool",
                    "attributes": {
                        "address": "pool1",
                        "reserve_in_usd": "23456.7",
                        "price_change_percentage": {"m5": "12.5", "m15": "18.0"},
                        "volume_usd": {"m5": "9876.5", "m15": "24000.0", "m30": "42000.0"},
                        "transactions": {"m5": {"buys": "11", "sells": "4", "buyers": "8", "sellers": "3"}},
                    },
                }
            ],
        }
        with aioresponses() as m:
            m.get(
                "https://api.geckoterminal.com/api/v2/networks/solana/tokens/multi/mint1?include=top_pools",
                payload=payload,
            )
            result = await client.batch_get_token_data(["mint1"])
            assert result["mint1"]["liq_known"] is True
            assert result["mint1"]["token_name"] == "Hormuz Reserve Protocol"
            assert result["mint1"]["token_symbol"] == "HRP"
            assert result["mint1"]["liq_usd"] == 23456.7
            assert result["mint1"]["price_change_m5"] == 12.5
            assert result["mint1"]["price_change_m15"] == 18.0
            assert result["mint1"]["volume_m5"] == 9876.5
            assert result["mint1"]["volume_m15"] == 24000.0
            assert result["mint1"]["volume_m30"] == 42000.0
            assert result["mint1"]["m5_buys"] == 11
            assert result["mint1"]["m5_sells"] == 4
            assert result["mint1"]["m5_buyers"] == 8
            assert result["mint1"]["m5_sellers"] == 3
            assert result["mint1"]["pairs"][0]["pairAddress"] == "pool1"
        await client.close()

    @pytest.mark.asyncio
    async def test_rate_limit_is_not_retried(self, mock_config):
        client = GeckoTerminalClient(config=mock_config)

        with aioresponses() as m:
            m.get(
                "https://api.geckoterminal.com/api/v2/networks/solana/tokens/multi/mint1?include=top_pools",
                status=429,
                body='{"status":{"error_code":429,"error_message":"rate limited"}}',
            )
            with pytest.raises(GeckoTerminalRateLimitError):
                await client.batch_get_token_data(["mint1"])

            assert len(m.requests) == 1
        await client.close()

    @pytest.mark.asyncio
    async def test_uses_30_address_multi_batches(self, mock_config):
        client = GeckoTerminalClient(config=mock_config)
        mints = [f"mint{i}" for i in range(31)]
        seen_chunks: list[list[str]] = []

        async def fake_make_request(path, params=None):
            suffix = path.rsplit("/", 1)[-1]
            chunk = suffix.split(",")
            seen_chunks.append(chunk)
            return {"data": [], "included": []}

        client._make_request = AsyncMock(side_effect=fake_make_request)

        await client.batch_get_token_data(mints)

        assert len(seen_chunks) == 2
        assert len(seen_chunks[0]) == 30
        assert len(seen_chunks[1]) == 1
        await client.close()
