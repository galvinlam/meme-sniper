"""Unit tests for Helius client."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import aiohttp
from aioresponses import aioresponses

from src.infrastructure.helius_client import (
    HeliusClient,
    HeliusError,
    HeliusRateLimitError,
)


@pytest.fixture
def mock_config():
    """Mock ConfigManager with required settings."""
    config = AsyncMock()
    config.get.side_effect = lambda key: {
        "helius_base_url": "https://mainnet.helius-rpc.com",
        "helius_api_key": "test_api_key_123",
    }.get(key)
    return config


@pytest.fixture
def helius_client(mock_config):
    """Create a Helius client with mocked config."""
    return HeliusClient(config_manager=mock_config)


class TestHeliusClient:
    """Tests for HeliusClient."""
    
    @pytest.mark.asyncio
    async def test_get_asset_returns_result_field(self, helius_client, mock_config):
        """Test that get_asset returns the 'result' field from mocked RPC response."""
        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "id": "test_mint_123",
                "content": {
                    "json_uri": "https://ipfs.io/ipfs/test",
                    "links": {
                        "twitter": "https://twitter.com/test",
                        "telegram": "https://t.me/test",
                        "website": "https://test.com",
                    },
                },
                "authorities": [],
            },
        }
        
        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                payload=mock_response,
                status=200,
            )
            
            result = await helius_client.get_asset("test_mint_123")
            
            assert result == mock_response["result"]
            assert result["content"]["json_uri"] == "https://ipfs.io/ipfs/test"
    
    @pytest.mark.asyncio
    async def test_get_asset_extracts_social_links(self, helius_client, mock_config):
        """Test that get_asset extracts social links correctly."""
        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "id": "test_mint_123",
                "content": {
                    "json_uri": "ipfs://QmTest",
                    "links": {
                        "twitter": "https://twitter.com/test_token",
                        "telegram": "https://t.me/test_token",
                        "website": "https://testtoken.com",
                    },
                },
            },
        }
        
        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                payload=mock_response,
                status=200,
            )
            
            result = await helius_client.get_asset("test_mint_123")
            
            links = result["content"]["links"]
            assert links["twitter"] == "https://twitter.com/test_token"
            assert links["telegram"] == "https://t.me/test_token"
            assert links["website"] == "https://testtoken.com"
    
    @pytest.mark.asyncio
    async def test_get_asset_returns_json_uri(self, helius_client, mock_config):
        """Test that get_asset returns the content.json_uri field."""
        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "content": {
                    "json_uri": "https://arweave.net/test_metadata.json",
                    "links": {},
                },
            },
        }
        
        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                payload=mock_response,
                status=200,
            )
            
            result = await helius_client.get_asset("test_mint_123")
            
            assert result["content"]["json_uri"] == "https://arweave.net/test_metadata.json"
    
    @pytest.mark.asyncio
    async def test_get_asset_429_raises_rate_limit_error(self, helius_client, mock_config):
        """Test that 429 response logs warning and raises HeliusRateLimitError."""
        
        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                body="Rate limit exceeded",
                status=429,
            )
            
            with pytest.raises(HeliusRateLimitError):
                await helius_client.get_asset("test_mint_123")

    @pytest.mark.asyncio
    async def test_get_asset_rotates_to_next_key_when_first_key_is_locally_rate_limited(self):
        config = AsyncMock()
        config.get.side_effect = lambda key: {
            "helius_base_url": "https://mainnet.helius-rpc.com",
            "helius_api_key": None,
            "helius_api_keys": "key_a,key_b",
        }.get(key)
        client = HeliusClient(config_manager=config)
        client._get_helius_rate_limiter("key_a", 0)._tokens = 0.0

        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"id": "test_mint_123"},
        }

        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=key_b",
                payload=mock_response,
                status=200,
            )

            result = await client.get_asset("test_mint_123")

        assert result == mock_response["result"]

    @pytest.mark.asyncio
    async def test_get_asset_rotates_helius_key_after_401_invalid_key(self):
        config = AsyncMock()
        config.get.side_effect = lambda key: {
            "helius_base_url": "https://mainnet.helius-rpc.com",
            "helius_api_key": None,
            "helius_api_keys": "key_a,key_b",
        }.get(key)
        client = HeliusClient(config_manager=config)

        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"id": "test_mint_123"},
        }

        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=key_a",
                body='{"jsonrpc":"2.0","error":{"code":-32401,"message":"Invalid API key"}}',
                status=401,
            )
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=key_b",
                payload=mock_response,
                status=200,
            )

            result = await client.get_asset("test_mint_123")

        assert result == mock_response["result"]

    @pytest.mark.asyncio
    async def test_get_asset_rotates_helius_key_after_429(self):
        config = AsyncMock()
        config.get.side_effect = lambda key: {
            "helius_base_url": "https://mainnet.helius-rpc.com",
            "helius_api_key": None,
            "helius_api_keys": "key_a,key_b",
        }.get(key)
        client = HeliusClient(config_manager=config)
        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"id": "test_mint_123"},
        }

        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=key_a",
                body="Rate limit exceeded",
                status=429,
                headers={"Retry-After": "30"},
            )
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=key_b",
                payload=mock_response,
                status=200,
            )

            result = await client.get_asset("test_mint_123")

        assert result == mock_response["result"]

    @pytest.mark.asyncio
    async def test_rpc_request_rotates_helius_key_after_429(self):
        config = AsyncMock()
        config.get.side_effect = lambda key: {
            "helius_base_url": "https://mainnet.helius-rpc.com",
            "helius_api_key": None,
            "helius_api_keys": "key_a,key_b",
        }.get(key)
        client = HeliusClient(config_manager=config)
        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"value": {"owner": "owner_1"}},
        }

        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=key_a",
                body="Rate limit exceeded",
                status=429,
                headers={"Retry-After": "30"},
            )
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=key_b",
                payload=mock_response,
                status=200,
            )

            result = await client.rpc_request(
                "getAccountInfo",
                ["account_1", {"encoding": "base64"}],
            )

        assert result == mock_response["result"]

    @pytest.mark.asyncio
    async def test_get_transaction_does_not_rotate_helius_key_after_429(self):
        config = AsyncMock()
        config.get.side_effect = lambda key: {
            "helius_base_url": "https://mainnet.helius-rpc.com",
            "helius_api_key": None,
            "helius_api_keys": "key_a,key_b",
        }.get(key)
        client = HeliusClient(config_manager=config)
        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=key_a",
                body="Rate limit exceeded",
                status=429,
                headers={"Retry-After": "30"},
            )

            with pytest.raises(HeliusError):
                await client.get_transaction("test_signature_123")

    @pytest.mark.asyncio
    async def test_get_transaction_does_not_fan_out_across_keys_after_429(self):
        config = AsyncMock()
        config.get.side_effect = lambda key: {
            "helius_base_url": "https://mainnet.helius-rpc.com",
            "helius_api_key": None,
            "helius_api_keys": "key_a,key_b,key_c",
        }.get(key)
        client = HeliusClient(config_manager=config)
        client._make_request_to_url = AsyncMock(
            side_effect=HeliusRateLimitError("max usage reached")
        )

        with pytest.raises(HeliusError):
            await client.get_transaction("test_signature_123")

        assert client._make_request_to_url.await_count == 1

    @pytest.mark.asyncio
    async def test_get_asset_triton_fallback_does_not_append_helius_api_key(self, mock_config):
        client = HeliusClient(
            config_manager=mock_config,
            triton_rpc_http="https://triton.rpc.example",
        )
        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"id": "test_mint_123"},
        }

        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                body="Helius unavailable",
                status=500,
            )
            m.post(
                "https://triton.rpc.example",
                payload=mock_response,
                status=200,
            )

            result = await client.get_asset("test_mint_123")

        assert result == mock_response["result"]
    
    @pytest.mark.asyncio
    async def test_get_asset_non_200_raises_helius_error(self, helius_client, mock_config):
        """Test that non-200 response logs error and raises HeliusError."""
        
        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                body="Internal Server Error",
                status=500,
            )
            
            with pytest.raises(HeliusError):
                await helius_client.get_asset("test_mint_123")
    
    @pytest.mark.asyncio
    async def test_network_error_raises_exception(self, helius_client, mock_config):
        """Test that network error raises an exception."""
        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                exception=aiohttp.ClientError("Connection refused"),
            )
            
            with pytest.raises(Exception):
                await helius_client.get_asset("test_mint_123")
    
    @pytest.mark.asyncio
    async def test_get_token_accounts_removed(self, helius_client):
        """get_token_accounts was a stub and has been removed."""
        assert not hasattr(helius_client, "get_token_accounts"), \
            "get_token_accounts stub should have been removed"
    
    @pytest.mark.asyncio
    async def test_get_transaction_returns_result_field(self, helius_client):
        """Test that get_transaction returns the 'result' field from RPC response."""
        mock_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "signature": "test_signature_123",
                "slot": 12345678,
                "transaction": {
                    "message": {
                        "accountKeys": ["key1", "key2", "key3"],
                    }
                },
            },
        }
        
        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                payload=mock_response,
                status=200,
            )
            
            result = await helius_client.get_transaction("test_signature_123")
            
            assert result == mock_response["result"]
            assert result["signature"] == "test_signature_123"
            assert result["slot"] == 12345678

    @pytest.mark.asyncio
    async def test_get_transaction_retries_transaction_rpc_missing_without_hitting_helius(self, mock_config):
        client = HeliusClient(
            config_manager=mock_config,
            triton_rpc_http="https://triton.rpc.example",
            transaction_triton_max_attempts=3,
        )
        client._health_monitor = MagicMock()

        triton_missing = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": None,
        }

        with aioresponses() as m, patch("src.infrastructure.helius_client.asyncio.sleep", AsyncMock()) as sleep_mock:
            m.post(
                "https://triton.rpc.example",
                payload=triton_missing,
                status=200,
            )
            m.post(
                "https://triton.rpc.example",
                payload=triton_missing,
                status=200,
            )
            m.post(
                "https://triton.rpc.example",
                payload=triton_missing,
                status=200,
            )

            result = await client.get_transaction("test_signature_123")

        assert result is None
        assert sleep_mock.await_count == 2

    @pytest.mark.asyncio
    async def test_get_transaction_falls_back_to_helius_when_transaction_rpc_errors(self, mock_config):
        client = HeliusClient(
            config_manager=mock_config,
            triton_rpc_http="https://triton.rpc.example",
            transaction_triton_max_attempts=1,
        )
        helius_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "signature": "test_signature_123",
                "slot": 12345678,
            },
        }

        with aioresponses() as m:
            m.post(
                "https://triton.rpc.example",
                exception=aiohttp.ClientError("provider unavailable"),
            )
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                payload=helius_response,
                status=200,
            )

            result = await client.get_transaction("test_signature_123")

        assert result == helius_response["result"]

    @pytest.mark.asyncio
    async def test_get_transaction_does_not_hit_helius_when_transaction_rpc_rate_limited(self, mock_config):
        client = HeliusClient(
            config_manager=mock_config,
            transaction_rpc_http="https://triton.rpc.example",
            transaction_triton_max_attempts=1,
        )
        rpc_rate_limit = {
            "jsonrpc": "2.0",
            "id": "1",
            "error": {"code": 429, "message": "Too many requests for a specific RPC call"},
        }

        with aioresponses() as m:
            m.post(
                "https://triton.rpc.example",
                payload=rpc_rate_limit,
                status=200,
            )

            with pytest.raises(HeliusRateLimitError):
                await client.get_transaction("test_signature_123")

    @pytest.mark.asyncio
    async def test_transaction_rpc_does_not_enable_das_fallback_to_public_rpc(self, mock_config):
        client = HeliusClient(
            config_manager=mock_config,
            transaction_rpc_http="https://api.mainnet-beta.solana.com",
        )

        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                body="quota exhausted",
                status=500,
            )

            with pytest.raises(HeliusError):
                await client.get_asset("test_mint_123")

    @pytest.mark.asyncio
    async def test_rpc_request_uses_transaction_rpc_before_helius(self, mock_config):
        client = HeliusClient(
            config_manager=mock_config,
            transaction_rpc_http="https://api.mainnet-beta.solana.com",
        )
        rpc_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"value": {"data": ["abc", "base64"]}},
        }

        with aioresponses() as m:
            m.post(
                "https://api.mainnet-beta.solana.com",
                payload=rpc_response,
                status=200,
            )

            result = await client.rpc_request("getAccountInfo", ["pool1", {"encoding": "base64"}])

        assert result == rpc_response["result"]

    @pytest.mark.asyncio
    async def test_global_helius_quota_limit_does_not_fan_out_across_keys(self):
        config = AsyncMock()
        config.get.side_effect = lambda key: {
            "helius_base_url": "https://mainnet.helius-rpc.com",
            "helius_api_key": None,
            "helius_api_keys": "key_a,key_b,key_c",
        }.get(key)
        client = HeliusClient(config_manager=config)
        client._make_request_to_url = AsyncMock(
            side_effect=HeliusRateLimitError(
                'Rate limited: {"error":{"code":-32429,"message":"max usage reached"}}'
            )
        )

        with pytest.raises(HeliusRateLimitError):
            await client.get_asset("test_mint_123")

        assert client._make_request_to_url.await_count == 1

    @pytest.mark.asyncio
    async def test_get_transaction_skips_triton_when_disabled(self, mock_config):
        client = HeliusClient(
            config_manager=mock_config,
            triton_rpc_http="https://triton.rpc.example",
            triton_enabled=False,
        )
        helius_response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "signature": "test_signature_123",
                "slot": 12345678,
            },
        }

        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                payload=helius_response,
                status=200,
            )

            result = await client.get_transaction("test_signature_123")

        assert result == helius_response["result"]

    @pytest.mark.asyncio
    async def test_get_transaction_uses_shared_cache_for_repeat_calls(self, mock_config):
        client = HeliusClient(config_manager=mock_config)
        response = {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {
                "signature": "cached_sig",
                "slot": 123,
            },
        }

        with aioresponses() as m:
            m.post(
                "https://mainnet.helius-rpc.com/?api-key=test_api_key_123",
                payload=response,
                status=200,
            )

            first = await client.get_transaction("cached_sig")
            second = await client.get_transaction("cached_sig")

        assert first == response["result"]
        assert second == response["result"]
