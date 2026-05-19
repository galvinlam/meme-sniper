"""Tests for DexScreener client."""

import pytest
from unittest.mock import AsyncMock

import aiohttp
from aioresponses import aioresponses

from src.infrastructure.dexscreener_client import (
    DexScreenerClient,
    DexScreenerError,
    DexScreenerRateLimitError,
    DexScreenerCircuitOpenError,
)


@pytest.fixture
def mock_config():
    """Create a mock ConfigManager."""
    config = AsyncMock()
    config.get = AsyncMock(return_value=None)
    return config


class TestBatchGetTokenData:
    """Tests for batch_get_token_data method."""
    
    @pytest.mark.asyncio
    async def test_chunks_35_mints_into_2_calls(self, mock_config):
        """Test that 35 mints are chunked into 2 API calls (30+5)."""
        client = DexScreenerClient(config=mock_config)
        mints = [f"mint_{i:02d}" for i in range(35)]
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/" + ",".join(mints[:30]),
                payload={"pairs": []},
            )
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/" + ",".join(mints[30:]),
                payload={"pairs": []},
            )
            
            result = await client.batch_get_token_data(mints)
            
            assert len(result) == 35
            for mint in mints:
                assert mint in result
        
        await client.close()
    
    @pytest.mark.asyncio
    async def test_returns_correct_dict_shape(self, mock_config):
        """Test that each mint returns the expected dict shape."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1", "mint2"]
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1,mint2",
                payload={"pairs": []},
            )
            
            result = await client.batch_get_token_data(mints)
            
            for mint in mints:
                assert mint in result
                assert "has_raydium_pair" in result[mint]
                assert "liq_usd" in result[mint]
                assert "twitter" in result[mint]
                assert "telegram" in result[mint]
                assert "website" in result[mint]
                assert "pairs" in result[mint]
        
        await client.close()
    
    @pytest.mark.asyncio
    async def test_has_raydium_pair_true(self, mock_config):
        """Test that has_raydium_pair is True when dexId is raydium."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1"]
        
        mock_response = {
            "pairs": [
                {
                    "baseToken": {"address": "mint1"},
                    "dexId": "raydium",
                    "liquidity": {"usd": 5000.0},
                }
            ]
        }
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )
            
            result = await client.batch_get_token_data(mints)
            
            assert result["mint1"]["has_raydium_pair"] is True
            assert result["mint1"]["liq_usd"] == 5000.0
            assert result["mint1"]["liq_known"] is True
        
        await client.close()

    @pytest.mark.asyncio
    async def test_parses_string_liquidity_and_market_fields(self, mock_config):
        """DexScreener often returns strings for liquidity and 5m metrics."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1"]

        mock_response = {
            "pairs": [
                {
                    "baseToken": {"address": "mint1"},
                    "dexId": "pumpfun",
                    "liquidity": {"usd": "4321.5"},
                    "priceChange": {"m5": "12.5"},
                    "txns": {"m5": {"buys": "8", "sells": "3"}},
                    "volume": {"m5": "9876.54"},
                }
            ]
        }

        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )

            result = await client.batch_get_token_data(mints)

            assert result["mint1"]["liq_usd"] == 4321.5
            assert result["mint1"]["liq_known"] is True
            assert result["mint1"]["price_change_m5"] == 12.5
            assert result["mint1"]["m5_buys"] == 8
            assert result["mint1"]["m5_sells"] == 3
            assert result["mint1"]["volume_m5"] == 9876.54

        await client.close()

    @pytest.mark.asyncio
    async def test_extracts_requested_token_identity_from_pair_payload(self, mock_config):
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1"]

        mock_response = {
            "pairs": [
                {
                    "baseToken": {"address": "So11111111111111111111111111111111111111112", "name": "Solana", "symbol": "SOL"},
                    "quoteToken": {"address": "mint1", "name": "Hormuz Reserve Protocol", "symbol": "HRP"},
                    "dexId": "raydium",
                    "liquidity": {"usd": "50000"},
                    "priceChange": {"m5": "7.5"},
                    "txns": {"m5": {"buys": "30", "sells": "6"}},
                    "volume": {"m5": "15000"},
                }
            ]
        }

        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )

            result = await client.batch_get_token_data(mints)

            assert result["mint1"]["token_name"] == "Hormuz Reserve Protocol"
            assert result["mint1"]["token_symbol"] == "HRP"

        await client.close()

    @pytest.mark.asyncio
    async def test_marks_liquidity_unknown_when_field_is_null(self, mock_config):
        """Pairs with liquidity=null should be marked as unknown, not numeric zero liquidity."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1"]

        mock_response = {
            "pairs": [
                {
                    "baseToken": {"address": "mint1"},
                    "dexId": "pumpfun",
                    "liquidity": None,
                    "priceChange": {"m5": 12.5},
                    "txns": {"m5": {"buys": 8, "sells": 3}},
                    "volume": {"m5": 9876.54},
                }
            ]
        }

        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )

            result = await client.batch_get_token_data(mints)

            assert result["mint1"]["liq_usd"] == 0.0
            assert result["mint1"]["liq_known"] is False
            assert result["mint1"]["m5_buys"] == 8

        await client.close()

    @pytest.mark.asyncio
    async def test_batch_tolerates_pairs_null_payload(self, mock_config):
        """DexScreener sometimes returns pairs=null for fresh tokens."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1", "mint2"]

        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1,mint2",
                payload={"pairs": None},
            )

            result = await client.batch_get_token_data(mints)

            assert result["mint1"]["pairs"] == []
            assert result["mint1"]["liq_usd"] == 0.0
            assert result["mint1"]["liq_known"] is False
            assert result["mint2"]["pairs"] == []

        await client.close()
    
    @pytest.mark.asyncio
    async def test_has_raydium_pair_false_for_other_dex(self, mock_config):
        """Test that has_raydium_pair is False when dexId is not raydium."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1"]
        
        mock_response = {
            "pairs": [
                {
                    "baseToken": {"address": "mint1"},
                    "dexId": "pump",
                    "liquidity": {"usd": 3000.0},
                }
            ]
        }
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )
            
            result = await client.batch_get_token_data(mints)
            
            assert result["mint1"]["has_raydium_pair"] is False
            assert result["mint1"]["liq_usd"] == 3000.0
            assert result["mint1"]["liq_known"] is True
        
        await client.close()
    
    @pytest.mark.asyncio
    async def test_extracts_socials_from_info_socials(self, mock_config):
        """Test that socials are extracted from info.socials array."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1"]
        
        mock_response = {
            "pairs": [
                {
                    "baseToken": {"address": "mint1"},
                    "dexId": "pump",
                    "liquidity": {"usd": 5000.0},
                    "info": {
                        "socials": [
                            {"type": "twitter", "url": "https://twitter.com/test"},
                            {"type": "telegram", "url": "https://t.me/test"},
                        ],
                        "websites": [
                            {"url": "https://test.com", "label": "Website"},
                        ],
                    },
                }
            ]
        }
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )
            
            result = await client.batch_get_token_data(mints)
            
            assert result["mint1"]["twitter"] == "https://twitter.com/test"
            assert result["mint1"]["telegram"] == "https://t.me/test"
            assert result["mint1"]["website"] == "https://test.com"
        
        await client.close()
    
    @pytest.mark.asyncio
    async def test_mints_with_no_pairs_return_defaults(self, mock_config):
        """Test that mints with no data return zero-value dicts, no KeyError."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1", "mint2", "mint3"]
        
        mock_response = {
            "pairs": [
                {
                    "baseToken": {"address": "mint1"},
                    "dexId": "pump",
                    "liquidity": {"usd": 1000.0},
                }
            ]
        }
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1,mint2,mint3",
                payload=mock_response,
            )
            
            result = await client.batch_get_token_data(mints)
            
            assert "mint1" in result
            assert "mint2" in result
            assert "mint3" in result
            assert result["mint1"]["liq_usd"] == 1000.0
            assert result["mint2"]["has_raydium_pair"] is False
            assert result["mint2"]["liq_usd"] == 0.0
            assert result["mint2"]["twitter"] is None
            assert result["mint3"]["has_raydium_pair"] is False
            assert result["mint3"]["liq_usd"] == 0.0
        
        await client.close()
    
    @pytest.mark.asyncio
    async def test_empty_mints_returns_empty_dict(self, mock_config):
        """Test that empty mints list returns empty dict."""
        client = DexScreenerClient(config=mock_config)
        result = await client.batch_get_token_data([])
        assert result == {}
        await client.close()


class TestRateLimiting:
    """Tests for rate limiting behavior."""
    
    @pytest.mark.asyncio
    async def test_429_raises_dexscreener_rate_limit_error(self, mock_config):
        """Test that 429 response raises DexScreenerRateLimitError."""
        client = DexScreenerClient(config=mock_config)
        mints = ["mint1"]
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                status=429,
                headers={"Retry-After": "60"},
                body="Rate limited",
                repeat=True,
            )
            
            with pytest.raises(DexScreenerRateLimitError):
                await client.batch_get_token_data(mints)
        
        await client.close()


class TestCircuitBreaker:
    """Tests for circuit breaker behavior."""
    
    @pytest.mark.asyncio
    async def test_network_error_records_circuit_breaker_error(self, mock_config):
        """Test that network error records error in circuit breaker."""
        client = DexScreenerClient(config=mock_config, failure_threshold=1)
        mints = ["mint1"]
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                exception=aiohttp.ClientError("Connection failed"),
            )
            
            with pytest.raises(Exception):
                await client.batch_get_token_data(mints)
            
            status = client._circuit_breaker.get_status()
            assert status["state"] in ["open", "closed"]
    
    @pytest.mark.asyncio
    async def test_circuit_open_raises_circuit_open_error(self, mock_config):
        """Test that circuit breaker open raises DexScreenerCircuitOpenError."""
        client = DexScreenerClient(config=mock_config, failure_threshold=1)
        await client._circuit_breaker._open_circuit("Test error")
        mints = ["mint1"]
        
        with pytest.raises(DexScreenerCircuitOpenError):
            await client.batch_get_token_data(mints)
        
        await client.close()


class TestGetTokenData:
    """Tests for get_token_data method."""
    
    @pytest.mark.asyncio
    async def test_single_token_lookup(self, mock_config):
        """Test getting data for a single token."""
        client = DexScreenerClient(config=mock_config)
        
        mock_response = {
            "pairs": [
                {
                    "baseToken": {"address": "mint1"},
                    "dexId": "raydium",
                    "liquidity": {"usd": 10000.0},
                    "info": {
                        "socials": [
                            {"type": "twitter", "url": "https://twitter.com/test"},
                        ],
                    },
                }
            ]
        }
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )
            
            result = await client.get_token_data("mint1")
            
            assert result["has_raydium_pair"] is True
            assert result["liq_usd"] == 10000.0
            assert result["twitter"] == "https://twitter.com/test"

        await client.close()

    @pytest.mark.asyncio
    async def test_single_token_tolerates_pairs_null_payload(self, mock_config):
        """Single-token lookups should tolerate pairs=null without crashing."""
        client = DexScreenerClient(config=mock_config)

        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload={"pairs": None},
            )

            result = await client.get_token_data("mint1")

            assert result["pairs"] == []
            assert result["liq_usd"] == 0.0
            assert result["liq_known"] is False
            assert result["has_raydium_pair"] is False

        await client.close()


class TestGetPairData:
    """Tests for get_pair_data method."""
    
    @pytest.mark.asyncio
    async def test_pair_lookup(self, mock_config):
        """Test getting data for a specific pair."""
        client = DexScreenerClient(config=mock_config)
        
        mock_response = {
            "pair": {
                "pairAddress": "pair123",
                "dexId": "raydium",
            }
        }
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/pairs/solana/pair123",
                payload=mock_response,
            )
            
            result = await client.get_pair_data("pair123")
            
            assert result["pair"]["pairAddress"] == "pair123"
        
        await client.close()


class TestErrorHandling:
    """Tests for error handling."""
    
    @pytest.mark.asyncio
    async def test_500_raises_dexscreener_error(self, mock_config):
        """Test that 500 response raises DexScreenerError."""
        client = DexScreenerClient(config=mock_config)
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                status=500,
                body="Server error",
                repeat=True,
            )
            
            with pytest.raises(DexScreenerError):
                await client.get_token_data("mint1")
        
        await client.close()
    
    @pytest.mark.asyncio
    async def test_400_raises_dexscreener_error(self, mock_config):
        """Test that 400 response raises DexScreenerError."""
        client = DexScreenerClient(config=mock_config)
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                status=400,
                body="Bad request",
            )
            
            with pytest.raises(DexScreenerError):
                await client.get_token_data("mint1")
        
        await client.close()
    
    @pytest.mark.asyncio
    async def test_invalid_json_raises_dexscreener_error(self, mock_config):
        """Test that invalid JSON response raises DexScreenerError."""
        client = DexScreenerClient(config=mock_config)
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                status=200,
                body="not valid json",
            )
            
            with pytest.raises(DexScreenerError):
                await client.get_token_data("mint1")
        
        await client.close()


class TestConfigUrl:
    """Tests for config-based URL."""
    
    @pytest.mark.asyncio
    async def test_custom_base_url_from_config(self):
        """Test that custom base URL is used from config."""
        config = AsyncMock()
        config.get = AsyncMock(return_value="https://custom.dexscreener.com")
        
        client = DexScreenerClient(config=config)
        mock_response = {"pairs": []}
        
        with aioresponses() as m:
            m.get(
                "https://custom.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )
            
            result = await client.get_token_data("mint1")
            assert result is not None
        
        await client.close()
    
    @pytest.mark.asyncio
    async def test_default_url_when_config_none(self, mock_config):
        """Test that default URL is used when config returns None."""
        client = DexScreenerClient(config=mock_config)
        mock_response = {"pairs": []}
        
        with aioresponses() as m:
            m.get(
                "https://api.dexscreener.com/latest/dex/tokens/mint1",
                payload=mock_response,
            )
            
            result = await client.get_token_data("mint1")
            assert result is not None
        
        await client.close()
