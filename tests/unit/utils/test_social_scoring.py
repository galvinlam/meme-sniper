"""Tests for social_scoring.py."""

import pytest
import aiohttp

from src.utils.social_scoring import (
    fetch_metadata,
    parse_socials_from_metadata,
    get_social_score_from_pumpfun_metadata,
)


class TestFetchMetadata:
    """Tests for fetch_metadata function."""

    @pytest.mark.asyncio
    async def test_happy_path_returns_json(self):
        """fetch_metadata happy path: returns parsed JSON dict."""
        test_data = {"name": "TestToken", "symbol": "TEST"}
        
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", payload=test_data)
            result = await fetch_metadata("https://example.com/metadata.json")
            assert result == test_data

    @pytest.mark.asyncio
    async def test_http_error_returns_empty_dict(self):
        """fetch_metadata HTTP error (non-200): returns {}."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", status=404)
            result = await fetch_metadata("https://example.com/metadata.json")
            assert result == {}

    @pytest.mark.asyncio
    async def test_timeout_returns_empty_dict(self):
        """fetch_metadata timeout: returns {}."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", exception=aiohttp.ClientError("Timeout"))
            result = await fetch_metadata("https://example.com/metadata.json", timeout=1.0)
            assert result == {}

    @pytest.mark.asyncio
    async def test_network_error_returns_empty_dict(self):
        """fetch_metadata network error: returns {}."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", exception=aiohttp.ClientConnectionError("Connection failed"))
            result = await fetch_metadata("https://example.com/metadata.json")
            assert result == {}

    @pytest.mark.asyncio
    async def test_invalid_json_returns_empty_dict(self):
        """fetch_metadata invalid JSON response: returns {}."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", body="not valid json", status=200)
            result = await fetch_metadata("https://example.com/metadata.json")
            assert result == {}

    @pytest.mark.asyncio
    async def test_non_dict_json_returns_empty_dict(self):
        """fetch_metadata non-dict JSON (e.g., list): returns {}."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", payload=[1, 2, 3])
            result = await fetch_metadata("https://example.com/metadata.json")
            assert result == {}


class TestParseSocialsFromMetadata:
    """Tests for parse_socials_from_metadata function."""

    def test_flat_format(self):
        """parse_socials_from_metadata flat format: {"twitter": "https://x.com/foo", ...}."""
        metadata = {
            "name": "TestToken",
            "twitter": "https://x.com/testtoken",
            "telegram": "https://t.me/testtoken",
            "website": "https://testtoken.com"
        }
        result = parse_socials_from_metadata(metadata)
        assert result.twitter == "https://x.com/testtoken"
        assert result.telegram == "https://t.me/testtoken"
        assert result.website == "https://testtoken.com"

    def test_nested_links_format(self):
        """parse_socials_from_metadata nested links format: {"links": {"twitter": "...", ...}}."""
        metadata = {
            "name": "TestToken",
            "links": {
                "twitter": "https://x.com/testtoken",
                "telegram": "https://t.me/testtoken",
                "website": "https://testtoken.com"
            }
        }
        result = parse_socials_from_metadata(metadata)
        assert result.twitter == "https://x.com/testtoken"
        assert result.telegram == "https://t.me/testtoken"
        assert result.website == "https://testtoken.com"

    def test_nested_takes_precedence(self):
        """Nested links take precedence over flat when both present."""
        metadata = {
            "name": "TestToken",
            "twitter": "https://x.com/flat",
            "telegram": "https://t.me/flat",
            "links": {
                "twitter": "https://x.com/nested",
                "website": "https://nested.com"
            }
        }
        result = parse_socials_from_metadata(metadata)
        assert result.twitter == "https://x.com/nested"  # nested wins
        assert result.telegram == "https://t.me/flat"     # flat used as fallback
        assert result.website == "https://nested.com"

    def test_all_empty_returns_social_links_with_none(self):
        """parse_socials_from_metadata all empty: returns SocialLinks with all None."""
        metadata = {
            "name": "TestToken",
            "description": "No socials here"
        }
        result = parse_socials_from_metadata(metadata)
        assert result.twitter is None
        assert result.telegram is None
        assert result.website is None
        assert result.has_any is False

    def test_whitespace_stripped(self):
        """Whitespace is stripped from social URLs."""
        metadata = {
            "twitter": "  https://x.com/test  ",
            "telegram": "   ",  # whitespace-only becomes None
            "website": ""
        }
        result = parse_socials_from_metadata(metadata)
        assert result.twitter == "https://x.com/test"
        assert result.telegram is None
        assert result.website is None

    def test_partial_socials(self):
        """Handles partial social data correctly."""
        metadata = {
            "twitter": "https://x.com/testtoken"
        }
        result = parse_socials_from_metadata(metadata)
        assert result.twitter == "https://x.com/testtoken"
        assert result.telegram is None
        assert result.website is None
        assert result.score == 40.0

    def test_none_values_in_metadata(self):
        """Handles explicit None values in metadata."""
        metadata = {
            "twitter": None,
            "telegram": "https://t.me/test",
            "website": None
        }
        result = parse_socials_from_metadata(metadata)
        assert result.twitter is None
        assert result.telegram == "https://t.me/test"
        assert result.website is None


class TestGetSocialScoreFromPumpfunMetadata:
    """Tests for get_social_score_from_pumpfun_metadata function."""

    @pytest.mark.asyncio
    async def test_full_flow_twitter_only(self):
        """get_social_score_from_pumpfun_metadata full flow: twitter only → 40/100 = 0.40."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", payload={
                "name": "TestToken",
                "twitter": "https://x.com/testtoken"
            })
            result = await get_social_score_from_pumpfun_metadata("https://example.com/metadata.json")
            assert result == pytest.approx(0.40, abs=0.001)

    @pytest.mark.asyncio
    async def test_full_flow_all_socials(self):
        """All socials present → 100/100 = 1.0."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", payload={
                "name": "TestToken",
                "twitter": "https://x.com/testtoken",
                "telegram": "https://t.me/testtoken",
                "website": "https://testtoken.com"
            })
            result = await get_social_score_from_pumpfun_metadata("https://example.com/metadata.json")
            assert result == pytest.approx(1.0, abs=0.001)

    @pytest.mark.asyncio
    async def test_full_flow_no_socials(self):
        """No socials → 0/100 = 0.0."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", payload={
                "name": "TestToken"
            })
            result = await get_social_score_from_pumpfun_metadata("https://example.com/metadata.json")
            assert result == 0.0

    @pytest.mark.asyncio
    async def test_fetch_fails_returns_zero(self):
        """get_social_score_from_pumpfun_metadata fetch fails → 0.0."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", status=500)
            result = await get_social_score_from_pumpfun_metadata("https://example.com/metadata.json")
            assert result == 0.0

    @pytest.mark.asyncio
    async def test_custom_timeout(self):
        """Custom timeout parameter is passed through."""
        import aioresponses
        with aioresponses.aioresponses() as m:
            m.get("https://example.com/metadata.json", payload={"name": "Test"})
            result = await get_social_score_from_pumpfun_metadata(
                "https://example.com/metadata.json",
                timeout=5.0
            )
            # Should complete without error
            assert result == 0.0  # No socials in payload
