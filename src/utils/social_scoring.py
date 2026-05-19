"""Social scoring from PumpFun metadata."""

import asyncio
from typing import Optional

import aiohttp
import structlog

from src.domain.models import SocialLinks

logger = structlog.get_logger(__name__)

FETCH_TIMEOUT_SECONDS = 3.0  # configurable via caller


async def fetch_metadata(uri: str, timeout: float = FETCH_TIMEOUT_SECONDS) -> dict:
    """
    Fetch IPFS/Arweave metadata JSON. Returns {} on any error.
    Log failures: logger.warning("metadata_fetch_failed", uri=uri, error=...)
    Never raise.
    """
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(uri, timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                if response.status != 200:
                    logger.warning("metadata_fetch_failed", uri=uri, error=f"HTTP {response.status}")
                    return {}
                try:
                    data = await response.json()
                    return data if isinstance(data, dict) else {}
                except Exception as e:
                    logger.warning("metadata_fetch_failed", uri=uri, error=f"JSON parse error: {e}")
                    return {}
    except asyncio.TimeoutError as e:
        logger.warning("metadata_fetch_failed", uri=uri, error=f"Timeout: {e}")
        return {}
    except aiohttp.ClientError as e:
        logger.warning("metadata_fetch_failed", uri=uri, error=f"Network error: {e}")
        return {}
    except Exception as e:
        logger.warning("metadata_fetch_failed", uri=uri, error=f"Unexpected error: {e}")
        return {}


def parse_socials_from_metadata(metadata: dict) -> SocialLinks:
    """
    Extract twitter, telegram, website from metadata dict.
    Handles both flat and nested {"links": {...}} shapes.
    Normalizes: strip whitespace, empty string → None.
    """
    # Check for nested links first
    links_data = metadata.get("links", {})

    def get_link(key: str) -> Optional[str]:
        """Get and normalize a link value."""
        # Try nested first if it exists, then flat
        value = None
        if isinstance(links_data, dict) and key in links_data:
            value = links_data[key]
        elif key in metadata:
            value = metadata[key]

        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return None

    return SocialLinks(
        twitter=get_link("twitter"),
        telegram=get_link("telegram"),
        website=get_link("website"),
    )


async def get_social_score_from_pumpfun_metadata(
    metadata_uri: str,
    timeout: float = FETCH_TIMEOUT_SECONDS,
) -> float:
    """
    Fetch metadata and return normalized social score (0.0–1.0).
    Uses SocialLinks.score (twitter=40, telegram=35, website=25, max=100)
    divided by 100.0 to normalize.
    Returns 0.0 on fetch failure or no socials found.
    """

    metadata = await fetch_metadata(metadata_uri, timeout)
    if not metadata:
        return 0.0
    socials = parse_socials_from_metadata(metadata)
    return socials.score / 100.0
