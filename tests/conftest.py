"""
Shared test fixtures for meme-hunter.
"""
import asyncio
import pytest
import fakeredis.aioredis


@pytest.fixture
def event_loop():
    """Shared event loop for all async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def valkey():
    """Fake Valkey client for unit tests — no real server required."""
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield client
    await client.aclose()


@pytest.fixture
def bot_id():
    return "TEST"
