"""StateStore - Valkey abstraction for watchlist, hotlist, and signal state.

Wraps ValkeyClient and provides typed operations for:
- Watchlist management (add, get, remove, list all)
- Hotlist management (add, get, remove, list all, score updates)
- Signal tracking (mark signaled, check signaled)
- SOL price storage

All operations are async and use the ValkeyClient for I/O.
"""

import json
from typing import Optional

from valkey.asyncio import Valkey

from src.infrastructure.valkey_client import ValkeyClient
from src.state.schema import (
    HOTLIST_SET,
    hotlist_key,
    SIGNALED_SET,
    SOL_PRICE_CHANGE_24H,
    SOL_PRICE_CHANGE_60M,
    SOL_PRICE_USD,
    SOL_PRICE_UPDATED_AT,
    WATCHLIST_SET,
    watchlist_key,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


class StateStore:
    """State store for meme-hunter using Valkey.
    
    Wraps ValkeyClient and provides high-level operations for:
    - Watchlist token management
    - Hotlist token management with score tracking
    - Signal deduplication
    - SOL price caching
    
    Args:
        valkey_client: ValkeyClient instance (connected)
    """
    
    def __init__(self, valkey_client: ValkeyClient):
        self._client = valkey_client
        self._logger = logger
    
    @property
    def _valkey(self) -> Valkey:
        """Get the raw Valkey client.
        
        Returns:
            Underlying Valkey client.
            
        Raises:
            RuntimeError: If ValkeyClient is not connected.
        """
        return self._client.client
    
    # ─────────────────────────────────────────────────────────────────────────────
    # Watchlist Operations
    # ─────────────────────────────────────────────────────────────────────────────
    
    async def add_to_watchlist(
        self,
        mint: str,
        data: dict,
        ttl_seconds: int,
    ) -> None:
        """Add a token to the watchlist.
        
        Stores the token data as a hash and adds the mint to the watchlist set.
        
        Args:
            mint: Token mint address
            data: Token data dictionary (status, t_start, prescore, etc.)
            ttl_seconds: TTL for the watchlist entry in seconds
        """
        key = watchlist_key(mint)
        
        # Convert data to strings for hash storage
        hash_data = {k: str(v) for k, v in data.items()}
        
        pipe = self._valkey.pipeline()
        pipe.hset(key, mapping=hash_data)
        pipe.expire(key, ttl_seconds)
        pipe.sadd(WATCHLIST_SET, mint)
        
        await pipe.execute()
        self._logger.debug("watchlist_added", mint=mint, ttl=ttl_seconds)
    
    async def get_watchlist_entry(self, mint: str) -> Optional[dict]:
        """Get watchlist entry data for a mint.
        
        Args:
            mint: Token mint address
            
        Returns:
            Dictionary of token data, or None if not found
        """
        key = watchlist_key(mint)
        data = await self._valkey.hgetall(key)
        
        if not data:
            return None
        
        # Try to parse numeric values
        result: dict = {}
        for k, v in data.items():
            # Try int first, then float, then keep as string
            try:
                result[k] = int(v)
            except (ValueError, TypeError):
                try:
                    result[k] = float(v)
                except (ValueError, TypeError):
                    result[k] = v
        
        return result
    
    async def remove_from_watchlist(self, mint: str) -> None:
        """Remove a token from the watchlist.
        
        Deletes the watchlist hash entry and removes mint from the watchlist set.
        
        Args:
            mint: Token mint address
        """
        key = watchlist_key(mint)
        
        pipe = self._valkey.pipeline()
        pipe.delete(key)
        pipe.srem(WATCHLIST_SET, mint)
        
        await pipe.execute()
        self._logger.debug("watchlist_removed", mint=mint)
    
    async def get_all_watchlist_mints(self) -> list[str]:
        """Get all mint addresses currently in the watchlist.
        
        Returns:
            List of mint addresses
        """
        mints = await self._valkey.smembers(WATCHLIST_SET)
        return list(mints) if mints else []
    
    # ─────────────────────────────────────────────────────────────────────────────
    # Hotlist Operations
    # ─────────────────────────────────────────────────────────────────────────────
    
    async def add_to_hotlist(self, mint: str, data: dict) -> None:
        """Add a token to the hotlist.
        
        Stores the token data as a hash and adds the mint to the hotlist set.
        
        Args:
            mint: Token mint address
            data: Token data dictionary (source, pre_boost, cycles, score, etc.)
        """
        key = hotlist_key(mint)
        
        # Convert data to strings for hash storage
        # Handle list fields (history) by JSON encoding
        hash_data: dict[str, str] = {}
        for k, v in data.items():
            if isinstance(v, list):
                hash_data[k] = json.dumps(v)
            else:
                hash_data[k] = str(v)
        
        pipe = self._valkey.pipeline()
        pipe.hset(key, mapping=hash_data)
        pipe.sadd(HOTLIST_SET, mint)
        
        await pipe.execute()
        self._logger.debug("hotlist_added", mint=mint)
    
    async def get_hotlist_entry(self, mint: str) -> Optional[dict]:
        """Get hotlist entry data for a mint.
        
        Args:
            mint: Token mint address
            
        Returns:
            Dictionary of token data, or None if not found
        """
        key = hotlist_key(mint)
        data = await self._valkey.hgetall(key)
        
        if not data:
            return None
        
        # Parse values, handling JSON arrays for history
        result: dict = {}
        for k, v in data.items():
            if k == "history":
                try:
                    result[k] = json.loads(v)
                except json.JSONDecodeError:
                    result[k] = []
            else:
                # Try int first, then float, then keep as string
                try:
                    result[k] = int(v)
                except (ValueError, TypeError):
                    try:
                        result[k] = float(v)
                    except (ValueError, TypeError):
                        result[k] = v
        
        return result
    
    async def remove_from_hotlist(self, mint: str) -> None:
        """Remove a token from the hotlist.
        
        Deletes the hotlist hash entry and removes mint from the hotlist set.
        
        Args:
            mint: Token mint address
        """
        key = hotlist_key(mint)
        
        pipe = self._valkey.pipeline()
        pipe.delete(key)
        pipe.srem(HOTLIST_SET, mint)
        
        await pipe.execute()
        self._logger.debug("hotlist_removed", mint=mint)
    
    async def get_all_hotlist_mints(self) -> list[str]:
        """Get all mint addresses currently in the hotlist.
        
        Returns:
            List of mint addresses
        """
        mints = await self._valkey.smembers(HOTLIST_SET)
        return list(mints) if mints else []
    
    async def update_hotlist_score(
        self,
        mint: str,
        score: float,
        history: list[float],
    ) -> None:
        """Update the score and history for a hotlist entry.
        
        Args:
            mint: Token mint address
            score: New score value
            history: List of recent scores (last N cycles)
        """
        key = hotlist_key(mint)
        
        # Increment cycles counter
        current = await self._valkey.hgetall(key)
        cycles = 0
        if current and "cycles" in current:
            try:
                cycles = int(current["cycles"])
            except (ValueError, TypeError):
                cycles = 0
        cycles += 1
        
        pipe = self._valkey.pipeline()
        pipe.hset(key, mapping={
            "score": str(score),
            "history": json.dumps(history),
            "cycles": str(cycles),
        })
        
        await pipe.execute()
        self._logger.debug("hotlist_score_updated", mint=mint, score=score, cycles=cycles)
    
    # ─────────────────────────────────────────────────────────────────────────────
    # Signal Tracking
    # ─────────────────────────────────────────────────────────────────────────────
    
    async def mark_signaled(self, mint: str) -> None:
        """Mark a mint as having fired a signal.
        
        Adds the mint to the signaled set for deduplication.
        
        Args:
            mint: Token mint address
        """
        await self._valkey.sadd(SIGNALED_SET, mint)
        self._logger.debug("mint_signaled", mint=mint)
    
    async def is_signaled(self, mint: str) -> bool:
        """Check if a mint has already fired a signal.
        
        Args:
            mint: Token mint address
            
        Returns:
            True if mint has been signaled, False otherwise
        """
        result = await self._valkey.sismember(SIGNALED_SET, mint)
        return bool(result)
    
    # ─────────────────────────────────────────────────────────────────────────────
    # SOL Price Operations
    # ─────────────────────────────────────────────────────────────────────────────
    
    async def set_sol_price(
        self,
        usd: float,
        change_60m: float,
        change_24h: float,
    ) -> None:
        """Store SOL price data.
        
        Args:
            usd: SOL price in USD
            change_60m: 60-minute price change percentage
            change_24h: 24-hour price change percentage
        """
        import time
        
        pipe = self._valkey.pipeline()
        pipe.set(SOL_PRICE_USD, str(usd))
        pipe.set(SOL_PRICE_CHANGE_60M, str(change_60m))
        pipe.set(SOL_PRICE_CHANGE_24H, str(change_24h))
        pipe.set(SOL_PRICE_UPDATED_AT, str(time.time()))
        
        await pipe.execute()
        self._logger.debug("sol_price_updated", usd=usd, change_60m=change_60m, change_24h=change_24h)
    
    async def get_sol_price(self) -> Optional[dict]:
        """Get stored SOL price data.
        
        Returns:
            Dictionary with usd, change_60m, change_24h, updated_at,
            or None if not found
        """
        pipe = self._valkey.pipeline()
        pipe.get(SOL_PRICE_USD)
        pipe.get(SOL_PRICE_CHANGE_60M)
        pipe.get(SOL_PRICE_CHANGE_24H)
        pipe.get(SOL_PRICE_UPDATED_AT)
        
        results = await pipe.execute()
        
        if results[0] is None:
            return None
        
        try:
            return {
                "usd": float(results[0]) if results[0] else 0.0,
                "change_60m": float(results[1]) if results[1] else 0.0,
                "change_24h": float(results[2]) if results[2] else 0.0,
                "updated_at": float(results[3]) if results[3] else 0.0,
            }
        except (ValueError, TypeError) as e:
            self._logger.warning("sol_price_parse_error", error=str(e))
            return None