import json
import time
import inspect
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Optional
import structlog
from src.infrastructure.valkey_client import ValkeyClient

logger = structlog.get_logger(__name__)

VALKEY_KEY_PREFIX = "watchlist"
VALKEY_INDEX_KEY = "watchlist:index"   # sorted set: score=t_admitted


class WatchlistStatus(str, Enum):
    ACTIVE    = "active"
    GRADUATED = "graduated"
    EXPIRED   = "expired"


@dataclass
class WatchlistEntry:
    mint: str
    metadata_uri: str
    t_admitted: float            # when promoted from pre-watchlist
    status: WatchlistStatus = WatchlistStatus.ACTIVE

    # Social snapshot (from pre-watchlist admission, don't re-fetch)
    social_meta_score: float = 0.0
    has_social: bool = False
    twitter: Optional[str] = None
    telegram: Optional[str] = None
    website: Optional[str] = None

    # Liquidity at admission (baseline for growth tracking)
    liq_usd_at_admission: float = 0.0

    # Momentum tracking (updated every 30s by watchlist worker)
    latest_prescore: float = 0.0
    peak_prescore: float = 0.0         # highest prescore seen — used by hotlist
    latest_prescore_at: Optional[float] = None
    prescore_history_count: int = 0    # how many prescore updates

    # Graduation / expiry
    t_graduated: Optional[float] = None
    t_expired: Optional[float] = None


class WatchlistStore:
    """
    Valkey-backed store for watchlist entries.
    
    Key schema:
      watchlist:{mint}   → JSON of WatchlistEntry
      watchlist:index    → sorted set: score=t_admitted, member=mint
    
    Capacity: max_size=800, FIFO eviction.
    TTL: ttl_seconds=21600 (360 min).
    """

    def __init__(self, valkey: ValkeyClient, max_size: int = 800, ttl_seconds: int = 21600):
        self.valkey = valkey
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

    def _key(self, mint: str) -> str:
        return f"{VALKEY_KEY_PREFIX}:{mint}"

    async def _pipeline(self):
        """Return a pipeline object, tolerating async-mocked pipeline() in tests."""
        pipe = self.valkey.client.pipeline()
        if inspect.isawaitable(pipe):
            pipe = await pipe
        return pipe

    async def add(self, entry: WatchlistEntry) -> None:
        """Add entry. FIFO evict if over max_size. Set TTL. Never raises."""
        try:
            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)
            
            pipe = await self._pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.zadd(VALKEY_INDEX_KEY, {entry.mint: entry.t_admitted})
            
            await pipe.execute()
            
            # Check size and evict if needed
            current_size = await self.size()
            if current_size > self.max_size:
                await self._evict_oldest()
                
            logger.debug("watchlist_added", mint=entry.mint, t_admitted=entry.t_admitted)
        except Exception as e:
            logger.warning("watchlist_add_failed", mint=entry.mint, error=str(e))

    async def get(self, mint: str) -> Optional[WatchlistEntry]:
        """Get by mint. Returns None if not found. Never raises."""
        try:
            key = self._key(mint)
            data = await self.valkey.client.get(key)
            
            if data is None:
                return None
            
            parsed = json.loads(data)
            # Convert status string back to enum
            parsed['status'] = WatchlistStatus(parsed.get('status', 'active'))
            return WatchlistEntry(**parsed)
        except Exception as e:
            logger.warning("watchlist_get_failed", mint=mint, error=str(e))
            return None

    async def update_prescore(self, mint: str, prescore: float, at: Optional[float] = None) -> None:
        """
        Update latest_prescore, update peak_prescore if higher, increment prescore_history_count.
        Never raises.
        """
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("watchlist_update_prescore_not_found", mint=mint)
                return
            
            entry.latest_prescore = prescore
            entry.latest_prescore_at = at or time.time()
            
            # Update peak if higher
            if prescore > entry.peak_prescore:
                entry.peak_prescore = prescore
            
            entry.prescore_history_count += 1
            
            await self._store(entry)
            logger.debug("watchlist_prescore_updated", mint=mint, prescore=prescore, peak=entry.peak_prescore)
        except Exception as e:
            logger.warning("watchlist_update_prescore_failed", mint=mint, error=str(e))

    async def mark_graduated(self, mint: str) -> None:
        """Set status=GRADUATED, t_graduated=now. Remove from active index. Never raises."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("watchlist_mark_graduated_not_found", mint=mint)
                return
            
            entry.status = WatchlistStatus.GRADUATED
            entry.t_graduated = time.time()

            key = self._key(mint)
            data = json.dumps(asdict(entry), default=str)
            pipe = await self._pipeline()
            pipe.set(key, data)
            pipe.zrem(VALKEY_INDEX_KEY, mint)
            await pipe.execute()
            logger.debug("watchlist_graduated", mint=mint, t_graduated=entry.t_graduated)
        except Exception as e:
            logger.warning("watchlist_mark_graduated_failed", mint=mint, error=str(e))

    async def mark_expired(self, mint: str) -> None:
        """Set status=EXPIRED, t_expired=now. Never raises."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("watchlist_mark_expired_not_found", mint=mint)
                return
            
            entry.status = WatchlistStatus.EXPIRED
            entry.t_expired = time.time()

            key = self._key(mint)
            data = json.dumps(asdict(entry), default=str)
            pipe = await self._pipeline()
            pipe.set(key, data)
            pipe.zrem(VALKEY_INDEX_KEY, mint)
            await pipe.execute()
            logger.debug("watchlist_expired", mint=mint, t_expired=entry.t_expired)
        except Exception as e:
            logger.warning("watchlist_mark_expired_failed", mint=mint, error=str(e))

    async def get_all_active(self) -> list[WatchlistEntry]:
        """Return all entries with status=ACTIVE. Never raises."""
        try:
            # Get all mints from index
            mints = await self.valkey.client.zrange(VALKEY_INDEX_KEY, 0, -1)
            
            entries = []
            for mint in mints:
                entry = await self.get(mint)
                if entry is not None and entry.status == WatchlistStatus.ACTIVE:
                    entries.append(entry)
            
            return entries
        except Exception as e:
            logger.warning("watchlist_get_all_active_failed", error=str(e))
            return []

    async def contains(self, mint: str) -> bool:
        """Fast check if mint is in store. Returns False on error."""
        try:
            key = self._key(mint)
            exists = await self.valkey.client.exists(key)
            return bool(exists)
        except Exception as e:
            logger.warning("watchlist_contains_failed", mint=mint, error=str(e))
            return False

    async def get_peak_prescore(self, mint: str) -> float:
        """Returns peak_prescore for mint, 0.0 if not found. Used by hotlist at graduation."""
        try:
            entry = await self.get(mint)
            if entry is None:
                return 0.0
            return entry.peak_prescore
        except Exception as e:
            logger.warning("watchlist_get_peak_prescore_failed", mint=mint, error=str(e))
            return 0.0

    async def size(self) -> int:
        """Current active count. Returns 0 on error."""
        try:
            return await self.valkey.client.zcard(VALKEY_INDEX_KEY)
        except Exception as e:
            logger.warning("watchlist_size_failed", error=str(e))
            return 0

    async def _store(self, entry: WatchlistEntry) -> None:
        """Internal: store entry without TTL refresh (used by updates)."""
        try:
            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)
            await self.valkey.client.set(key, data)
        except Exception as e:
            logger.warning("watchlist_store_failed", mint=entry.mint, error=str(e))

    async def _evict_oldest(self) -> None:
        """Remove oldest entry from index + delete its key. Called when over max_size."""
        try:
            # Get oldest entry (lowest score)
            oldest = await self.valkey.client.zrange(VALKEY_INDEX_KEY, 0, 0)
            if not oldest:
                return
            
            mint = oldest[0]
            key = self._key(mint)
            
            pipe = await self._pipeline()
            pipe.delete(key)
            pipe.zrem(VALKEY_INDEX_KEY, mint)
            
            await pipe.execute()
            logger.debug("watchlist_evicted", mint=mint)
        except Exception as e:
            logger.warning("watchlist_evict_oldest_failed", error=str(e))
