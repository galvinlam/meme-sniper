import json
import time
from dataclasses import MISSING, dataclass, asdict
from enum import Enum
from typing import Optional
import structlog
from src.infrastructure.valkey_client import ValkeyClient

logger = structlog.get_logger(__name__)

VALKEY_KEY_PREFIX = "pre_watchlist"   # key = "pre_watchlist:{mint}"
VALKEY_INDEX_KEY = "pre_watchlist:index"   # sorted set: score=t_admitted, member=mint


class PreWatchlistStatus(str, Enum):
    MONITORING = "monitoring"
    PROMOTED   = "promoted"
    DISCARDED  = "discarded"


@dataclass
class PreWatchlistEntry:
    mint: str
    metadata_uri: str = ""      # IPFS/Arweave URI for social metadata (default empty for schema compat)
    t_admitted: float = 0.0     # unix timestamp when added (default 0 for schema compat)
    status: PreWatchlistStatus = PreWatchlistStatus.MONITORING
    # Snapshot from DexScreener at admission (may be empty until T+1)
    social_meta_score: float = 0.0    # 0.0-1.0 from social_scoring.py
    liq_usd_snapshot: float = 0.0
    has_social: bool = False
    twitter: Optional[str] = None
    telegram: Optional[str] = None
    website: Optional[str] = None
    discard_reason: Optional[str] = None
    t_promoted: Optional[float] = None
    t_discarded: Optional[float] = None
    check_count: int = 0              # how many T+N checks have run


class PreWatchlistStore:
    """
    Valkey-backed store for pre-watchlist entries.
    
    Key schema:
      pre_watchlist:{mint}  → JSON hash of PreWatchlistEntry
      pre_watchlist:index   → sorted set: score=t_admitted, member=mint
    
    TTL: each entry key gets ttl_seconds applied on add/update.
    FIFO: on add, if len > max_size, evict oldest from sorted set + delete key.
    """

    def __init__(self, valkey: ValkeyClient, max_size: int = 1000, ttl_seconds: int = 900):
        self.valkey = valkey
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

    def _key(self, mint: str) -> str:
        return f"{VALKEY_KEY_PREFIX}:{mint}"

    async def add(self, entry) -> None:
        """Add entry. Evict oldest if over max_size. Set TTL. Never raises.
        
        Accepts both PreWatchlistEntry (t_admitted) and domain model entries
        (discovered_at) — maps either field to the index score.
        """
        try:
            key = self._key(entry.mint)
            # Support both field names: service uses t_admitted, domain model uses discovered_at
            t_score = getattr(entry, "t_admitted", None) or getattr(entry, "discovered_at", time.time())
            entry_dict = {k: v for k, v in vars(entry).items() if not k.startswith("_")}
            data = json.dumps(entry_dict, default=str)
            
            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            pipe.zadd(VALKEY_INDEX_KEY, {entry.mint: t_score})
            
            await pipe.execute()
            
            # Check size and evict if needed
            current_size = await self.size()
            if current_size > self.max_size:
                await self._evict_oldest()
                
            logger.debug("pre_watchlist_added", mint=entry.mint, t_score=t_score)
        except Exception as e:
            logger.warning("pre_watchlist_add_failed", mint=entry.mint, error=str(e))

    async def get(self, mint: str) -> Optional[PreWatchlistEntry]:
        """Get entry by mint. Returns None if not found. Never raises."""
        try:
            key = self._key(mint)
            data = await self.valkey.client.get(key)
            
            if data is None:
                return None
            
            parsed = json.loads(data)
            # Backfill legacy field names used by older snapshots.
            if "metadata_uri" not in parsed and "uri" in parsed:
                parsed["metadata_uri"] = parsed["uri"]
            if "t_admitted" not in parsed and "discovered_at" in parsed:
                parsed["t_admitted"] = parsed["discovered_at"]
            # Convert status string back to enum
            parsed['status'] = PreWatchlistStatus(parsed.get('status', 'monitoring'))
            # Filter to only known fields (tolerates schema migrations)
            fields = PreWatchlistEntry.__dataclass_fields__
            filtered = {k: v for k, v in parsed.items() if k in fields}
            # Fill defaults for missing required/current fields.
            for name, field in fields.items():
                if name in filtered:
                    continue
                if field.default is not MISSING:
                    filtered[name] = field.default
                elif field.default_factory is not MISSING:
                    filtered[name] = field.default_factory()
            filtered.setdefault("metadata_uri", "")
            filtered.setdefault("t_admitted", 0.0)
            return PreWatchlistEntry(**filtered)
        except Exception as e:
            logger.warning("pre_watchlist_get_failed", mint=mint, error=str(e))
            return None

    async def update(self, entry: PreWatchlistEntry) -> None:
        """Update existing entry. Refreshes TTL. Never raises."""
        try:
            key = self._key(entry.mint)
            data = json.dumps(asdict(entry), default=str)
            
            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.expire(key, self.ttl_seconds)
            
            await pipe.execute()
            logger.debug("pre_watchlist_updated", mint=entry.mint)
        except Exception as e:
            logger.warning("pre_watchlist_update_failed", mint=entry.mint, error=str(e))

    async def mark_promoted(self, mint: str, t_promoted: Optional[float] = None) -> None:
        """Set status=PROMOTED, t_promoted=now. Never raises."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("pre_watchlist_promote_not_found", mint=mint)
                return
            
            entry.status = PreWatchlistStatus.PROMOTED
            entry.t_promoted = t_promoted or time.time()
            await self.update(entry)
            logger.debug("pre_watchlist_promoted", mint=mint, t_promoted=entry.t_promoted)
        except Exception as e:
            logger.warning("pre_watchlist_mark_promoted_failed", mint=mint, error=str(e))

    async def mark_discarded(self, mint: str, reason: str, t_discarded: Optional[float] = None) -> None:
        """Set status=DISCARDED, discard_reason, t_discarded=now. Never raises."""
        try:
            entry = await self.get(mint)
            if entry is None:
                logger.warning("pre_watchlist_discard_not_found", mint=mint)
                return
            
            entry.status = PreWatchlistStatus.DISCARDED
            entry.discard_reason = reason
            entry.t_discarded = t_discarded or time.time()
            await self.update(entry)
            logger.debug("pre_watchlist_discarded", mint=mint, reason=reason)
        except Exception as e:
            logger.warning("pre_watchlist_mark_discarded_failed", mint=mint, error=str(e))

    async def get_all_monitoring(self) -> list[PreWatchlistEntry]:
        """Return all entries with status=MONITORING. Never raises."""
        try:
            # Get all mints from index
            mints = await self.valkey.client.zrange(VALKEY_INDEX_KEY, 0, -1)
            
            entries = []
            for mint in mints:
                entry = await self.get(mint)
                if entry is not None and entry.status == PreWatchlistStatus.MONITORING:
                    entries.append(entry)
            
            return entries
        except Exception as e:
            logger.warning("pre_watchlist_get_all_monitoring_failed", error=str(e))
            return []

    async def size(self) -> int:
        """Return current number of entries (from sorted set). Returns 0 on error."""
        try:
            return await self.valkey.client.zcard(VALKEY_INDEX_KEY)
        except Exception as e:
            logger.warning("pre_watchlist_size_failed", error=str(e))
            return 0

    async def _evict_oldest(self) -> None:
        """Remove oldest entry from index + delete its key. Called when over max_size."""
        try:
            # Get oldest entry (lowest score)
            oldest = await self.valkey.client.zrange(VALKEY_INDEX_KEY, 0, 0)
            if not oldest:
                return
            
            mint = oldest[0]
            key = self._key(mint)
            
            pipe = self.valkey.client.pipeline()
            pipe.delete(key)
            pipe.zrem(VALKEY_INDEX_KEY, mint)
            
            await pipe.execute()
            logger.debug("pre_watchlist_evicted", mint=mint)
        except Exception as e:
            logger.warning("pre_watchlist_evict_oldest_failed", error=str(e))
