"""Watchlist momentum worker — periodic batch scoring of all active watchlist tokens."""

import asyncio
import time
from typing import Optional

import structlog
from solana.rpc.async_api import AsyncClient

from src.services.watchlist_store import WatchlistStore, WatchlistEntry
from src.services.hotlist_store import HotlistStore
from src.infrastructure.dexscreener_client import DexScreenerClient
from src.infrastructure.valkey_client import ValkeyClient
from src.utils.pumpfun_curve import get_virtual_liq_usd
from src.utils.onchain_activity import extract_trade_window_from_dexscreener
from src.domain.prescore import compute_prescore, PrescoreInputs

logger = structlog.get_logger(__name__)

SOL_PRICE_VALKEY_KEY = "sol:price:usd"  # matches StateStore.set_sol_price → schema.SOL_PRICE_USD


class WatchlistMomentumWorker:
    """
    Periodic batch scoring of all active watchlist tokens.

    Every `interval_seconds`:
    1. Load all active WatchlistEntry from WatchlistStore
    2. Batch DexScreener call for all mints in one request
    3. For each mint: get virtual_liq_usd from bonding curve RPC
    4. Read sol_price_usd from Valkey
    5. Call compute_prescore() using:
         - virtual_liq_usd (from RPC)
         - vol_usd_5m, buy_pressure_5m, unique_buyers_5m (from DexScreener via onchain_activity)
         - social_meta (from WatchlistEntry.social_meta_score — already stored, no re-fetch)
    6. Call watchlist_store.update_prescore(mint, prescore.prescore)
    7. Log tokens where prescore changed significantly (delta > 0.05)
    """

    def __init__(
        self,
        watchlist_store: WatchlistStore,
        dex_client: DexScreenerClient,
        valkey: ValkeyClient,
        rpc: AsyncClient,
        hotlist_store: Optional[HotlistStore] = None,
        interval_seconds: float = 30.0,
        # Prescore thresholds — all configurable
        liq_threshold_usd: float = 50_000.0,
        vol_threshold_usd: float = 20_000.0,
        buyers_threshold: int = 20,
        buy_pressure_threshold: float = 3.0,
        qualified_threshold: float = 0.65,
    ):
        self.watchlist_store = watchlist_store
        self.hotlist_store = hotlist_store
        self.dex_client = dex_client
        self.valkey = valkey
        self.rpc = rpc
        self.interval_seconds = interval_seconds
        self.liq_threshold_usd = liq_threshold_usd
        self.vol_threshold_usd = vol_threshold_usd
        self.buyers_threshold = buyers_threshold
        self.buy_pressure_threshold = buy_pressure_threshold
        self.qualified_threshold = qualified_threshold
        self._running = False

    async def start(self) -> None:
        """Run scoring loop until stop() called. Never raises."""
        self._running = True
        logger.info("watchlist_momentum_worker_started", interval=self.interval_seconds)
        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("momentum_cycle_error", error=str(e))
            await asyncio.sleep(self.interval_seconds)

    async def stop(self) -> None:
        self._running = False
        logger.info("watchlist_momentum_worker_stopped")

    async def _run_cycle(self) -> None:
        """
        One full scoring cycle. Steps:
        1. Get all active entries from watchlist_store
        2. If empty, return early (log debug)
        3. Batch DexScreener call for ALL mints
        4. Read sol_price_usd from Valkey (float, default 0.0 on miss)
        5. For each entry: score it, update store
        Log: logger.info("momentum_cycle_complete", total=N, scored=N, errors=N, elapsed_ms=...)
        """
        start_time = time.monotonic()
        
        # Step 1: Get all active entries
        entries = await self.watchlist_store.get_all_active()
        
        # Step 2: Early return if empty
        if not entries:
            logger.debug("momentum_cycle_empty_watchlist")
            return
        
        total = len(entries)
        scored = 0
        errors = 0
        
        try:
            # Step 3: Batch DexScreener call for all mints
            mints = [entry.mint for entry in entries]
            dex_data_map = await self.dex_client.batch_get_token_data(mints)
            
            # Step 4: Read SOL price from Valkey
            sol_price_usd = await self._get_sol_price()
            
            # Step 5: Score each entry
            for entry in entries:
                try:
                    dex_data = dex_data_map.get(entry.mint, {})
                    prescore = await self._score_one(entry, dex_data, sol_price_usd)
                    
                    # Update store with new prescore
                    await self.watchlist_store.update_prescore(entry.mint, prescore)
                    if self.hotlist_store is not None:
                        await self.hotlist_store.backfill_watchlist_context(
                            entry.mint,
                            peak_prescore=max(entry.peak_prescore, prescore),
                        )
                    scored += 1
                    
                except Exception as e:
                    logger.error("momentum_score_one_error", mint=entry.mint, error=str(e))
                    errors += 1
                    
        except Exception as e:
            logger.error("momentum_cycle_dex_error", error=str(e))
            errors = total
        
        elapsed_ms = (time.monotonic() - start_time) * 1000
        logger.info(
            "momentum_cycle_complete",
            total=total,
            scored=scored,
            errors=errors,
            elapsed_ms=round(elapsed_ms, 2),
        )

    async def _score_one(
        self,
        entry: WatchlistEntry,
        dex_data: dict,
        sol_price_usd: float,
    ) -> float:
        """
        Score a single token. Returns prescore float.
        Steps:
        1. extract_trade_window_from_dexscreener(entry.mint, dex_data)
        2. get_virtual_liq_usd(entry.mint, self.rpc, sol_price_usd)
        3. Build PrescoreInputs:
             mint=entry.mint
             virtual_liq_usd=virtual_liq_usd
             vol_usd_5m=tw.volume_usd
             buy_pressure_5m=tw.buy_sell_ratio
             unique_buyers_5m=tw.unique_buyer_estimate
             social_meta=entry.social_meta_score   # NO re-fetch
        4. compute_prescore(inputs, thresholds...)
        5. Return result.prescore
        Log delta if abs(new - entry.latest_prescore) > 0.05:
            logger.info("prescore_delta", mint=..., old=..., new=..., peak=...)
        Never raises — return 0.0 on any error.
        """
        try:
            # Step 1: Extract trade window from DexScreener data
            tw = extract_trade_window_from_dexscreener(entry.mint, dex_data)
            
            # Step 2: Get virtual liquidity from bonding curve
            virtual_liq_usd = await get_virtual_liq_usd(entry.mint, self.rpc, sol_price_usd)
            
            # Step 3: Build PrescoreInputs
            inputs = PrescoreInputs(
                mint=entry.mint,
                virtual_liq_usd=virtual_liq_usd,
                vol_usd_5m=tw.volume_usd,
                buy_pressure_5m=tw.buy_sell_ratio,
                unique_buyers_5m=tw.unique_buyer_estimate,
                social_meta=entry.social_meta_score,  # NO re-fetch from IPFS
            )
            
            # Step 4: Compute prescore
            result = compute_prescore(
                inputs,
                liq_threshold_usd=self.liq_threshold_usd,
                vol_threshold_usd=self.vol_threshold_usd,
                buyers_threshold=self.buyers_threshold,
                buy_pressure_threshold=self.buy_pressure_threshold,
                qualified_threshold=self.qualified_threshold,
            )
            
            # Log delta if significant change
            old_prescore = entry.latest_prescore or 0.0
            new_prescore = result.prescore
            if abs(new_prescore - old_prescore) > 0.05:
                logger.info(
                    "prescore_delta",
                    mint=entry.mint,
                    old=round(old_prescore, 4),
                    new=round(new_prescore, 4),
                    peak=round(entry.peak_prescore, 4),
                )
            
            # Step 5: Return prescore
            return result.prescore
            
        except Exception as e:
            logger.error("score_one_error", mint=entry.mint, error=str(e))
            return 0.0

    async def _get_sol_price(self) -> float:
        """Read SOL price from Valkey. Returns 0.0 if missing or error."""
        try:
            price_str = await self.valkey.client.get(SOL_PRICE_VALKEY_KEY)
            if price_str is None:
                logger.debug("sol_price_not_found_in_valkey")
                return 0.0
            return float(price_str)
        except Exception as e:
            logger.warning("sol_price_read_error", error=str(e))
            return 0.0
