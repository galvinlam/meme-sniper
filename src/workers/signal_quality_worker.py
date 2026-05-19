"""Periodic signal-quality tracker for fixed-horizon outcome snapshots."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

import structlog

from src.infrastructure.dexscreener_client import DexScreenerClient
from src.infrastructure.geckoterminal_client import GeckoTerminalClient
from src.services.ledger import Ledger, SignalRecord
from src.services.market_snapshot_service import MarketSnapshotRequest, MarketSnapshotService
from src.services.pumpswap_tape_store import PumpSwapTapeStore
from src.services.signal_quality_metrics import (
    HORIZON_SPECS,
    classify_market,
    floatish,
    intish,
    summarize_quality,
)
from src.services.signal_quality_store import SignalQualityStore

logger = structlog.get_logger(__name__)


class SignalQualityWorker:
    """Snapshots fired signals at fixed horizons and writes a rolling scorecard."""

    FRESH_FETCH_HORIZONS = frozenset({"m5", "m15"})

    def __init__(
        self,
        ledger: Ledger,
        quality_store: SignalQualityStore,
        market_client: GeckoTerminalClient,
        fallback_client: DexScreenerClient,
        market_snapshot_service: MarketSnapshotService | None = None,
        tape_store: PumpSwapTapeStore | None = None,
        interval_seconds: float = 300.0,
        lookback_seconds: float = 25 * 3600,
        recent_limit: int = 500,
        latest_snapshot_max_age_seconds: float = 120.0,
        tape_snapshot_max_age_seconds: float = 45.0,
    ) -> None:
        self.ledger = ledger
        self.quality_store = quality_store
        self.market_client = market_client
        self.fallback_client = fallback_client
        self.market_snapshot_service = market_snapshot_service
        self.tape_store = tape_store
        self.interval_seconds = interval_seconds
        self.lookback_seconds = lookback_seconds
        self.recent_limit = recent_limit
        self.latest_snapshot_max_age_seconds = latest_snapshot_max_age_seconds
        self.tape_snapshot_max_age_seconds = max(1.0, tape_snapshot_max_age_seconds)
        self._running = False

    async def start(self) -> None:
        self._running = True
        logger.info(
            "signal_quality_worker_started",
            interval_seconds=self.interval_seconds,
            lookback_seconds=self.lookback_seconds,
            latest_snapshot_max_age_seconds=self.latest_snapshot_max_age_seconds,
            tape_snapshot_max_age_seconds=self.tape_snapshot_max_age_seconds,
        )
        while self._running:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("signal_quality_cycle_failed", error=str(e))
            await asyncio.sleep(self.interval_seconds)
        logger.info("signal_quality_worker_stopped")

    async def stop(self) -> None:
        self._running = False

    async def _run_cycle(self) -> None:
        signals = await self.ledger.list_recent(limit=self.recent_limit)
        if not signals:
            return

        now = time.time()
        recent_signals = [signal for signal in signals if self._signal_age_seconds(signal, now) <= self.lookback_seconds]
        if not recent_signals:
            return

        trackables: list[tuple[SignalRecord, dict, list[str]]] = []
        fetch_trackables: list[tuple[SignalRecord, dict, list[str]]] = []
        fetch_mints: list[str] = []
        updated = 0
        for signal in recent_signals:
            record = await self.quality_store.ensure_from_signal(signal)
            age_seconds = self._signal_age_seconds(signal, now)
            due_horizons = [
                label
                for label, seconds in HORIZON_SPECS
                if age_seconds >= seconds and label not in (record.get("horizons") or {})
            ]
            if not due_horizons:
                continue
            trackables.append((signal, record, due_horizons))
            latest = record.get("latest") or {}
            reusable_horizons = [
                label for label in due_horizons if self._can_reuse_latest_snapshot(label)
            ]
            fetch_due_horizons = [
                label for label in due_horizons if not self._can_reuse_latest_snapshot(label)
            ]
            if reusable_horizons and self._is_recent_snapshot(latest, now):
                horizons = dict(record.get("horizons") or {})
                for label in reusable_horizons:
                    horizon_snapshot = dict(latest)
                    horizon_snapshot["horizon"] = label
                    horizon_snapshot["snapshot_source"] = "latest_reuse"
                    horizons[label] = horizon_snapshot
                record["horizons"] = horizons
                record["last_checked_at"] = now
                await self.quality_store.upsert(record)
                updated += 1
            else:
                fetch_due_horizons = list(due_horizons)
            if not fetch_due_horizons:
                continue
            fetch_trackables.append((signal, record, fetch_due_horizons))
            fetch_mints.append(signal.mint)

        if fetch_trackables:
            tape_map: dict[str, dict] = {}
            vendor_map = {}
            dex_needed: list[str] = []
            if self.market_snapshot_service is not None and fetch_mints:
                signal_map = {signal.mint: signal for signal, _record, _due_horizons in fetch_trackables}
                requests = [
                    MarketSnapshotRequest(
                        mint=mint,
                        trade_venue=signal_map[mint].trade_venue,
                        market_tier="low",
                        use_tape=self._uses_pumpswap_tape(signal_map[mint]),
                        tape_as_primary=self._uses_pumpswap_tape(signal_map[mint]),
                        tape_max_age_seconds=(
                            self.tape_snapshot_max_age_seconds
                            if self._uses_pumpswap_tape(signal_map[mint])
                            else None
                        ),
                    )
                    for mint in fetch_mints
                ]
                await self.market_snapshot_service.replace_interest("signal_quality", requests)
                vendor_map = await self.market_snapshot_service.batch_get(requests)
            else:
                if self.tape_store is not None:
                    tape_mints = list(
                        {
                            signal.mint
                            for signal, _record, _due_horizons in fetch_trackables
                            if self._uses_pumpswap_tape(signal)
                        }
                    )
                    if tape_mints:
                        tape_map = await self.tape_store.get_snapshots(
                            tape_mints,
                            max_age_seconds=self.tape_snapshot_max_age_seconds,
                        )

                vendor_mints = [mint for mint in fetch_mints if mint not in tape_map]
                gecko_map = (
                    await self.market_client.batch_get_token_data(vendor_mints) if vendor_mints else {}
                )
                dex_needed = [
                    mint for mint in vendor_mints if self._needs_dex_fallback(gecko_map.get(mint, {}))
                ]
                dex_map = (
                    await self.fallback_client.batch_get_token_data(dex_needed) if dex_needed else {}
                )
                vendor_map = dict(gecko_map)
                for mint in dex_needed:
                    vendor_map[mint] = self._merge_vendor_snapshot(
                        primary=gecko_map.get(mint, {}),
                        fallback=dex_map.get(mint, {}),
                    )

            for signal, record, due_horizons in fetch_trackables:
                tape = tape_map.get(signal.mint, {})
                vendor = vendor_map.get(signal.mint, {})
                primary = tape or vendor
                snapshot = self._build_snapshot(
                    signal,
                    primary,
                    vendor,
                    now,
                    snapshot_source=str(primary.get("_market_data_source") or ("pumpswap_tape" if tape else "fresh_fetch")),
                )
                horizons = dict(record.get("horizons") or {})
                for label in due_horizons:
                    horizon_snapshot = dict(snapshot)
                    horizon_snapshot["horizon"] = label
                    horizons[label] = horizon_snapshot
                record["horizons"] = horizons
                record["last_checked_at"] = now
                await self.quality_store.upsert(record)
                updated += 1
        elif self.market_snapshot_service is not None:
            await self.market_snapshot_service.clear_interest("signal_quality")
            tape_map = {}
            dex_needed = []
        else:
            tape_map = {}
            dex_needed = []

        logger.info(
                "signal_quality_cycle_complete",
                total=len(recent_signals),
                tracked=len(trackables),
                fetched=len(fetch_trackables),
                tape_hits=len(tape_map),
                dex_fallbacks=len(dex_needed),
                updated=updated,
            )

        summary_records = await self.quality_store.list_recent(max_age_seconds=self.lookback_seconds, limit=self.recent_limit)
        summary = {
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "lookback_seconds": self.lookback_seconds,
            "horizons": summarize_quality(summary_records),
        }
        await self.quality_store.write_summary(summary)

    def _is_recent_snapshot(self, snapshot: dict, now: float) -> bool:
        captured_at = snapshot.get("captured_at")
        if not captured_at:
            return False
        try:
            dt = datetime.fromisoformat(str(captured_at).replace("Z", "+00:00"))
        except Exception:
            return False
        return (now - dt.timestamp()) <= self.latest_snapshot_max_age_seconds

    def _can_reuse_latest_snapshot(self, horizon_label: str) -> bool:
        return horizon_label not in self.FRESH_FETCH_HORIZONS

    def _needs_dex_fallback(self, gecko: dict) -> bool:
        if not gecko:
            return True
        liq_usd = floatish(gecko.get("liq_usd"))
        volume_m5 = floatish(gecko.get("volume_m5"))
        pool_address = gecko.get("pool_address")
        return liq_usd <= 0.0 and volume_m5 <= 0.0 and not pool_address

    def _merge_vendor_snapshot(self, primary: dict, fallback: dict) -> dict:
        merged = dict(primary or {})
        for key, value in (fallback or {}).items():
            if key.startswith("_"):
                continue
            if key not in merged or merged.get(key) in (None, 0, 0.0, "", []):
                merged[key] = value
        return merged

    def _signal_age_seconds(self, signal: SignalRecord, now: float) -> float:
        dt = datetime.fromisoformat(signal.timestamp.replace("Z", "+00:00"))
        return max(0.0, now - dt.timestamp())

    def _uses_pumpswap_tape(self, signal: SignalRecord) -> bool:
        return str(signal.trade_venue or "").lower() == "pumpswap"

    def _build_snapshot(
        self,
        signal: SignalRecord,
        primary: dict,
        dex: dict,
        now: float,
        *,
        snapshot_source: str,
    ) -> dict:
        dt = datetime.fromisoformat(signal.timestamp.replace("Z", "+00:00"))
        age_seconds = max(0.0, now - dt.timestamp())
        liq_usd = max(floatish(primary.get("liq_usd")), floatish(dex.get("liq_usd")))
        volume_m5 = max(floatish(primary.get("volume_m5")), floatish(dex.get("volume_m5")))
        price_change_m5 = floatish(primary.get("price_change_m5"))
        if price_change_m5 == 0.0:
            price_change_m5 = floatish(dex.get("price_change_m5"))

        return {
            "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "age_seconds": age_seconds,
            "market_state": classify_market(signal.liq_usd, dex, primary),
            "liq_usd": liq_usd,
            "price_change_m5": price_change_m5,
            "volume_m5": volume_m5,
            "m5_buys": max(intish(primary.get("m5_buys")), intish(dex.get("m5_buys"))),
            "m5_sells": max(intish(primary.get("m5_sells")), intish(dex.get("m5_sells"))),
            "m5_buyers": intish(primary.get("m5_buyers")),
            "m5_sellers": intish(primary.get("m5_sellers")),
            "pair_address": (
                primary.get("pool_address")
                or primary.get("pairAddress")
                or primary.get("pair_address")
                or dex.get("pairAddress")
                or dex.get("pair_address")
            ),
            "dex_id": (
                primary.get("dexId")
                or primary.get("dex_id")
                or dex.get("dexId")
                or dex.get("dex_id")
                or signal.trade_venue
            ),
            "snapshot_source": snapshot_source,
        }
