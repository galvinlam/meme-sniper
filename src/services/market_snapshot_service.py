"""Canonical vendor market snapshot service for screening and tracking."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import structlog

from src.domain.models import TradeVenue
from src.infrastructure.geckoterminal_client import GeckoTerminalRateLimitError
logger = structlog.get_logger(__name__)


class MarketSnapshotClient(Protocol):
    async def batch_get_token_data(self, mints: list[str]) -> dict[str, dict]:
        ...


class TapeSnapshotStore(Protocol):
    async def get_snapshots(
        self,
        mints: list[str],
        *,
        max_age_seconds: float | None = None,
    ) -> dict[str, dict]:
        ...


@dataclass(frozen=True)
class MarketSnapshotRequest:
    mint: str
    trade_venue: TradeVenue
    preferred_provider: str | None = None
    fallback_provider: str | None = None
    market_tier: str = "medium"
    allow_single_mint_gecko: bool = False
    gecko_materiality_required: bool = True
    use_tape: bool = False
    tape_as_primary: bool = False
    tape_max_age_seconds: float | None = None
    cached_snapshot: dict | None = None
    skip_vendor_if_local_complete: bool = False


class MarketSnapshotService:
    """Shared in-process market snapshot service with consistent source priority."""

    def __init__(
        self,
        *,
        gecko_client: MarketSnapshotClient | None = None,
        dex_client: MarketSnapshotClient | None = None,
        tape_store: TapeSnapshotStore | None = None,
        raydium_tape_store: TapeSnapshotStore | None = None,
        cache_ttl_seconds: float = 15.0,
        refresh_interval_seconds: float = 10.0,
        price_series_max_age_seconds: float = 300.0,
        gecko_high_priority_cap: int = 4,
        gecko_medium_priority_cap: int = 1,
        gecko_rate_limit_cooldown_seconds: float = 120.0,
        gecko_single_mint_cooldown_seconds: float = 60.0,
    ) -> None:
        self.gecko_client = gecko_client
        self.dex_client = dex_client
        self.tape_store = tape_store
        self.raydium_tape_store = raydium_tape_store
        self.cache_ttl_seconds = max(0.0, float(cache_ttl_seconds))
        self.refresh_interval_seconds = max(1.0, float(refresh_interval_seconds))
        self.price_series_max_age_seconds = max(120.0, float(price_series_max_age_seconds))
        self.gecko_high_priority_cap = max(0, int(gecko_high_priority_cap))
        self.gecko_medium_priority_cap = max(0, int(gecko_medium_priority_cap))
        self.gecko_rate_limit_cooldown_seconds = max(0.0, float(gecko_rate_limit_cooldown_seconds))
        self.gecko_single_mint_cooldown_seconds = max(0.0, float(gecko_single_mint_cooldown_seconds))
        self._cache: dict[tuple[str, str, str], tuple[float, dict]] = {}
        self._interests: dict[str, dict[str, MarketSnapshotRequest]] = {}
        self._price_series: dict[str, deque[dict]] = {}
        self._gecko_mint_last_fetch: dict[str, float] = {}
        self._interest_lock = asyncio.Lock()
        self._vendor_fetch_lock = asyncio.Lock()
        self._refresh_wakeup = asyncio.Event()
        self._stopped = False
        self._gecko_rate_limited_until = 0.0

    async def start(self) -> None:
        try:
            while not self._stopped:
                try:
                    await self.refresh_registered()
                except Exception as exc:
                    logger.warning(
                        "market_snapshot_refresh_cycle_failed",
                        error=str(exc),
                    )
                self._refresh_wakeup.clear()
                try:
                    await asyncio.wait_for(
                        self._refresh_wakeup.wait(),
                        timeout=self.refresh_interval_seconds,
                    )
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise

    async def stop(self) -> None:
        self._stopped = True
        self._refresh_wakeup.set()

    async def replace_interest(
        self,
        consumer: str,
        requests: list[MarketSnapshotRequest],
    ) -> None:
        normalized: dict[str, MarketSnapshotRequest] = {}
        for request in requests:
            if request.mint:
                normalized[request.mint] = request
        async with self._interest_lock:
            if normalized:
                self._interests[consumer] = normalized
            else:
                self._interests.pop(consumer, None)
        self._refresh_wakeup.set()

    async def clear_interest(self, consumer: str) -> None:
        async with self._interest_lock:
            self._interests.pop(consumer, None)
        self._refresh_wakeup.set()

    async def refresh_registered(self) -> None:
        async with self._interest_lock:
            aggregated: dict[str, MarketSnapshotRequest] = {}
            for requests in self._interests.values():
                for mint, request in requests.items():
                    aggregated[mint] = request
        if not aggregated:
            return
        await self._build_snapshots(aggregated)

    async def batch_get(self, requests: list[MarketSnapshotRequest]) -> dict[str, dict]:
        if not requests:
            return {}

        normalized: dict[str, MarketSnapshotRequest] = {}
        for request in requests:
            if request.mint:
                normalized[request.mint] = request
        if not normalized:
            return {}
        return await self._build_snapshots(normalized)

    async def _build_snapshots(
        self,
        normalized: dict[str, MarketSnapshotRequest],
    ) -> dict[str, dict]:
        tape_results = await self._fetch_tape_snapshots(normalized)
        vendor_requests = {
            mint: request
            for mint, request in normalized.items()
            if not self._should_skip_vendor_refresh(
                request=request,
                tape_snapshot=tape_results.get(mint),
            )
        }
        vendor_skipped_count = len(normalized) - len(vendor_requests)
        vendor_results = await self._fetch_vendor_results(vendor_requests)
        results: dict[str, dict] = {}
        for mint, request in normalized.items():
            snapshot = self._build_canonical_snapshot(
                request=request,
                vendor_snapshot=vendor_results.get(mint, {}),
                tape_snapshot=tape_results.get(mint),
            )
            snapshot = self._apply_central_price_metrics(
                request=request,
                snapshot=snapshot,
                tape_snapshot=tape_results.get(mint),
            )
            results[mint] = self._apply_missing_field_metadata(snapshot)
        self._log_source_mix(
            request_count=len(normalized),
            vendor_request_count=len(vendor_requests),
            vendor_skipped_count=vendor_skipped_count,
            tape_results=tape_results,
            results=results,
        )
        return results

    def _log_source_mix(
        self,
        *,
        request_count: int,
        vendor_request_count: int,
        vendor_skipped_count: int,
        tape_results: dict[str, dict],
        results: dict[str, dict],
    ) -> None:
        tape_count = len(tape_results)
        tape_primary_count = sum(
            1
            for snapshot in results.values()
            if str(snapshot.get("_market_data_primary") or "") in {"pumpswap_tape", "raydium_tape"}
        )
        disagreement_count = sum(
            1
            for snapshot in results.values()
            if snapshot.get("_market_data_disagreements")
        )
        if tape_count <= 0 and vendor_skipped_count <= 0 and disagreement_count <= 0:
            return
        logger.info(
            "market_snapshot_source_mix",
            request_count=request_count,
            vendor_request_count=vendor_request_count,
            vendor_skipped_count=vendor_skipped_count,
            tape_count=tape_count,
            tape_primary_count=tape_primary_count,
            provider_disagreement_count=disagreement_count,
        )

    async def _fetch_vendor_results(
        self,
        normalized: dict[str, MarketSnapshotRequest],
    ) -> dict[str, dict]:
        async with self._vendor_fetch_lock:
            now = time.time()
            policy_now = time.monotonic()
            vendor_results: dict[str, dict] = {}
            pending: dict[str, MarketSnapshotRequest] = {}

            for mint, request in normalized.items():
                primary, fallback = self._provider_policy(request, now=policy_now)
                cache_key = (mint, primary, fallback or "")
                cached = self._cache.get(cache_key)
                if cached is not None and (now - cached[0]) <= self.cache_ttl_seconds:
                    vendor_results[mint] = dict(cached[1])
                else:
                    pending[mint] = request

            if not pending:
                return vendor_results

            primary_groups: dict[str, list[str]] = {}
            for mint, request in pending.items():
                primary, _fallback = self._provider_policy(request, now=policy_now)
                primary_groups.setdefault(primary, []).append(mint)

            primary_data: dict[str, dict] = {}
            primary_failed: set[str] = set()
            gecko_high_remaining = self.gecko_high_priority_cap
            gecko_medium_remaining = self.gecko_medium_priority_cap
            for provider, mints in primary_groups.items():
                provider_mints = list(mints)
                if provider == "gecko":
                    provider_mints, skipped, gecko_high_remaining, gecko_medium_remaining = self._select_gecko_mints(
                        mints=provider_mints,
                        requests=pending,
                        high_remaining=gecko_high_remaining,
                        medium_remaining=gecko_medium_remaining,
                    )
                    if skipped:
                        primary_failed.update(skipped)
                snapshots, failed = await self._fetch_provider(provider, provider_mints)
                primary_data.update(snapshots)
                if failed:
                    primary_failed.update(provider_mints)

            fallback_groups: dict[str, list[str]] = {}
            for mint, request in pending.items():
                primary, fallback = self._provider_policy(request, now=policy_now)
                if fallback is None:
                    continue
                if mint in primary_failed or self._snapshot_needs_fallback(
                    primary_data.get(mint, {}),
                    request=request,
                ):
                    fallback_groups.setdefault(fallback, []).append(mint)

            fallback_data: dict[str, dict] = {}
            for provider, mints in fallback_groups.items():
                provider_mints = list(mints)
                if provider == "gecko":
                    provider_mints, _skipped, gecko_high_remaining, gecko_medium_remaining = self._select_gecko_mints(
                        mints=provider_mints,
                        requests=pending,
                        high_remaining=gecko_high_remaining,
                        medium_remaining=gecko_medium_remaining,
                    )
                snapshots, _failed = await self._fetch_provider(provider, provider_mints)
                fallback_data.update(snapshots)

            for mint, request in pending.items():
                primary, fallback = self._provider_policy(request, now=policy_now)
                merged = self._merge_provider_snapshots(
                    primary_provider=primary,
                    primary_snapshot=primary_data.get(mint, {}),
                    fallback_provider=fallback,
                    fallback_snapshot=fallback_data.get(mint, {}),
                )
                vendor_results[mint] = self._apply_missing_field_metadata(merged)
                self._cache[(mint, primary, fallback or "")] = (now, dict(vendor_results[mint]))
            return vendor_results

    def _provider_policy(
        self,
        request: MarketSnapshotRequest,
        *,
        now: float | None = None,
    ) -> tuple[str, str | None]:
        if now is None:
            now = time.monotonic()
        if request.preferred_provider:
            primary = request.preferred_provider
            fallback = request.fallback_provider
        else:
            tier = str(request.market_tier or "medium")
            if request.trade_venue == TradeVenue.PUMPSWAP:
                if tier == "high":
                    primary, fallback = "gecko", "dexscreener"
                elif tier == "low":
                    primary, fallback = "dexscreener", None
                else:
                    primary, fallback = "dexscreener", "gecko"
            else:
                if tier == "low":
                    primary, fallback = "dexscreener", None
                else:
                    primary, fallback = "dexscreener", "gecko"

        if self._is_gecko_rate_limited(now):
            if primary == "gecko":
                primary = "dexscreener"
            if fallback == "gecko":
                fallback = None
        if not request.gecko_materiality_required and not request.preferred_provider:
            if primary == "gecko":
                primary = "dexscreener"
            if fallback == "gecko":
                fallback = None
        return primary, fallback

    def _is_gecko_rate_limited(self, now: float | None = None) -> bool:
        if now is None:
            now = time.monotonic()
        return self._gecko_rate_limited_until > now

    def _mark_gecko_rate_limited(self) -> None:
        if self.gecko_rate_limit_cooldown_seconds <= 0.0:
            return
        self._gecko_rate_limited_until = max(
            self._gecko_rate_limited_until,
            time.monotonic() + self.gecko_rate_limit_cooldown_seconds,
        )

    def _select_gecko_mints(
        self,
        *,
        mints: list[str],
        requests: dict[str, MarketSnapshotRequest],
        high_remaining: int,
        medium_remaining: int,
    ) -> tuple[list[str], list[str], int, int]:
        if not mints:
            return [], [], high_remaining, medium_remaining
        if self._is_gecko_rate_limited():
            return [], list(mints), high_remaining, medium_remaining

        high: list[str] = []
        medium: list[str] = []
        skipped: list[str] = []
        skipped_recent: list[str] = []
        skipped_single: list[str] = []
        for mint in mints:
            request = requests.get(mint)
            if request is not None and self._request_has_non_gecko_vendor_path(request) and self._is_gecko_single_mint_cooling_down(mint):
                skipped_recent.append(mint)
                continue
            tier = str(request.market_tier or "medium") if request is not None else "medium"
            if tier == "high":
                if high_remaining > 0:
                    high.append(mint)
                    high_remaining -= 1
                else:
                    skipped.append(mint)
            elif tier == "medium":
                if medium_remaining > 0:
                    medium.append(mint)
                    medium_remaining -= 1
                else:
                    skipped.append(mint)
            else:
                    skipped.append(mint)

        selected = high + medium
        if len(selected) == 1:
            single_mint = selected[0]
            request = requests.get(single_mint)
            if (
                request is not None
                and self._request_has_non_gecko_vendor_path(request)
                and not request.allow_single_mint_gecko
            ):
                if single_mint in high:
                    high.remove(single_mint)
                if single_mint in medium:
                    medium.remove(single_mint)
                selected = []
                skipped_single.append(single_mint)
                tier = str(request.market_tier or "medium") if request is not None else "medium"
                if tier == "high":
                    high_remaining += 1
                elif tier == "medium":
                    medium_remaining += 1

        combined_skipped = skipped + skipped_recent + skipped_single
        if combined_skipped:
            logger.info(
                "market_snapshot_gecko_pruned",
                selected_count=len(selected),
                skipped_count=len(combined_skipped),
                high_selected=len(high),
                medium_selected=len(medium),
                skipped_recent_count=len(skipped_recent),
                skipped_single_count=len(skipped_single),
            )
        return selected, combined_skipped, high_remaining, medium_remaining

    def _is_gecko_single_mint_cooling_down(self, mint: str) -> bool:
        if self.gecko_single_mint_cooldown_seconds <= 0.0:
            return False
        last_fetch = self._gecko_mint_last_fetch.get(mint)
        if last_fetch is None:
            return False
        return (time.monotonic() - last_fetch) < self.gecko_single_mint_cooldown_seconds

    def _request_has_non_gecko_vendor_path(self, request: MarketSnapshotRequest) -> bool:
        if request.preferred_provider:
            providers = [request.preferred_provider, request.fallback_provider]
        else:
            tier = str(request.market_tier or "medium")
            if request.trade_venue == TradeVenue.PUMPSWAP:
                if tier == "high":
                    providers = ["gecko", "dexscreener"]
                elif tier == "low":
                    providers = ["dexscreener", None]
                else:
                    providers = ["dexscreener", "gecko"]
            else:
                if tier == "low":
                    providers = ["dexscreener", None]
                else:
                    providers = ["dexscreener", "gecko"]
        return "dexscreener" in providers and self.dex_client is not None

    async def _fetch_tape_snapshots(
        self,
        requests: dict[str, MarketSnapshotRequest],
    ) -> dict[str, dict]:
        if self.tape_store is None and self.raydium_tape_store is None:
            return {}

        groups: dict[tuple[str, float], list[str]] = {}
        for mint, request in requests.items():
            if not request.use_tape:
                continue
            store = self._tape_store_for_request(request)
            if store is None:
                continue
            max_age_seconds = float(request.tape_max_age_seconds or 0.0)
            if max_age_seconds <= 0.0:
                continue
            groups.setdefault((self._tape_source_for_request(request), max_age_seconds), []).append(mint)

        if not groups:
            return {}

        snapshots: dict[str, dict] = {}
        for (source, max_age_seconds), mints in groups.items():
            sample_request = requests[mints[0]]
            store = self._tape_store_for_request(sample_request)
            if store is None:
                continue
            group_snapshots = await store.get_snapshots(
                list(dict.fromkeys(mints)),
                max_age_seconds=max_age_seconds,
            )
            for mint, snapshot in group_snapshots.items():
                payload = self._sanitize_snapshot(snapshot)
                payload["_market_data_source"] = source
                snapshots[mint] = payload
        return snapshots

    def _tape_store_for_request(self, request: MarketSnapshotRequest) -> TapeSnapshotStore | None:
        if request.trade_venue == TradeVenue.PUMPSWAP:
            return self.tape_store
        if request.trade_venue == TradeVenue.RAYDIUM:
            return self.raydium_tape_store
        return None

    def _tape_source_for_request(self, request: MarketSnapshotRequest) -> str:
        if request.trade_venue == TradeVenue.RAYDIUM:
            return "raydium_tape"
        if request.trade_venue == TradeVenue.PUMPSWAP:
            return "pumpswap_tape"
        return "local_tape"

    async def _fetch_provider(self, provider: str, mints: list[str]) -> tuple[dict[str, dict], bool]:
        client = self._client_for_provider(provider)
        if client is None or not mints:
            return {}, True
        try:
            snapshots = await client.batch_get_token_data(mints)
        except GeckoTerminalRateLimitError as exc:
            if provider == "gecko":
                self._mark_gecko_rate_limited()
            logger.warning(
                "market_snapshot_provider_fetch_failed",
                provider=provider,
                mint_count=len(mints),
                error=str(exc),
            )
            return {}, True
        except Exception as exc:
            logger.warning(
                "market_snapshot_provider_fetch_failed",
                provider=provider,
                mint_count=len(mints),
                error=str(exc),
            )
            return {}, True
        normalized: dict[str, dict] = {}
        for mint in mints:
            snapshot = dict(snapshots.get(mint, {}) or {})
            snapshot["_market_data_source"] = provider
            normalized[mint] = self._apply_missing_field_metadata(snapshot)
        if provider == "gecko" and mints:
            fetched_at = time.monotonic()
            for mint in mints:
                self._gecko_mint_last_fetch[mint] = fetched_at
        return normalized, False

    def _client_for_provider(self, provider: str) -> MarketSnapshotClient | None:
        if provider == "gecko":
            return self.gecko_client
        if provider == "dexscreener":
            return self.dex_client
        return None

    def _snapshot_needs_fallback(
        self,
        snapshot: dict,
        *,
        request: MarketSnapshotRequest | None = None,
    ) -> bool:
        if not snapshot:
            return True
        unavailable = set(snapshot.get("_market_unavailable_fields", []) or [])
        provider = str(snapshot.get("_market_data_source") or "")
        primary_provider = str(snapshot.get("_market_data_primary") or provider)
        liq_usd = float(snapshot.get("liq_usd", 0.0) or 0.0)
        volume_m5 = float(snapshot.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(snapshot.get("volume_m15", 0.0) or 0.0)
        m5_buys = int(snapshot.get("m5_buys", 0) or 0)
        m5_buyers = int(snapshot.get("m5_buyers", 0) or 0)
        liq_known = bool(snapshot.get("liq_known", False))
        pairs = snapshot.get("pairs") or []
        has_any_market_presence = (
            liq_known
            or liq_usd > 0.0
            or volume_m5 > 0.0
            or volume_m15 > 0.0
            or m5_buys > 0
            or m5_buyers > 0
            or bool(pairs)
        )
        if not has_any_market_presence:
            return True
        core_missing = (
            "volume_m5" in unavailable
            or "m5_buys" in unavailable
            or self._market_value_missing(snapshot.get("volume_m5"))
            or self._market_value_missing(snapshot.get("m5_buys"))
        )
        if core_missing:
            return True
        if (
            request is not None
            and request.trade_venue == TradeVenue.RAYDIUM
            and request.gecko_materiality_required
            and str(request.market_tier or "medium") in {"medium", "high"}
            and (
                "volume_m15" in unavailable
                or "volume_m30" in unavailable
                or "price_change_m15" in unavailable
                or self._market_field_absent(snapshot, "volume_m15")
                or self._market_field_absent(snapshot, "volume_m30")
                or self._market_field_absent(snapshot, "price_change_m15")
            )
        ):
            return True
        buyer_identity_missing = (
            "m5_buyers" in unavailable
            or "m5_sellers" in unavailable
            or self._market_field_absent(snapshot, "m5_buyers")
            or self._market_field_absent(snapshot, "m5_sellers")
        )
        if buyer_identity_missing and primary_provider in {"dexscreener", "pumpswap_tape", "raydium_tape"}:
            return False
        return buyer_identity_missing

    def _should_skip_vendor_refresh(
        self,
        *,
        request: MarketSnapshotRequest,
        tape_snapshot: dict | None,
    ) -> bool:
        if not request.skip_vendor_if_local_complete:
            return False

        local_snapshot = self._build_local_snapshot(
            request=request,
            tape_snapshot=tape_snapshot,
        )
        if not local_snapshot:
            return False

        # Medium-tier screening may rely on fresh live tape, but low-tier
        # monitors can safely ride recent cached state to avoid wasting vendor
        # calls on non-essential refreshes.
        if str(request.market_tier or "medium") != "low" and not bool(tape_snapshot):
            return False
        return not self._snapshot_needs_fallback(local_snapshot)

    def _build_local_snapshot(
        self,
        *,
        request: MarketSnapshotRequest,
        tape_snapshot: dict | None,
    ) -> dict:
        snapshot = self._build_canonical_snapshot(
            request=request,
            vendor_snapshot={},
            tape_snapshot=tape_snapshot,
        )
        return self._apply_missing_field_metadata(snapshot)

    def _market_value_missing(self, value) -> bool:
        if value is None:
            return True
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return float(value) <= 0.0
        if isinstance(value, (list, tuple, dict, str)):
            return len(value) == 0
        return False

    def _market_field_absent(self, snapshot: dict, field: str) -> bool:
        return field not in snapshot or snapshot.get(field) is None

    def _merge_provider_snapshots(
        self,
        *,
        primary_provider: str,
        primary_snapshot: dict,
        fallback_provider: str | None,
        fallback_snapshot: dict,
    ) -> dict:
        merged = dict(primary_snapshot or {})
        if merged:
            merged["_market_data_source"] = primary_provider
            merged["_market_data_primary"] = primary_provider
        if not fallback_provider or not fallback_snapshot:
            return merged
        if not merged:
            merged = dict(fallback_snapshot)
            merged["_market_data_source"] = fallback_provider
            merged["_market_data_primary"] = fallback_provider
            merged["_market_data_fallback"] = fallback_provider
            return merged
        for key, value in fallback_snapshot.items():
            if key.startswith("_"):
                continue
            if self._market_value_missing(merged.get(key)) and not self._market_value_missing(value):
                merged[key] = value
        merged["_market_data_fallback"] = fallback_provider
        return merged

    def _apply_missing_field_metadata(self, snapshot: dict) -> dict:
        if not snapshot:
            return {"_market_unavailable_fields": []}

        unavailable: set[str] = set()
        liq_known = bool(snapshot.get("liq_known", False))
        liq_usd = float(snapshot.get("liq_usd", 0.0) or 0.0)
        if not liq_known and liq_usd <= 0.0:
            unavailable.update({"liq_usd", "price_change_m5", "price_change_m15"})

        volume_m5 = float(snapshot.get("volume_m5", 0.0) or 0.0)
        volume_m15 = float(snapshot.get("volume_m15", 0.0) or 0.0)
        m5_buys = int(snapshot.get("m5_buys", 0) or 0)
        m5_sells = int(snapshot.get("m5_sells", 0) or 0)
        m5_buyers = int(snapshot.get("m5_buyers", 0) or 0)
        m5_sellers = int(snapshot.get("m5_sellers", 0) or 0)
        log_event_count_m5 = int(snapshot.get("log_event_count_m5", 0) or 0)
        log_buy_count_m5 = int(snapshot.get("log_buy_count_m5", 0) or 0)
        log_sell_count_m5 = int(snapshot.get("log_sell_count_m5", 0) or 0)
        no_activity_read = (
            volume_m5 <= 0.0
            and volume_m15 <= 0.0
            and m5_buys == 0
            and m5_sells == 0
            and m5_buyers == 0
            and m5_sellers == 0
            and log_event_count_m5 == 0
            and log_buy_count_m5 == 0
            and log_sell_count_m5 == 0
        )
        if no_activity_read:
            unavailable.update(
                {
                    "volume_m5",
                    "volume_m15",
                    "volume_m30",
                    "m5_buys",
                    "m5_sells",
                    "m5_buyers",
                    "m5_sellers",
                    "buy_pressure_ratio",
                    "buyer_breadth_ratio",
                    "price_change_m5",
                    "price_change_m15",
                }
            )

        for field in ("m5_buyers", "m5_sellers"):
            if self._market_field_absent(snapshot, field):
                unavailable.add(field)

        identity_counts_zero = m5_buyers == 0 and m5_sellers == 0
        identity_series_missing = int(snapshot.get("unique_traders_m5", 0) or 0) <= 0
        has_trade_activity = (
            volume_m5 > 0.0
            or volume_m15 > 0.0
            or m5_buys > 0
            or m5_sells > 0
            or log_event_count_m5 > 0
            or log_buy_count_m5 > 0
            or log_sell_count_m5 > 0
        )
        if identity_counts_zero and identity_series_missing and has_trade_activity:
            unavailable.update({"m5_buyers", "m5_sellers", "buyer_breadth_ratio"})

        if ("m5_buyers" in unavailable) or ("m5_sellers" in unavailable):
            unavailable.add("buyer_breadth_ratio")
        if self._market_field_absent(snapshot, "m5_buys") or self._market_field_absent(snapshot, "m5_sells"):
            unavailable.add("buy_pressure_ratio")

        if "m5_buyers" in unavailable:
            snapshot["m5_buyers"] = None
        if "m5_sellers" in unavailable:
            snapshot["m5_sellers"] = None
        if "buyer_breadth_ratio" in unavailable:
            snapshot["buyer_breadth_ratio"] = None

        snapshot["_market_unavailable_fields"] = sorted(unavailable)
        snapshot["_market_data_complete"] = len(unavailable) == 0
        return snapshot

    def _build_canonical_snapshot(
        self,
        *,
        request: MarketSnapshotRequest,
        vendor_snapshot: dict,
        tape_snapshot: dict | None,
    ) -> dict:
        vendor = self._sanitize_snapshot(vendor_snapshot)
        cached = self._sanitize_snapshot(request.cached_snapshot or {})
        tape = self._sanitize_snapshot(tape_snapshot or {})

        if request.tape_as_primary and tape:
            tape_source = str(tape.get("_market_data_source") or self._tape_source_for_request(request))
            merged = dict(tape)
            merged["_market_data_source"] = tape_source
            merged["_market_data_primary"] = tape_source
            if vendor:
                self._record_market_data_disagreements(merged, vendor)
            merged = self._merge_fill_missing(merged, vendor)
            merged = self._merge_fill_missing(merged, cached)
            if vendor:
                merged["_market_data_vendor"] = str(vendor.get("_market_data_source") or "market")
                merged["_market_data_source"] = f'{merged["_market_data_source"]}+vendor'
            elif cached:
                merged["_market_data_source"] = f'{merged["_market_data_source"]}+cache'
            return merged

        merged = self._merge_fill_missing(vendor, cached)
        if request.use_tape and tape:
            tape_source = str(tape.get("_market_data_source") or self._tape_source_for_request(request))
            if not merged:
                merged = dict(tape)
                merged["_market_data_source"] = tape_source
                merged["_market_data_primary"] = tape_source
                return merged

            merged["_market_data_source"] = str(merged.get("_market_data_source") or "market")
            self._record_market_data_disagreements(tape, merged)
            for key in (
                "price_usd",
                "volume_m1",
                "price_change_m1",
                "buy_volume_m5_usd",
                "sell_volume_m5_usd",
                "buy_sell_volume_ratio",
                "unique_traders_m5",
                "two_sided_signer_ratio",
                "same_signer_flip_ratio",
                "top_signer_trade_share",
                "log_event_count_m5",
                "log_buy_count_m5",
                "log_sell_count_m5",
                "decoded_trade_count_m5",
                "tape_decode_coverage_ratio",
                "tape_coverage_quality",
            ):
                if key in tape and tape.get(key) is not None:
                    merged[key] = tape.get(key)

            merged = self._merge_fill_missing(
                merged,
                tape,
                fields=(
                    "price_usd",
                    "liq_usd",
                    "liq_known",
                    "price_change_m5",
                    "price_change_m15",
                    "volume_m1",
                    "volume_m5",
                    "volume_m15",
                    "volume_m30",
                    "buy_volume_m5_usd",
                    "sell_volume_m5_usd",
                    "buy_sell_volume_ratio",
                    "m5_buys",
                    "m5_sells",
                    "m5_buyers",
                    "m5_sellers",
                    "buy_pressure_ratio",
                    "buyer_breadth_ratio",
                    "log_event_count_m5",
                    "log_buy_count_m5",
                    "log_sell_count_m5",
                    "decoded_trade_count_m5",
                    "tape_decode_coverage_ratio",
                    "tape_coverage_quality",
                    "pairs",
                ),
            )
            merged["_market_data_source"] = f'{merged["_market_data_source"]}+{tape_source}'
        return merged

    def _record_market_data_disagreements(
        self,
        primary_snapshot: dict,
        comparison_snapshot: dict,
    ) -> None:
        if not primary_snapshot or not comparison_snapshot:
            return
        fields = (
            "liq_usd",
            "price_usd",
            "price_change_m1",
            "price_change_m5",
            "price_change_m15",
            "volume_m1",
            "volume_m5",
            "volume_m15",
            "volume_m30",
            "buy_volume_m5_usd",
            "sell_volume_m5_usd",
            "buy_sell_volume_ratio",
            "m5_buys",
            "m5_sells",
            "m5_buyers",
            "m5_sellers",
            "buy_pressure_ratio",
            "buyer_breadth_ratio",
        )
        disagreements = set(primary_snapshot.get("_market_data_disagreements") or [])
        for field in fields:
            if field not in primary_snapshot or field not in comparison_snapshot:
                continue
            primary_value = primary_snapshot.get(field)
            comparison_value = comparison_snapshot.get(field)
            if primary_value is None or comparison_value is None:
                continue
            if self._market_values_materially_differ(primary_value, comparison_value):
                disagreements.add(field)
        if disagreements:
            primary_snapshot["_market_data_disagreements"] = sorted(disagreements)

    def _market_values_materially_differ(self, first, second) -> bool:
        try:
            first_float = float(first)
            second_float = float(second)
        except (TypeError, ValueError):
            return first != second
        if first_float == second_float:
            return False
        scale = max(abs(first_float), abs(second_float), 1.0)
        return abs(first_float - second_float) / scale >= 0.05

    def _merge_fill_missing(
        self,
        base_snapshot: dict,
        fallback_snapshot: dict,
        *,
        fields: tuple[str, ...] | None = None,
    ) -> dict:
        if not fallback_snapshot:
            return dict(base_snapshot or {})
        if not base_snapshot:
            return dict(fallback_snapshot)

        merged = dict(base_snapshot)
        keys = fields or tuple(key for key in fallback_snapshot.keys() if not key.startswith("_"))
        for key in keys:
            fallback_value = fallback_snapshot.get(key)
            if key == "pairs":
                if not merged.get(key) and fallback_value:
                    merged[key] = fallback_value
                continue
            if self._market_value_missing(merged.get(key)) and not self._market_value_missing(fallback_value):
                merged[key] = fallback_value
        return merged

    def _sanitize_snapshot(self, snapshot: dict) -> dict:
        cleaned = dict(snapshot or {})
        cleaned.pop("_market_unavailable_fields", None)
        cleaned.pop("_market_data_complete", None)
        return cleaned

    def _apply_central_price_metrics(
        self,
        *,
        request: MarketSnapshotRequest,
        snapshot: dict,
        tape_snapshot: dict | None,
    ) -> dict:
        merged = dict(snapshot or {})
        observed_at, price_usd, price_source = self._select_price_sample(
            request=request,
            snapshot=merged,
            tape_snapshot=tape_snapshot,
        )
        if price_usd > 0.0 and observed_at > 0.0:
            derived_price_change_m1 = self._derive_price_change_m1(
                mint=request.mint,
                observed_at=observed_at,
                current_price_usd=price_usd,
                preferred_source=(
                    price_source
                    if price_source in {"pumpswap_tape", "raydium_tape"}
                    else None
                ),
            )
            if derived_price_change_m1 is not None:
                provider_price_change_m1 = merged.get("price_change_m1")
                if (
                    request.trade_venue == TradeVenue.PUMPSWAP
                    or provider_price_change_m1 is None
                ):
                    merged["price_change_m1"] = derived_price_change_m1
                    merged["_derived_price_change_m1"] = True
                    merged["_price_change_m1_source"] = (
                        f"{price_source}_series"
                        if price_source in {"pumpswap_tape", "raydium_tape"}
                        else "market_snapshot_series"
                    )
            self._record_price_sample(
                mint=request.mint,
                observed_at=observed_at,
                price_usd=price_usd,
                source=price_source,
            )
        return merged

    def _select_price_sample(
        self,
        *,
        request: MarketSnapshotRequest,
        snapshot: dict,
        tape_snapshot: dict | None,
    ) -> tuple[float, float, str]:
        now = time.time()
        if (
            request.trade_venue in {TradeVenue.PUMPSWAP, TradeVenue.RAYDIUM}
            and request.use_tape
            and tape_snapshot
        ):
            tape_price = float((tape_snapshot or {}).get("price_usd", 0.0) or 0.0)
            tape_observed_at = float((tape_snapshot or {}).get("updated_at") or 0.0)
            if tape_price > 0.0:
                return (
                    tape_observed_at if tape_observed_at > 0.0 else now,
                    tape_price,
                    str((tape_snapshot or {}).get("_market_data_source") or self._tape_source_for_request(request)),
                )
        snapshot_price = float(snapshot.get("price_usd", 0.0) or 0.0)
        snapshot_observed_at = float(snapshot.get("updated_at") or 0.0)
        if snapshot_price > 0.0:
            return (
                snapshot_observed_at if snapshot_observed_at > 0.0 else now,
                snapshot_price,
                str(snapshot.get("_market_data_source") or "market_snapshot"),
            )
        return now, 0.0, "market_snapshot"

    def _derive_price_change_m1(
        self,
        *,
        mint: str,
        observed_at: float,
        current_price_usd: float,
        preferred_source: str | None = None,
    ) -> float | None:
        if current_price_usd <= 0.0 or observed_at <= 0.0:
            return None
        series = list(self._price_series.get(mint, ()))
        if not series:
            return None

        history_points: list[tuple[float, float, float]] = []
        for point in series:
            if not isinstance(point, dict):
                continue
            ts = float(point.get("ts", 0.0) or 0.0)
            prior_price_usd = float(point.get("price_usd", 0.0) or 0.0)
            source = str(point.get("source") or "")
            if ts <= 0.0 or prior_price_usd <= 0.0 or ts >= observed_at:
                continue
            if preferred_source and source != preferred_source:
                continue
            age_seconds = observed_at - ts
            if age_seconds > 150.0:
                continue
            history_points.append((ts, prior_price_usd, age_seconds))
        if not history_points:
            return None

        preferred = [point for point in history_points if 45.0 <= point[2] <= 75.0]
        candidates = preferred or [point for point in history_points if point[2] >= 20.0]
        if not candidates:
            return None
        _anchor_ts, anchor_price_usd, _anchor_age_seconds = min(
            candidates,
            key=lambda point: abs(point[2] - 60.0),
        )
        if anchor_price_usd <= 0.0:
            return None
        return ((current_price_usd - anchor_price_usd) / anchor_price_usd) * 100.0

    def _record_price_sample(
        self,
        *,
        mint: str,
        observed_at: float,
        price_usd: float,
        source: str,
    ) -> None:
        if not mint or observed_at <= 0.0 or price_usd <= 0.0:
            return
        series = self._price_series.setdefault(mint, deque())
        min_ts = observed_at - self.price_series_max_age_seconds
        while series and float(series[0].get("ts", 0.0) or 0.0) < min_ts:
            series.popleft()
        if series and abs(float(series[-1].get("ts", 0.0) or 0.0) - observed_at) < 1e-6:
            series[-1] = {
                "ts": observed_at,
                "price_usd": price_usd,
                "source": source,
            }
            return
        series.append(
            {
                "ts": observed_at,
                "price_usd": price_usd,
                "source": source,
            }
        )
