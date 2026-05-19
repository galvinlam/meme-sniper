import pytest
import asyncio

from src.domain.models import TradeVenue
from src.services.market_snapshot_service import MarketSnapshotRequest, MarketSnapshotService


class _StubClient:
    def __init__(self, payload: dict[str, dict]):
        self.payload = payload
        self.calls: list[list[str]] = []

    async def batch_get_token_data(self, mints: list[str]) -> dict[str, dict]:
        self.calls.append(list(mints))
        return {mint: dict(self.payload.get(mint, {})) for mint in mints}


class _SlowStubClient(_StubClient):
    async def batch_get_token_data(self, mints: list[str]) -> dict[str, dict]:
        await asyncio.sleep(0.05)
        return await super().batch_get_token_data(mints)


class _StubTapeStore:
    def __init__(self, payload: dict[str, dict]):
        self.payload = payload
        self.calls: list[tuple[list[str], float | None]] = []

    async def get_snapshots(self, mints: list[str], *, max_age_seconds: float | None = None) -> dict[str, dict]:
        self.calls.append((list(mints), max_age_seconds))
        return {mint: dict(self.payload.get(mint, {})) for mint in mints if mint in self.payload}


class TestMarketSnapshotService:
    async def test_defaults_favor_snapshot_reuse_and_tight_gecko_budget(self):
        service = MarketSnapshotService()

        assert service.cache_ttl_seconds == 15.0
        assert service.refresh_interval_seconds == 10.0
        assert service.gecko_high_priority_cap == 4
        assert service.gecko_medium_priority_cap == 1
        assert service.gecko_rate_limit_cooldown_seconds == 120.0

    async def test_pumpswap_prefers_gecko_and_uses_dex_only_to_fill_missing_fields(self):
        gecko = _StubClient(
            {
                "mint1": {
                    "liq_usd": 25_000.0,
                    "liq_known": True,
                    "volume_m5": 0.0,
                    "m5_buys": 0,
                }
            }
        )
        dex = _StubClient(
            {
                "mint1": {
                    "liq_usd": 19_000.0,
                    "liq_known": True,
                    "volume_m5": 12_000.0,
                    "m5_buys": 44,
                }
            }
        )
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="mint1",
                    trade_venue=TradeVenue.PUMPSWAP,
                    market_tier="high",
                    allow_single_mint_gecko=True,
                )
            ]
        )

        snapshot = result["mint1"]
        assert snapshot["_market_data_source"] == "gecko"
        assert snapshot["liq_usd"] == 25_000.0
        assert snapshot["volume_m5"] == 12_000.0
        assert snapshot["m5_buys"] == 44
        assert gecko.calls == [["mint1"]]
        assert dex.calls == [["mint1"]]

    async def test_raydium_prefers_dex_when_gecko_materiality_not_required(self):
        gecko = _StubClient({"mint2": {"liq_usd": 30_000.0, "liq_known": True}})
        dex = _StubClient({"mint2": {"liq_usd": 28_000.0, "liq_known": True, "m5_buys": 12}})
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="mint2",
                    trade_venue=TradeVenue.RAYDIUM,
                    gecko_materiality_required=False,
                )
            ]
        )

        snapshot = result["mint2"]
        assert snapshot["_market_data_source"] == "dexscreener"
        assert snapshot["liq_usd"] == 28_000.0
        assert snapshot["m5_buys"] == 12
        assert dex.calls == [["mint2"]]
        assert gecko.calls == []

    async def test_raydium_uses_gecko_fallback_when_dex_lacks_decision_windows(self):
        gecko = _StubClient(
            {
                "mint_ray": {
                    "liq_usd": 60_500.0,
                    "liq_known": True,
                    "price_change_m15": 9.2,
                    "volume_m15": 24_000.0,
                    "volume_m30": 50_000.0,
                    "m5_buyers": 90,
                    "m5_sellers": 24,
                }
            }
        )
        dex = _StubClient(
            {
                "mint_ray": {
                    "liq_usd": 60_000.0,
                    "liq_known": True,
                    "price_change_m5": 0.9,
                    "volume_m5": 6_400.0,
                    "m5_buys": 150,
                    "m5_sells": 45,
                }
            }
        )
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="mint_ray",
                    trade_venue=TradeVenue.RAYDIUM,
                    market_tier="medium",
                    allow_single_mint_gecko=True,
                    gecko_materiality_required=True,
                )
            ]
        )

        snapshot = result["mint_ray"]
        assert snapshot["_market_data_source"] == "dexscreener"
        assert snapshot["_market_data_fallback"] == "gecko"
        assert snapshot["volume_m5"] == 6_400.0
        assert snapshot["m5_buys"] == 150
        assert snapshot["volume_m15"] == 24_000.0
        assert snapshot["price_change_m15"] == 9.2
        assert dex.calls == [["mint_ray"]]
        assert gecko.calls == [["mint_ray"]]

    async def test_dex_missing_buyer_identity_does_not_force_gecko_fallback(self):
        gecko = _StubClient({"mint2": {"liq_usd": 30_000.0, "liq_known": True, "m5_buyers": 44}})
        dex = _StubClient(
            {
                "mint2": {
                    "liq_usd": 28_000.0,
                    "liq_known": True,
                    "volume_m5": 14_000.0,
                    "volume_m15": 28_000.0,
                    "m5_buys": 12,
                    "m5_sells": 8,
                }
            }
        )
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [MarketSnapshotRequest(mint="mint2", trade_venue=TradeVenue.PUMPSWAP, market_tier="medium")]
        )

        snapshot = result["mint2"]
        assert snapshot["_market_data_source"] == "dexscreener"
        assert snapshot["volume_m5"] == 14_000.0
        assert snapshot["m5_buys"] == 12
        assert gecko.calls == []
        assert dex.calls == [["mint2"]]

    async def test_cache_reuses_recent_snapshot(self):
        gecko = _StubClient({"mint3": {"liq_usd": 10_000.0, "liq_known": True}})
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=None,
            cache_ttl_seconds=60.0,
            gecko_medium_priority_cap=2,
        )

        req = [MarketSnapshotRequest(mint="mint3", trade_venue=TradeVenue.PUMPSWAP)]
        first = await service.batch_get(req)
        second = await service.batch_get(req)

        assert first["mint3"]["liq_usd"] == 10_000.0
        assert second["mint3"]["liq_usd"] == 10_000.0
        assert gecko.calls == [["mint3"]]

    async def test_refresh_registered_fetches_union_once(self):
        gecko = _StubClient(
            {
                "mint_a": {"liq_usd": 11_000.0, "liq_known": True},
                "mint_b": {"liq_usd": 12_000.0, "liq_known": True},
            }
        )
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=None,
            cache_ttl_seconds=60.0,
            gecko_medium_priority_cap=2,
        )

        await service.replace_interest(
            "hotlist",
            [MarketSnapshotRequest(mint="mint_a", trade_venue=TradeVenue.PUMPSWAP)],
        )
        await service.replace_interest(
            "tracking",
            [
                MarketSnapshotRequest(mint="mint_a", trade_venue=TradeVenue.PUMPSWAP),
                MarketSnapshotRequest(mint="mint_b", trade_venue=TradeVenue.PUMPSWAP),
            ],
        )

        await service.refresh_registered()

        assert gecko.calls == [["mint_a", "mint_b"]]

    async def test_clear_interest_removes_stale_mints_from_refresh(self):
        gecko = _StubClient(
            {
                "mint_a": {"liq_usd": 11_000.0, "liq_known": True},
                "mint_b": {"liq_usd": 12_000.0, "liq_known": True},
            }
        )
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=None,
            cache_ttl_seconds=0.0,
            gecko_medium_priority_cap=2,
        )

        await service.replace_interest(
            "hotlist",
            [
                MarketSnapshotRequest(mint="mint_a", trade_venue=TradeVenue.PUMPSWAP),
                MarketSnapshotRequest(mint="mint_b", trade_venue=TradeVenue.PUMPSWAP),
            ],
        )
        await service.refresh_registered()
        await service.replace_interest(
            "hotlist",
            [MarketSnapshotRequest(mint="mint_b", trade_venue=TradeVenue.PUMPSWAP)],
        )
        await service.refresh_registered()

        assert gecko.calls == [["mint_a", "mint_b"], ["mint_b"]]

    async def test_concurrent_snapshot_requests_share_one_vendor_fetch(self):
        gecko = _SlowStubClient({"mint_shared": {"liq_usd": 15_000.0, "liq_known": True}})
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=None,
            cache_ttl_seconds=60.0,
            gecko_high_priority_cap=1,
        )
        requests = [
            MarketSnapshotRequest(
                mint="mint_shared",
                trade_venue=TradeVenue.PUMPSWAP,
                market_tier="high",
            )
        ]

        first, second = await asyncio.gather(
            service.batch_get(requests),
            service.batch_get(requests),
        )

        assert first["mint_shared"]["liq_usd"] == 15_000.0
        assert second["mint_shared"]["liq_usd"] == 15_000.0
        assert gecko.calls == [["mint_shared"]]

    async def test_direct_pool_prefers_vendor_and_overlays_tape_microstructure(self):
        gecko = _StubClient(
            {
                "mint4": {
                    "liq_usd": 25_000.0,
                    "liq_known": True,
                    "volume_m5": 12_000.0,
                    "m5_buys": 44,
                }
            }
        )
        tape = _StubTapeStore(
            {
                "mint4": {
                    "unique_traders_m5": 22,
                    "volume_m1": 4_000.0,
                    "m5_buyers": 18,
                }
            }
        )
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=None,
            tape_store=tape,
            cache_ttl_seconds=0.0,
        )

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="mint4",
                    trade_venue=TradeVenue.PUMPSWAP,
                    use_tape=True,
                    tape_as_primary=False,
                    tape_max_age_seconds=60.0,
                )
            ]
        )

        snapshot = result["mint4"]
        assert snapshot["_market_data_source"] == "gecko+pumpswap_tape"
        assert snapshot["liq_usd"] == 25_000.0
        assert snapshot["volume_m5"] == 12_000.0
        assert snapshot["unique_traders_m5"] == 22
        assert snapshot["volume_m1"] == 4_000.0
        assert snapshot["m5_buyers"] == 18
        assert tape.calls == [(["mint4"], 60.0)]

    async def test_pumpswap_graduate_prefers_tape_and_fills_missing_vendor_fields(self):
        gecko = _StubClient(
            {
                "mint5": {
                    "liq_usd": 21_000.0,
                    "liq_known": True,
                    "volume_m5": 15_000.0,
                }
            }
        )
        tape = _StubTapeStore(
            {
                "mint5": {
                    "price_change_m1": 4.2,
                    "volume_m1": 2_500.0,
                }
            }
        )
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=None,
            tape_store=tape,
            cache_ttl_seconds=0.0,
        )

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="mint5",
                    trade_venue=TradeVenue.PUMPSWAP,
                    use_tape=True,
                    tape_as_primary=True,
                    tape_max_age_seconds=45.0,
                )
            ]
        )

        snapshot = result["mint5"]
        assert snapshot["_market_data_source"] == "pumpswap_tape+vendor"
        assert snapshot["price_change_m1"] == 4.2
        assert snapshot["volume_m1"] == 2_500.0
        assert snapshot["liq_usd"] == 21_000.0
        assert snapshot["volume_m5"] == 15_000.0

    async def test_pumpswap_derives_m1_from_tape_price_series(self):
        gecko = _StubClient({"mint6": {"liq_usd": 22_000.0, "liq_known": True}})
        tape = _StubTapeStore(
            {
                "mint6": {
                    "price_usd": 1.00,
                    "price_change_m1": 0.0,
                    "liq_usd": 22_000.0,
                    "liq_known": True,
                    "volume_m5": 12_000.0,
                    "m5_buys": 80,
                    "m5_buyers": 50,
                    "updated_at": 1_000.0,
                }
            }
        )
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=None,
            tape_store=tape,
            cache_ttl_seconds=0.0,
        )
        request = MarketSnapshotRequest(
            mint="mint6",
            trade_venue=TradeVenue.PUMPSWAP,
            use_tape=True,
            tape_as_primary=True,
            tape_max_age_seconds=45.0,
        )

        first = await service.batch_get([request])
        assert first["mint6"]["price_change_m1"] == 0.0

        tape.payload["mint6"] = {
            "price_usd": 1.20,
            "price_change_m1": 0.0,
            "liq_usd": 24_000.0,
            "liq_known": True,
            "volume_m5": 18_000.0,
            "m5_buys": 110,
            "m5_buyers": 70,
            "updated_at": 1_060.0,
        }
        second = await service.batch_get([request])

        assert second["mint6"]["price_change_m1"] == pytest.approx(20.0)
        assert second["mint6"]["_derived_price_change_m1"] is True
        assert second["mint6"]["_price_change_m1_source"] == "pumpswap_tape_series"

    async def test_low_tier_pumpswap_uses_dex_only(self):
        gecko = _StubClient({"mint7": {"liq_usd": 31_000.0, "liq_known": True}})
        dex = _StubClient({"mint7": {"liq_usd": 29_000.0, "liq_known": True, "m5_buys": 18}})
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get([
            MarketSnapshotRequest(mint="mint7", trade_venue=TradeVenue.PUMPSWAP, market_tier="low")
        ])

        snapshot = result["mint7"]
        assert snapshot["liq_usd"] == 29_000.0
        assert snapshot["m5_buys"] == 18
        assert snapshot["_market_data_source"] == "dexscreener"
        assert dex.calls == [["mint7"]]
        assert gecko.calls == []

    async def test_gecko_fetch_is_pruned_by_priority_caps(self):
        gecko = _StubClient(
            {
                "high1": {"liq_usd": 20_000.0, "liq_known": True, "volume_m5": 10_000.0, "m5_buys": 50, "m5_buyers": 30},
                "med1": {"liq_usd": 21_000.0, "liq_known": True, "volume_m5": 11_000.0, "m5_buys": 55, "m5_buyers": 35},
            }
        )
        dex = _StubClient(
            {
                "high2": {"liq_usd": 22_000.0, "liq_known": True},
                "med2": {"liq_usd": 23_000.0, "liq_known": True},
            }
        )
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=dex,
            cache_ttl_seconds=0.0,
            gecko_high_priority_cap=1,
            gecko_medium_priority_cap=1,
        )

        await service.batch_get(
            [
                MarketSnapshotRequest(mint="high1", trade_venue=TradeVenue.PUMPSWAP, market_tier="high", allow_single_mint_gecko=True),
                MarketSnapshotRequest(mint="high2", trade_venue=TradeVenue.PUMPSWAP, market_tier="high", allow_single_mint_gecko=True),
                MarketSnapshotRequest(mint="med1", trade_venue=TradeVenue.PUMPSWAP, market_tier="medium", allow_single_mint_gecko=True),
                MarketSnapshotRequest(mint="med2", trade_venue=TradeVenue.PUMPSWAP, market_tier="medium", allow_single_mint_gecko=True),
            ]
        )

        assert gecko.calls == [["high1"], ["med1"]]
        assert dex.calls == [["med1", "med2"], ["high1", "high2"]]

    async def test_medium_tier_pumpswap_can_skip_vendor_when_fresh_tape_is_complete(self):
        gecko = _StubClient({"mint_local": {"liq_usd": 31_000.0, "liq_known": True}})
        dex = _StubClient({"mint_local": {"liq_usd": 29_000.0, "liq_known": True}})
        tape = _StubTapeStore(
            {
                "mint_local": {
                    "price_usd": 0.0042,
                    "updated_at": 1_000.0,
                    "liq_usd": 27_500.0,
                    "liq_known": True,
                    "price_change_m1": 5.0,
                    "price_change_m5": 18.0,
                    "price_change_m15": 24.0,
                    "volume_m1": 6_000.0,
                    "volume_m5": 24_000.0,
                    "volume_m15": 58_000.0,
                    "m5_buys": 170,
                    "m5_sells": 61,
                    "buy_pressure_ratio": 0.736,
                    "unique_traders_m5": 88,
                }
            }
        )
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=dex,
            tape_store=tape,
            cache_ttl_seconds=0.0,
        )

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="mint_local",
                    trade_venue=TradeVenue.PUMPSWAP,
                    market_tier="medium",
                    use_tape=True,
                    tape_as_primary=True,
                    tape_max_age_seconds=45.0,
                    skip_vendor_if_local_complete=True,
                )
            ]
        )

        snapshot = result["mint_local"]
        assert snapshot["_market_data_source"] == "pumpswap_tape"
        assert snapshot["volume_m5"] == 24_000.0
        assert snapshot["m5_buys"] == 170
        assert gecko.calls == []
        assert dex.calls == []

    async def test_low_tier_can_skip_vendor_with_complete_cached_snapshot(self):
        gecko = _StubClient({"mint_cached": {"liq_usd": 31_000.0, "liq_known": True}})
        dex = _StubClient({"mint_cached": {"liq_usd": 29_000.0, "liq_known": True}})
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=dex,
            cache_ttl_seconds=0.0,
        )

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="mint_cached",
                    trade_venue=TradeVenue.PUMPSWAP,
                    market_tier="low",
                    cached_snapshot={
                        "_market_data_source": "hotlist_cache_bootstrap",
                        "liq_usd": 26_000.0,
                        "liq_known": True,
                        "price_change_m5": 9.0,
                        "price_change_m15": 14.0,
                        "volume_m5": 17_500.0,
                        "volume_m15": 42_000.0,
                        "m5_buys": 120,
                        "m5_sells": 48,
                        "m5_buyers": 82,
                        "m5_sellers": 30,
                        "buy_pressure_ratio": 0.714,
                        "buyer_breadth_ratio": 0.732,
                    },
                    skip_vendor_if_local_complete=True,
                )
            ]
        )

        snapshot = result["mint_cached"]
        assert snapshot["_market_data_source"] == "hotlist_cache_bootstrap"
        assert snapshot["volume_m15"] == 42_000.0
        assert snapshot["m5_buyers"] == 82
        assert gecko.calls == []
        assert dex.calls == []

    async def test_low_tier_dex_snapshot_marks_buyer_identity_unavailable(self):
        dex = _StubClient({
            "mint8": {
                "liq_usd": 18_000.0,
                "liq_known": True,
                "volume_m5": 9_000.0,
                "volume_m15": 21_000.0,
                "m5_buys": 120,
                "m5_sells": 60,
            }
        })
        service = MarketSnapshotService(gecko_client=None, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get([
            MarketSnapshotRequest(mint="mint8", trade_venue=TradeVenue.PUMPSWAP, market_tier="low")
        ])

        snapshot = result["mint8"]
        assert snapshot["m5_buys"] == 120
        assert "m5_buyers" in snapshot["_market_unavailable_fields"]
        assert "m5_sellers" in snapshot["_market_unavailable_fields"]
        assert "buyer_breadth_ratio" in snapshot["_market_unavailable_fields"]

    async def test_missing_buyer_identity_fields_are_normalized_to_none(self):
        gecko = _StubClient(
            {
                "mint_missing": {
                    "liq_usd": 22_000.0,
                    "liq_known": True,
                    "volume_m5": 14_000.0,
                    "volume_m15": 30_000.0,
                    "m5_buys": 120,
                    "m5_sells": 80,
                    "m5_buyers": None,
                    "m5_sellers": None,
                }
            }
        )
        service = MarketSnapshotService(gecko_client=gecko, dex_client=None, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [MarketSnapshotRequest(mint="mint_missing", trade_venue=TradeVenue.PUMPSWAP, market_tier="high")]
        )

        snapshot = result["mint_missing"]
        assert snapshot["m5_buyers"] is None
        assert snapshot["m5_sellers"] is None
        assert snapshot["buyer_breadth_ratio"] is None
        assert "m5_buyers" in snapshot["_market_unavailable_fields"]
        assert "m5_sellers" in snapshot["_market_unavailable_fields"]
        assert "buyer_breadth_ratio" in snapshot["_market_unavailable_fields"]

    async def test_single_mint_high_tier_request_does_not_hit_gecko_without_explicit_opt_in(self):
        gecko = _StubClient({"solo": {"liq_usd": 42_000.0, "liq_known": True}})
        dex = _StubClient({"solo": {"liq_usd": 39_000.0, "liq_known": True, "volume_m5": 11_000.0}})
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="solo",
                    trade_venue=TradeVenue.PUMPSWAP,
                    market_tier="high",
                )
            ]
        )

        assert result["solo"]["_market_data_source"] == "dexscreener"
        assert gecko.calls == []
        assert dex.calls == [["solo"]]

    async def test_single_mint_gecko_refresh_requires_explicit_opt_in(self):
        gecko = _StubClient({"solo": {"liq_usd": 42_000.0, "liq_known": True}})
        dex = _StubClient({"solo": {"liq_usd": 39_000.0, "liq_known": True}})
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="solo",
                    trade_venue=TradeVenue.PUMPSWAP,
                    market_tier="high",
                    allow_single_mint_gecko=True,
                )
            ]
        )

        assert result["solo"]["_market_data_source"] == "gecko"
        assert gecko.calls == [["solo"]]

    async def test_repeated_single_mint_gecko_refresh_is_suppressed_by_per_mint_cooldown(self):
        gecko = _StubClient(
            {
                "solo": {
                    "liq_usd": 42_000.0,
                    "liq_known": True,
                    "volume_m5": 12_000.0,
                    "m5_buys": 120,
                    "m5_buyers": 80,
                    "m5_sellers": 40,
                }
            }
        )
        dex = _StubClient({"solo": {"liq_usd": 39_000.0, "liq_known": True, "volume_m5": 10_000.0}})
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=dex,
            cache_ttl_seconds=0.0,
            gecko_single_mint_cooldown_seconds=60.0,
        )
        request = MarketSnapshotRequest(
            mint="solo",
            trade_venue=TradeVenue.PUMPSWAP,
            market_tier="high",
            allow_single_mint_gecko=True,
        )

        first = await service.batch_get([request])
        second = await service.batch_get([request])

        assert first["solo"]["_market_data_source"] == "gecko"
        assert second["solo"]["_market_data_source"] == "dexscreener"
        assert gecko.calls == [["solo"]]
        assert dex.calls == [["solo"]]

    async def test_raydium_screening_can_stay_dex_only_even_when_gecko_has_data(self):
        gecko = _StubClient({"ray": {"liq_usd": 82_000.0, "liq_known": True, "m5_buyers": 70}})
        dex = _StubClient({"ray": {"liq_usd": 79_000.0, "liq_known": True, "volume_m15": 65_000.0}})
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="ray",
                    trade_venue=TradeVenue.RAYDIUM,
                    market_tier="high",
                    gecko_materiality_required=False,
                )
            ]
        )

        assert result["ray"]["_market_data_source"] == "dexscreener"
        assert gecko.calls == []
        assert dex.calls == [["ray"]]

    async def test_raydium_request_can_explicitly_allow_material_gecko_fallback(self):
        gecko = _StubClient({"ray": {"liq_usd": 82_000.0, "liq_known": True, "m5_buyers": 70}})
        dex = _StubClient({"ray": {}})
        service = MarketSnapshotService(gecko_client=gecko, dex_client=dex, cache_ttl_seconds=0.0)

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="ray",
                    trade_venue=TradeVenue.RAYDIUM,
                    market_tier="high",
                    gecko_materiality_required=True,
                    allow_single_mint_gecko=True,
                )
            ]
        )

        assert result["ray"]["_market_data_source"] == "dexscreener"
        assert result["ray"]["_market_data_fallback"] == "gecko"
        assert result["ray"]["liq_usd"] == 82_000.0
        assert gecko.calls == [["ray"]]

    async def test_raydium_can_use_fresh_tape_as_primary_and_skip_vendor(self):
        gecko = _StubClient({"ray_tape": {"liq_usd": 90_000.0, "liq_known": True}})
        dex = _StubClient({"ray_tape": {"liq_usd": 85_000.0, "liq_known": True}})
        raydium_tape = _StubTapeStore(
            {
                "ray_tape": {
                    "price_usd": 0.0042,
                    "updated_at": 1_000.0,
                    "liq_usd": 88_000.0,
                    "liq_known": True,
                    "price_change_m1": 3.5,
                    "price_change_m5": 14.0,
                    "price_change_m15": 19.0,
                    "volume_m1": 7_500.0,
                    "volume_m5": 32_000.0,
                    "volume_m15": 78_000.0,
                    "m5_buys": 190,
                    "m5_sells": 72,
                    "m5_buyers": 84,
                    "m5_sellers": 31,
                    "buy_pressure_ratio": 0.725,
                    "buyer_breadth_ratio": 0.321,
                    "unique_traders_m5": 103,
                }
            }
        )
        service = MarketSnapshotService(
            gecko_client=gecko,
            dex_client=dex,
            raydium_tape_store=raydium_tape,
            cache_ttl_seconds=0.0,
        )

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="ray_tape",
                    trade_venue=TradeVenue.RAYDIUM,
                    market_tier="medium",
                    use_tape=True,
                    tape_as_primary=True,
                    tape_max_age_seconds=30.0,
                    skip_vendor_if_local_complete=True,
                )
            ]
        )

        snapshot = result["ray_tape"]
        assert snapshot["_market_data_source"] == "raydium_tape"
        assert snapshot["_market_data_primary"] == "raydium_tape"
        assert snapshot["liq_usd"] == 88_000.0
        assert snapshot["volume_m5"] == 32_000.0
        assert snapshot["m5_buys"] == 190
        assert snapshot["_market_data_complete"] is True
        assert raydium_tape.calls == [(["ray_tape"], 30.0)]
        assert gecko.calls == []
        assert dex.calls == []

    async def test_tape_primary_records_vendor_disagreement_without_overwriting_tape(self):
        dex = _StubClient(
            {
                "ray_disagree": {
                    "liq_usd": 20_000.0,
                    "liq_known": True,
                    "volume_m5": 0.0,
                    "m5_buys": 0,
                    "m5_sells": 0,
                }
            }
        )
        raydium_tape = _StubTapeStore(
            {
                "ray_disagree": {
                    "liq_usd": 76_000.0,
                    "liq_known": True,
                    "volume_m5": 28_000.0,
                    "volume_m15": 70_000.0,
                    "m5_buys": 160,
                    "m5_sells": 65,
                    "m5_buyers": 70,
                    "m5_sellers": 28,
                    "buy_pressure_ratio": 0.711,
                    "buyer_breadth_ratio": 0.311,
                    "updated_at": 1_000.0,
                }
            }
        )
        service = MarketSnapshotService(
            gecko_client=None,
            dex_client=dex,
            raydium_tape_store=raydium_tape,
            cache_ttl_seconds=0.0,
        )

        result = await service.batch_get(
            [
                MarketSnapshotRequest(
                    mint="ray_disagree",
                    trade_venue=TradeVenue.RAYDIUM,
                    market_tier="low",
                    use_tape=True,
                    tape_as_primary=True,
                    tape_max_age_seconds=30.0,
                    skip_vendor_if_local_complete=False,
                )
            ]
        )

        snapshot = result["ray_disagree"]
        assert snapshot["_market_data_source"] == "raydium_tape+vendor"
        assert snapshot["liq_usd"] == 76_000.0
        assert snapshot["volume_m5"] == 28_000.0
        assert snapshot["m5_buys"] == 160
        assert sorted(snapshot["_market_data_disagreements"]) == [
            "liq_usd",
            "m5_buys",
            "m5_sells",
            "volume_m5",
        ]
        assert dex.calls == [["ray_disagree"]]
