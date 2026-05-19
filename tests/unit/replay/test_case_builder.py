from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from src.replay.case_builder import HistoricalReplayCaseBuilder, format_summary
from src.services.ledger import SignalRecord
from src.services.signal_quality_store import SignalQualityStore


def make_signal(signal_id: str = "sig-1", mint: str = "mint-1", *, timestamp: str = "2026-04-01T18:00:00Z") -> SignalRecord:
    return SignalRecord(
        signal_id=signal_id,
        mint=mint,
        source="pump_grad",
        conviction=82.0,
        conviction_level="MEDIUM",
        peak_prescore=0.0,
        pre_boost=0.0,
        liq_usd=22_000.0,
        price_change_m5=45.0,
        volume_m5=5_000.0,
        volume_m15=9_000.0,
        volume_acceleration=2.0,
        m5_buys=20,
        m5_sells=5,
        m5_buyers=18,
        m5_sellers=5,
        buy_pressure_ratio=0.8,
        buyer_breadth_ratio=0.7,
        momentum_score=81.0,
        structure_score=68.0,
        maturity_score=57.0,
        maturity_delta=8.5,
        new_buyers_ratio=0.9,
        top_wallet_share_estimate=0.1,
        cycle_count=4,
        bot_id="SE",
        timestamp=timestamp,
        source_detail="no_watchlist_context",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        pool_address="pool-1",
        lp_mint="lp-1",
        price_usd_at_signal=0.00001234,
        conviction_model="unified_maturity",
        maturity_phase="ignition",
        signal_profile="early_sniper",
        continuation_style="broad_continuation",
        is_mature=False,
        risk_flags=["thin_liquidity"],
    )


def make_quality_record(signal_id: str = "sig-1") -> dict[str, object]:
    return {
        "signal_id": signal_id,
        "mint": "mint-1",
        "score": 82.0,
        "conviction": 82.0,
        "signal_timestamp": "2026-04-01T18:00:00Z",
        "created_at": 1_717_000_000.0,
        "last_checked_at": 1_717_000_600.0,
        "latest": {
            "captured_at": "2026-04-01T18:25:00Z",
            "age_seconds": 1500.0,
            "market_state": "dead",
            "liq_usd": 11_000.0,
            "price_change_m5": 15.0,
            "volume_m5": 2_000.0,
            "m5_buys": 12,
            "m5_sells": 9,
        },
        "horizons": {
            "m5": {
                "captured_at": "2026-04-01T18:05:00Z",
                "age_seconds": 300.0,
                "market_state": "holding",
                "liq_usd": 21_000.0,
                "price_change_m5": 8.0,
                "volume_m5": 4_500.0,
                "m5_buys": 18,
                "m5_sells": 5,
            },
            "m15": {
                "captured_at": "2026-04-01T18:15:00Z",
                "age_seconds": 900.0,
                "market_state": "fading",
                "liq_usd": 18_000.0,
                "price_change_m5": 12.0,
                "volume_m5": 3_300.0,
                "m5_buys": 15,
                "m5_sells": 8,
            },
        },
    }


def make_builder() -> HistoricalReplayCaseBuilder:
    ledger = MagicMock()
    quality_store = MagicMock(spec=SignalQualityStore)
    return HistoricalReplayCaseBuilder(ledger, quality_store)


class TestHistoricalReplayCaseBuilder:
    def test_build_case_uses_quality_trajectory(self):
        builder = make_builder()
        signal = make_signal()
        quality = make_quality_record()

        case = builder.build_case(signal, quality)

        assert case.mint == "mint-1"
        assert case.signal_id == "sig-1"
        assert case.signal_snapshot["signal_source"] == "ledger"
        assert case.signal_snapshot["signal_quality_joined"] is True
        assert case.provider_context["signal_quality"]["horizon_labels"] == ["m5", "m15"]
        assert case.strategy_context["latest_market_state"] == "dead"
        assert [update.raw.get("label") for update in case.se_updates] == ["m5", "m15", "latest"]
        assert [entry["horizon"] for entry in case.market_outcome.market_horizons] == ["m5", "m10", "m15", "m30"]
        assert case.market_outcome.market_horizons[0]["approximate"] is False
        assert case.market_outcome.market_horizons[1]["approximate"] is True
        assert case.market_outcome.market_horizons[3]["approximate"] is True
        assert case.market_outcome.forward_horizons["m10"]["source_labels"] == ["m5", "m15"]
        assert case.market_outcome.forward_horizons["m30"]["approximate"] is True
        assert case.market_outcome.forward_price_path[1]["horizon"] == "m10"
        assert case.market_outcome.horizon_returns["m30"] == 16.5
        assert case.market_outcome.final_action == "exit"
        assert case.market_outcome.realized_pnl_pct == 16.5
        assert case.trade_outcome.final_action == "exit"
        assert case.trade_outcome.realized_pnl_pct == 16.5
        assert case.market_outcome.max_favorable_excursion_pct == 16.5
        assert case.market_outcome.max_adverse_excursion_pct == 0.0
        assert case.metadata["quality_joined"] is True
        assert case.metadata["quality_horizon_count"] == 2
        assert case.metadata["forward_horizon_approximate_labels"] == ["m10", "m30"]
        assert case.metadata["enrichment_used"] is False

    async def test_build_recent_cases_joins_ledger_and_quality_store(self):
        ledger = MagicMock()
        quality_store = MagicMock(spec=SignalQualityStore)
        signal_a = make_signal("sig-a", "mint-a")
        signal_b = make_signal("sig-b", "mint-b")
        ledger.list_recent = AsyncMock(return_value=[signal_a, signal_b])
        quality_store.get = AsyncMock(side_effect=[make_quality_record("sig-a"), None])
        builder = HistoricalReplayCaseBuilder(ledger, quality_store)

        cases, summary = await builder.build_recent_cases(limit=2)

        assert len(cases) == 1
        assert cases[0].signal_id == "sig-a"
        assert summary["signals_scanned"] == 2
        assert summary["quality_matched"] == 1
        assert summary["quality_missing"] == 1
        assert summary["cases_built"] == 1
        assert summary["horizon_updates"] == 3
        ledger.list_recent.assert_awaited_once_with(limit=2)
        assert quality_store.get.await_count == 2

    def test_write_jsonl_and_summary(self, tmp_path: Path):
        builder = make_builder()
        case = builder.build_case(make_signal(), make_quality_record())
        output = tmp_path / "cases.jsonl"

        written = builder.write_jsonl(output, [case])
        summary = builder.summarize_cases([case])

        assert written == 1
        payload = json.loads(output.read_text().strip())
        assert payload["signal_id"] == "sig-1"
        assert payload["market_outcome"]["final_action"] == "exit"
        assert payload["market_outcome"]["market_horizons"][1]["horizon"] == "m10"
        assert payload["market_outcome"]["forward_horizons"]["m10"]["source_labels"] == ["m5", "m15"]
        assert payload["market_outcome"]["horizon_returns"]["m30"] == 16.5
        assert payload["trade_outcome"]["final_action"] == "exit"
        assert summary["cases"] == 1
        assert summary["horizon_updates"] == 3
        assert format_summary({"a": 1}) == json.dumps({"a": 1}, sort_keys=True)
