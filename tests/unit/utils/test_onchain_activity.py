"""Tests for onchain_activity.py — DexScreener-based extraction."""
import pytest
from src.utils.onchain_activity import (
    TradeWindow,
    extract_trade_window_from_dexscreener,
    get_volume_usd_from_dex,
    get_buy_sell_ratio_from_dex,
    get_unique_buyers_estimate_from_dex,
)


class TestTradeWindow:
    """Test TradeWindow dataclass and properties."""

    def test_trade_window_defaults(self):
        tw = TradeWindow(mint="abc", window_seconds=300.0)
        assert tw.mint == "abc"
        assert tw.window_seconds == 300.0
        assert tw.buy_count == 0
        assert tw.sell_count == 0
        assert tw.volume_usd == 0.0

    def test_trade_window_buy_sell_ratio_normal(self):
        tw = TradeWindow(mint="x", window_seconds=300.0, buy_count=10, sell_count=2)
        assert tw.buy_sell_ratio == 5.0

    def test_trade_window_buy_sell_ratio_no_sells(self):
        tw = TradeWindow(mint="x", window_seconds=300.0, buy_count=5, sell_count=0)
        assert tw.buy_sell_ratio == 5.0

    def test_trade_window_buy_sell_ratio_no_trades(self):
        tw = TradeWindow(mint="x", window_seconds=300.0, buy_count=0, sell_count=0)
        assert tw.buy_sell_ratio == 0.0

    def test_trade_window_buy_sell_ratio_buy_zero(self):
        tw = TradeWindow(mint="x", window_seconds=300.0, buy_count=0, sell_count=5)
        assert tw.buy_sell_ratio == 0.0

    def test_unique_buyer_estimate(self):
        tw = TradeWindow(mint="x", window_seconds=300.0, buy_count=15, sell_count=3)
        assert tw.unique_buyer_estimate == 15  # equals buy_count


class TestExtractTradeWindow:
    """Test extract_trade_window_from_dexscreener."""

    def dex_data(self, pairs):
        """Helper to build dex_data."""
        return {"has_raydium_pair": True, "liq_usd": 10000.0, "pairs": pairs}

    def single_pair(self, buys=10, sells=3, vol=5000.0, liq=10000.0):
        return {
            "liquidity": {"usd": liq},
            "txns": {"m5": {"buys": buys, "sells": sells}},
            "volume": {"m5": vol},
        }

    def test_happy_path(self):
        dex_data = self.dex_data([self.single_pair(buys=10, sells=3, vol=5000.0)])
        tw = extract_trade_window_from_dexscreener("mint123", dex_data)
        assert tw.mint == "mint123"
        assert tw.buy_count == 10
        assert tw.sell_count == 3
        assert tw.volume_usd == 5000.0
        assert tw.buy_sell_ratio == pytest.approx(10 / 3)

    def test_multi_pair_picks_highest_liq(self):
        pair_low = self.single_pair(buys=1, sells=1, vol=100.0, liq=1000.0)
        pair_high = self.single_pair(buys=50, sells=10, vol=25000.0, liq=50000.0)
        dex_data = self.dex_data([pair_low, pair_high])
        tw = extract_trade_window_from_dexscreener("mint456", dex_data)
        assert tw.buy_count == 50
        assert tw.sell_count == 10
        assert tw.volume_usd == 25000.0

    def test_empty_pairs_returns_zeros(self):
        dex_data = {"has_raydium_pair": False, "liq_usd": 0.0, "pairs": []}
        tw = extract_trade_window_from_dexscreener("mint789", dex_data)
        assert tw.buy_count == 0
        assert tw.sell_count == 0
        assert tw.volume_usd == 0.0

    def test_missing_pairs_key_returns_zeros(self):
        dex_data = {"has_raydium_pair": True}
        tw = extract_trade_window_from_dexscreener("mint000", dex_data)
        assert tw.buy_count == 0
        assert tw.sell_count == 0
        assert tw.volume_usd == 0.0

    def test_missing_txns_key_returns_zeros(self):
        pair = {"liquidity": {"usd": 1000.0}, "volume": {"m5": 500.0}}
        dex_data = self.dex_data([pair])
        tw = extract_trade_window_from_dexscreener("mint111", dex_data)
        assert tw.buy_count == 0
        assert tw.sell_count == 0
        assert tw.volume_usd == 500.0  # volume still parses

    def test_missing_m5_key_returns_zeros(self):
        pair = {"liquidity": {"usd": 1000.0}, "txns": {}, "volume": {"m5": 500.0}}
        dex_data = self.dex_data([pair])
        tw = extract_trade_window_from_dexscreener("mint222", dex_data)
        assert tw.buy_count == 0
        assert tw.sell_count == 0

    def test_malformed_liquidity_logs_warning(self):
        pair = {"liquidity": "bad_data", "volume": {"m5": 100.0}}
        dex_data = self.dex_data([pair])
        tw = extract_trade_window_from_dexscreener("mint333", dex_data)
        assert tw.buy_count == 0
        assert tw.sell_count == 0
        assert tw.volume_usd == 0.0

    def test_string_numbers_parsed(self):
        pair = {
            "liquidity": {"usd": 1000.0},
            "txns": {"m5": {"buys": "25", "sells": "5"}},
            "volume": {"m5": "1500.0"},
        }
        dex_data = self.dex_data([pair])
        tw = extract_trade_window_from_dexscreener("mint444", dex_data)
        assert tw.buy_count == 25
        assert tw.sell_count == 5
        assert tw.volume_usd == 1500.0


class TestPublicAPI:
    """Test public convenience functions."""

    def sample_dex_data(self):
        return {
            "has_raydium_pair": True,
            "liq_usd": 50000.0,
            "pairs": [{
                "liquidity": {"usd": 50000.0},
                "txns": {"m5": {"buys": 30, "sells": 6}},
                "volume": {"m5": 10000.0},
            }],
        }

    def test_get_volume_usd_from_dex(self):
        vol = get_volume_usd_from_dex("m1", self.sample_dex_data())
        assert vol == 10000.0

    def test_get_buy_sell_ratio_from_dex(self):
        ratio = get_buy_sell_ratio_from_dex("m2", self.sample_dex_data())
        assert ratio == pytest.approx(5.0)

    def test_get_unique_buyers_estimate_from_dex(self):
        estimate = get_unique_buyers_estimate_from_dex("m3", self.sample_dex_data())
        assert estimate == 30

    def test_public_api_returns_zero_on_error(self):
        bad_data = {"pairs": [{"liquidity": None}]}
        assert get_volume_usd_from_dex("m", bad_data) == 0.0
        assert get_buy_sell_ratio_from_dex("m", bad_data) == 0.0
        assert get_unique_buyers_estimate_from_dex("m", bad_data) == 0

    def test_public_api_empty_pairs(self):
        empty_data = {"has_raydium_pair": False, "pairs": []}
        assert get_volume_usd_from_dex("m", empty_data) == 0.0
        assert get_buy_sell_ratio_from_dex("m", empty_data) == 0.0
        assert get_unique_buyers_estimate_from_dex("m", empty_data) == 0
