from dataclasses import dataclass
import structlog

logger = structlog.get_logger(__name__)

@dataclass
class TradeWindow:
    mint: str
    window_seconds: float
    buy_count: int = 0
    sell_count: int = 0
    volume_usd: float = 0.0

    @property
    def buy_sell_ratio(self) -> float:
        if self.sell_count == 0:
            return float(self.buy_count)
        return self.buy_count / self.sell_count

    @property
    def unique_buyer_estimate(self) -> int:
        return self.buy_count  # proxy, good enough


def extract_trade_window_from_dexscreener(mint: str, dex_data: dict, window_seconds: float = 300.0) -> TradeWindow:
    """Extract 5m metrics from DexScreener batch_get_token_data response dict.
    dex_data = {"has_raydium_pair": bool, "liq_usd": float, "pairs": [...], ...}
    Uses most liquid pair. Returns zero TradeWindow on any error. Never raises."""
    try:
        pairs = dex_data.get("pairs", [])
        if not pairs:
            return TradeWindow(mint=mint, window_seconds=window_seconds)
        best = max(pairs, key=lambda p: _floatish((p.get("liquidity") or {}).get("usd", 0.0)))
        txns_m5 = best.get("txns", {}).get("m5", {})
        return TradeWindow(
            mint=mint, window_seconds=window_seconds,
            buy_count=int(_floatish(txns_m5.get("buys", 0))),
            sell_count=int(_floatish(txns_m5.get("sells", 0))),
            volume_usd=_floatish(best.get("volume", {}).get("m5", 0.0)),
        )
    except Exception as e:
        logger.warning("extract_trade_window_failed", mint=mint, error=str(e))
        return TradeWindow(mint=mint, window_seconds=window_seconds)


def _floatish(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def get_volume_usd_from_dex(mint: str, dex_data: dict) -> float:
    return extract_trade_window_from_dexscreener(mint, dex_data).volume_usd

def get_buy_sell_ratio_from_dex(mint: str, dex_data: dict) -> float:
    return extract_trade_window_from_dexscreener(mint, dex_data).buy_sell_ratio

def get_unique_buyers_estimate_from_dex(mint: str, dex_data: dict) -> int:
    return extract_trade_window_from_dexscreener(mint, dex_data).unique_buyer_estimate
