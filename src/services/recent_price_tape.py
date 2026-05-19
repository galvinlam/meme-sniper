"""Small recent-price tape guards shared by screening signal paths."""

from typing import Optional

CURRENT_TAPE_RECENT_PRICE_WINDOW_SECONDS = 180.0
CURRENT_TAPE_RECENT_PULLBACK_RED_CANDLE_PCT = -2.5
CURRENT_TAPE_RECENT_LAST_TICK_RED_CANDLE_PCT = -0.5


def _floatish(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def evaluate_recent_price_pullback(
    *,
    price_history: list,
    current_price_usd: float,
    price_change_m1: Optional[float],
    now: float,
    window_seconds: float = CURRENT_TAPE_RECENT_PRICE_WINDOW_SECONDS,
    pullback_red_candle_pct: float = CURRENT_TAPE_RECENT_PULLBACK_RED_CANDLE_PCT,
    last_tick_red_candle_pct: float = CURRENT_TAPE_RECENT_LAST_TICK_RED_CANDLE_PCT,
) -> dict:
    context = {
        "recent_price_pullback_red_candle": False,
        "recent_price_pullback_pct": None,
        "recent_price_last_tick_change_pct": None,
        "recent_price_window_seconds": None,
        "recent_price_samples": 0,
    }
    current_price = _floatish(current_price_usd)
    if current_price <= 0.0:
        return context

    recent_points: list[tuple[float, float]] = []
    for point in list(price_history or []):
        if not isinstance(point, dict):
            continue
        ts = _floatish(point.get("ts"))
        price = _floatish(point.get("price_usd"))
        if ts <= 0.0 or price <= 0.0:
            continue
        if now - ts <= window_seconds:
            recent_points.append((ts, price))
    if not recent_points:
        return context

    recent_points.sort(key=lambda item: item[0])
    latest_prior_price = recent_points[-1][1]
    recent_high = max(price for _ts, price in recent_points)
    pullback_pct = ((current_price / max(recent_high, 1e-12)) - 1.0) * 100.0
    last_tick_change_pct = (
        (current_price / max(latest_prior_price, 1e-12)) - 1.0
    ) * 100.0

    context.update(
        {
            "recent_price_pullback_red_candle": (
                price_change_m1 is None
                and pullback_pct <= pullback_red_candle_pct
                and last_tick_change_pct <= last_tick_red_candle_pct
            ),
            "recent_price_pullback_pct": pullback_pct,
            "recent_price_last_tick_change_pct": last_tick_change_pct,
            "recent_price_window_seconds": max(0.0, now - recent_points[0][0]),
            "recent_price_samples": len(recent_points),
        }
    )
    return context
