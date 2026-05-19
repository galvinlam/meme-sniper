from scripts.market_pulse import classify_market, select_pair_for_context


def test_select_pair_for_context_prefers_tracked_raydium_pool_over_larger_pumpswap_pair():
    pairs = [
        {
            "dexId": "pumpswap",
            "pairAddress": "pump-pair",
            "liquidity": {"usd": 300_000},
        },
        {
            "dexId": "raydium",
            "pairAddress": "ray-pair",
            "liquidity": {"usd": 55_000},
        },
    ]

    selected = select_pair_for_context(pairs, venue="raydium", pool_address="ray-pair")

    assert selected["pairAddress"] == "ray-pair"


def test_select_pair_for_context_uses_raydium_pair_when_pool_is_unknown():
    pairs = [
        {
            "dexId": "pumpswap",
            "pairAddress": "pump-pair",
            "liquidity": {"usd": 300_000},
        },
        {
            "dexId": "raydium-clmm",
            "pairAddress": "ray-pair",
            "liquidity": {"usd": 55_000},
        },
    ]

    selected = select_pair_for_context(pairs, venue="raydium")

    assert selected["pairAddress"] == "ray-pair"


def test_raydium_market_classification_does_not_use_wrong_venue_gecko_top_pool():
    dex = {
        "pair_address": "ray-pair",
        "liq_usd": 4_000.0,
        "volume_m5": 0.0,
        "price_change_m5": 0.0,
    }
    gecko = {
        "pool_address": "pump-pair",
        "liq_usd": 300_000.0,
        "volume_m5": 25_000.0,
        "price_change_m5": 5.0,
    }

    state = classify_market(None, dex, gecko, venue="raydium")

    assert state == "dead"
