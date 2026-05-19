from src.utils.market_identity import normalize_buyer_identity_payload


def test_normalize_buyer_identity_payload_clears_false_zero_identity():
    payload = {
        "buyer_identity_available": True,
        "m5_buyers": 0,
        "m5_sellers": 0,
        "buyer_breadth_ratio": 0.0,
        "unique_traders_m5": 0,
        "m5_buys": 120,
        "m5_sells": 80,
        "volume_m5": 15000.0,
        "volume_m15": 25000.0,
    }

    normalized = normalize_buyer_identity_payload(payload)

    assert normalized["buyer_identity_available"] is False
    assert normalized["m5_buyers"] is None
    assert normalized["m5_sellers"] is None
    assert normalized["buyer_breadth_ratio"] is None


def test_normalize_buyer_identity_payload_preserves_real_identity():
    payload = {
        "buyer_identity_available": True,
        "m5_buyers": 45,
        "m5_sellers": 12,
        "buyer_breadth_ratio": 0.79,
        "unique_traders_m5": 88,
        "m5_buys": 120,
        "m5_sells": 80,
        "volume_m5": 15000.0,
        "volume_m15": 25000.0,
    }

    normalized = normalize_buyer_identity_payload(payload)

    assert normalized == payload
