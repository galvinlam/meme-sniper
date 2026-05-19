from src.replay.scoring import action_aggressiveness, canonical_action, compare_ai_to_se


def test_canonical_action_aliases():
    assert canonical_action("protect_only") == "hold"
    assert canonical_action("trim_medium") == "hard_trim"
    assert canonical_action("exit_confirmed") == "exit"


def test_action_aggressiveness_orders_actions():
    assert action_aggressiveness("hold") < action_aggressiveness("soft_trim")
    assert action_aggressiveness("soft_trim") < action_aggressiveness("hard_trim")
    assert action_aggressiveness("hard_trim") < action_aggressiveness("exit")


def test_compare_ai_to_se_returns_useful_fields():
    result = compare_ai_to_se(
        "soft_trim",
        {"market_posture": "healthy"},
        {
            "final_action": "exit",
            "realized_pnl_pct": 9.5,
            "max_favorable_excursion_pct": 32.0,
            "max_adverse_excursion_pct": -4.5,
            "final_price_change_pct": 3.0,
        },
    )
    assert result["agreement"] is False
    assert result["se_action"] == "hold"
    assert result["outcome_label"] == "profitable"
    assert result["realized_pnl_pct"] == 9.5
