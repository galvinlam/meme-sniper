from scripts.audit_direct_pools import (
    direct_pool_window_outcome,
    simulate_direct_pool_scalp_strategy,
    summarize_direct_pool_audit_history,
    summarize_direct_pool_scalp_strategy,
)


def audit_row(ts, age, price, liq=80_000.0, buys=18, sells=1, buyers=14, unique=16):
    return {
        "ts": ts,
        "launch_age_seconds": age,
        "price_usd": price,
        "liq_usd": liq,
        "m5_buys": buys,
        "m5_sells": sells,
        "m5_buyers": buyers,
        "unique_traders_m5": unique,
        "buy_pressure_ratio": buys / max(1, buys + sells),
        "volume_m5": 100.0,
        "buy_volume_m5_usd": 90.0,
        "sell_volume_m5_usd": 10.0,
        "price_change_m1": 5.0,
        "price_change_m5": 1.0,
    }


def test_direct_pool_window_outcome_ignores_rows_after_launch_window():
    first_pass = audit_row(ts=1_040.0, age=40.0, price=1.0)
    rows = [
        first_pass,
        audit_row(ts=1_720.0, age=720.0, price=1.25),
        audit_row(ts=1_900.0, age=900.0, price=1.20),
        audit_row(ts=2_200.0, age=1_200.0, price=5.0),
    ]

    out12 = direct_pool_window_outcome(rows, first_pass, 12 * 60)
    out15 = direct_pool_window_outcome(rows, first_pass, 15 * 60)

    assert out12["max_return_pct"] == 25.0
    assert out12["last_return_pct"] == 25.0
    assert out15["max_return_pct"] == 25.0
    assert out15["last_return_pct"] == 20.0
    assert out15["artifact_like"] is False


def test_summarize_direct_pool_audit_history_reports_launch_relative_12m_15m():
    rows_by_mint = {
        "mint1": [
            audit_row(ts=1_029.0, age=29.0, price=0.9),
            audit_row(ts=1_040.0, age=40.0, price=1.0),
            audit_row(ts=1_780.0, age=780.0, price=1.3),
            audit_row(ts=1_950.0, age=950.0, price=3.0),
        ]
    }

    summary = summarize_direct_pool_audit_history(rows_by_mint)

    assert summary["pass_mints"] == 1
    passer = summary["passers"][0]
    assert passer["first_pass_age_seconds"] == 29.0
    assert passer["outcome_12m"]["max_return_pct"] == 11.11
    assert passer["outcome_15m"]["max_return_pct"] == 44.44
    assert summary["outcome_summary"]["12m"]["clean_median_max_return_pct"] == 11.11
    assert summary["outcome_summary"]["15m"]["clean_median_max_return_pct"] == 44.44


def test_summarize_direct_pool_audit_history_accepts_sampled_tape_with_strong_wss_activity():
    row = audit_row(ts=1_030.0, age=30.0, price=1.0, buys=4, sells=1, buyers=0, unique=0)
    row.update(
        {
            "log_event_count_m5": 32,
            "log_buy_count_m5": 27,
            "log_sell_count_m5": 5,
            "decoded_trade_count_m5": 5,
            "tape_decode_coverage_ratio": 0.15625,
            "tape_coverage_quality": "sampled",
            "buy_pressure_ratio": 0.84375,
            "buy_volume_m5_usd": 176.0,
            "sell_volume_m5_usd": 44.0,
            "volume_m5": 220.0,
            "price_change_m1": 9.0,
            "price_change_m5": 9.0,
        }
    )

    summary = summarize_direct_pool_audit_history({"mint1": [row]})

    assert summary["pass_mints"] == 1
    passer = summary["passers"][0]
    assert passer["m5_buyers"] == 0
    assert passer["effective_total_trades"] == 32
    assert passer["tape_coverage_quality"] == "sampled"


def test_summarize_direct_pool_audit_history_rejects_unsafe_source_detail():
    unsafe = audit_row(ts=1_030.0, age=30.0, price=1.0)
    unsafe["source_detail"] = "direct_pool_token_safety_pending"
    safe = audit_row(ts=2_030.0, age=30.0, price=1.0)
    safe["source_detail"] = "direct_pool"
    rows_by_mint = {
        "unsafe": [unsafe],
        "safe": [safe, audit_row(ts=2_400.0, age=400.0, price=1.3)],
    }

    summary = summarize_direct_pool_audit_history(rows_by_mint)

    assert summary["pass_mints"] == 1
    assert summary["passers"][0]["mint"] == "safe"
    assert summary["passers"][0]["source_detail"] == "direct_pool"


def test_summarize_direct_pool_audit_history_accepts_lp_control_risk():
    creator_controls = audit_row(ts=1_030.0, age=30.0, price=1.0)
    creator_controls["source_detail"] = "direct_pool_creator_controls_lp"
    lp_pending = audit_row(ts=2_030.0, age=30.0, price=1.0)
    lp_pending["source_detail"] = "direct_pool_lp_control_pending"
    rows_by_mint = {
        "creator_controls": [creator_controls],
        "lp_pending": [lp_pending],
    }

    summary = summarize_direct_pool_audit_history(rows_by_mint)

    assert summary["pass_mints"] == 2
    assert summary["safety_blocked_market_qualified_mints"] == 0
    assert {row["source_detail"] for row in summary["passers"]} == {
        "direct_pool_creator_controls_lp",
        "direct_pool_lp_control_pending",
    }


def test_summarize_direct_pool_audit_history_rejects_present_but_empty_source_detail():
    unknown = audit_row(ts=1_030.0, age=30.0, price=1.0)
    unknown["source_detail"] = ""
    legacy = audit_row(ts=2_030.0, age=30.0, price=1.0)
    rows_by_mint = {
        "unknown": [unknown],
        "legacy": [legacy],
    }

    summary = summarize_direct_pool_audit_history(rows_by_mint)

    assert summary["pass_mints"] == 1
    assert summary["passers"][0]["mint"] == "legacy"


def test_summarize_direct_pool_audit_history_reports_token_safety_blocked_market_passers():
    unsafe = audit_row(ts=1_030.0, age=30.0, price=1.0)
    unsafe["source_detail"] = "direct_pool_token_safety_pending"
    weak_unsafe = audit_row(ts=2_030.0, age=30.0, price=1.0, buys=4, sells=4, buyers=3, unique=4)
    weak_unsafe["source_detail"] = "direct_pool_token_safety_pending"
    rows_by_mint = {
        "unsafe": [unsafe, audit_row(ts=1_300.0, age=300.0, price=1.4)],
        "weak_unsafe": [weak_unsafe],
    }

    summary = summarize_direct_pool_audit_history(rows_by_mint)

    assert summary["pass_mints"] == 0
    assert summary["safety_blocked_market_qualified_mints"] == 1
    blocked = summary["safety_blocked_market_qualified"][0]
    assert blocked["mint"] == "unsafe"
    assert blocked["source_detail"] == "direct_pool_token_safety_pending"
    assert blocked["safety_block_reason"] == "token_safety_pending"
    assert blocked["outcome_12m"]["max_return_pct"] == 40.0
    assert summary["safety_blocked_outcome_summary"]["12m"]["clean_median_max_return_pct"] == 40.0


def test_direct_pool_scalp_strategy_requires_strong_confirmation_after_twenty_five_seconds():
    first_pass = audit_row(ts=1_025.0, age=25.0, price=1.0)
    weak_confirmation_row = audit_row(ts=1_031.0, age=31.0, price=1.01, buys=10, sells=8, buyers=8, unique=10)
    confirmed = audit_row(ts=1_051.0, age=51.0, price=1.03)
    target = audit_row(ts=1_140.0, age=140.0, price=1.25)

    result = simulate_direct_pool_scalp_strategy([first_pass, weak_confirmation_row, confirmed, target], first_pass)

    assert result["trade"] is True
    assert result["entry_delay_seconds"] == 26.0
    assert result["exit_reason"] == "target"
    assert result["pnl_pct"] == 15.0


def test_direct_pool_scalp_strategy_skips_without_strict_confirmation():
    first_pass = audit_row(ts=1_025.0, age=25.0, price=1.0)
    weak = audit_row(ts=1_051.0, age=51.0, price=1.02, buys=6, sells=5, buyers=5, unique=6)

    result = simulate_direct_pool_scalp_strategy([first_pass, weak], first_pass)

    assert result["trade"] is False
    assert result["skip_reason"] == "no_confirm"


def test_direct_pool_scalp_strategy_exits_if_no_meaningful_rise_in_sixty_seconds():
    first_pass = audit_row(ts=1_025.0, age=25.0, price=1.0)
    confirmed = audit_row(ts=1_051.0, age=51.0, price=1.01)
    stalled = audit_row(ts=1_115.0, age=115.0, price=1.02)

    result = simulate_direct_pool_scalp_strategy([first_pass, confirmed, stalled], first_pass)

    assert result["trade"] is True
    assert result["exit_reason"] == "no_rise_60s"
    assert result["pnl_pct"] == -4.01


def test_direct_pool_scalp_strategy_treats_zero_liquidity_as_rug():
    first_pass = audit_row(ts=1_025.0, age=25.0, price=1.0)
    confirmed = audit_row(ts=1_051.0, age=51.0, price=1.01)
    rug = audit_row(ts=1_110.0, age=110.0, price=0.01, liq=0.0)

    result = simulate_direct_pool_scalp_strategy([first_pass, confirmed, rug], first_pass)

    assert result["trade"] is True
    assert result["exit_reason"] == "rug"
    assert result["pnl_pct"] == -90.0


def test_summarize_direct_pool_scalp_strategy_reports_accepted_lp_risk_candidates():
    winner = audit_row(ts=1_025.0, age=25.0, price=1.0)
    winner["source_detail"] = "direct_pool_creator_controls_lp"
    winner_confirm = audit_row(ts=1_051.0, age=51.0, price=1.01)
    winner_confirm["source_detail"] = "direct_pool_creator_controls_lp"
    winner_target = audit_row(ts=1_120.0, age=120.0, price=1.22)

    skipped = audit_row(ts=2_025.0, age=25.0, price=1.0)
    skipped["source_detail"] = "direct_pool_lp_control_pending"
    skipped_weak = audit_row(ts=2_051.0, age=51.0, price=1.01, buys=6, sells=6, buyers=5, unique=6)
    skipped_weak["source_detail"] = "direct_pool_lp_control_pending"

    summary = summarize_direct_pool_scalp_strategy(
        {
            "winner": [winner, winner_confirm, winner_target],
            "skipped": [skipped, skipped_weak],
        }
    )

    assert summary["candidate_mints"] == 2
    assert summary["trades"] == 1
    assert summary["skips"] == 1
    assert summary["exits"]["target"] == 1
    assert summary["total_pnl_units"] == 0.15
    assert summary["by_block_reason"]["creator_controls_lp"]["trades"] == 1
    assert summary["by_block_reason"]["lp_control_pending"]["skips"] == 1
