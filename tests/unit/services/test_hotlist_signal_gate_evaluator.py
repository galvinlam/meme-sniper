import pytest

from src.domain.models import TradeVenue
from src.services.hotlist_signal_gate_evaluator import (
    HotlistCurrentTapeGateInput,
    HotlistSignalCycleGateInput,
    HotlistSignalLiquidityGateInput,
    evaluate_current_tape_gate,
    evaluate_signal_cycle_gate,
    evaluate_signal_liquidity_gate,
)


def test_signal_cycle_gate_requires_min_cycles_for_no_context_pumpswap_grad():
    passed, context = evaluate_signal_cycle_gate(
        HotlistSignalCycleGateInput(
            trade_venue="pumpswap",
            is_no_context_pump_grad=True,
            next_cycle_count=3,
            signal_min_cycles_no_context_pumpswap=4,
        )
    )

    assert passed is False
    assert context["signal_min_cycles"] == 4


def test_signal_liquidity_gate_allows_near_floor_exception_for_strong_grad():
    passed, context = evaluate_signal_liquidity_gate(
        HotlistSignalLiquidityGateInput(
            is_pumpswap_grad=True,
            is_early_pumpswap_grad_window=True,
            is_no_context_pump_grad=True,
            conviction=67.9,
            signal_min_liq_usd=20_000.0,
            broad_sponsorship_signal_threshold=68.0,
            liq_usd=19_250.0,
            liq_known=True,
            volume_m5=24_250.0,
            volume_m15=41_856.0,
            volume_acceleration=1.74,
            m5_buys=732,
            m5_buyers=630,
            buy_pressure_ratio=0.802,
            momentum_score=75.6,
            maturity_score=52.4,
            maturity_delta=5.3,
            buyer_identity_available=True,
            buyer_breadth_ratio=0.813,
            price_change_m1=37.8,
            pumpswap_grad_recommended_stage="confirmed",
            pumpswap_grad_should_fire=True,
        )
    )

    assert passed is True
    assert context["gate_signal_liquidity_policy"] == "near_floor_exception"


def test_signal_liquidity_gate_allows_twenty_k_to_twenty_four_k_elite_grad():
    passed, context = evaluate_signal_liquidity_gate(
        HotlistSignalLiquidityGateInput(
            is_pumpswap_grad=True,
            is_early_pumpswap_grad_window=True,
            is_no_context_pump_grad=True,
            conviction=77.32,
            signal_min_liq_usd=24_000.0,
            broad_sponsorship_signal_threshold=68.0,
            liq_usd=20_554.0,
            liq_known=True,
            volume_m5=89_826.0,
            volume_m15=89_826.0,
            volume_acceleration=1.8,
            m5_buys=1_142,
            m5_buyers=918,
            buy_pressure_ratio=0.9018,
            momentum_score=72.0,
            maturity_score=54.0,
            maturity_delta=8.0,
            buyer_identity_available=True,
            buyer_breadth_ratio=0.88,
            price_change_m1=2.4,
            pumpswap_grad_recommended_stage="confirmed",
            pumpswap_grad_should_fire=True,
        )
    )

    assert passed is True
    assert context["gate_signal_liquidity_policy"] == "elite_twenty_k_grad_exception"


def test_signal_liquidity_gate_blocks_elite_grad_below_twenty_k():
    passed, context = evaluate_signal_liquidity_gate(
        HotlistSignalLiquidityGateInput(
            is_pumpswap_grad=True,
            is_early_pumpswap_grad_window=True,
            is_no_context_pump_grad=True,
            conviction=77.32,
            signal_min_liq_usd=24_000.0,
            broad_sponsorship_signal_threshold=68.0,
            liq_usd=19_950.0,
            liq_known=True,
            volume_m5=89_826.0,
            volume_m15=89_826.0,
            volume_acceleration=1.8,
            m5_buys=1_142,
            m5_buyers=918,
            buy_pressure_ratio=0.9018,
            momentum_score=72.0,
            maturity_score=54.0,
            maturity_delta=8.0,
            buyer_identity_available=True,
            buyer_breadth_ratio=0.88,
            price_change_m1=2.4,
            pumpswap_grad_recommended_stage="confirmed",
            pumpswap_grad_should_fire=True,
        )
    )

    assert passed is False
    assert context["gate_signal_liq_floor"] == 24_000.0


def test_signal_liquidity_gate_allows_elite_continuation_near_floor_exception():
    passed, context = evaluate_signal_liquidity_gate(
        HotlistSignalLiquidityGateInput(
            is_pumpswap_grad=True,
            is_early_pumpswap_grad_window=True,
            is_no_context_pump_grad=True,
            conviction=71.93,
            signal_min_liq_usd=20_000.0,
            broad_sponsorship_signal_threshold=68.0,
            liq_usd=19_009.25,
            liq_known=True,
            volume_m5=39_187.27,
            volume_m15=121_984.28,
            volume_acceleration=1.22,
            m5_buys=1669,
            m5_buyers=1325,
            buy_pressure_ratio=0.8321,
            momentum_score=71.4,
            maturity_score=55.2625,
            maturity_delta=16.6135,
            buyer_identity_available=True,
            buyer_breadth_ratio=0.8298,
            price_change_m1=0.4,
            pumpswap_grad_recommended_stage="confirmed",
            pumpswap_grad_should_fire=True,
        )
    )

    assert passed is True
    assert context["gate_signal_liquidity_policy"] == "elite_continuation_near_floor_exception"


def test_signal_liquidity_gate_allows_near_floor_high_participation_exception():
    passed, context = evaluate_signal_liquidity_gate(
        HotlistSignalLiquidityGateInput(
            is_pumpswap_grad=True,
            is_early_pumpswap_grad_window=True,
            is_no_context_pump_grad=True,
            conviction=67.0,
            signal_min_liq_usd=20_000.0,
            broad_sponsorship_signal_threshold=68.0,
            liq_usd=19_650.0,
            liq_known=True,
            volume_m5=32_900.0,
            volume_m15=32_900.0,
            volume_acceleration=1.0,
            m5_buys=1_650,
            m5_buyers=0,
            buy_pressure_ratio=0.79,
            momentum_score=58.0,
            maturity_score=42.0,
            maturity_delta=2.0,
            buyer_identity_available=False,
            buyer_breadth_ratio=0.0,
            price_change_m1=2.0,
            pumpswap_grad_recommended_stage="confirmed",
            pumpswap_grad_should_fire=True,
        )
    )

    assert passed is True
    assert context["gate_signal_liquidity_policy"] == "near_floor_participation_exception"


def test_signal_liquidity_gate_allows_elite_near_floor_participation_cooldown():
    passed, context = evaluate_signal_liquidity_gate(
        HotlistSignalLiquidityGateInput(
            is_pumpswap_grad=True,
            is_early_pumpswap_grad_window=True,
            is_no_context_pump_grad=True,
            conviction=67.28,
            signal_min_liq_usd=20_000.0,
            broad_sponsorship_signal_threshold=68.0,
            liq_usd=18_045.87,
            liq_known=True,
            volume_m5=37_302.74,
            volume_m15=125_232.41,
            volume_acceleration=0.8936,
            m5_buys=2_153,
            m5_buyers=1_545,
            buy_pressure_ratio=0.8642,
            momentum_score=70.0,
            maturity_score=56.886,
            maturity_delta=10.0,
            buyer_identity_available=True,
            buyer_breadth_ratio=0.8397,
            price_change_m1=-2.5608,
            pumpswap_grad_recommended_stage="confirmed",
            pumpswap_grad_should_fire=True,
        )
    )

    assert passed is True
    assert context["gate_signal_liquidity_policy"] == "elite_near_floor_participation_exception"


def test_current_tape_gate_relaxes_thresholds_in_early_window():
    passed, context = evaluate_current_tape_gate(
        HotlistCurrentTapeGateInput(
            trade_venue=TradeVenue.PUMPSWAP,
            liq_usd=40_000.0,
            volume_m5=20_000.0,
            volume_m15=60_000.0,
            volume_m30=80_000.0,
            m5_buys=150,
            m5_sells=60,
            m5_buyers=120,
            buy_pressure_ratio=0.71,
            buyer_identity_available=True,
            buyer_breadth_ratio=0.64,
            volume_acceleration=0.82,
            price_change_m5=12.0,
            maturity_delta=3.0,
            age_seconds=240.0,
            momentum_score=41.0,
            structure_score=43.0,
            price_change_m1=1.8,
            premium=False,
            is_early_pumpswap_grad_window=True,
            premium_current_tape_min_momentum_score=55.0,
            premium_current_tape_min_structure_score=60.0,
            signal_current_tape_min_momentum_score=50.0,
            signal_current_tape_min_structure_score=55.0,
        )
    )

    assert passed is True
    assert context["gate_min_momentum_score"] == pytest.approx(40.0)
    assert context["gate_min_structure_score"] == pytest.approx(42.0)


def test_current_tape_gate_relaxes_high_liq_second_leg_without_ratio_floor():
    passed, context = evaluate_current_tape_gate(
        HotlistCurrentTapeGateInput(
            trade_venue=TradeVenue.PUMPSWAP,
            liq_usd=72_497.21,
            volume_m5=70_272.53,
            volume_m15=70_272.53,
            volume_m30=120_000.0,
            m5_buys=434,
            m5_sells=254,
            m5_buyers=0,
            buy_pressure_ratio=0.6746,
            buyer_identity_available=False,
            buyer_breadth_ratio=0.0,
            volume_acceleration=0.0,
            price_change_m5=5.78,
            maturity_delta=0.0,
            age_seconds=540.0,
            momentum_score=33.0,
            structure_score=51.43,
            price_change_m1=14.78,
            premium=False,
            is_early_pumpswap_grad_window=True,
            premium_current_tape_min_momentum_score=55.0,
            premium_current_tape_min_structure_score=60.0,
            signal_current_tape_min_momentum_score=50.0,
            signal_current_tape_min_structure_score=55.0,
        )
    )

    assert passed is True
    assert context["gate_min_momentum_score"] == pytest.approx(32.0)
