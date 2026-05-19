from src.services.tracking_trend_evaluator import (
    TrendStreakState,
    evaluate_buys_trend,
    evaluate_ratio_trend,
)


def test_ratio_trend_counts_small_pullback_as_hold():
    trend = evaluate_ratio_trend(
        previous=100.0,
        current=98.0,
        build_threshold=1.05,
        hold_threshold=0.97,
        fade_threshold=0.93,
        existing_build_streak=0,
        existing_hold_streak=2,
        existing_fade_streak=0,
    )

    assert trend == TrendStreakState(build_streak=0, hold_streak=3, fade_streak=0)


def test_ratio_trend_counts_large_pullback_as_fade():
    trend = evaluate_ratio_trend(
        previous=100.0,
        current=91.0,
        build_threshold=1.05,
        hold_threshold=0.97,
        fade_threshold=0.93,
        existing_build_streak=1,
        existing_hold_streak=2,
        existing_fade_streak=0,
    )

    assert trend == TrendStreakState(build_streak=0, hold_streak=0, fade_streak=1)


def test_buys_trend_counts_small_pullback_as_hold():
    trend = evaluate_buys_trend(
        previous=300,
        current=287,
        existing_build_streak=0,
        existing_hold_streak=1,
        existing_fade_streak=0,
    )

    assert trend == TrendStreakState(build_streak=0, hold_streak=2, fade_streak=0)


def test_buys_trend_counts_sharp_drop_as_fade():
    trend = evaluate_buys_trend(
        previous=300,
        current=220,
        existing_build_streak=2,
        existing_hold_streak=1,
        existing_fade_streak=0,
    )

    assert trend == TrendStreakState(build_streak=0, hold_streak=0, fade_streak=1)
