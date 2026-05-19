from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TrendStreakState:
    build_streak: int
    hold_streak: int
    fade_streak: int


def evaluate_ratio_trend(
    *,
    previous: Optional[float],
    current: float,
    build_threshold: float,
    hold_threshold: float,
    fade_threshold: float,
    existing_build_streak: int,
    existing_hold_streak: int,
    existing_fade_streak: int,
) -> TrendStreakState:
    if previous is None or previous <= 0.0 or current <= 0.0:
        return TrendStreakState(
            build_streak=existing_build_streak,
            hold_streak=existing_hold_streak,
            fade_streak=existing_fade_streak,
        )

    ratio = current / previous
    if ratio >= build_threshold:
        return TrendStreakState(
            build_streak=int(existing_build_streak or 0) + 1,
            hold_streak=int(existing_hold_streak or 0) + 1,
            fade_streak=0,
        )
    if ratio <= fade_threshold:
        return TrendStreakState(
            build_streak=0,
            hold_streak=0,
            fade_streak=int(existing_fade_streak or 0) + 1,
        )
    if ratio >= hold_threshold:
        return TrendStreakState(
            build_streak=0,
            hold_streak=int(existing_hold_streak or 0) + 1,
            fade_streak=0,
        )
    return TrendStreakState(
        build_streak=0,
        hold_streak=0,
        fade_streak=0,
    )


def evaluate_buys_trend(
    *,
    previous: Optional[int],
    current: int,
    existing_build_streak: int,
    existing_hold_streak: int,
    existing_fade_streak: int,
) -> TrendStreakState:
    if previous is None or previous <= 0 or current <= 0:
        return TrendStreakState(
            build_streak=existing_build_streak,
            hold_streak=existing_hold_streak,
            fade_streak=existing_fade_streak,
        )

    build_floor = max(previous + 20, int(previous * 1.08))
    hold_floor = max(1, min(previous - 15, int(previous * 0.90)))
    fade_ceiling = max(0, min(previous - 25, int(previous * 0.78)))

    if current >= build_floor:
        return TrendStreakState(
            build_streak=int(existing_build_streak or 0) + 1,
            hold_streak=int(existing_hold_streak or 0) + 1,
            fade_streak=0,
        )
    if current <= fade_ceiling:
        return TrendStreakState(
            build_streak=0,
            hold_streak=0,
            fade_streak=int(existing_fade_streak or 0) + 1,
        )
    if current >= hold_floor:
        return TrendStreakState(
            build_streak=0,
            hold_streak=int(existing_hold_streak or 0) + 1,
            fade_streak=0,
        )
    return TrendStreakState(
        build_streak=0,
        hold_streak=0,
        fade_streak=0,
    )
