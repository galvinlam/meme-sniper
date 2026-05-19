"""Prescore formula for meme coin screening."""

from dataclasses import dataclass
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class PrescoreInputs:
    mint: str
    virtual_liq_usd: float
    vol_usd_5m: float
    buy_pressure_5m: float  # buys/sells ratio (e.g. 2.5 = 2.5x more buys than sells)
    unique_buyers_5m: int
    social_meta: float  # 0.0-1.0 from get_social_score_from_pumpfun_metadata
    social_proxy: Optional[float] = None  # computed if None


@dataclass
class PrescoreResult:
    mint: str
    prescore: float
    qualified: bool
    # Components
    virtual_liq_score: float
    social_score: float
    social_proxy: float
    social_meta: float
    buy_pressure_score: float
    buyers_score: float
    vol_score: float
    bp_norm: float


def _clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value between min and max."""
    return max(min_val, min(max_val, value))


def compute_prescore(
    inputs: PrescoreInputs,
    # Thresholds — all passed by caller from ConfigManager
    liq_threshold_usd: float = 50_000.0,
    vol_threshold_usd: float = 20_000.0,
    buyers_threshold: int = 20,
    buy_pressure_threshold: float = 3.0,
    qualified_threshold: float = 0.65,
) -> PrescoreResult:
    """
    Compute prescore from inputs.

    Formula (weights locked):
      buyers_score = min(unique_buyers_5m / buyers_threshold, 1.0)
      bp_norm      = clamp((buy_pressure_5m - 1.0) / 2.0, 0.0, 1.0)
      vol_score    = min(vol_usd_5m / vol_threshold_usd, 1.0)
      social_proxy = 0.4*buyers_score + 0.4*bp_norm + 0.2*vol_score
      social_score = 0.6*social_proxy + 0.4*social_meta
      prescore     = (
          0.4 * min(virtual_liq_usd / liq_threshold_usd, 1.0) +
          0.3 * social_score +
          0.3 * min(buy_pressure_5m / buy_pressure_threshold, 1.0)
      )
      qualified = prescore >= qualified_threshold
    """
    # Component scores
    buyers_score = min(inputs.unique_buyers_5m / buyers_threshold, 1.0)
    bp_norm = _clamp((inputs.buy_pressure_5m - 1.0) / 2.0, 0.0, 1.0)
    vol_score = min(inputs.vol_usd_5m / vol_threshold_usd, 1.0)

    # Social proxy (computed from on-chain signals)
    social_proxy = 0.4 * buyers_score + 0.4 * bp_norm + 0.2 * vol_score

    # Final social score combines proxy with metadata score
    social_score = 0.6 * social_proxy + 0.4 * inputs.social_meta

    # Virtual liquidity score (capped at 1.0)
    virtual_liq_score = min(inputs.virtual_liq_usd / liq_threshold_usd, 1.0)

    # Buy pressure score (capped at 1.0)
    buy_pressure_score = min(inputs.buy_pressure_5m / buy_pressure_threshold, 1.0)

    # Final prescore
    prescore = (
        0.4 * virtual_liq_score +
        0.3 * social_score +
        0.3 * buy_pressure_score
    )

    qualified = prescore >= qualified_threshold

    logger.debug("prescore_computed", mint=inputs.mint, prescore=prescore, qualified=qualified)

    return PrescoreResult(
        mint=inputs.mint,
        prescore=prescore,
        qualified=qualified,
        virtual_liq_score=virtual_liq_score,
        social_score=social_score,
        social_proxy=social_proxy,
        social_meta=inputs.social_meta,
        buy_pressure_score=buy_pressure_score,
        buyers_score=buyers_score,
        vol_score=vol_score,
        bp_norm=bp_norm,
    )