"""Ledger service — immutable append-only log of trade signals.

Records every signal at the moment it fires. Outcome tracking is out of scope;
that belongs to an external auditing process that reads from this ledger.
"""

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional
import structlog

from src.infrastructure.valkey_client import ValkeyClient

logger = structlog.get_logger(__name__)

VALKEY_KEY_PREFIX = "ledger"
VALKEY_INDEX_KEY = "ledger:index"


@dataclass
class SignalRecord:
    signal_id: str        # uuid4 string
    mint: str
    source: str           # "pump_grad" | "organic_raydium"
    conviction: float
    conviction_level: str # "HIGH" | "MEDIUM"
    peak_prescore: float
    pre_boost: float
    liq_usd: float
    price_change_m5: float
    volume_m5: float
    volume_m15: float
    volume_acceleration: float
    m5_buys: int
    m5_sells: int
    m5_buyers: int
    m5_sellers: int
    buy_pressure_ratio: float
    buyer_breadth_ratio: float
    momentum_score: float
    structure_score: float
    maturity_score: float
    maturity_delta: float
    new_buyers_ratio: float
    top_wallet_share_estimate: float
    cycle_count: int
    bot_id: str
    timestamp: str        # ISO8601 UTC e.g. "2026-03-21T07:00:00Z"
    unique_traders_m5: int = 0
    two_sided_signer_ratio: float = 0.0
    same_signer_flip_ratio: float = 0.0
    pre_floor_conviction: float = 0.0
    trigger_path: Optional[str] = None
    current_tape_gate: Optional[str] = None
    current_tape_failures: Optional[list[str]] = None
    late_continuation_uplift: float = 0.0
    tradeability_uplift: float = 0.0
    mature_tradeability_uplift: float = 0.0
    ascending_m1_volume_persistence: bool = False
    ascending_m1_volume_fast_track: bool = False
    shadow_archetype: Optional[str] = None
    shadow_archetype_score: float = 0.0
    shadow_archetype_scores: Optional[dict[str, float]] = None
    shadow_archetype_would_fire: bool = False
    shadow_archetype_trigger: Optional[str] = None
    source_detail: Optional[str] = None
    source_platform: Optional[str] = None
    trade_venue: Optional[str] = None
    detection_mode: Optional[str] = None
    pool_address: Optional[str] = None
    lp_mint: Optional[str] = None
    price_usd_at_signal: Optional[float] = None
    conviction_model: Optional[str] = None
    maturity_phase: Optional[str] = None
    signal_profile: Optional[str] = None
    continuation_style: Optional[str] = None
    is_mature: Optional[bool] = None
    tradeable_signal_lane: Optional[str] = None
    signal_stage_at_fire: Optional[str] = None
    signal_time_horizon: Optional[str] = None
    expected_development_window_seconds: Optional[float] = None
    buyer_identity_available: Optional[bool] = None
    market_data_source: Optional[str] = None
    risk_flags: Optional[list[str]] = None


class Ledger:
    """Valkey-backed immutable signal log.

    Key schema:
        ledger:{signal_id}   → JSON of SignalRecord (no TTL — permanent)
        ledger:index         → sorted set: score=timestamp_epoch, member=signal_id
        ledger:mint:{mint}   → list of signal_ids for that mint (LPUSH, no TTL)

    All methods are exception-safe and never raise.
    """

    def __init__(self, valkey: ValkeyClient):
        self.valkey = valkey

    def _key(self, signal_id: str) -> str:
        return f"{VALKEY_KEY_PREFIX}:{signal_id}"

    def _mint_key(self, mint: str) -> str:
        return f"{VALKEY_KEY_PREFIX}:mint:{mint}"

    @staticmethod
    def _timestamp_to_epoch(timestamp: str) -> float:
        return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()

    async def record(self, record: SignalRecord) -> None:
        """Append signal to ledger. Never raises."""
        try:
            key = self._key(record.signal_id)
            data = json.dumps(asdict(record), default=str)
            score = self._timestamp_to_epoch(record.timestamp)

            pipe = self.valkey.client.pipeline()
            pipe.set(key, data)
            pipe.zadd(VALKEY_INDEX_KEY, {record.signal_id: score})
            pipe.lpush(self._mint_key(record.mint), record.signal_id)
            await pipe.execute()

            logger.info(
                "ledger_record_written",
                signal_id=record.signal_id,
                mint=record.mint,
                timestamp=record.timestamp,
            )
        except Exception as e:
            logger.warning(
                "ledger_record_failed",
                signal_id=getattr(record, "signal_id", "unknown"),
                mint=getattr(record, "mint", "unknown"),
                error=str(e),
            )

    async def get(self, signal_id: str) -> Optional[SignalRecord]:
        """Fetch by signal_id. Returns None if not found. Never raises."""
        try:
            data = await self.valkey.client.get(self._key(signal_id))
            if data is None:
                return None
            p = json.loads(data)
            return SignalRecord(
                signal_id=p["signal_id"],
                mint=p["mint"],
                source=p["source"],
                source_detail=p.get("source_detail"),
                conviction=p["conviction"],
                conviction_level=p["conviction_level"],
                peak_prescore=p["peak_prescore"],
                pre_boost=p["pre_boost"],
                liq_usd=p["liq_usd"],
                price_change_m5=p["price_change_m5"],
                pool_address=p.get("pool_address"),
                lp_mint=p.get("lp_mint"),
                price_usd_at_signal=p.get("price_usd_at_signal"),
                volume_m5=p.get("volume_m5", 0.0),
                volume_m15=p.get("volume_m15", 0.0),
                volume_acceleration=p.get("volume_acceleration", 0.0),
                m5_buys=p.get("m5_buys", 0),
                m5_sells=p.get("m5_sells", 0),
                m5_buyers=p.get("m5_buyers", 0),
                m5_sellers=p.get("m5_sellers", 0),
                buy_pressure_ratio=p.get("buy_pressure_ratio", 0.0),
                buyer_breadth_ratio=p.get("buyer_breadth_ratio", 0.0),
                momentum_score=p.get("momentum_score", 0.0),
                structure_score=p.get("structure_score", 0.0),
                maturity_score=p.get("maturity_score", 0.0),
                maturity_delta=p.get("maturity_delta", 0.0),
                new_buyers_ratio=p.get("new_buyers_ratio", 0.0),
                top_wallet_share_estimate=p.get("top_wallet_share_estimate", 0.0),
                unique_traders_m5=p.get("unique_traders_m5", 0),
                two_sided_signer_ratio=p.get("two_sided_signer_ratio", 0.0),
                same_signer_flip_ratio=p.get("same_signer_flip_ratio", 0.0),
                conviction_model=p.get("conviction_model"),
                cycle_count=p.get("cycle_count", 0),
                bot_id=p["bot_id"],
                timestamp=p["timestamp"],
                pre_floor_conviction=p.get("pre_floor_conviction", p.get("conviction", 0.0)),
                trigger_path=p.get("trigger_path"),
                current_tape_gate=p.get("current_tape_gate"),
                current_tape_failures=p.get("current_tape_failures"),
                late_continuation_uplift=p.get("late_continuation_uplift", 0.0),
                tradeability_uplift=p.get("tradeability_uplift", 0.0),
                mature_tradeability_uplift=p.get("mature_tradeability_uplift", 0.0),
                ascending_m1_volume_persistence=p.get("ascending_m1_volume_persistence", False),
                ascending_m1_volume_fast_track=p.get("ascending_m1_volume_fast_track", False),
                shadow_archetype=p.get("shadow_archetype"),
                shadow_archetype_score=p.get("shadow_archetype_score", 0.0),
                shadow_archetype_scores=p.get("shadow_archetype_scores"),
                shadow_archetype_would_fire=p.get("shadow_archetype_would_fire", False),
                shadow_archetype_trigger=p.get("shadow_archetype_trigger"),
                source_platform=p.get("source_platform"),
                trade_venue=p.get("trade_venue"),
                detection_mode=p.get("detection_mode"),
                maturity_phase=p.get("maturity_phase"),
                signal_profile=p.get("signal_profile"),
                continuation_style=p.get("continuation_style"),
                is_mature=p.get("is_mature"),
                tradeable_signal_lane=p.get("tradeable_signal_lane"),
                signal_stage_at_fire=p.get("signal_stage_at_fire"),
                signal_time_horizon=p.get("signal_time_horizon"),
                expected_development_window_seconds=p.get("expected_development_window_seconds"),
                buyer_identity_available=p.get("buyer_identity_available"),
                market_data_source=p.get("market_data_source"),
                risk_flags=p.get("risk_flags"),
            )
        except Exception as e:
            logger.warning("ledger_read_error", signal_id=signal_id, error=str(e))
            return None

    async def list_recent(self, limit: int = 50) -> list[SignalRecord]:
        """Return most recent N records by timestamp desc. Never raises."""
        try:
            signal_ids = await self.valkey.client.zrevrange(
                VALKEY_INDEX_KEY, 0, limit - 1
            )
            records = []
            for sid in signal_ids:
                rec = await self.get(sid)
                if rec is not None:
                    records.append(rec)
            return records
        except Exception as e:
            logger.warning("ledger_list_recent_failed", limit=limit, error=str(e))
            return []

    async def list_by_mint(self, mint: str) -> list[SignalRecord]:
        """Return all records for a mint. Never raises."""
        try:
            signal_ids = await self.valkey.client.lrange(self._mint_key(mint), 0, -1)
            records = []
            for sid in signal_ids:
                rec = await self.get(sid)
                if rec is not None:
                    records.append(rec)
            return records
        except Exception as e:
            logger.warning("ledger_list_by_mint_failed", mint=mint, error=str(e))
            return []
