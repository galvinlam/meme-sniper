"""Aggressive spike signal publisher - publishes short-duration scalp signals."""

import json
import os
from datetime import datetime, timezone
from uuid import uuid4
from typing import Optional

import structlog

from src.domain.events import AggressiveSpikeSignalEvent
from src.infrastructure.valkey_client import ValkeyClient
from src.services.ledger import Ledger, SignalRecord
from src.services.hotlist_store import HotlistStore
from src.services.pubsub import EventBus

logger = structlog.get_logger(__name__)
SPIKE_SIGNAL_CHANNEL = "SE:aggressive_spike_signals"
SPIKE_TOPIC = "aggressive_spike_signal"
SPIKE_SIGNALED_KEY = "aggressive_spike_signaled_tokens"


class AggressiveSpikeSignalPublisher:
    """Publishes aggressive spike signals without touching the core signal dedupe path."""

    def __init__(
        self,
        valkey: ValkeyClient,
        event_bus: EventBus,
        channel: str = SPIKE_SIGNAL_CHANNEL,
        signaled_key: str = SPIKE_SIGNALED_KEY,
        ledger: Optional[Ledger] = None,
        hotlist_store: Optional[HotlistStore] = None,
    ):
        self.valkey = valkey
        self.event_bus = event_bus
        self.channel = channel
        self.signaled_key = signaled_key
        self.ledger = ledger
        self.hotlist_store = hotlist_store
        self._bot_id = os.environ.get("BOT_ID") or os.environ.get("SE_BOT_ID", "SE")

    async def start(self) -> None:
        self.event_bus.subscribe(SPIKE_TOPIC, self._on_signal)
        logger.info(
            "aggressive_spike_publisher_started",
            channel=self.channel,
            signaled_key=self.signaled_key,
            bot_id=self._bot_id,
        )

    async def stop(self) -> None:
        self.event_bus.unsubscribe(SPIKE_TOPIC, self._on_signal)
        logger.info("aggressive_spike_publisher_stopped")

    async def _on_signal(self, event: AggressiveSpikeSignalEvent) -> None:
        try:
            if await self._already_signaled(event.mint):
                logger.info("aggressive_spike_signal_skipped_dedup", mint=event.mint)
                return

            payload = self._build_payload(event)
            await self._publish(payload)
            await self._add_to_signaled_set(event.mint)

            if self.ledger is not None:
                ledger_record = SignalRecord(
                    signal_id=payload["signal_id"],
                    mint=payload["mint"],
                    source=payload["source"],
                    source_detail=payload.get("source_detail"),
                    source_platform=payload.get("source_platform"),
                    trade_venue=payload.get("trade_venue"),
                    detection_mode=payload.get("detection_mode"),
                    conviction=payload["conviction"],
                    conviction_level=payload["conviction_level"],
                    peak_prescore=payload["peak_prescore"],
                    pre_boost=event.pre_boost,
                    liq_usd=payload["liq_usd"],
                    price_change_m5=payload["price_change_m5"],
                    pool_address=payload.get("pool_address"),
                    lp_mint=payload.get("lp_mint"),
                    price_usd_at_signal=payload.get("price_usd_at_signal"),
                    volume_m5=payload["volume_m5"],
                    volume_m15=payload["volume_m15"],
                    volume_acceleration=payload["volume_acceleration"],
                    m5_buys=payload["m5_buys"],
                    m5_sells=payload["m5_sells"],
                    m5_buyers=payload["m5_buyers"],
                    m5_sellers=payload["m5_sellers"],
                    buy_pressure_ratio=payload["buy_pressure_ratio"],
                    buyer_breadth_ratio=payload["buyer_breadth_ratio"],
                    momentum_score=payload["momentum_score"],
                    maturity_score=0.0,
                    maturity_delta=0.0,
                    new_buyers_ratio=payload.get("new_buyers_ratio", 0.0),
                    top_wallet_share_estimate=payload.get("top_wallet_share_estimate", 0.0),
                    conviction_model=payload.get("conviction_model"),
                    cycle_count=payload["cycle_count"],
                    bot_id=payload["bot_id"],
                    timestamp=payload["timestamp"],
                    maturity_phase=payload.get("maturity_phase"),
                    signal_profile=payload.get("signal_profile"),
                    continuation_style=payload.get("continuation_style"),
                    is_mature=payload.get("is_mature"),
                    risk_flags=payload.get("risk_flags"),
                )
                await self.ledger.record(ledger_record)

            logger.info(
                "aggressive_spike_signal_published",
                mint=event.mint,
                conviction=event.conviction,
                conviction_level=payload["conviction_level"],
                source=event.source,
                source_detail=event.source_detail,
                channel=self.channel,
                signal_id=payload["signal_id"],
            )
        except Exception as e:
            logger.error(
                "aggressive_spike_signal_publish_error",
                mint=event.mint,
                error=str(e),
                error_type=type(e).__name__,
            )

    async def _already_signaled(self, mint: str) -> bool:
        try:
            return await self.valkey.client.sismember(self.signaled_key, mint)
        except Exception as e:
            logger.warning(
                "aggressive_spike_dedup_check_failed",
                mint=mint,
                error=str(e),
                error_type=type(e).__name__,
            )
            return False

    def _build_payload(self, event: AggressiveSpikeSignalEvent) -> dict:
        conviction_level = "HIGH" if event.conviction >= 85.0 else "MEDIUM"
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        risk_flags = list(event.risk_flags or [])
        if "aggressive_spike" not in risk_flags:
            risk_flags.append("aggressive_spike")
        if event.source_detail and event.source_detail not in risk_flags:
            risk_flags.append(event.source_detail)
        return {
            "signal_id": str(uuid4()),
            "ts": timestamp,
            "mint": event.mint,
            "signal_lane": event.signal_lane,
            "execution_policy": event.execution_policy,
            "se_signal_type": event.signal_lane,
            "venue": event.trade_venue,
            "bonding_stage": event.detection_mode,
            "pool_address": event.pool_address,
            "lp_mint": event.lp_mint,
            "pair_or_pool_id": event.pool_address,
            "dex_id": event.trade_venue,
            "base_mint": event.mint,
            "quote_mint": None,
            "quote_symbol": None,
            "score": event.conviction,
            "source": event.source,
            "signal_source": event.source,
            "strategy_profile": f"{event.source}:{event.source_detail}" if event.source_detail else event.source,
            "signal_profile": event.signal_profile,
            "continuation_style": event.continuation_style,
            "active_liquidity_venue": event.trade_venue,
            "source_detail": event.source_detail,
            "source_platform": event.source_platform,
            "trade_venue": event.trade_venue,
            "detection_mode": event.detection_mode,
            "conviction": event.conviction,
            "conviction_level": conviction_level,
            "conviction_model": event.conviction_model,
            "peak_prescore": event.peak_prescore,
            "pre_boost": event.pre_boost,
            "liq_usd": event.liq_usd,
            "price_change_m5": event.price_change_m5,
            "price_usd_at_signal": event.price_usd_at_signal,
            "volume_m5": event.volume_m5,
            "volume_m15": event.volume_m15,
            "volume_acceleration": event.volume_acceleration,
            "m5_buys": event.m5_buys,
            "m5_sells": event.m5_sells,
            "m5_buyers": event.m5_buyers,
            "m5_sellers": event.m5_sellers,
            "buy_pressure_ratio": event.buy_pressure_ratio,
            "buyer_breadth_ratio": event.buyer_breadth_ratio,
            "momentum_score": event.momentum_score,
            "maturity_score": 0.0,
            "maturity_delta": 0.0,
            "maturity_phase": None,
            "new_buyers_ratio": event.new_buyers_ratio,
            "top_wallet_share_estimate": event.top_wallet_share_estimate,
            "cycle_count": event.cycle_count,
            "risk_flags": risk_flags,
            "position_size_pct": event.position_size_pct,
            "stop_loss_pct": event.stop_loss_pct,
            "tp1_pct": event.tp1_pct,
            "trailing_stop_pct": event.trailing_stop_pct,
            "max_hold_seconds": event.max_hold_seconds,
            "phase": event.phase,
            "migration_timestamp": event.migration_timestamp,
            "migration_price_usd": event.migration_price_usd,
            "current_price_usd": event.current_price_usd,
            "spike_high_usd": event.spike_high_usd,
            "pullback_low_usd": event.pullback_low_usd,
            "market_cap_usd": event.market_cap_usd,
            "pool_depth_usd": event.pool_depth_usd,
            "mc_to_liq": event.mc_to_liq,
            "buy_volume_sol": event.buy_volume_sol,
            "sell_volume_sol": event.sell_volume_sol,
            "unique_buyer_count": event.unique_buyer_count,
            "largest_single_sell_sol": event.largest_single_sell_sol,
            "timestamp": timestamp,
            "bot_id": self._bot_id,
        }

    async def _publish(self, payload: dict) -> None:
        await self.valkey.client.publish(self.channel, json.dumps(payload))

    async def _add_to_signaled_set(self, mint: str) -> None:
        try:
            await self.valkey.client.sadd(self.signaled_key, mint)
        except Exception as e:
            logger.warning(
                "aggressive_spike_signaled_set_write_failed",
                mint=mint,
                error=str(e),
                error_type=type(e).__name__,
            )
