"""Publish periodic post-signal market-state updates for already signaled mints."""

import json
import os
from datetime import datetime, timezone
from uuid import uuid4

import structlog

from src.domain.events import SignalUpdateEvent
from src.infrastructure.valkey_client import ValkeyClient
from src.services.pubsub import EventBus

logger = structlog.get_logger(__name__)

SIGNAL_UPDATE_CHANNEL = "SE:signal_updates"
SIGNAL_UPDATE_AUDIT_KEY_PREFIX = "signal_update_audit"
SIGNAL_UPDATE_AUDIT_INDEX_KEY = "signal_update_audit:index"
SIGNAL_UPDATE_AUDIT_TTL_SECONDS = 7 * 86400


class SignalUpdatePublisher:
    """Subscribe to `signal_update` events and publish update payloads to Valkey pub/sub."""

    def __init__(
        self,
        valkey: ValkeyClient,
        event_bus: EventBus,
        channel: str = SIGNAL_UPDATE_CHANNEL,
    ) -> None:
        self.valkey = valkey
        self.event_bus = event_bus
        self.channel = channel
        self._bot_id = os.environ.get("BOT_ID") or os.environ.get("SE_BOT_ID", "SE")

    async def start(self) -> None:
        self.event_bus.subscribe("signal_update", self._on_signal_update)
        logger.info(
            "signal_update_publisher_started",
            channel=self.channel,
            bot_id=self._bot_id,
        )

    async def stop(self) -> None:
        self.event_bus.unsubscribe("signal_update", self._on_signal_update)
        logger.info("signal_update_publisher_stopped")

    async def _on_signal_update(self, event: SignalUpdateEvent) -> None:
        try:
            payload = self._build_payload(event)
            await self._write_audit(payload)
            await self.valkey.client.publish(self.channel, json.dumps(payload, separators=(",", ":")))
            logger.info(
                "signal_update_published",
                mint=event.mint,
                signal_id=event.signal_id,
                conviction=event.conviction,
                tracking_status=event.tracking_status,
                channel=self.channel,
            )
        except Exception as e:
            logger.error(
                "signal_update_publish_error",
                mint=getattr(event, "mint", "unknown"),
                signal_id=getattr(event, "signal_id", "unknown"),
                error=str(e),
                error_type=type(e).__name__,
            )

    def _build_payload(self, event: SignalUpdateEvent) -> dict:
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        payload = {
            "update_id": str(uuid4()),
            "signal_id": event.signal_id,
            "ts": timestamp,
            "mint": event.mint,
            "trade_venue": event.trade_venue,
            "detection_mode": event.detection_mode,
            "pool_address": event.pool_address,
            "source": event.source,
            "source_detail": event.source_detail,
            "source_platform": event.source_platform,
            "conviction": event.conviction,
            "conviction_model": event.conviction_model,
            "price_usd": event.price_usd,
            "liq_usd": event.liq_usd,
            "pool_base_reserve_raw": event.pool_base_reserve_raw,
            "pool_quote_reserve_raw": event.pool_quote_reserve_raw,
            "pool_base_reserve_delta_pct": event.pool_base_reserve_delta_pct,
            "pool_quote_reserve_delta_pct": event.pool_quote_reserve_delta_pct,
            "exit_liquidity_status": event.exit_liquidity_status,
            "exit_liquidity_reason": event.exit_liquidity_reason,
            "market_posture": event.market_posture,
            "posture_reasons": event.posture_reasons,
            "structure_warnings": event.structure_warnings,
            "participation": event.participation,
            "data_confidence": event.data_confidence,
            "extension_state": event.extension_state,
            "se_degraded": event.se_degraded,
            "provider_health": event.provider_health,
            "provider_health_components": event.provider_health_components,
            "provider_rate_limited": event.provider_rate_limited,
            "provider_fallback": event.provider_fallback,
            "market_data_source": event.market_data_source,
            "realtime_structure_confidence": event.realtime_structure_confidence,
            "realtime_structure_reason": event.realtime_structure_reason,
            "price_extension_pct_from_signal": event.price_extension_pct_from_signal,
            "post_signal_peak_conviction": event.post_signal_peak_conviction,
            "post_signal_peak_volume_m5": event.post_signal_peak_volume_m5,
            "post_signal_peak_liq_usd": event.post_signal_peak_liq_usd,
            "post_signal_peak_price_change_m5": event.post_signal_peak_price_change_m5,
            "conviction_from_peak_pct": event.conviction_from_peak_pct,
            "volume_from_peak_pct": event.volume_from_peak_pct,
            "liq_from_peak_pct": event.liq_from_peak_pct,
            "price_from_peak_pct": event.price_from_peak_pct,
            "price_change_m5": event.price_change_m5,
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
            "structure_score": event.structure_score,
            "maturity_score": event.maturity_score,
            "maturity_delta": event.maturity_delta,
            "maturity_phase": event.maturity_phase,
            "signal_profile": event.signal_profile,
            "continuation_style": event.continuation_style,
            "is_mature": event.is_mature,
            "tradeable_signal_lane": event.tradeable_signal_lane,
            "signal_time_horizon": event.signal_time_horizon,
            "expected_development_window_seconds": event.expected_development_window_seconds,
            "new_buyers_ratio": event.new_buyers_ratio,
            "top_wallet_share_estimate": event.top_wallet_share_estimate,
            "cycle_count": event.cycle_count,
            "tracking_status": event.tracking_status,
            "tracking_reason": event.tracking_reason,
            "bot_id": self._bot_id,
            "timestamp": timestamp,
        }
        return self._prune_payload(payload)

    def _prune_payload(self, payload: dict) -> dict:
        pruned: dict = {}
        for key, value in payload.items():
            if value is None:
                continue
            if isinstance(value, str) and value == "":
                continue
            if isinstance(value, (list, dict)) and len(value) == 0:
                continue
            pruned[key] = value
        return pruned

    async def _write_audit(self, payload: dict) -> None:
        try:
            update_id = str(payload.get("update_id") or "")
            signal_id = str(payload.get("signal_id") or "")
            mint = str(payload.get("mint") or "")
            key = f"{SIGNAL_UPDATE_AUDIT_KEY_PREFIX}:{update_id}"
            score = datetime.fromisoformat(str(payload["timestamp"]).replace("Z", "+00:00")).timestamp()
            pipe = self.valkey.client.pipeline()
            pipe.set(key, json.dumps(payload, separators=(",", ":")))
            pipe.expire(key, SIGNAL_UPDATE_AUDIT_TTL_SECONDS)
            pipe.zadd(SIGNAL_UPDATE_AUDIT_INDEX_KEY, {update_id: score})
            pipe.expire(SIGNAL_UPDATE_AUDIT_INDEX_KEY, SIGNAL_UPDATE_AUDIT_TTL_SECONDS * 2)
            if signal_id:
                signal_index_key = f"{SIGNAL_UPDATE_AUDIT_KEY_PREFIX}:signal:{signal_id}"
                pipe.zadd(signal_index_key, {update_id: score})
                pipe.expire(signal_index_key, SIGNAL_UPDATE_AUDIT_TTL_SECONDS * 2)
            if mint:
                mint_index_key = f"{SIGNAL_UPDATE_AUDIT_KEY_PREFIX}:mint:{mint}"
                pipe.zadd(mint_index_key, {update_id: score})
                pipe.expire(mint_index_key, SIGNAL_UPDATE_AUDIT_TTL_SECONDS * 2)
            await pipe.execute()
        except Exception as e:
            logger.warning(
                "signal_update_audit_write_failed",
                update_id=payload.get("update_id"),
                signal_id=payload.get("signal_id"),
                mint=payload.get("mint"),
                error=str(e),
            )
