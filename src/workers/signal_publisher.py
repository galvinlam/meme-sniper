"""Signal publisher - subscribes to TradeSignalEvent and publishes to Valkey pub/sub."""

import json
import os
import structlog
from datetime import datetime, timezone
from uuid import uuid4
from typing import Optional

from src.domain.events import TradeSignalEvent
from src.services.pubsub import EventBus
from src.infrastructure.valkey_client import ValkeyClient
from src.services.ledger import Ledger, SignalRecord
from src.services.hotlist_store import HotlistStore

logger = structlog.get_logger(__name__)
SIGNAL_CHANNEL = "SE:signals"
SIGNALED_KEY = "signaled_tokens"
PUMPSWAP_AMM_PROGRAM_ID = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"
PUMPSWAP_NATIVE_EXECUTION_ROUTE = "pumpswap_amm_native"
WSOL_MINT = "So11111111111111111111111111111111111111112"
_STAGE_LIKE_SIGNAL_PROFILES = {"screening", "confirmed", "arming", "ready_to_fire", "signaled"}
_PRE_FIRE_STAGE_ALIASES = {"screening", "confirmed", "arming", "reentry_arming"}


class SignalPublisher:
    """
    Subscribes to 'trade_signal' events on the EventBus.
    
    For each event:
    1. Check Valkey `signaled_tokens` set for deduplication (skip if already there)
    2. Build a signal payload dict
    3. Publish to Valkey pub/sub channel `trading_signals` (via `valkey.client.publish()`)
    4. Add mint to `signaled_tokens` set with no TTL (permanent dedup across restarts)
    5. Log the signal
    """

    def __init__(
        self,
        valkey: ValkeyClient,
        event_bus: EventBus,
        channel: str = SIGNAL_CHANNEL,
        signaled_key: str = SIGNALED_KEY,
        ledger: Optional[Ledger] = None,
        hotlist_store: Optional[HotlistStore] = None,
    ):
        """Initialize SignalPublisher.
        
        Args:
            valkey: Connected ValkeyClient instance.
            event_bus: EventBus instance.
            channel: Valkey pub/sub channel name.
            signaled_key: Valkey set key for deduplication.
        """
        self.valkey = valkey
        self.event_bus = event_bus
        self.channel = channel
        self.signaled_key = signaled_key
        self.ledger = ledger
        self.hotlist_store = hotlist_store
        self._bot_id = os.environ.get("BOT_ID") or os.environ.get("SE_BOT_ID", "SE")

    async def start(self) -> None:
        """Subscribe to 'trade_signal' on event_bus. Non-blocking."""
        self.event_bus.subscribe("trade_signal", self._on_trade_signal)
        logger.info(
            "signal_publisher_started",
            channel=self.channel,
            signaled_key=self.signaled_key,
            bot_id=self._bot_id,
        )

    async def stop(self) -> None:
        """Unsubscribe."""
        self.event_bus.unsubscribe("trade_signal", self._on_trade_signal)
        logger.info("signal_publisher_stopped")

    async def _on_trade_signal(self, event: TradeSignalEvent) -> None:
        """Handler: dedup → build payload → publish → sadd → log.
        
        Never raises — catches all exceptions and logs them.
        """
        try:
            # 1. Deduplication
            if await self._already_signaled(event):
                logger.info(
                    "signal_skipped_dedup",
                    mint=event.mint,
                )
                return

            # 2. Build payload
            payload = self._build_payload(event)
            lifecycle_context = self._signal_lifecycle_context(event)

            # 3. Publish
            await self._publish(payload)

            # 4. Add mint to dedup set
            await self._add_to_signaled_set(event)

            # 5. Mark hotlist entry signaled only after downstream publish succeeded
            if self.hotlist_store is not None:
                await self.hotlist_store.mark_signaled(
                    event.mint,
                    signal_id=payload["signal_id"],
                    signal_ts=payload["timestamp"],
                    reentry_signal_emitted=(event.tradeable_signal_lane == "rebreakout_runner"),
                    tradeable_signal_lane=event.tradeable_signal_lane,
                    signal_time_horizon=lifecycle_context.get("signal_time_horizon"),
                    expected_development_window_seconds=lifecycle_context.get(
                        "expected_development_window_seconds"
                    ),
                )

            # 6. Write to ledger (fire-and-forget; never blocks signal path)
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
                    structure_score=payload["structure_score"],
                    maturity_score=payload["maturity_score"],
                    maturity_delta=payload["maturity_delta"],
                    new_buyers_ratio=payload["new_buyers_ratio"],
                    top_wallet_share_estimate=payload["top_wallet_share_estimate"],
                    unique_traders_m5=payload.get("unique_traders_m5", 0),
                    two_sided_signer_ratio=payload.get("two_sided_signer_ratio", 0.0),
                    same_signer_flip_ratio=payload.get("same_signer_flip_ratio", 0.0),
                    conviction_model=payload.get("conviction_model"),
                    pre_floor_conviction=payload.get("pre_floor_conviction", payload["conviction"]),
                    trigger_path=payload.get("trigger_path"),
                    current_tape_gate=payload.get("current_tape_gate"),
                    current_tape_failures=payload.get("current_tape_failures"),
                    late_continuation_uplift=payload.get("late_continuation_uplift", 0.0),
                    tradeability_uplift=payload.get("tradeability_uplift", 0.0),
                    mature_tradeability_uplift=payload.get("mature_tradeability_uplift", 0.0),
                    ascending_m1_volume_persistence=payload.get("ascending_m1_volume_persistence", False),
                    ascending_m1_volume_fast_track=payload.get("ascending_m1_volume_fast_track", False),
                    shadow_archetype=payload.get("shadow_archetype"),
                    shadow_archetype_score=payload.get("shadow_archetype_score", 0.0),
                    shadow_archetype_scores=payload.get("shadow_archetype_scores"),
                    shadow_archetype_would_fire=payload.get("shadow_archetype_would_fire", False),
                    shadow_archetype_trigger=payload.get("shadow_archetype_trigger"),
                    cycle_count=payload["cycle_count"],
                    bot_id=payload["bot_id"],
                    timestamp=payload["timestamp"],
                    maturity_phase=payload.get("maturity_phase"),
                    signal_profile=event.signal_profile,
                    continuation_style=payload.get("continuation_style"),
                    is_mature=payload.get("is_mature"),
                    tradeable_signal_lane=payload.get("tradeable_signal_lane"),
                    signal_stage_at_fire=event.signal_stage_at_fire,
                    signal_time_horizon=payload.get("signal_time_horizon"),
                    expected_development_window_seconds=payload.get(
                        "expected_development_window_seconds"
                    ),
                    buyer_identity_available=payload.get("buyer_identity_available"),
                    market_data_source=payload.get("market_data_source"),
                    risk_flags=payload.get("risk_flags"),
                )
                await self.ledger.record(ledger_record)

            # 7. Log
            logger.info(
                "signal_published",
                mint=event.mint,
                conviction=event.conviction,
                conviction_level=payload["conviction_level"],
                source=event.source,
                source_detail=event.source_detail,
                liq_usd=event.liq_usd,
                peak_prescore=event.peak_prescore,
                pre_boost=event.pre_boost,
                volume_m5=event.volume_m5,
                volume_acceleration=event.volume_acceleration,
                buy_volume_m5_usd=event.buy_volume_m5_usd,
                sell_volume_m5_usd=event.sell_volume_m5_usd,
                buy_sell_volume_ratio=event.buy_sell_volume_ratio,
                buy_volume_dominance_uplift=event.buy_volume_dominance_uplift,
                buy_pressure_ratio=event.buy_pressure_ratio,
                buyer_breadth_ratio=event.buyer_breadth_ratio,
                momentum_score=event.momentum_score,
                structure_score=event.structure_score,
                maturity_score=event.maturity_score,
                maturity_delta=event.maturity_delta,
                maturity_phase=event.maturity_phase,
                signal_profile=event.signal_profile,
                continuation_style=event.continuation_style,
                conviction_model=event.conviction_model,
                trigger_path=event.trigger_path,
                pre_floor_conviction=event.pre_floor_conviction,
                current_tape_gate=event.current_tape_gate,
                current_tape_failures=event.current_tape_failures,
                late_continuation_uplift=event.late_continuation_uplift,
                tradeability_uplift=event.tradeability_uplift,
                mature_tradeability_uplift=event.mature_tradeability_uplift,
                shadow_archetype=event.shadow_archetype,
                shadow_archetype_score=event.shadow_archetype_score,
                shadow_archetype_scores=event.shadow_archetype_scores,
                shadow_archetype_would_fire=event.shadow_archetype_would_fire,
                shadow_archetype_trigger=event.shadow_archetype_trigger,
                cycle_count=event.cycle_count,
                channel=self.channel,
                signal_id=payload["signal_id"],
            )
        except Exception as e:
            logger.error(
                "signal_publish_error",
                mint=event.mint,
                error=str(e),
                error_type=type(e).__name__,
            )

    def _dedup_member(self, event: TradeSignalEvent) -> str:
        lane = str(event.tradeable_signal_lane or "")
        if lane == "rebreakout_runner":
            return f"reentry:{event.mint}"
        return event.mint

    async def _already_signaled(self, event: TradeSignalEvent) -> bool:
        """Check if mint is already in the signaled set."""
        try:
            member = self._dedup_member(event)
            return await self.valkey.client.sismember(self.signaled_key, member)
        except Exception as e:
            logger.warning(
                "dedup_check_failed",
                mint=event.mint,
                error=str(e),
                error_type=type(e).__name__,
            )
            # If we cannot check, assume not signaled (allow publish)
            return False

    async def _add_to_signaled_set(self, event: TradeSignalEvent) -> None:
        member = self._dedup_member(event)
        try:
            await self.valkey.client.sadd(self.signaled_key, member)
        except Exception as e:
            logger.error(
                "add_to_signaled_set_failed",
                mint=event.mint,
                dedup_member=member,
                error=str(e),
                error_type=type(e).__name__,
            )

    def _build_payload(self, event: TradeSignalEvent) -> dict:
        """Build signal payload dict."""
        conviction_level = "HIGH" if event.conviction >= 85.0 else "MEDIUM"
        # UTC timestamp with Z suffix
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        venue = event.trade_venue
        bonding_stage = event.detection_mode
        pool_address = event.pool_address
        is_pumpswap_direct = (
            str(venue or "") == "pumpswap"
            and str(bonding_stage or "") == "direct_pool"
            and bool(pool_address)
        )
        base_mint = event.base_mint or event.mint
        quote_mint = event.quote_mint or (WSOL_MINT if is_pumpswap_direct else None)
        execution_route = event.execution_route or (
            PUMPSWAP_NATIVE_EXECUTION_ROUTE if is_pumpswap_direct else None
        )
        execution_venue = event.execution_venue or ("pumpswap" if is_pumpswap_direct else None)
        execution_pool_account = event.execution_pool_account or (
            pool_address if is_pumpswap_direct else None
        )
        amm_program_id = event.amm_program_id or (
            PUMPSWAP_AMM_PROGRAM_ID if is_pumpswap_direct else None
        )
        amm_pool_account = event.amm_pool_account or (pool_address if is_pumpswap_direct else None)
        risk_flags = list(event.risk_flags or [])
        if event.source_detail and event.source_detail not in risk_flags:
            risk_flags.append(event.source_detail)
        lifecycle_context = self._signal_lifecycle_context(event)
        model_signal_profile = event.signal_profile
        model_signal_stage_at_fire = event.signal_stage_at_fire
        return {
            "signal_id": str(uuid4()),
            "ts": timestamp,
            "mint": event.mint,
            "venue": venue,
            "bonding_stage": bonding_stage,
            "pool_address": pool_address,
            "lp_mint": event.lp_mint,
            "pair_or_pool_id": pool_address,
            "dex_id": venue,
            "base_mint": base_mint,
            "quote_mint": quote_mint,
            "quote_symbol": None,
            "pool_base_token_account": event.pool_base_token_account,
            "pool_quote_token_account": event.pool_quote_token_account,
            "quote_decimals": event.quote_decimals,
            "execution_route": execution_route,
            "execution_venue": execution_venue,
            "execution_pool_account": execution_pool_account,
            "amm_program_id": amm_program_id,
            "amm_pool_account": amm_pool_account,
            "amm_base_mint": base_mint if is_pumpswap_direct else None,
            "amm_quote_mint": quote_mint if is_pumpswap_direct else None,
            "amm_pool_base_token_account": (
                event.pool_base_token_account if is_pumpswap_direct else None
            ),
            "amm_pool_quote_token_account": (
                event.pool_quote_token_account if is_pumpswap_direct else None
            ),
            "amm_lp_mint": event.lp_mint if is_pumpswap_direct else None,
            "score": event.conviction,
            "source": event.source,
            "signal_source": event.source,
            "strategy_profile": (
                f"{event.source}:{event.source_detail}"
                if event.source_detail
                else event.source
            ),
            "signal_profile": self._display_signal_profile(event),
            "model_signal_profile": model_signal_profile,
            "continuation_style": event.continuation_style,
            "tradeable_signal_lane": event.tradeable_signal_lane,
            "signal_stage_at_fire": self._display_signal_stage_at_fire(event),
            "model_signal_stage_at_fire": model_signal_stage_at_fire,
            "signal_time_horizon": lifecycle_context.get("signal_time_horizon"),
            "expected_development_window_seconds": lifecycle_context.get(
                "expected_development_window_seconds"
            ),
            "buyer_identity_available": event.buyer_identity_available,
            "market_data_source": event.market_data_source,
            "active_liquidity_venue": venue,
            "source_detail": event.source_detail,
            "source_platform": event.source_platform,
            "trade_venue": event.trade_venue,
            "detection_mode": event.detection_mode,
            "gate_first_true_at": event.gate_first_true_at,
            "gate_to_signal_seconds": event.gate_to_signal_seconds,
            "conviction": event.conviction,
            "conviction_level": conviction_level,
            "conviction_model": event.conviction_model,
            "pre_floor_conviction": event.pre_floor_conviction,
            "trigger_path": event.trigger_path,
            "current_tape_gate": event.current_tape_gate,
            "current_tape_failures": list(event.current_tape_failures or []),
            "late_continuation_uplift": event.late_continuation_uplift,
            "tradeability_uplift": event.tradeability_uplift,
            "mature_tradeability_uplift": event.mature_tradeability_uplift,
            "ascending_m1_volume_persistence": event.ascending_m1_volume_persistence,
            "ascending_m1_volume_fast_track": event.ascending_m1_volume_fast_track,
            "shadow_archetype": event.shadow_archetype,
            "shadow_archetype_score": event.shadow_archetype_score,
            "shadow_archetype_scores": dict(event.shadow_archetype_scores or {}),
            "shadow_archetype_would_fire": event.shadow_archetype_would_fire,
            "shadow_archetype_trigger": event.shadow_archetype_trigger,
            "peak_prescore": event.peak_prescore,
            "pre_boost": event.pre_boost,
            "price_change_m5": event.price_change_m5,
            "price_usd_at_signal": event.price_usd_at_signal,
            "migration_price": None,
            "token_decimals": event.token_decimals,
            "total_supply": None,
            "normalized_total_supply": None,
            "liq_usd": event.liq_usd,
            "liquidity_usd": event.liq_usd,
            "market_cap_usd": None,
            "fdv_usd": None,
            "pool_created_at": None,
            "is_migrated": bonding_stage == "graduation",
            "migration_ts": None,
            "dev_wallets": [],
            "top_holder_wallets": [],
            "largest_known_holder_pct": None,
            "creator_wallet": None,
            "known_risk_wallets": [],
            "pool_fee_bps": None,
            "token_program": None,
            "has_mutable_metadata": None,
            "freeze_authority_present": None,
            "mint_authority_present": None,
            "liquidity_locked": None,
            "honeypot_risk": None,
            "transfer_fee_token": None,
            "risk_flags": risk_flags,
            "structure_warnings": list(event.structure_warnings or []),
            "volume_m5": event.volume_m5,
            "volume_m15": event.volume_m15,
            "volume_acceleration": event.volume_acceleration,
            "buy_volume_m5_usd": event.buy_volume_m5_usd,
            "sell_volume_m5_usd": event.sell_volume_m5_usd,
            "buy_sell_volume_ratio": event.buy_sell_volume_ratio,
            "buy_volume_dominance_uplift": event.buy_volume_dominance_uplift,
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
            "is_mature": event.is_mature,
            "new_buyers_ratio": event.new_buyers_ratio,
            "top_wallet_share_estimate": event.top_wallet_share_estimate,
            "cycle_count": event.cycle_count,
            "bot_id": self._bot_id,
            "timestamp": timestamp,
        }

    def _display_signal_profile(self, event: TradeSignalEvent) -> Optional[str]:
        raw_profile = str(event.signal_profile or "").strip()
        if raw_profile and raw_profile not in _STAGE_LIKE_SIGNAL_PROFILES:
            return raw_profile

        trigger_path = str(event.trigger_path or "").strip()
        lane = str(event.tradeable_signal_lane or "").strip()
        continuation_style = str(event.continuation_style or "").strip()

        if trigger_path in {
            "early_grad_momentum",
            "early_breakout",
            "pre_spike_fast_momentum",
            "arming_tradeable_spike_promotion",
        }:
            return "early_sniper"
        if trigger_path in {
            "direct_second_leg_reclaim",
            "arming_second_leg_reclaim_promotion",
        }:
            return "second_leg_reclaim"
        if continuation_style:
            return continuation_style
        if lane == "raydium_direct_runner":
            return "steady_runner"
        if lane == "rebreakout_runner":
            return "rebreakout_runner"
        if "continuation" in lane:
            return lane
        if trigger_path:
            return trigger_path
        return raw_profile or None

    def _display_signal_stage_at_fire(self, event: TradeSignalEvent) -> str:
        raw_stage = str(event.signal_stage_at_fire or "").strip()
        if raw_stage and raw_stage not in _PRE_FIRE_STAGE_ALIASES:
            return raw_stage
        return "ready_to_fire"

    def _signal_lifecycle_context(self, event: TradeSignalEvent) -> dict:
        lane = str(event.tradeable_signal_lane or "")
        if lane == "raydium_direct_runner":
            return {
                "signal_time_horizon": "slow_runner",
                "expected_development_window_seconds": 10_800.0,
            }
        if lane == "rebreakout_runner":
            return {
                "signal_time_horizon": "runner_reentry",
                "expected_development_window_seconds": 14_400.0,
            }
        return {
            "signal_time_horizon": "standard",
            "expected_development_window_seconds": None,
        }

    async def _publish(self, payload: dict) -> None:
        """Publish payload to Valkey channel."""
        try:
            # JSON-serialize payload (Valkey client expects string)
            serialized = json.dumps(payload)
            await self.valkey.client.publish(self.channel, serialized)
        except Exception as e:
            logger.error(
                "publish_failed",
                channel=self.channel,
                signal_id=payload.get("signal_id"),
                error=str(e),
                error_type=type(e).__name__,
            )
            raise  # Re-raise to be caught by outer try-except

