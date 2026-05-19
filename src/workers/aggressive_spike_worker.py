"""Stream-based aggressive spike worker fed by shared PumpSwap tape events."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import structlog

from src.domain.events import (
    AggressiveSpikeSignalEvent,
    NewPumpSwapPoolEvent,
    PumpSwapPoolRemovedEvent,
    PumpSwapTapeTradeEvent,
)
from src.services.pubsub import EventBus
from src.state.store import StateStore
from src.watchers.pumpswap_watcher import WSOL_MINT

logger = structlog.get_logger(__name__)


@dataclass
class SpikeState:
    mint: str
    pool_address: str
    creator: str
    lp_mint: str
    source_platform: str
    trade_venue: str
    detection_mode: str
    migration_timestamp: float
    migration_price_usd: float
    migration_price_sol: float
    pool_sol_at_open: float
    spike_high_usd: float
    pullback_low_usd: float
    current_price_usd: float
    current_sol_reserve: float
    current_token_reserve: float
    token_decimals: int
    buy_volume_sol: float = 0.0
    sell_volume_sol: float = 0.0
    buyer_addresses: set[str] = field(default_factory=set)
    largest_single_sell_sol: float = 0.0
    phase: str = "WATCH"
    last_signature: Optional[str] = None
    last_update_at: Optional[float] = None
    market_cap_usd: float = 0.0
    pool_depth_usd: float = 0.0
    mc_to_liq: float = 0.0
    price_history: deque[tuple[float, float]] = field(default_factory=deque)
    trigger_published: bool = False


class AggressiveSpikeWorker:
    """Dedicated PumpSwap scalp lane driven by shared tape trade events."""

    def __init__(
        self,
        wss_url: str,
        helius,
        state_store: StateStore,
        event_bus: EventBus,
        *,
        enabled: bool = True,
        trigger_after_seconds: float = 90.0,
        max_watch_seconds: float = 300.0,
        below_open_skip_after_seconds: float = 60.0,
        price_run_multiple: float = 1.40,
        min_buy_pressure_ratio: float = 0.55,
        min_unique_buyers: int = 15,
        max_single_sell_pct: float = 0.12,
        max_mc_to_liq: float = 25.0,
        momentum_60s_ratio: float = 1.02,
        position_size_pct: float = 0.25,
        stop_loss_pct: float = 0.25,
        tp1_pct: float = 0.10,
        trailing_stop_pct: float = 0.08,
        max_hold_seconds: int = 900,
        reconnect_delay_seconds: float = 5.0,
        heartbeat_interval_seconds: float = 20.0,
        idle_ping_threshold_seconds: float = 30.0,
        transaction_max_attempts: int = 3,
        transaction_retry_backoff_seconds: float = 2.0,
        enabled_quote_mints: Optional[set[str]] = None,
        min_sol_price_age_seconds: float = 120.0,
        skip_on_missing_sol_price: bool = True,
    ):
        self.wss_url = wss_url
        self.helius = helius
        self.state_store = state_store
        self.event_bus = event_bus
        self.enabled = enabled
        self.trigger_after_seconds = trigger_after_seconds
        self.max_watch_seconds = max_watch_seconds
        self.below_open_skip_after_seconds = below_open_skip_after_seconds
        self.price_run_multiple = price_run_multiple
        self.min_buy_pressure_ratio = min_buy_pressure_ratio
        self.min_unique_buyers = min_unique_buyers
        self.max_single_sell_pct = max_single_sell_pct
        self.max_mc_to_liq = max_mc_to_liq
        self.momentum_60s_ratio = momentum_60s_ratio
        self.position_size_pct = position_size_pct
        self.stop_loss_pct = stop_loss_pct
        self.tp1_pct = tp1_pct
        self.trailing_stop_pct = trailing_stop_pct
        self.max_hold_seconds = max_hold_seconds
        self.reconnect_delay_seconds = reconnect_delay_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.idle_ping_threshold_seconds = idle_ping_threshold_seconds
        self.transaction_max_attempts = max(1, transaction_max_attempts)
        self.transaction_retry_backoff_seconds = max(0.0, transaction_retry_backoff_seconds)
        self.enabled_quote_mints = set(enabled_quote_mints or {WSOL_MINT})
        self.min_sol_price_age_seconds = max(0.0, min_sol_price_age_seconds)
        self.skip_on_missing_sol_price = skip_on_missing_sol_price
        self._running = False
        self._heartbeat_task: asyncio.Task | None = None
        self._monitors: dict[str, SpikeState] = {}

    async def start(self) -> None:
        self._running = True
        self.event_bus.subscribe("new_pumpswap_pool", self._on_new_pool)
        self.event_bus.subscribe("pumpswap_pool_removed", self._on_pool_removed)
        self.event_bus.subscribe("pumpswap_tape_trade", self._on_tape_trade)
        logger.info(
            "aggressive_spike_worker_started",
            enabled=self.enabled,
            mode="shared_tape",
        )
        if not self.enabled:
            return
        self._heartbeat_task = asyncio.create_task(self._run_heartbeat())
        try:
            while self._running:
                await asyncio.sleep(self.heartbeat_interval_seconds)
        except asyncio.CancelledError:
            pass
        finally:
            if self._heartbeat_task is not None:
                self._heartbeat_task.cancel()
                self._heartbeat_task = None
        logger.info("aggressive_spike_worker_stopped")

    async def stop(self) -> None:
        self._running = False
        self.event_bus.unsubscribe("new_pumpswap_pool", self._on_new_pool)
        self.event_bus.unsubscribe("pumpswap_pool_removed", self._on_pool_removed)
        self.event_bus.unsubscribe("pumpswap_tape_trade", self._on_tape_trade)
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None

    async def _on_new_pool(self, event: NewPumpSwapPoolEvent) -> None:
        if not self.enabled:
            return

        reject_reason = self._admission_reject_reason(event)
        if reject_reason is not None:
            logger.info(
                "aggressive_spike_monitor_rejected",
                mint=event.mint,
                pool_address=event.pool_address,
                pool_origin=event.pool_origin,
                base_mint=event.base_mint,
                quote_mint=event.quote_mint,
                initial_sol_reserve=event.initial_sol_reserve,
                initial_token_reserve=event.initial_token_reserve,
                token_decimals=event.token_decimals,
                reject_reason=reject_reason,
            )
            return

        if event.pool_address in self._monitors:
            return

        sol_price_usd = await self._get_sol_price_usd()
        if sol_price_usd is None:
            logger.info(
                "aggressive_spike_monitor_skipped_missing_sol_price",
                mint=event.mint,
                pool_address=event.pool_address,
            )
            return
        migration_price_sol = float(event.initial_sol_reserve or 0.0) / float(
            event.initial_token_reserve or 1.0
        )
        migration_price_usd = migration_price_sol * sol_price_usd
        migration_timestamp = float(event.migration_timestamp or event.timestamp or time.time())

        state = SpikeState(
            mint=event.mint,
            pool_address=event.pool_address,
            creator=event.creator,
            lp_mint=event.lp_mint or "",
            source_platform=str(event.source_platform),
            trade_venue=str(event.trade_venue),
            detection_mode=str(event.detection_mode),
            migration_timestamp=migration_timestamp,
            migration_price_usd=migration_price_usd,
            migration_price_sol=migration_price_sol,
            pool_sol_at_open=float(event.initial_sol_reserve or 0.0),
            spike_high_usd=migration_price_usd,
            pullback_low_usd=migration_price_usd,
            current_price_usd=migration_price_usd,
            current_sol_reserve=float(event.initial_sol_reserve or 0.0),
            current_token_reserve=float(event.initial_token_reserve or 0.0),
            token_decimals=int(event.token_decimals or 0),
        )
        state.price_history.append((migration_timestamp, migration_price_usd))
        self._monitors[event.pool_address] = state

    async def _on_tape_trade(self, event: PumpSwapTapeTradeEvent) -> None:
        if not self.enabled:
            return
        if event.quote_mint not in self.enabled_quote_mints:
            return
        state = self._monitors.get(event.pool_address)
        if state is None or state.trigger_published:
            return
        sol_delta = float(event.quote_amount or 0.0)
        if str(event.direction).upper() == "SELL":
            sol_delta *= -1.0
        await self._update_state(
            state,
            signature=str(event.signature or ""),
            signer=str(event.signer or ""),
            sol_delta=sol_delta,
            current_sol_reserve=float(event.current_quote_reserve or 0.0),
            current_token_reserve=float(event.current_token_reserve or 0.0),
            now_ts=float(event.timestamp or time.time()),
        )

    async def _on_pool_removed(self, event: PumpSwapPoolRemovedEvent) -> None:
        state = self._monitors.pop(event.pool_address, None)
        if state is not None:
            logger.info(
                "aggressive_spike_monitor_stopped_pool_removed",
                mint=state.mint,
                pool_address=event.pool_address,
                signature=event.signature,
            )

    def _supports_event(self, event: NewPumpSwapPoolEvent) -> bool:
        return self._admission_reject_reason(event) is None

    def _admission_reject_reason(self, event: NewPumpSwapPoolEvent) -> str | None:
        if not event.pool_address:
            return "missing_pool_address"
        if (
            float(event.initial_sol_reserve or 0.0) <= 0.0
            or float(event.initial_token_reserve or 0.0) <= 0.0
        ):
            return "missing_initial_reserves"
        if (
            event.quote_mint not in self.enabled_quote_mints
            and event.base_mint not in self.enabled_quote_mints
        ):
            return "unsupported_quote_mint"
        return None

    async def _run_heartbeat(self) -> None:
        try:
            while self._running:
                await self._expire_stale_monitors()
                await asyncio.sleep(self.heartbeat_interval_seconds)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("aggressive_spike_heartbeat_failed", error=str(exc))

    async def _expire_stale_monitors(self) -> None:
        now = time.time()
        for pool_address, state in list(self._monitors.items()):
            elapsed = now - state.migration_timestamp
            if elapsed > self.max_watch_seconds and not state.trigger_published:
                await self._skip_monitor(pool_address, "watch_window_elapsed")

    async def _update_state(
        self,
        state: SpikeState,
        *,
        signature: str,
        signer: str,
        sol_delta: float,
        current_sol_reserve: float,
        current_token_reserve: float,
        now_ts: float,
    ) -> None:
        sol_price_usd = await self._get_sol_price_usd()
        if sol_price_usd is None:
            if self.skip_on_missing_sol_price:
                await self._skip_monitor(state.pool_address, "missing_sol_price")
                return
            sol_price_usd = 0.0
        current_price_usd = self._compute_price_usd(
            current_sol_reserve,
            current_token_reserve,
            sol_price_usd,
        )
        market_cap_usd = current_price_usd * 1_000_000_000.0
        pool_depth_usd = current_sol_reserve * sol_price_usd
        mc_to_liq = market_cap_usd / pool_depth_usd if pool_depth_usd > 0 else 0.0

        state.last_signature = signature
        state.last_update_at = now_ts
        state.current_sol_reserve = current_sol_reserve
        state.current_token_reserve = current_token_reserve
        state.current_price_usd = current_price_usd
        state.market_cap_usd = market_cap_usd
        state.pool_depth_usd = pool_depth_usd
        state.mc_to_liq = mc_to_liq

        if sol_delta > 0:
            state.buy_volume_sol += sol_delta
            if signer:
                state.buyer_addresses.add(signer)
        elif sol_delta < 0:
            sell_delta = abs(sol_delta)
            state.sell_volume_sol += sell_delta
            if sell_delta > state.largest_single_sell_sol:
                state.largest_single_sell_sol = sell_delta

        if current_price_usd > state.spike_high_usd:
            state.spike_high_usd = current_price_usd

        elapsed = max(0.0, now_ts - state.migration_timestamp)
        if elapsed >= self.trigger_after_seconds:
            state.phase = "ARMED"
            if current_price_usd < state.pullback_low_usd:
                state.pullback_low_usd = current_price_usd

        state.price_history.append((now_ts, current_price_usd))
        self._trim_price_history(state.price_history, now_ts)

        skip_reason = self._skip_reason(state, elapsed)
        if skip_reason:
            await self._skip_monitor(state.pool_address, skip_reason)
            return

        if self._should_trigger(state, elapsed):
            await self._publish_trigger(state)

    def _skip_reason(self, state: SpikeState, elapsed: float) -> str | None:
        if elapsed > self.max_watch_seconds and not state.trigger_published:
            return "watch_window_elapsed"
        if (
            elapsed >= self.below_open_skip_after_seconds
            and state.current_price_usd < state.migration_price_usd
        ):
            return "below_open_after_warmup"
        if state.mc_to_liq > self.max_mc_to_liq:
            return "mc_to_liq_exceeded"
        return None

    def _should_trigger(self, state: SpikeState, elapsed: float) -> bool:
        if elapsed < self.trigger_after_seconds or state.trigger_published:
            return False

        total_volume = state.buy_volume_sol + state.sell_volume_sol
        if total_volume <= 0:
            return False

        current_price = state.current_price_usd
        price_60s_ago = self._price_n_seconds_ago(state.price_history, 60.0)
        if price_60s_ago is None or price_60s_ago <= 0:
            return False

        gate1 = (
            state.spike_high_usd > state.migration_price_usd * self.price_run_multiple
            and state.pullback_low_usd > state.migration_price_usd
            and current_price > (state.spike_high_usd + state.pullback_low_usd) / 2.0
        )
        gate2 = (
            (state.buy_volume_sol / total_volume) > self.min_buy_pressure_ratio
            and len(state.buyer_addresses) >= self.min_unique_buyers
            and state.current_sol_reserve >= state.pool_sol_at_open
            and state.largest_single_sell_sol
            < state.current_sol_reserve * self.max_single_sell_pct
        )
        momentum = current_price > price_60s_ago * self.momentum_60s_ratio
        return gate1 and gate2 and momentum

    async def _publish_trigger(self, state: SpikeState) -> None:
        state.phase = "TRIGGERED"
        state.trigger_published = True
        total_volume = state.buy_volume_sol + state.sell_volume_sol
        conviction = min(
            100.0,
            50.0
            + min(
                20.0,
                max(
                    0.0,
                    (
                        (state.spike_high_usd / max(state.migration_price_usd, 1e-12))
                        - 1.0
                    )
                    * 50.0,
                ),
            )
            + min(15.0, (state.buy_volume_sol / max(total_volume, 1e-12)) * 20.0)
            + min(15.0, len(state.buyer_addresses)),
        )
        event = AggressiveSpikeSignalEvent(
            mint=state.mint,
            conviction=conviction,
            source="pump_grad",
            peak_prescore=0.0,
            pre_boost=0.0,
            liq_usd=state.pool_depth_usd,
            price_change_m5=max(
                0.0,
                (
                    (state.current_price_usd / max(state.migration_price_usd, 1e-12))
                    - 1.0
                )
                * 100.0,
            ),
            pool_address=state.pool_address,
            lp_mint=state.lp_mint or None,
            price_usd_at_signal=state.current_price_usd,
            volume_m5=(state.buy_volume_sol + state.sell_volume_sol)
            * max(state.pool_depth_usd / max(state.current_sol_reserve, 1e-12), 0.0),
            buy_pressure_ratio=state.buy_volume_sol / max(total_volume, 1e-12),
            buyer_breadth_ratio=float(len(state.buyer_addresses))
            / max(total_volume, 1e-12),
            momentum_score=min(
                100.0,
                (
                    (
                        state.current_price_usd
                        / max(
                            self._price_n_seconds_ago(state.price_history, 60.0)
                            or state.current_price_usd,
                            1e-12,
                        )
                    )
                    - 1.0
                )
                * 1000.0,
            ),
            source_detail="aggressive_spike_stream",
            source_platform=state.source_platform,
            trade_venue=state.trade_venue,
            detection_mode=state.detection_mode,
            risk_flags=["aggressive_spike_stream"],
            position_size_pct=self.position_size_pct,
            stop_loss_pct=self.stop_loss_pct,
            tp1_pct=self.tp1_pct,
            trailing_stop_pct=self.trailing_stop_pct,
            max_hold_seconds=self.max_hold_seconds,
            signal_lane="aggressive_spike_stream",
            execution_policy="spike_scalp",
            phase=state.phase,
            migration_timestamp=state.migration_timestamp,
            migration_price_usd=state.migration_price_usd,
            current_price_usd=state.current_price_usd,
            spike_high_usd=state.spike_high_usd,
            pullback_low_usd=state.pullback_low_usd,
            market_cap_usd=state.market_cap_usd,
            pool_depth_usd=state.pool_depth_usd,
            mc_to_liq=state.mc_to_liq,
            buy_volume_sol=state.buy_volume_sol,
            sell_volume_sol=state.sell_volume_sol,
            unique_buyer_count=len(state.buyer_addresses),
            largest_single_sell_sol=state.largest_single_sell_sol,
        )
        await self.event_bus.publish("aggressive_spike_signal", event)
        logger.info(
            "aggressive_spike_triggered",
            mint=state.mint,
            pool_address=state.pool_address,
            current_price_usd=round(state.current_price_usd, 10),
            buy_volume_sol=round(state.buy_volume_sol, 4),
            sell_volume_sol=round(state.sell_volume_sol, 4),
            unique_buyers=len(state.buyer_addresses),
        )
        self._monitors.pop(state.pool_address, None)

    async def _skip_monitor(self, pool_address: str, reason: str) -> None:
        state = self._monitors.pop(pool_address, None)
        if state is None:
            return
        state.phase = "SKIP"
        logger.info(
            "aggressive_spike_skipped",
            mint=state.mint,
            pool_address=pool_address,
            reason=reason,
        )

    async def _get_sol_price_usd(self) -> float | None:
        data = await self.state_store.get_sol_price()
        if not data:
            return None if self.skip_on_missing_sol_price else 0.0
        updated_at = float(data.get("updated_at") or 0.0)
        if self.min_sol_price_age_seconds > 0 and updated_at > 0:
            age = max(0.0, time.time() - updated_at)
            if age > self.min_sol_price_age_seconds:
                return None if self.skip_on_missing_sol_price else float(data.get("usd") or 0.0)
        return float(data.get("usd") or 0.0)

    def _compute_price_usd(
        self,
        sol_reserve: float,
        token_reserve: float,
        sol_price_usd: float,
    ) -> float:
        if sol_reserve <= 0 or token_reserve <= 0 or sol_price_usd <= 0:
            return 0.0
        return (sol_reserve / token_reserve) * sol_price_usd

    def _trim_price_history(
        self, history: deque[tuple[float, float]], now_ts: float
    ) -> None:
        cutoff = now_ts - 600.0
        while history and history[0][0] < cutoff:
            history.popleft()

    def _price_n_seconds_ago(
        self,
        history: deque[tuple[float, float]],
        seconds: float,
    ) -> float | None:
        if not history:
            return None
        target = history[-1][0] - seconds
        candidate = history[0][1]
        for ts, price in history:
            if ts <= target:
                candidate = price
            else:
                break
        return candidate
