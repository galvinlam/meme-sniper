"""Long-lived Solana WSS PumpSwap tape builder for local market snapshots."""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import structlog
import websockets

from src.domain.events import (
    NewPumpSwapPoolEvent,
    PumpSwapObservationCompletedEvent,
    PumpSwapPoolRemovedEvent,
    PumpSwapTapeTradeEvent,
)
from src.domain.models import DetectionMode, SourcePlatform, TradeVenue
from src.infrastructure.helius_client import HeliusClient
from src.services.candidate_store import CandidateStatus, CandidateStore
from src.services.hotlist_store import HotlistStatus, HotlistStore
from src.services.pubsub import EventBus
from src.services.pumpswap_tape_store import PumpSwapTapeStore
from src.state.store import StateStore
from src.utils.pumpswap_swap import (
    USDC_MINT,
    USDT_MINT,
    WSOL_MINT,
    extract_pumpswap_swap_context_with_reason,
)

logger = structlog.get_logger(__name__)


@dataclass
class TapeTrade:
    timestamp: float
    signer: str
    direction: str
    quote_amount: float
    volume_usd: float
    price_usd: float


@dataclass
class TapeLogActivity:
    timestamp: float
    direction: str


@dataclass
class PumpSwapTapeState:
    mint: str
    pool_address: str
    quote_mint: str
    pool_base_token_account: str = ""
    pool_quote_token_account: str = ""
    source_platform: str = ""
    trade_venue: str = ""
    detection_mode: str = ""
    current_quote_reserve: float = 0.0
    current_token_reserve: float = 0.0
    monitor_started_at: float = field(default_factory=time.time)
    last_update_at: float = field(default_factory=time.time)
    lease_expires_at: float = field(default_factory=time.time)
    stream_expires_at: float = field(default_factory=time.time)
    reserve_stream_expires_at: float = field(default_factory=time.time)
    transaction_fetches_used: int = 0
    last_transaction_fetch_at: float = 0.0
    observed_at: float = field(default_factory=time.time)
    last_audit_snapshot_at: float = 0.0
    source_detail: str = ""
    last_source_detail_refresh_at: float = 0.0
    trades: deque[TapeTrade] = field(default_factory=deque)
    log_activity: deque[TapeLogActivity] = field(default_factory=deque)


class PumpSwapTapeWorker:
    """Maintains rolling PumpSwap tape snapshots from Solana WSS logs."""

    def __init__(
        self,
        wss_url: str,
        helius: HeliusClient,
        state_store: StateStore,
        event_bus: EventBus,
        tape_store: PumpSwapTapeStore,
        candidate_store: CandidateStore | None = None,
        hotlist_store: HotlistStore | None = None,
        *,
        max_monitor_age_seconds: float = 7200.0,
        inactive_timeout_seconds: float = 900.0,
        new_pool_lease_seconds: float = 900.0,
        seeded_monitor_lease_seconds: float = 600.0,
        seed_refresh_interval_seconds: float = 120.0,
        live_stream_window_seconds: float = 900.0,
        direct_pool_live_stream_window_seconds: float = 900.0,
        reserve_stream_window_seconds: float = 900.0,
        direct_pool_reserve_stream_window_seconds: float = 900.0,
        seed_candidate_max_age_seconds: float = 30.0,
        seed_hotlist_max_age_seconds: float = 900.0,
        max_transaction_fetches_per_monitor: int = 500,
        graduation_initial_dense_transaction_fetches: int = 40,
        graduation_sample_min_fetch_interval_seconds: float = 3.0,
        direct_pool_max_transaction_fetches_per_monitor: int = 5000,
        direct_pool_dense_fetch_window_seconds: float = 90.0,
        direct_pool_initial_dense_transaction_fetches: int = 40,
        direct_pool_sample_min_fetch_interval_seconds: float = 3.0,
        direct_pool_promote_dense_min_volume_m5_usd: float = 10_000.0,
        direct_pool_promote_dense_min_m5_buys: int = 70,
        direct_pool_promote_dense_min_m5_buyers: int = 35,
        direct_pool_promote_dense_min_buy_pressure_ratio: float = 0.64,
        enable_direct_pool_tape: bool = False,
        direct_pool_audit_enabled: bool = False,
        direct_pool_audit_window_seconds: float = 600.0,
        direct_pool_audit_sample_interval_seconds: float = 5.0,
        heartbeat_interval_seconds: float = 20.0,
        idle_ping_threshold_seconds: float = 30.0,
        transaction_max_attempts: int = 1,
        transaction_retry_backoff_seconds: float = 0.0,
        transaction_global_min_interval_seconds: float = 1.0,
        transaction_rate_limit_cooldown_seconds: float = 30.0,
        snapshot_windows_seconds: tuple[float, ...] = (60.0, 300.0, 900.0, 1800.0),
    ) -> None:
        self.wss_url = wss_url
        self.helius = helius
        self.state_store = state_store
        self.event_bus = event_bus
        self.tape_store = tape_store
        self.candidate_store = candidate_store
        self.hotlist_store = hotlist_store
        self.max_monitor_age_seconds = max(60.0, max_monitor_age_seconds)
        self.inactive_timeout_seconds = max(30.0, inactive_timeout_seconds)
        self.new_pool_lease_seconds = max(60.0, new_pool_lease_seconds)
        self.seeded_monitor_lease_seconds = max(60.0, seeded_monitor_lease_seconds)
        self.seed_refresh_interval_seconds = max(30.0, seed_refresh_interval_seconds)
        self.live_stream_window_seconds = max(5.0, live_stream_window_seconds)
        self.direct_pool_live_stream_window_seconds = max(
            self.live_stream_window_seconds,
            direct_pool_live_stream_window_seconds,
        )
        self.reserve_stream_window_seconds = max(5.0, reserve_stream_window_seconds)
        self.direct_pool_reserve_stream_window_seconds = max(
            self.reserve_stream_window_seconds,
            direct_pool_reserve_stream_window_seconds,
        )
        self.seed_candidate_max_age_seconds = max(
            5.0, seed_candidate_max_age_seconds
        )
        self.seed_hotlist_max_age_seconds = max(5.0, seed_hotlist_max_age_seconds)
        self.max_transaction_fetches_per_monitor = max(
            1, int(max_transaction_fetches_per_monitor)
        )
        self.graduation_initial_dense_transaction_fetches = max(
            1, int(graduation_initial_dense_transaction_fetches)
        )
        self.graduation_sample_min_fetch_interval_seconds = max(
            0.0, float(graduation_sample_min_fetch_interval_seconds)
        )
        self.direct_pool_max_transaction_fetches_per_monitor = max(
            self.max_transaction_fetches_per_monitor,
            int(direct_pool_max_transaction_fetches_per_monitor),
        )
        self.direct_pool_dense_fetch_window_seconds = max(
            0.0, float(direct_pool_dense_fetch_window_seconds)
        )
        self.direct_pool_initial_dense_transaction_fetches = max(
            1, int(direct_pool_initial_dense_transaction_fetches)
        )
        self.direct_pool_sample_min_fetch_interval_seconds = max(
            0.0, float(direct_pool_sample_min_fetch_interval_seconds)
        )
        self.direct_pool_promote_dense_min_volume_m5_usd = max(
            0.0, float(direct_pool_promote_dense_min_volume_m5_usd)
        )
        self.direct_pool_promote_dense_min_m5_buys = max(
            1, int(direct_pool_promote_dense_min_m5_buys)
        )
        self.direct_pool_promote_dense_min_m5_buyers = max(
            1, int(direct_pool_promote_dense_min_m5_buyers)
        )
        self.direct_pool_promote_dense_min_buy_pressure_ratio = max(
            0.0, float(direct_pool_promote_dense_min_buy_pressure_ratio)
        )
        self.enable_direct_pool_tape = bool(enable_direct_pool_tape)
        self.direct_pool_audit_enabled = bool(direct_pool_audit_enabled)
        self.direct_pool_audit_window_seconds = max(30.0, float(direct_pool_audit_window_seconds))
        self.direct_pool_audit_sample_interval_seconds = max(
            1.0, float(direct_pool_audit_sample_interval_seconds)
        )
        self.heartbeat_interval_seconds = max(1.0, heartbeat_interval_seconds)
        self.idle_ping_threshold_seconds = max(1.0, idle_ping_threshold_seconds)
        self.transaction_max_attempts = max(1, transaction_max_attempts)
        self.transaction_retry_backoff_seconds = max(0.0, transaction_retry_backoff_seconds)
        self.transaction_global_min_interval_seconds = max(
            0.0, float(transaction_global_min_interval_seconds)
        )
        self.transaction_rate_limit_cooldown_seconds = max(
            1.0, float(transaction_rate_limit_cooldown_seconds)
        )
        self.snapshot_windows_seconds = tuple(sorted(snapshot_windows_seconds))
        self._running = False
        self._websocket = None
        self._heartbeat_task: asyncio.Task | None = None
        self._request_id = 1
        self._pending_subscription_requests: dict[int, tuple[str, str, bool]] = {}
        self._subscription_to_pool: dict[int, str] = {}
        self._pool_to_subscription: dict[str, int] = {}
        self._account_subscription_to_target: dict[int, tuple[str, bool]] = {}
        self._account_to_subscription: dict[str, int] = {}
        self._monitors: dict[str, PumpSwapTapeState] = {}
        self._last_message_time: float | None = None
        self._last_seed_refresh_at: float = 0.0
        self._last_transaction_fetch_at: float = 0.0
        self._transaction_fetch_cooldown_until: float = 0.0

    async def start(self) -> None:
        self._running = True
        self.event_bus.subscribe("new_pumpswap_pool", self._on_new_pool)
        self.event_bus.subscribe(
            "pumpswap_migration_observation_completed",
            self._on_observation_completed,
        )
        await self._seed_existing_monitors()
        logger.info("pumpswap_tape_worker_started", wss_url=self.wss_url)

        attempt = 0
        while self._running:
            try:
                await self._connect_and_listen()
                attempt = 0
            except asyncio.CancelledError:
                break
            except Exception as exc:
                attempt += 1
                logger.warning(
                    "pumpswap_tape_connection_failed",
                    attempt=attempt,
                    error=str(exc),
                )
                await asyncio.sleep(5.0)

        logger.info("pumpswap_tape_worker_stopped")

    async def stop(self) -> None:
        self._running = False
        self.event_bus.unsubscribe("new_pumpswap_pool", self._on_new_pool)
        self.event_bus.unsubscribe(
            "pumpswap_migration_observation_completed",
            self._on_observation_completed,
        )
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        if self._websocket is not None:
            await asyncio.wait_for(self._websocket.close(), timeout=2.0)
            self._websocket = None
        self._pending_subscription_requests.clear()
        self._subscription_to_pool.clear()
        self._pool_to_subscription.clear()
        self._account_subscription_to_target.clear()
        self._account_to_subscription.clear()

    async def _connect_and_listen(self) -> None:
        async with websockets.connect(self.wss_url, ping_interval=None) as ws:
            self._websocket = ws
            self._last_message_time = time.monotonic()
            self._heartbeat_task = asyncio.create_task(self._run_heartbeat())
            await self._subscribe_existing_monitors()
            try:
                while self._running:
                    raw = await ws.recv()
                    self._last_message_time = time.monotonic()
                    msg = self._normalize_ws_message(json.loads(raw))
                    if msg is not None:
                        await self._handle_ws_message(msg)
            finally:
                if self._heartbeat_task is not None:
                    self._heartbeat_task.cancel()
                    self._heartbeat_task = None
                self._websocket = None
                self._pending_subscription_requests.clear()
                self._subscription_to_pool.clear()
                self._pool_to_subscription.clear()
                self._account_subscription_to_target.clear()
                self._account_to_subscription.clear()

    async def _on_new_pool(self, event: NewPumpSwapPoolEvent) -> None:
        if (
            self._is_direct_pool_detection_mode(str(event.detection_mode))
            and not self.enable_direct_pool_tape
        ):
            logger.info(
                "pumpswap_tape_direct_pool_skipped_disabled",
                mint=event.mint,
                pool_address=event.pool_address,
            )
            return
        await self._ensure_monitor(
            mint=event.mint,
            pool_address=event.pool_address,
            quote_mint=str(event.quote_mint or ""),
            source_platform=str(event.source_platform),
            trade_venue=str(event.trade_venue),
            detection_mode=str(event.detection_mode),
            initial_quote_reserve=float(event.initial_sol_reserve or 0.0),
            initial_token_reserve=float(event.initial_token_reserve or 0.0),
            observed_at=float(event.migration_timestamp or event.timestamp or time.time()),
            lease_seconds=self.new_pool_lease_seconds,
            pool_base_token_account=str(event.pool_base_token_account or ""),
            pool_quote_token_account=str(event.pool_quote_token_account or ""),
        )

    async def _on_observation_completed(
        self,
        event: PumpSwapObservationCompletedEvent,
    ) -> None:
        state = self._monitors.get(event.pool_address)
        if state is None:
            return
        if self._should_keep_logs_after_observation(state):
            return
        state.stream_expires_at = min(state.stream_expires_at, time.time())
        await self._unsubscribe_logs(event.pool_address)

    async def _seed_existing_monitors(self) -> None:
        now = time.time()
        if self.candidate_store is not None:
            for status in (
                CandidateStatus.HARD_FILTERED,
                CandidateStatus.QUALITY_CHECKED,
                CandidateStatus.MOMENTUM_TRACKING,
            ):
                records = await self.candidate_store.get_by_status(status)
                for record in records:
                    candidate = record.candidate
                    if candidate.trade_venue != TradeVenue.PUMPSWAP:
                        continue
                    if candidate.source_platform != SourcePlatform.PUMPFUN:
                        continue
                    observed_at = float(
                        candidate.migration_timestamp or candidate.detected_at or now
                    )
                    if (now - observed_at) > self.seed_candidate_max_age_seconds:
                        continue
                    await self._ensure_monitor(
                        mint=candidate.mint,
                        pool_address=candidate.pool_address,
                        quote_mint=WSOL_MINT,
                        source_platform=str(candidate.source_platform),
                        trade_venue=str(candidate.trade_venue),
                        detection_mode=str(candidate.detection_mode),
                        initial_quote_reserve=float(candidate.effective_pool_sol_reserve_value() or 0.0),
                        initial_token_reserve=float(
                            candidate.initial_token_reserve
                            or candidate.bootstrap_token_reserve
                            or 0.0
                        ),
                        observed_at=observed_at,
                        lease_seconds=self.seeded_monitor_lease_seconds,
                        pool_base_token_account="",
                        pool_quote_token_account="",
                    )

        if self.hotlist_store is not None:
            entries = await self.hotlist_store.get_all_monitoring()
            for entry in entries:
                if entry.trade_venue != TradeVenue.PUMPSWAP:
                    continue
                if entry.source_platform != SourcePlatform.PUMPFUN:
                    continue
                if int(entry.pool_quote_reserve_raw or 0) <= 0 or int(entry.pool_base_reserve_raw or 0) <= 0:
                    continue
                observed_at = float(entry.t_added or now)
                if (now - observed_at) > self.seed_hotlist_max_age_seconds:
                    continue
                await self._ensure_monitor(
                    mint=entry.mint,
                    pool_address=entry.pool_address,
                    quote_mint=WSOL_MINT,
                    source_platform=str(entry.source_platform),
                    trade_venue=str(entry.trade_venue),
                    detection_mode=str(entry.detection_mode),
                    initial_quote_reserve=float(entry.pool_quote_reserve_raw or 0.0) / 1_000_000_000.0,
                    initial_token_reserve=float(entry.pool_base_reserve_raw or 0.0),
                    observed_at=observed_at,
                    lease_seconds=self.seeded_monitor_lease_seconds,
                    pool_base_token_account=str(entry.pool_base_token_account or ""),
                    pool_quote_token_account=str(entry.pool_quote_token_account or ""),
                )

    async def _ensure_monitor(
        self,
        *,
        mint: str,
        pool_address: str,
        quote_mint: str,
        source_platform: str,
        trade_venue: str,
        detection_mode: str,
        initial_quote_reserve: float,
        initial_token_reserve: float,
        observed_at: float,
        lease_seconds: float,
        pool_base_token_account: str,
        pool_quote_token_account: str,
    ) -> None:
        if not pool_address:
            return
        if quote_mint not in {WSOL_MINT, USDC_MINT, USDT_MINT}:
            return
        existing = self._monitors.get(pool_address)
        lease_expires_at = time.time() + max(1.0, float(lease_seconds))
        if existing is not None:
            existing.lease_expires_at = max(existing.lease_expires_at, lease_expires_at)
            existing.stream_expires_at = max(
                existing.stream_expires_at,
                observed_at + self._stream_window_seconds(detection_mode),
            )
            existing.reserve_stream_expires_at = max(
                existing.reserve_stream_expires_at,
                observed_at + self._reserve_stream_window_seconds(detection_mode),
            )
            accounts_updated = False
            if not existing.quote_mint and quote_mint:
                existing.quote_mint = quote_mint
            if not existing.pool_base_token_account and pool_base_token_account:
                existing.pool_base_token_account = pool_base_token_account
                accounts_updated = True
            if not existing.pool_quote_token_account and pool_quote_token_account:
                existing.pool_quote_token_account = pool_quote_token_account
                accounts_updated = True
            if initial_quote_reserve > 0.0:
                existing.current_quote_reserve = max(existing.current_quote_reserve, initial_quote_reserve)
            if initial_token_reserve > 0.0:
                existing.current_token_reserve = max(existing.current_token_reserve, initial_token_reserve)
            if accounts_updated and time.time() <= existing.reserve_stream_expires_at:
                await self._subscribe_pool_accounts(existing)
            return

        state = PumpSwapTapeState(
            mint=mint,
            pool_address=pool_address,
            quote_mint=quote_mint,
            pool_base_token_account=pool_base_token_account,
            pool_quote_token_account=pool_quote_token_account,
            source_platform=source_platform,
            trade_venue=trade_venue,
            detection_mode=detection_mode,
            current_quote_reserve=max(0.0, initial_quote_reserve),
            current_token_reserve=max(0.0, initial_token_reserve),
            monitor_started_at=time.time(),
            last_update_at=time.time(),
            lease_expires_at=lease_expires_at,
            stream_expires_at=observed_at + self._stream_window_seconds(detection_mode),
            reserve_stream_expires_at=observed_at + self._reserve_stream_window_seconds(detection_mode),
            observed_at=observed_at,
        )
        self._monitors[pool_address] = state
        await self._write_snapshot(state)
        await self._subscribe_pool(pool_address)
        if time.time() <= state.reserve_stream_expires_at:
            await self._subscribe_pool_accounts(state)
        logger.info(
            "pumpswap_tape_monitor_started",
            mint=mint,
            pool_address=pool_address,
            quote_mint=quote_mint,
        )

    async def _subscribe_existing_monitors(self) -> None:
        for pool_address in list(self._monitors.keys()):
            state = self._monitors.get(pool_address)
            if state is not None:
                if time.time() <= state.stream_expires_at:
                    await self._subscribe_pool(pool_address)
                if time.time() <= state.reserve_stream_expires_at:
                    await self._subscribe_pool_accounts(state)

    async def _subscribe_pool(self, pool_address: str) -> None:
        if self._websocket is None or pool_address in self._pool_to_subscription:
            return
        request_id = self._next_request_id()
        self._pending_subscription_requests[request_id] = ("logs", pool_address, False)
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "logsSubscribe",
            "params": [
                {"mentions": [pool_address]},
                {"commitment": "processed"},
            ],
        }
        await self._websocket.send(json.dumps(payload))

    async def _subscribe_pool_accounts(self, state: PumpSwapTapeState) -> None:
        if time.time() > state.reserve_stream_expires_at:
            return
        await self._subscribe_account(state.pool_address, state.pool_base_token_account, is_quote=False)
        await self._subscribe_account(state.pool_address, state.pool_quote_token_account, is_quote=True)

    async def _subscribe_account(
        self,
        pool_address: str,
        account_address: str,
        *,
        is_quote: bool,
    ) -> None:
        if self._websocket is None or not account_address or account_address in self._account_to_subscription:
            return
        request_id = self._next_request_id()
        self._pending_subscription_requests[request_id] = ("account", pool_address, is_quote)
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "accountSubscribe",
            "params": [
                account_address,
                {
                    "commitment": "processed",
                    "encoding": "jsonParsed",
                },
            ],
        }
        await self._websocket.send(json.dumps(payload))

    async def _unsubscribe_pool(self, pool_address: str) -> None:
        await self._unsubscribe_logs(pool_address)
        state = self._monitors.get(pool_address)
        if state is not None:
            await self._unsubscribe_account(state.pool_base_token_account)
            await self._unsubscribe_account(state.pool_quote_token_account)

    async def _unsubscribe_logs(self, pool_address: str) -> None:
        subscription_id = self._pool_to_subscription.pop(pool_address, None)
        if subscription_id is None or self._websocket is None:
            return
        self._subscription_to_pool.pop(subscription_id, None)
        request_id = self._next_request_id()
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "logsUnsubscribe",
            "params": [subscription_id],
        }
        await self._websocket.send(json.dumps(payload))

    async def _unsubscribe_account(self, account_address: str) -> None:
        subscription_id = self._account_to_subscription.pop(account_address, None)
        if subscription_id is None or self._websocket is None:
            return
        self._account_subscription_to_target.pop(subscription_id, None)
        request_id = self._next_request_id()
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "accountUnsubscribe",
            "params": [subscription_id],
        }
        await self._websocket.send(json.dumps(payload))

    async def _handle_ws_message(self, msg: dict) -> None:
        if "id" in msg and "result" in msg and isinstance(msg.get("result"), int):
            request_id = int(msg["id"])
            pending = self._pending_subscription_requests.pop(request_id, None)
            if pending:
                subscription_id = int(msg["result"])
                kind, target, is_quote = pending
                if kind == "logs":
                    self._subscription_to_pool[subscription_id] = target
                    self._pool_to_subscription[target] = subscription_id
                else:
                    state = self._monitors.get(target)
                    account_address = (
                        state.pool_quote_token_account if (state is not None and is_quote) else
                        state.pool_base_token_account if state is not None else ""
                    )
                    if account_address:
                        self._account_subscription_to_target[subscription_id] = (target, is_quote)
                        self._account_to_subscription[account_address] = subscription_id
            return

        if msg.get("method") == "accountNotification":
            await self._handle_account_notification(msg)
            return

        if msg.get("method") != "logsNotification":
            return

        params = msg.get("params") or {}
        result = params.get("result") or {}
        value = result.get("value") or {}
        subscription_id = params.get("subscription")
        pool_address = self._subscription_to_pool.get(int(subscription_id)) if subscription_id is not None else None
        state = self._monitors.get(pool_address or "")
        if state is None:
            return
        logs = value.get("logs") or []
        if self._is_remove_instruction(logs):
            await self._handle_pool_removed(
                state,
                signature=str(value.get("signature") or ""),
            )
            return
        if time.time() > state.stream_expires_at:
            await self._unsubscribe_logs(state.pool_address)
            return
        self._record_log_activity(state, logs)
        should_fetch_tx, stop_logs = self._should_fetch_transaction(state)
        if stop_logs:
            await self._unsubscribe_logs(state.pool_address)
            return
        if not should_fetch_tx:
            return
        signature = value.get("signature")
        if not signature:
            return
        now = time.time()
        state.transaction_fetches_used += 1
        state.last_transaction_fetch_at = now
        self._last_transaction_fetch_at = now
        tx = await self._get_transaction_with_retry(signature)
        if not isinstance(tx, dict):
            return
        await self._apply_swap_transaction(state, signature, tx)

    async def _handle_account_notification(self, msg: dict) -> None:
        params = msg.get("params") or {}
        subscription_id = params.get("subscription")
        if subscription_id is None:
            return
        target = self._account_subscription_to_target.get(int(subscription_id))
        if target is None:
            return
        pool_address, is_quote = target
        state = self._monitors.get(pool_address)
        if state is None:
            return
        if time.time() > state.reserve_stream_expires_at:
            return
        value = ((params.get("result") or {}).get("value") or {})
        balance = self._parsed_account_balance(value)
        if balance is None:
            return
        amount, mint = balance
        if mint == state.quote_mint:
            state.current_quote_reserve = amount
        elif mint == state.mint:
            state.current_token_reserve = amount
        elif is_quote:
            state.current_quote_reserve = amount
        else:
            state.current_token_reserve = amount
        state.last_update_at = time.time()
        await self._write_snapshot(state)

    async def _apply_swap_transaction(
        self,
        state: PumpSwapTapeState,
        signature: str,
        tx: dict,
    ) -> None:
        context, parse_failure_reason = extract_pumpswap_swap_context_with_reason(
            tx,
            pool_address=state.pool_address,
            token_mint=state.mint,
            known_quote_mint=state.quote_mint,
            known_pool_base_token_account=state.pool_base_token_account,
            known_pool_quote_token_account=state.pool_quote_token_account,
            fallback_current_token_reserve=state.current_token_reserve,
            fallback_current_quote_reserve=state.current_quote_reserve,
        )
        if context is None:
            logger.info(
                "pumpswap_tape_swap_parse_failed",
                mint=state.mint,
                pool_address=state.pool_address,
                signature=signature,
                reason=parse_failure_reason or "unknown",
                has_known_base_account=bool(state.pool_base_token_account),
                has_known_quote_account=bool(state.pool_quote_token_account),
                transaction_fetches_used=state.transaction_fetches_used,
                detection_mode=state.detection_mode,
            )
            return

        quote_mint = str(context.get("quote_mint") or state.quote_mint)
        quote_price_usd = await self._quote_price_usd(quote_mint)
        if quote_price_usd <= 0.0:
            logger.info(
                "pumpswap_tape_swap_parse_failed",
                mint=state.mint,
                pool_address=state.pool_address,
                signature=signature,
                reason="quote_price_unavailable",
                quote_mint=quote_mint,
                detection_mode=state.detection_mode,
            )
            return

        quote_delta = float(context["quote_delta"])
        current_quote_reserve = float(context["current_quote_reserve"])
        current_token_reserve = float(context["current_token_reserve"])
        price_usd = self._compute_price_usd(
            quote_mint=quote_mint,
            quote_reserve=current_quote_reserve,
            token_reserve=current_token_reserve,
            quote_price_usd=quote_price_usd,
        )
        if price_usd <= 0.0:
            return

        trade = TapeTrade(
            timestamp=float(context["timestamp"]),
            signer=str(context.get("signer") or ""),
            direction="BUY" if quote_delta > 0 else "SELL",
            quote_amount=abs(quote_delta),
            volume_usd=abs(quote_delta) * quote_price_usd,
            price_usd=price_usd,
        )
        state.quote_mint = quote_mint
        state.current_quote_reserve = current_quote_reserve
        state.current_token_reserve = current_token_reserve
        state.last_update_at = trade.timestamp
        state.trades.append(trade)
        self._trim_state_windows(state)
        await self._write_snapshot(state)
        await self.event_bus.publish(
            "pumpswap_tape_trade",
            PumpSwapTapeTradeEvent(
                mint=state.mint,
                pool_address=state.pool_address,
                signature=signature,
                quote_mint=state.quote_mint,
                signer=trade.signer,
                direction=trade.direction,
                quote_amount=trade.quote_amount,
                volume_usd=trade.volume_usd,
                price_usd=trade.price_usd,
                current_quote_reserve=current_quote_reserve,
                current_token_reserve=current_token_reserve,
                source_platform=state.source_platform,
                trade_venue=state.trade_venue,
                detection_mode=state.detection_mode,
                timestamp=trade.timestamp,
            ),
        )

    async def _handle_pool_removed(
        self,
        state: PumpSwapTapeState,
        *,
        signature: str,
    ) -> None:
        logger.info(
            "pumpswap_pool_removed_detected",
            mint=state.mint,
            pool_address=state.pool_address,
            signature=signature,
            source_platform=state.source_platform,
            detection_mode=state.detection_mode,
        )
        await self.event_bus.publish(
            "pumpswap_pool_removed",
            PumpSwapPoolRemovedEvent(
                mint=state.mint,
                pool_address=state.pool_address,
                signature=signature or None,
                source_platform=state.source_platform or None,
                trade_venue=state.trade_venue or None,
                detection_mode=state.detection_mode or None,
            ),
        )
        if self.candidate_store is not None:
            record = await self.candidate_store.get(state.mint)
            if record is not None and record.status not in {
                CandidateStatus.SIGNALED,
                CandidateStatus.EXPIRED,
                CandidateStatus.DISCARDED,
            }:
                await self.candidate_store.update_status(
                    state.mint,
                    CandidateStatus.DISCARDED,
                    discard_reason="pumpswap_pool_removed",
                    notes="pool_removed",
                )
        if self.hotlist_store is not None:
            entry = await self.hotlist_store.get(state.mint)
            if entry is not None and entry.status not in {
                HotlistStatus.SIGNAL_TRACKING,
                HotlistStatus.SIGNALED,
                HotlistStatus.EXPIRED,
                HotlistStatus.DISCARDED,
            }:
                await self.hotlist_store.evict_removed_pool(
                    state.mint,
                    pool_address=state.pool_address,
                    signature=signature,
                )
        await self.tape_store.delete_snapshot(state.mint)
        await self._unsubscribe_pool(state.pool_address)
        self._monitors.pop(state.pool_address, None)

    def _is_remove_instruction(self, logs: list) -> bool:
        for log in logs:
            text = str(log or "").strip().lower()
            if "instruction: remove" in text:
                return True
        return False

    def _record_log_activity(self, state: PumpSwapTapeState, logs: list) -> None:
        state.log_activity.append(
            TapeLogActivity(
                timestamp=time.time(),
                direction=self._swap_direction_from_logs(logs),
            )
        )
        self._trim_state_windows(state)

    def _swap_direction_from_logs(self, logs: list) -> str:
        for log in logs:
            text = str(log or "").strip().lower()
            if "instruction: buy" in text or "buyevent" in text:
                return "BUY"
            if "instruction: sell" in text or "sellevent" in text:
                return "SELL"
        return "UNKNOWN"

    def _trim_state_windows(self, state: PumpSwapTapeState) -> None:
        self._trim_trades(state)
        self._trim_log_activity(state)

    def _trim_trades(self, state: PumpSwapTapeState) -> None:
        if not state.trades:
            return
        cutoff = state.last_update_at - max(self.snapshot_windows_seconds)
        while state.trades and state.trades[0].timestamp < cutoff:
            state.trades.popleft()

    def _trim_log_activity(self, state: PumpSwapTapeState) -> None:
        if not state.log_activity:
            return
        cutoff = time.time() - max(self.snapshot_windows_seconds)
        while state.log_activity and state.log_activity[0].timestamp < cutoff:
            state.log_activity.popleft()

    async def _write_snapshot(self, state: PumpSwapTapeState) -> None:
        quote_price_usd = await self._quote_price_usd(state.quote_mint)
        snapshot = self._build_snapshot(state, quote_price_usd)
        await self.tape_store.upsert_snapshot(state.mint, snapshot)
        await self._maybe_append_direct_pool_audit_snapshot(state, snapshot)

    async def _maybe_append_direct_pool_audit_snapshot(
        self,
        state: PumpSwapTapeState,
        snapshot: dict,
    ) -> None:
        if not self.direct_pool_audit_enabled or not self._is_direct_pool_state(state):
            return
        now = time.time()
        launch_age_seconds = max(0.0, now - float(state.observed_at or state.monitor_started_at or now))
        if launch_age_seconds > self.direct_pool_audit_window_seconds:
            return
        if (
            state.last_audit_snapshot_at > 0.0
            and (now - state.last_audit_snapshot_at) < self.direct_pool_audit_sample_interval_seconds
        ):
            return
        state.last_audit_snapshot_at = now
        await self._refresh_direct_pool_source_detail(state, now=now)
        audit_snapshot = dict(snapshot)
        audit_snapshot["launch_age_seconds"] = launch_age_seconds
        audit_snapshot["source_detail"] = state.source_detail
        await self.tape_store.append_direct_pool_audit_snapshot(state.mint, audit_snapshot)

    async def _refresh_direct_pool_source_detail(
        self,
        state: PumpSwapTapeState,
        *,
        now: float,
    ) -> None:
        if (
            state.last_source_detail_refresh_at > 0.0
            and (now - state.last_source_detail_refresh_at) < 15.0
        ):
            return
        state.last_source_detail_refresh_at = now
        try:
            candidate_detail = ""
            if self.candidate_store is not None:
                record = await self.candidate_store.get(state.mint)
                candidate_detail = str(
                    getattr(getattr(record, "candidate", None), "source_detail", "") or ""
                ).strip()
            if candidate_detail:
                state.source_detail = candidate_detail
                return
            if self.hotlist_store is not None:
                entry = await self.hotlist_store.get(state.mint)
                hotlist_detail = str(getattr(entry, "source_detail", "") or "").strip()
                if hotlist_detail:
                    state.source_detail = hotlist_detail
        except Exception as exc:
            logger.warning(
                "pumpswap_direct_source_detail_refresh_failed",
                mint=state.mint,
                error=str(exc),
            )

    def _stream_window_seconds(self, detection_mode: str) -> float:
        if detection_mode in {
            DetectionMode.DIRECT_POOL.value,
            str(DetectionMode.DIRECT_POOL),
        }:
            return self.direct_pool_live_stream_window_seconds
        return self.live_stream_window_seconds

    def _reserve_stream_window_seconds(self, detection_mode: str) -> float:
        if detection_mode in {
            DetectionMode.DIRECT_POOL.value,
            str(DetectionMode.DIRECT_POOL),
        }:
            return self.direct_pool_reserve_stream_window_seconds
        return self.reserve_stream_window_seconds

    def _should_keep_logs_after_observation(self, state: PumpSwapTapeState) -> bool:
        return state.detection_mode in {
            DetectionMode.GRADUATION.value,
            str(DetectionMode.GRADUATION),
            DetectionMode.DIRECT_POOL.value,
            str(DetectionMode.DIRECT_POOL),
        }

    def _is_direct_pool_state(self, state: PumpSwapTapeState) -> bool:
        return self._is_direct_pool_detection_mode(state.detection_mode)

    def _is_direct_pool_detection_mode(self, detection_mode: str) -> bool:
        return detection_mode in {
            DetectionMode.DIRECT_POOL.value,
            str(DetectionMode.DIRECT_POOL),
        }


    def _should_fetch_transaction(self, state: PumpSwapTapeState) -> tuple[bool, bool]:
        now = time.time()
        if now < self._transaction_fetch_cooldown_until:
            return False, False
        if (
            self._last_transaction_fetch_at > 0.0
            and (now - self._last_transaction_fetch_at)
            < self.transaction_global_min_interval_seconds
        ):
            return False, False

        if not self._is_direct_pool_state(state):
            if state.transaction_fetches_used >= self.max_transaction_fetches_per_monitor:
                return False, True
            if state.transaction_fetches_used < self.graduation_initial_dense_transaction_fetches:
                return True, False
            if (
                state.last_transaction_fetch_at > 0.0
                and (now - state.last_transaction_fetch_at)
                < self.graduation_sample_min_fetch_interval_seconds
            ):
                return False, False
            return True, False

        if state.transaction_fetches_used >= self.direct_pool_max_transaction_fetches_per_monitor:
            return False, True
        now = time.time()
        if (
            (now - float(state.monitor_started_at or now)) <= self.direct_pool_dense_fetch_window_seconds
            or state.transaction_fetches_used < self.direct_pool_initial_dense_transaction_fetches
            or self._is_promising_direct_pool_state(state, now=now)
        ):
            return True, False
        if self.direct_pool_sample_min_fetch_interval_seconds <= 0.0:
            return True, False
        if (
            state.last_transaction_fetch_at > 0.0
            and (now - state.last_transaction_fetch_at) < self.direct_pool_sample_min_fetch_interval_seconds
        ):
            return False, False
        return True, False

    def _is_promising_direct_pool_state(self, state: PumpSwapTapeState, *, now: float) -> bool:
        m5 = self._window_metrics(state.trades, now=now, window_seconds=300.0)
        return (
            float(m5.get("volume_usd") or 0.0) >= self.direct_pool_promote_dense_min_volume_m5_usd
            and int(m5.get("buy_count") or 0) >= self.direct_pool_promote_dense_min_m5_buys
            and int(m5.get("buyer_count") or 0) >= self.direct_pool_promote_dense_min_m5_buyers
            and float(m5.get("buy_pressure_ratio") or 0.0)
            >= self.direct_pool_promote_dense_min_buy_pressure_ratio
        )

    def _build_snapshot(self, state: PumpSwapTapeState, quote_price_usd: float) -> dict:
        now = state.last_update_at or time.time()
        current_price_usd = self._compute_price_usd(
            quote_mint=state.quote_mint,
            quote_reserve=state.current_quote_reserve,
            token_reserve=state.current_token_reserve,
            quote_price_usd=quote_price_usd,
        )
        liq_usd = self._compute_liquidity_usd(
            quote_reserve=state.current_quote_reserve,
            quote_price_usd=quote_price_usd,
        )

        window_metrics = {
            int(window): self._window_metrics(state.trades, now=now, window_seconds=window)
            for window in self.snapshot_windows_seconds
        }
        log_metrics = {
            int(window): self._log_window_metrics(
                state.log_activity,
                now=now,
                window_seconds=window,
            )
            for window in self.snapshot_windows_seconds
        }
        m1 = window_metrics.get(60, {})
        m5 = window_metrics.get(300, {})
        m15 = window_metrics.get(900, {})
        m30 = window_metrics.get(1800, {})
        logs_m5 = log_metrics.get(300, {})
        log_event_count_m5 = int(logs_m5.get("event_count") or 0)
        decoded_trade_count_m5 = int(m5.get("total_count") or 0)
        tape_decode_coverage_ratio = (
            decoded_trade_count_m5 / log_event_count_m5
            if log_event_count_m5 > 0
            else 1.0 if decoded_trade_count_m5 > 0 else 0.0
        )
        if log_event_count_m5 <= 0 and decoded_trade_count_m5 <= 0:
            tape_coverage_quality = "none"
        elif tape_decode_coverage_ratio >= 0.8:
            tape_coverage_quality = "dense"
        elif tape_decode_coverage_ratio >= 0.2:
            tape_coverage_quality = "sampled"
        else:
            tape_coverage_quality = "log_only"

        return {
            "mint": state.mint,
            "pool_address": state.pool_address,
            "liq_usd": liq_usd,
            "liq_known": liq_usd > 0.0,
            "price_change_m1": float(m1.get("price_change_pct") or 0.0),
            "price_change_m5": float(m5.get("price_change_pct") or 0.0),
            "price_change_m15": float(m15.get("price_change_pct") or 0.0),
            "volume_m1": float(m1.get("volume_usd") or 0.0),
            "volume_m5": float(m5.get("volume_usd") or 0.0),
            "volume_m15": float(m15.get("volume_usd") or 0.0),
            "volume_m30": float(m30.get("volume_usd") or 0.0),
            "buy_volume_m1_usd": float(m1.get("buy_volume_usd") or 0.0),
            "sell_volume_m1_usd": float(m1.get("sell_volume_usd") or 0.0),
            "buy_volume_m5_usd": float(m5.get("buy_volume_usd") or 0.0),
            "sell_volume_m5_usd": float(m5.get("sell_volume_usd") or 0.0),
            "buy_volume_m15_usd": float(m15.get("buy_volume_usd") or 0.0),
            "sell_volume_m15_usd": float(m15.get("sell_volume_usd") or 0.0),
            "buy_volume_m30_usd": float(m30.get("buy_volume_usd") or 0.0),
            "sell_volume_m30_usd": float(m30.get("sell_volume_usd") or 0.0),
            "buy_sell_volume_ratio": float(m5.get("buy_sell_volume_ratio") or 0.0),
            "m5_buys": int(m5.get("buy_count") or 0),
            "m5_sells": int(m5.get("sell_count") or 0),
            "m5_buyers": int(m5.get("buyer_count") or 0),
            "m5_sellers": int(m5.get("seller_count") or 0),
            "unique_traders_m5": int(m5.get("unique_trader_count") or 0),
            "buy_pressure_ratio": float(m5.get("buy_pressure_ratio") or 0.0),
            "buyer_breadth_ratio": float(m5.get("buyer_breadth_ratio") or 0.0),
            "two_sided_signer_ratio": float(m5.get("two_sided_signer_ratio") or 0.0),
            "same_signer_flip_ratio": float(m5.get("same_signer_flip_ratio") or 0.0),
            "top_signer_trade_share": float(m5.get("top_signer_trade_share") or 0.0),
            "log_event_count_m5": log_event_count_m5,
            "log_buy_count_m5": int(logs_m5.get("buy_count") or 0),
            "log_sell_count_m5": int(logs_m5.get("sell_count") or 0),
            "decoded_trade_count_m5": decoded_trade_count_m5,
            "tape_decode_coverage_ratio": round(tape_decode_coverage_ratio, 4),
            "tape_coverage_quality": tape_coverage_quality,
            "pairs": [
                {
                    "pairAddress": state.pool_address,
                    "pair_address": state.pool_address,
                    "dexId": "pumpswap_tape",
                    "dex_id": "pumpswap_tape",
                    "liquidity": {"usd": liq_usd},
                }
            ],
            "_market_data_source": "pumpswap_tape",
            "updated_at": now,
            "quote_mint": state.quote_mint,
            "source_platform": state.source_platform,
            "trade_venue": state.trade_venue,
            "detection_mode": state.detection_mode,
            "price_usd": current_price_usd,
            "launch_age_seconds": max(0.0, now - float(state.observed_at or state.monitor_started_at or now)),
        }

    def _log_window_metrics(
        self,
        activity: deque[TapeLogActivity],
        *,
        now: float,
        window_seconds: float,
    ) -> dict[str, float | int]:
        cutoff = now - window_seconds
        selected = [row for row in activity if row.timestamp >= cutoff]
        buy_count = sum(1 for row in selected if row.direction == "BUY")
        sell_count = sum(1 for row in selected if row.direction == "SELL")
        directional_count = buy_count + sell_count
        return {
            "event_count": len(selected),
            "buy_count": buy_count,
            "sell_count": sell_count,
            "buy_pressure_ratio": (
                buy_count / directional_count if directional_count > 0 else 0.0
            ),
        }

    def _window_metrics(
        self,
        trades: deque[TapeTrade],
        *,
        now: float,
        window_seconds: float,
    ) -> dict[str, float | int]:
        cutoff = now - window_seconds
        selected = [trade for trade in trades if trade.timestamp >= cutoff]
        buy_trades = [trade for trade in selected if trade.direction == "BUY"]
        sell_trades = [trade for trade in selected if trade.direction == "SELL"]
        total_count = len(selected)
        buy_count = len(buy_trades)
        sell_count = len(sell_trades)
        volume_usd = sum(trade.volume_usd for trade in selected)
        buy_volume_usd = sum(trade.volume_usd for trade in buy_trades)
        sell_volume_usd = sum(trade.volume_usd for trade in sell_trades)
        buy_sell_volume_ratio = buy_volume_usd / max(sell_volume_usd, 1.0)
        buyers = {trade.signer for trade in buy_trades if trade.signer}
        sellers = {trade.signer for trade in sell_trades if trade.signer}
        unique_traders = {trade.signer for trade in selected if trade.signer}
        signer_counts: Counter[str] = Counter()
        signer_directions: dict[str, set[str]] = {}
        same_signer_flip_count = 0
        previous_trade: TapeTrade | None = None
        for trade in selected:
            if trade.signer:
                signer_counts[trade.signer] += 1
                signer_directions.setdefault(trade.signer, set()).add(trade.direction)
            if (
                previous_trade is not None
                and trade.signer
                and trade.signer == previous_trade.signer
                and trade.direction != previous_trade.direction
            ):
                same_signer_flip_count += 1
            previous_trade = trade
        two_sided_signers = sum(
            1 for directions in signer_directions.values() if len(directions) > 1
        )
        top_signer_trade_share = (
            max(signer_counts.values()) / total_count if total_count > 0 and signer_counts else 0.0
        )
        same_signer_flip_ratio = (
            same_signer_flip_count / max(total_count - 1, 1) if total_count > 1 else 0.0
        )
        current_price = selected[-1].price_usd if selected else (trades[-1].price_usd if trades else 0.0)
        start_price = selected[0].price_usd if selected else current_price
        price_change_pct = 0.0
        if current_price > 0.0 and start_price > 0.0:
            price_change_pct = ((current_price / start_price) - 1.0) * 100.0
        return {
            "buy_count": buy_count,
            "sell_count": sell_count,
            "buyer_count": len(buyers),
            "seller_count": len(sellers),
            "unique_trader_count": len(unique_traders),
            "volume_usd": volume_usd,
            "buy_volume_usd": buy_volume_usd,
            "sell_volume_usd": sell_volume_usd,
            "buy_sell_volume_ratio": buy_sell_volume_ratio,
            "buy_pressure_ratio": (buy_count / total_count) if total_count > 0 else 0.0,
            "buyer_breadth_ratio": (len(buyers) / total_count) if total_count > 0 else 0.0,
            "two_sided_signer_ratio": (
                two_sided_signers / len(unique_traders) if unique_traders else 0.0
            ),
            "same_signer_flip_ratio": same_signer_flip_ratio,
            "top_signer_trade_share": top_signer_trade_share,
            "price_change_pct": price_change_pct,
        }

    async def _quote_price_usd(self, quote_mint: str) -> float:
        if quote_mint in {USDC_MINT, USDT_MINT}:
            return 1.0
        if quote_mint != WSOL_MINT:
            return 0.0
        data = await self.state_store.get_sol_price()
        if not data:
            return 0.0
        return float(data.get("usd") or 0.0)

    def _compute_price_usd(
        self,
        *,
        quote_mint: str,
        quote_reserve: float,
        token_reserve: float,
        quote_price_usd: float,
    ) -> float:
        if quote_reserve <= 0.0 or token_reserve <= 0.0 or quote_price_usd <= 0.0:
            return 0.0
        if quote_mint in {USDC_MINT, USDT_MINT}:
            return quote_reserve / token_reserve
        return (quote_reserve / token_reserve) * quote_price_usd

    def _compute_liquidity_usd(self, *, quote_reserve: float, quote_price_usd: float) -> float:
        if quote_reserve <= 0.0 or quote_price_usd <= 0.0:
            return 0.0
        return quote_reserve * quote_price_usd * 2.0

    async def _run_heartbeat(self) -> None:
        try:
            while self._running and self._websocket is not None:
                now = time.monotonic()
                if self._last_message_time is None or (now - self._last_message_time) >= self.idle_ping_threshold_seconds:
                    await self._websocket.send(json.dumps({"jsonrpc": "2.0", "method": "ping"}))
                await self._refresh_seeded_monitors(now_ts=time.time())
                await self._expire_monitors()
                await asyncio.sleep(self.heartbeat_interval_seconds)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("pumpswap_tape_heartbeat_failed", error=str(exc))

    async def _expire_monitors(self) -> None:
        now = time.time()
        for pool_address, state in list(self._monitors.items()):
            age = max(0.0, now - state.last_update_at)
            monitor_age = max(0.0, now - (state.trades[0].timestamp if state.trades else state.last_update_at))
            if now > state.reserve_stream_expires_at:
                await self._unsubscribe_account(state.pool_base_token_account)
                await self._unsubscribe_account(state.pool_quote_token_account)
            if (
                ((now > state.stream_expires_at) and (now > state.reserve_stream_expires_at))
                or now > state.lease_expires_at
                or age > self.inactive_timeout_seconds
                or monitor_age > self.max_monitor_age_seconds
            ):
                await self._unsubscribe_pool(pool_address)
                self._monitors.pop(pool_address, None)
                logger.info(
                    "pumpswap_tape_monitor_expired",
                    mint=state.mint,
                    pool_address=pool_address,
                    stream_expired=now > state.stream_expires_at,
                    reserve_stream_expired=now > state.reserve_stream_expires_at,
                    lease_expired=now > state.lease_expires_at,
                    inactive_age_seconds=round(age, 1),
                    monitor_age_seconds=round(monitor_age, 1),
                )

    async def _refresh_seeded_monitors(self, *, now_ts: float) -> None:
        if (now_ts - self._last_seed_refresh_at) < self.seed_refresh_interval_seconds:
            return
        self._last_seed_refresh_at = now_ts
        await self._seed_existing_monitors()

    async def _get_transaction_with_retry(self, signature: str) -> dict | None:
        for attempt in range(1, self.transaction_max_attempts + 1):
            try:
                tx = await self.helius.get_transaction(signature)
                if tx is not None:
                    return tx
            except Exception as exc:
                logger.warning(
                    "pumpswap_tape_get_transaction_failed",
                    signature=signature,
                    attempt=attempt,
                    error=str(exc),
                )
                if self._is_transaction_rate_limit_error(exc):
                    self._transaction_fetch_cooldown_until = (
                        time.time() + self.transaction_rate_limit_cooldown_seconds
                    )
                    break
            if attempt < self.transaction_max_attempts:
                await asyncio.sleep(self.transaction_retry_backoff_seconds)
        return None

    def _is_transaction_rate_limit_error(self, exc: Exception) -> bool:
        message = str(exc).lower()
        return (
            "rate limit" in message
            or "rate_limited" in message
            or "too many requests" in message
            or "cooling down" in message
            or "max usage reached" in message
        )

    def _normalize_ws_message(self, msg):
        try:
            if isinstance(msg, list):
                if not msg:
                    return None
                msg = msg[0]
            if isinstance(msg, dict):
                if "params" not in msg and "result" in msg and "subscription" in msg:
                    return {
                        "params": {
                            "result": msg["result"],
                            "subscription": msg["subscription"],
                        }
                    }
                return msg
            if hasattr(msg, "to_json"):
                parsed = json.loads(msg.to_json())
                if "params" not in parsed and "result" in parsed and "subscription" in parsed:
                    return {
                        "params": {
                            "result": parsed["result"],
                            "subscription": parsed["subscription"],
                        }
                    }
                return parsed
        except Exception as exc:
            logger.debug("pumpswap_tape_normalize_failed", error=str(exc))
        return msg

    def _parsed_account_balance(self, account_value: dict) -> tuple[float, str] | None:
        data = account_value.get("data")
        parsed = data.get("parsed") if isinstance(data, dict) else None
        info = parsed.get("info") if isinstance(parsed, dict) else None
        mint = str(info.get("mint") or "") if isinstance(info, dict) else ""
        token_amount = info.get("tokenAmount") if isinstance(info, dict) else None
        if not isinstance(token_amount, dict):
            return None
        ui_amount = token_amount.get("uiAmount")
        if isinstance(ui_amount, (int, float)):
            return float(ui_amount), mint
        amount = token_amount.get("amount")
        decimals = token_amount.get("decimals")
        try:
            if amount is None or decimals is None:
                return None
            return float(amount) / float(10 ** int(decimals)), mint
        except Exception:
            return None

    def _next_request_id(self) -> int:
        request_id = self._request_id
        self._request_id += 1
        return request_id
