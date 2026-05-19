"""Long-lived Solana WSS Raydium tape builder for local market snapshots."""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import structlog
import websockets

from src.domain.events import NewRaydiumPoolEvent
from src.infrastructure.helius_client import HeliusClient
from src.services.pubsub import EventBus
from src.services.raydium_tape_store import RaydiumTapeStore
from src.state.store import StateStore
from src.utils.pumpswap_swap import USDC_MINT, USDT_MINT, WSOL_MINT
from src.utils.raydium_swap import extract_raydium_swap_context_with_reason

logger = structlog.get_logger(__name__)
USD1_MINT = "USD1ttGY1N17NEEHLmELoaybftRBUSErhqYiQzvEmuB"
RAYDIUM_USDT_MINT = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"


@dataclass
class RaydiumTapeTrade:
    timestamp: float
    signer: str
    direction: str
    quote_amount: float
    volume_usd: float
    price_usd: float


@dataclass
class RaydiumTapeState:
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
    trades: deque[RaydiumTapeTrade] = field(default_factory=deque)


class RaydiumTapeWorker:
    """Maintains rolling Raydium tape snapshots from Solana WSS logs."""

    def __init__(
        self,
        wss_url: str,
        helius: HeliusClient,
        state_store: StateStore,
        event_bus: EventBus,
        tape_store: RaydiumTapeStore,
        *,
        max_monitor_age_seconds: float = 7200.0,
        inactive_timeout_seconds: float = 900.0,
        new_pool_lease_seconds: float = 1800.0,
        live_stream_window_seconds: float = 1800.0,
        reserve_stream_window_seconds: float = 1800.0,
        max_transaction_fetches_per_monitor: int = 5000,
        sample_min_fetch_interval_seconds: float = 1.0,
        heartbeat_interval_seconds: float = 20.0,
        idle_ping_threshold_seconds: float = 30.0,
        transaction_max_attempts: int = 1,
        transaction_retry_backoff_seconds: float = 0.0,
        snapshot_windows_seconds: tuple[float, ...] = (60.0, 300.0, 900.0, 1800.0),
    ) -> None:
        self.wss_url = wss_url
        self.helius = helius
        self.state_store = state_store
        self.event_bus = event_bus
        self.tape_store = tape_store
        self.max_monitor_age_seconds = max(60.0, max_monitor_age_seconds)
        self.inactive_timeout_seconds = max(30.0, inactive_timeout_seconds)
        self.new_pool_lease_seconds = max(60.0, new_pool_lease_seconds)
        self.live_stream_window_seconds = max(30.0, live_stream_window_seconds)
        self.reserve_stream_window_seconds = max(30.0, reserve_stream_window_seconds)
        self.max_transaction_fetches_per_monitor = max(1, int(max_transaction_fetches_per_monitor))
        self.sample_min_fetch_interval_seconds = max(0.0, sample_min_fetch_interval_seconds)
        self.heartbeat_interval_seconds = max(5.0, heartbeat_interval_seconds)
        self.idle_ping_threshold_seconds = max(5.0, idle_ping_threshold_seconds)
        self.transaction_max_attempts = max(1, int(transaction_max_attempts))
        self.transaction_retry_backoff_seconds = max(0.0, transaction_retry_backoff_seconds)
        self.snapshot_windows_seconds = tuple(sorted(snapshot_windows_seconds))
        self._running = False
        self._websocket = None
        self._heartbeat_task: asyncio.Task | None = None
        self._last_message_time: float | None = None
        self._next_request = 1
        self._pending_subscription_requests: dict[int, tuple[str, str, bool]] = {}
        self._subscription_to_pool: dict[int, str] = {}
        self._pool_to_subscription: dict[str, int] = {}
        self._account_subscription_to_target: dict[int, tuple[str, bool]] = {}
        self._account_to_subscription: dict[str, int] = {}
        self._monitors: dict[str, RaydiumTapeState] = {}

    async def start(self) -> None:
        self._running = True
        self.event_bus.subscribe("new_raydium_pool", self._on_new_pool)
        while self._running:
            try:
                async with websockets.connect(self.wss_url, ping_interval=None) as websocket:
                    self._websocket = websocket
                    self._last_message_time = time.monotonic()
                    self._heartbeat_task = asyncio.create_task(self._run_heartbeat())
                    await self._subscribe_existing_monitors()
                    async for raw in websocket:
                        self._last_message_time = time.monotonic()
                        await self._handle_ws_message(json.loads(raw))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("raydium_tape_worker_connection_failed", error=str(exc))
                await asyncio.sleep(5.0)
            finally:
                if self._heartbeat_task is not None:
                    self._heartbeat_task.cancel()
                    self._heartbeat_task = None
                self._websocket = None

    async def stop(self) -> None:
        self._running = False
        self.event_bus.unsubscribe("new_raydium_pool", self._on_new_pool)
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        if self._websocket is not None:
            await self._websocket.close()

    async def _on_new_pool(self, event: NewRaydiumPoolEvent) -> None:
        await self._ensure_monitor(
            mint=event.mint,
            pool_address=event.pool_address,
            quote_mint=str(event.quote_mint or ""),
            source_platform=str(event.source_platform),
            trade_venue=str(event.trade_venue),
            detection_mode=str(event.detection_mode),
            observed_at=float(event.timestamp or time.time()),
            pool_base_token_account=str(event.pool_base_token_account or ""),
            pool_quote_token_account=str(event.pool_quote_token_account or ""),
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
        observed_at: float,
        pool_base_token_account: str,
        pool_quote_token_account: str,
    ) -> None:
        if not pool_address or quote_mint not in {
            WSOL_MINT,
            USDC_MINT,
            USDT_MINT,
            RAYDIUM_USDT_MINT,
            USD1_MINT,
        }:
            return
        lease_expires_at = time.time() + self.new_pool_lease_seconds
        existing = self._monitors.get(pool_address)
        if existing is not None:
            existing.lease_expires_at = max(existing.lease_expires_at, lease_expires_at)
            return
        state = RaydiumTapeState(
            mint=mint,
            pool_address=pool_address,
            quote_mint=quote_mint,
            pool_base_token_account=pool_base_token_account,
            pool_quote_token_account=pool_quote_token_account,
            source_platform=source_platform,
            trade_venue=trade_venue,
            detection_mode=detection_mode,
            lease_expires_at=lease_expires_at,
            stream_expires_at=observed_at + self.live_stream_window_seconds,
            reserve_stream_expires_at=observed_at + self.reserve_stream_window_seconds,
        )
        self._monitors[pool_address] = state
        await self._write_snapshot(state)
        await self._subscribe_pool(pool_address)
        await self._subscribe_pool_accounts(state)
        logger.info("raydium_tape_monitor_started", mint=mint, pool_address=pool_address)

    async def _subscribe_existing_monitors(self) -> None:
        for pool_address in list(self._monitors.keys()):
            await self._subscribe_pool(pool_address)
            state = self._monitors.get(pool_address)
            if state is not None:
                await self._subscribe_pool_accounts(state)

    def _next_request_id(self) -> int:
        request_id = self._next_request
        self._next_request += 1
        return request_id

    async def _subscribe_pool(self, pool_address: str) -> None:
        if self._websocket is None or pool_address in self._pool_to_subscription:
            return
        request_id = self._next_request_id()
        self._pending_subscription_requests[request_id] = ("logs", pool_address, False)
        await self._websocket.send(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "logsSubscribe",
                    "params": [{"mentions": [pool_address]}, {"commitment": "processed"}],
                }
            )
        )

    async def _subscribe_pool_accounts(self, state: RaydiumTapeState) -> None:
        await self._subscribe_account(state.pool_address, state.pool_base_token_account, is_quote=False)
        await self._subscribe_account(state.pool_address, state.pool_quote_token_account, is_quote=True)

    async def _subscribe_account(self, pool_address: str, account_address: str, *, is_quote: bool) -> None:
        if self._websocket is None or not account_address or account_address in self._account_to_subscription:
            return
        request_id = self._next_request_id()
        self._pending_subscription_requests[request_id] = ("account", pool_address, is_quote)
        await self._websocket.send(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "accountSubscribe",
                    "params": [account_address, {"commitment": "processed", "encoding": "jsonParsed"}],
                }
            )
        )

    async def _handle_ws_message(self, msg: dict) -> None:
        if "id" in msg and "result" in msg and isinstance(msg.get("result"), int):
            request_id = int(msg["id"])
            pending = self._pending_subscription_requests.pop(request_id, None)
            if pending is None:
                return
            subscription_id = int(msg["result"])
            kind, target, is_quote = pending
            if kind == "logs":
                self._subscription_to_pool[subscription_id] = target
                self._pool_to_subscription[target] = subscription_id
                return
            state = self._monitors.get(target)
            account_address = (
                state.pool_quote_token_account if state is not None and is_quote else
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
        subscription_id = params.get("subscription")
        pool_address = self._subscription_to_pool.get(int(subscription_id)) if subscription_id is not None else None
        state = self._monitors.get(pool_address or "")
        if state is None or time.time() > state.stream_expires_at:
            return
        if not self._should_fetch_transaction(state):
            return
        signature = (((params.get("result") or {}).get("value") or {}).get("signature"))
        if not signature:
            return
        state.transaction_fetches_used += 1
        state.last_transaction_fetch_at = time.time()
        tx = await self._get_transaction_with_retry(str(signature))
        if isinstance(tx, dict):
            await self._apply_swap_transaction(state, str(signature), tx)

    async def _handle_account_notification(self, msg: dict) -> None:
        params = msg.get("params") or {}
        subscription_id = params.get("subscription")
        target = self._account_subscription_to_target.get(int(subscription_id)) if subscription_id is not None else None
        if target is None:
            return
        pool_address, is_quote = target
        state = self._monitors.get(pool_address)
        if state is None:
            return
        amount = self._parsed_account_amount(((params.get("result") or {}).get("value") or {}))
        if amount is None:
            return
        if is_quote:
            state.current_quote_reserve = amount
        else:
            state.current_token_reserve = amount
        state.last_update_at = time.time()
        await self._write_snapshot(state)

    def _should_fetch_transaction(self, state: RaydiumTapeState) -> bool:
        if state.transaction_fetches_used >= self.max_transaction_fetches_per_monitor:
            return False
        if (
            state.last_transaction_fetch_at > 0.0
            and (time.time() - state.last_transaction_fetch_at) < self.sample_min_fetch_interval_seconds
        ):
            return False
        return True

    async def _get_transaction_with_retry(self, signature: str) -> dict | None:
        for attempt in range(self.transaction_max_attempts):
            try:
                tx = await self.helius.get_transaction(signature)
                if isinstance(tx, dict):
                    return tx
            except Exception as exc:
                logger.info(
                    "raydium_tape_get_transaction_failed",
                    signature=signature,
                    attempt=attempt + 1,
                    error=str(exc),
                )
            if self.transaction_retry_backoff_seconds > 0.0:
                await asyncio.sleep(self.transaction_retry_backoff_seconds)
        return None

    async def _apply_swap_transaction(self, state: RaydiumTapeState, signature: str, tx: dict) -> None:
        context, reason = extract_raydium_swap_context_with_reason(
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
            logger.info("raydium_tape_swap_parse_failed", mint=state.mint, signature=signature, reason=reason)
            return
        quote_mint = str(context.get("quote_mint") or state.quote_mint)
        quote_price_usd = await self._quote_price_usd(quote_mint)
        if quote_price_usd <= 0.0:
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
        trade = RaydiumTapeTrade(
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
        self._trim_trades(state)
        await self._write_snapshot(state)

    async def _write_snapshot(self, state: RaydiumTapeState) -> None:
        quote_price_usd = await self._quote_price_usd(state.quote_mint)
        await self.tape_store.upsert_snapshot(state.mint, self._build_snapshot(state, quote_price_usd))

    def _trim_trades(self, state: RaydiumTapeState) -> None:
        cutoff = state.last_update_at - max(self.snapshot_windows_seconds)
        while state.trades and state.trades[0].timestamp < cutoff:
            state.trades.popleft()

    def _build_snapshot(self, state: RaydiumTapeState, quote_price_usd: float) -> dict:
        now = state.last_update_at or time.time()
        price_usd = self._compute_price_usd(
            quote_mint=state.quote_mint,
            quote_reserve=state.current_quote_reserve,
            token_reserve=state.current_token_reserve,
            quote_price_usd=quote_price_usd,
        )
        liq_usd = self._compute_liquidity_usd(
            quote_reserve=state.current_quote_reserve,
            quote_price_usd=quote_price_usd,
        )
        windows = {
            int(window): self._window_metrics(state.trades, now=now, window_seconds=window)
            for window in self.snapshot_windows_seconds
        }
        m1 = windows.get(60, {})
        m5 = windows.get(300, {})
        m15 = windows.get(900, {})
        m30 = windows.get(1800, {})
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
            "pairs": [{"pairAddress": state.pool_address, "dexId": "raydium_tape", "liquidity": {"usd": liq_usd}}],
            "_market_data_source": "raydium_tape",
            "updated_at": now,
            "quote_mint": state.quote_mint,
            "source_platform": state.source_platform,
            "trade_venue": state.trade_venue,
            "detection_mode": state.detection_mode,
            "price_usd": price_usd,
        }

    def _window_metrics(self, trades: deque[RaydiumTapeTrade], *, now: float, window_seconds: float) -> dict:
        selected = [trade for trade in trades if trade.timestamp >= now - window_seconds]
        buys = [trade for trade in selected if trade.direction == "BUY"]
        sells = [trade for trade in selected if trade.direction == "SELL"]
        total = len(selected)
        buy_volume_usd = sum(trade.volume_usd for trade in buys)
        sell_volume_usd = sum(trade.volume_usd for trade in sells)
        buyers = {trade.signer for trade in buys if trade.signer}
        sellers = {trade.signer for trade in sells if trade.signer}
        unique = {trade.signer for trade in selected if trade.signer}
        signer_counts = Counter(trade.signer for trade in selected if trade.signer)
        signer_directions: dict[str, set[str]] = {}
        for trade in selected:
            if trade.signer:
                signer_directions.setdefault(trade.signer, set()).add(trade.direction)
        two_sided = sum(1 for directions in signer_directions.values() if len(directions) > 1)
        current_price = selected[-1].price_usd if selected else (trades[-1].price_usd if trades else 0.0)
        start_price = selected[0].price_usd if selected else current_price
        price_change_pct = ((current_price / start_price) - 1.0) * 100.0 if current_price > 0.0 and start_price > 0.0 else 0.0
        return {
            "buy_count": len(buys),
            "sell_count": len(sells),
            "buyer_count": len(buyers),
            "seller_count": len(sellers),
            "unique_trader_count": len(unique),
            "volume_usd": sum(trade.volume_usd for trade in selected),
            "buy_volume_usd": buy_volume_usd,
            "sell_volume_usd": sell_volume_usd,
            "buy_sell_volume_ratio": buy_volume_usd / max(sell_volume_usd, 1.0),
            "buy_pressure_ratio": len(buys) / total if total else 0.0,
            "buyer_breadth_ratio": len(buyers) / total if total else 0.0,
            "two_sided_signer_ratio": two_sided / len(unique) if unique else 0.0,
            "same_signer_flip_ratio": 0.0,
            "top_signer_trade_share": max(signer_counts.values()) / total if total and signer_counts else 0.0,
            "price_change_pct": price_change_pct,
        }

    async def _quote_price_usd(self, quote_mint: str) -> float:
        if quote_mint in {USDC_MINT, USDT_MINT, RAYDIUM_USDT_MINT, USD1_MINT}:
            return 1.0
        if quote_mint != WSOL_MINT:
            return 0.0
        data = await self.state_store.get_sol_price()
        return float((data or {}).get("usd") or 0.0)

    def _compute_price_usd(self, *, quote_mint: str, quote_reserve: float, token_reserve: float, quote_price_usd: float) -> float:
        if quote_reserve <= 0.0 or token_reserve <= 0.0 or quote_price_usd <= 0.0:
            return 0.0
        return (quote_reserve / token_reserve) * quote_price_usd

    def _compute_liquidity_usd(self, *, quote_reserve: float, quote_price_usd: float) -> float:
        if quote_reserve <= 0.0 or quote_price_usd <= 0.0:
            return 0.0
        return quote_reserve * quote_price_usd * 2.0

    def _parsed_account_amount(self, value: dict) -> float | None:
        parsed = ((value.get("data") or {}).get("parsed") or {}).get("info") or {}
        token_amount = parsed.get("tokenAmount") or {}
        ui_amount = token_amount.get("uiAmount")
        if isinstance(ui_amount, (int, float)):
            return float(ui_amount)
        amount = token_amount.get("amount")
        decimals = int(token_amount.get("decimals") or 0)
        if amount is None:
            return None
        try:
            return float(amount) / float(10**decimals)
        except Exception:
            return None

    async def _run_heartbeat(self) -> None:
        try:
            while self._running and self._websocket is not None:
                if self._last_message_time is None or (time.monotonic() - self._last_message_time) >= self.idle_ping_threshold_seconds:
                    await self._websocket.send(json.dumps({"jsonrpc": "2.0", "method": "ping"}))
                await self._expire_monitors()
                await asyncio.sleep(self.heartbeat_interval_seconds)
        except asyncio.CancelledError:
            pass

    async def _expire_monitors(self) -> None:
        now = time.time()
        for pool_address, state in list(self._monitors.items()):
            age = max(0.0, now - state.last_update_at)
            if now > state.lease_expires_at or age > self.inactive_timeout_seconds:
                self._monitors.pop(pool_address, None)
