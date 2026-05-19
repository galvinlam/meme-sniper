"""PumpPortal API client for real-time token data and trades.

Provides WebSocket connectivity to PumpPortal for real-time
token creation, trades, and migration events.
"""

import asyncio
import json
import time
from typing import Callable, List, Optional, Any
from dataclasses import dataclass

import structlog
import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatusCode

from src.config.manager import ConfigManager
from src.utils.health import CircuitBreaker, HealthTracker, HealthMonitor

logger = structlog.get_logger(__name__)


class PumpPortalError(Exception):
    """Base exception for PumpPortal client errors."""
    pass


class PumpPortalConnectionError(PumpPortalError):
    """Raised when WebSocket connection fails."""
    pass


class PumpPortalAPIError(PumpPortalError):
    """Raised when API returns error."""
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class RawNewMintMessage:
    """Raw message for new token creation events."""
    signature: str
    mint: str
    name: str
    symbol: str
    uri: str
    bonding_curve_key: str
    trader_public_key: str
    initial_buy: float
    sol_amount: float
    v_tokens_in_bonding_curve: float
    v_sol_in_bonding_curve: float
    market_cap_sol: float
    pool: str


@dataclass
class RawTradeMessage:
    """Raw message for trade events (buy/sell)."""
    signature: str
    mint: str
    trader_public_key: str
    tx_type: str         # "buy" | "sell"
    token_amount: float
    sol_amount: float
    v_tokens_in_bonding_curve: float
    v_sol_in_bonding_curve: float
    market_cap_sol: float
    pool: str


@dataclass
class RawMigrationMessage:
    """Raw message for migration events to Raydium."""
    signature: str
    mint: str
    pool: str            # the new Raydium pool address


class PumpPortalClient:
    """PumpPortal WebSocket client with subscription management.
    
    Features:
    - WebSocket URL from ConfigManager (pumpportal_ws_url)
    - Circuit breaker on connection failures
    - Exponential backoff reconnect (max 10 attempts, cap 60s)
    - Subscriber pattern: subscribe(callback) / unsubscribe(callback)
    """
    
    def __init__(
        self,
        config_manager: ConfigManager,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        max_reconnect_attempts: int = 10,
        reconnect_delay_base: float = 1.0,
        stale_feed_seconds: float = 600.0,
        stale_check_interval_seconds: float = 30.0,
        health_monitor: Optional[HealthMonitor] = None,
    ):
        self._config = config_manager
        self._ws = None
        self._ws_task = None
        self._heartbeat_task = None
        self._stale_watchdog_task = None
        self._subscribers: List[Callable[[Any], Any]] = []
        self._is_connected = False
        self._is_running = False
        self._reconnect_count = 0
        self._last_message_time: float | None = None
        self._last_heartbeat_time: float | None = None
        self._want_new_tokens = False
        self._want_migrations = False
        self._token_trade_keys: set[str] = set()
        self._stale_feed_seconds = stale_feed_seconds
        self._stale_check_interval_seconds = stale_check_interval_seconds
        self._heartbeat_interval_seconds = 20.0
        self._idle_ping_threshold_seconds = 30.0
        self._reconnect_lock = asyncio.Lock()
        
        self._circuit_breaker = CircuitBreaker(
            name="pumpportal",
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
        self._health_tracker = HealthTracker(
            name="pumpportal",
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
        
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_delay_base = reconnect_delay_base
        self._health_monitor = health_monitor

        logger.info(
            "pumpportal_client_initialized",
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
            max_reconnect_attempts=max_reconnect_attempts,
            stale_feed_seconds=stale_feed_seconds,
            stale_check_interval_seconds=stale_check_interval_seconds,
        )
    
    async def _get_ws_url(self) -> str:
        """Get PumpPortal WebSocket URL from config."""
        url = await self._config.get("pumpportal_ws_url")
        if not url:
            raise PumpPortalError("pumpportal_ws_url not configured")
        return url
    
    def subscribe(self, callback: Callable[[Any], Any]) -> None:
        """Subscribe to real-time WebSocket feed."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)
            logger.info(
                "pumpportal_subscriber_added",
                subscriber_count=len(self._subscribers),
            )
    
    def unsubscribe(self, callback: Callable[[Any], Any]) -> None:
        """Unsubscribe from real-time WebSocket feed."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)
            logger.info(
                "pumpportal_subscriber_removed",
                subscriber_count=len(self._subscribers),
            )

    @property
    def subscriber_count(self) -> int:
        """Get the number of subscribers."""
        return len(self._subscribers)
    
    async def connect(self) -> None:
        """Connect to PumpPortal WebSocket with circuit breaker check."""
        if self._is_running:
            logger.debug("pumpportal_connect_already_running")
            return
        
        if not await self._circuit_breaker.can_execute():
            logger.error("pumpportal_connect_circuit_open")
            raise PumpPortalError("Circuit breaker is open - cannot connect")
        
        self._is_running = True
        
        try:
            await self._connect_with_retry()
        except Exception as e:
            self._is_running = False
            logger.error("pumpportal_connect_failed", error=str(e))
            raise PumpPortalConnectionError(f"Failed to connect: {e}") from e
    
    async def _connect_with_retry(self) -> None:
        """Connect with exponential backoff retry."""
        attempt = 0
        max_delay = 60.0
        
        while self._is_running and attempt < self._max_reconnect_attempts:
            try:
                await self._do_connect()
                return
            except Exception as e:
                attempt += 1
                self._reconnect_count = attempt
                await self._health_tracker.record_error(str(e))
                await self._circuit_breaker.record_error(str(e))
                
                if attempt >= self._max_reconnect_attempts:
                    logger.error(
                        "pumpportal_max_reconnect_exceeded",
                        attempts=attempt,
                    )
                    raise
                
                delay = min(self._reconnect_delay_base * (2 ** (attempt - 1)), max_delay)
                logger.warning(
                    "pumpportal_reconnect_attempt",
                    attempt=attempt,
                    delay_seconds=delay,
                    error=str(e),
                )
                await asyncio.sleep(delay)
    
    async def _do_connect(self) -> None:
        """Establish WebSocket connection."""
        # Clean up any old tasks before reconnecting
        if self._ws_task and not self._ws_task.done():
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass
        if self._heartbeat_task and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        if self._stale_watchdog_task and not self._stale_watchdog_task.done():
            self._stale_watchdog_task.cancel()
            try:
                await self._stale_watchdog_task
            except asyncio.CancelledError:
                pass
        
        ws_url = await self._get_ws_url()
        logger.info("pumpportal_ws_connecting", url=ws_url)
        start_time = time.monotonic()
        
        try:
            self._ws = await websockets.connect(
                ws_url,
                ping_interval=20,
                ping_timeout=10,
            )
            latency_ms = (time.monotonic() - start_time) * 1000
            self._is_connected = True
            self._reconnect_count = 0
            self._last_message_time = time.monotonic()
            self._last_heartbeat_time = time.monotonic()
            await self._health_tracker.record_success(latency_ms)
            await self._circuit_breaker.record_success()
            if self._health_monitor:
                self._health_monitor.record_success("pumpportal")
            logger.info("pumpportal_connected", url=ws_url, latency_ms=round(latency_ms, 2))
            await self._restore_subscriptions()
            self._heartbeat_task = asyncio.create_task(self._run_heartbeat())
            self._ws_task = asyncio.create_task(self._process_messages())
            self._stale_watchdog_task = asyncio.create_task(self._stale_watchdog())
        except (ConnectionClosed, InvalidStatusCode, OSError) as e:
            latency_ms = (time.monotonic() - start_time) * 1000
            await self._health_tracker.record_error(str(e), latency_ms)
            await self._circuit_breaker.record_error(str(e))
            if self._health_monitor:
                self._health_monitor.record_failure("pumpportal", str(e))
            logger.error("pumpportal_connection_failed", error=str(e), attempt=self._reconnect_count+1)
            raise
    
    async def _process_messages(self) -> None:
        """Process incoming WebSocket messages."""
        if not self._ws:
            return
        
        logger.info("pumpportal_ws_processing_started")
        reconnect_needed = False
        try:
            async for message in self._ws:
                await self._handle_message(message)
            logger.warning("pumpportal_ws_stream_ended")
            self._is_connected = False
            reconnect_needed = self._is_running
        except asyncio.CancelledError:
            self._is_connected = False
            raise
        except ConnectionClosed as e:
            logger.warning("pumpportal_disconnected", reason=e.reason, reconnect_in_seconds=self._reconnect_delay_base)
            self._is_connected = False
            reconnect_needed = self._is_running
        except Exception as e:
            logger.error("pumpportal_ws_processing_error", error=str(e))
            self._is_connected = False
            reconnect_needed = self._is_running
            if not reconnect_needed:
                raise
        finally:
            if self._heartbeat_task and self._heartbeat_task is not asyncio.current_task() and not self._heartbeat_task.done():
                self._heartbeat_task.cancel()
                try:
                    await self._heartbeat_task
                except asyncio.CancelledError:
                    pass
            if (
                self._stale_watchdog_task
                and self._stale_watchdog_task is not asyncio.current_task()
                and not self._stale_watchdog_task.done()
            ):
                self._stale_watchdog_task.cancel()
                try:
                    await self._stale_watchdog_task
                except asyncio.CancelledError:
                    pass

        if reconnect_needed:
            logger.info("pumpportal_ws_attempting_reconnect")
            await self._connect_with_retry()
    
    async def _handle_message(self, message) -> None:
        """Handle and distribute a single message."""
        start_time = time.monotonic()
        
        try:
            if isinstance(message, bytes):
                message = message.decode("utf-8")
            
            data = json.loads(message)
            
            # Parse the message
            parsed = self._parse_message(data)
            
            if parsed is None:
                return

            self._last_message_time = time.monotonic()
            if self._health_monitor:
                self._health_monitor.record_success("pumpportal")

            # Determine message type for debug logging
            if isinstance(parsed, RawNewMintMessage):
                msg_type = "new_token"
            elif isinstance(parsed, RawTradeMessage):
                msg_type = "trade"
            elif isinstance(parsed, RawMigrationMessage):
                msg_type = "migration"
            else:
                msg_type = "unknown"
            logger.debug("pumpportal_message_received", type=msg_type, mint=getattr(parsed, "mint", None))
            
            # Distribute to subscribers
            for callback in self._subscribers:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(parsed)
                    else:
                        callback(parsed)
                except Exception as e:
                    logger.error("pumpportal_subscriber_error", error=str(e))
            
            latency_ms = (time.monotonic() - start_time) * 1000
            logger.debug(
                "pumpportal_message_processed",
                msg_type=type(parsed).__name__,
                latency_ms=round(latency_ms, 2),
                subscriber_count=len(self._subscribers),
            )
            
        except json.JSONDecodeError as e:
            logger.error("pumpportal_ws_json_decode_error", error=str(e), message_preview=str(message)[:200])
        except Exception as e:
            logger.error("pumpportal_ws_handle_error", error=str(e))

    async def _restore_subscriptions(self) -> None:
        """Replay desired subscriptions after a reconnect."""
        if not self._ws or not self._is_connected:
            return

        if self._want_new_tokens:
            await self._send_subscription({"method": "subscribeNewToken"})
            logger.info("pumpportal_subscribed_new_tokens")

        if self._want_migrations:
            await self._send_subscription({"method": "subscribeMigration"})
            logger.info("pumpportal_subscribed_migrations")

        if self._token_trade_keys:
            payload = {
                "method": "subscribeTokenTrade",
                "keys": sorted(self._token_trade_keys),
            }
            await self._send_subscription(payload)
            logger.info(
                "pumpportal_subscribed_token_trades",
                mint_count=len(self._token_trade_keys),
            )

    def _should_send_heartbeat(self) -> bool:
        if self._last_message_time is None:
            return True
        return (time.monotonic() - self._last_message_time) >= self._idle_ping_threshold_seconds

    async def _send_subscription(self, payload: dict[str, Any]) -> None:
        if not self._ws or not self._is_connected:
            logger.warning("pumpportal_not_connected")
            raise PumpPortalConnectionError("Not connected to WebSocket")
        await self._ws.send(json.dumps(payload))

    async def _send_heartbeat(self) -> None:
        if not self._ws or not self._is_connected:
            return
        await self._ws.send(json.dumps({"jsonrpc": "2.0", "method": "ping"}))
        self._last_heartbeat_time = time.monotonic()
        logger.debug("pumpportal_heartbeat_ping_sent")

    def _message_age_seconds(self) -> float | None:
        if self._last_message_time is None:
            return None
        return max(0.0, time.monotonic() - self._last_message_time)

    def get_feed_freshness(self) -> dict[str, float | bool | None]:
        age = self._message_age_seconds()
        return {
            "last_message_ago_s": round(age, 1) if age is not None else None,
            "stale_feed_seconds": self._stale_feed_seconds,
            "is_stale": self._feed_is_stale(),
        }

    def _feed_is_stale(self) -> bool:
        age = self._message_age_seconds()
        if age is None:
            return False
        return age >= self._stale_feed_seconds

    async def _run_heartbeat(self) -> None:
        """Send an app-level ping when the feed has gone idle."""
        logger.debug(
            "pumpportal_heartbeat_started",
            heartbeat_interval_seconds=self._heartbeat_interval_seconds,
            idle_ping_threshold_seconds=self._idle_ping_threshold_seconds,
        )
        try:
            while self._is_running and self._is_connected and self._ws:
                if self._should_send_heartbeat():
                    await self._send_heartbeat()
                await asyncio.sleep(self._heartbeat_interval_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("pumpportal_heartbeat_error", error=str(e))

    async def _stale_watchdog(self) -> None:
        """Reconnect if the websocket stays open but message flow goes stale."""
        logger.info(
            "pumpportal_stale_watchdog_started",
            stale_feed_seconds=self._stale_feed_seconds,
            check_interval_seconds=self._stale_check_interval_seconds,
        )
        try:
            while self._is_running and self._is_connected and self._ws:
                await asyncio.sleep(self._stale_check_interval_seconds)
                if not self._is_running or not self._is_connected or not self._ws:
                    break
                if not self._feed_is_stale():
                    continue

                age = self._message_age_seconds()
                error = f"stale_feed_no_messages_for_{int(age or 0)}s"
                logger.warning(
                    "pumpportal_feed_stale",
                    age_seconds=round(age or 0.0, 1),
                    stale_feed_seconds=self._stale_feed_seconds,
                )
                await self._health_tracker.record_error(error)
                await self._circuit_breaker.record_error(error)
                if self._health_monitor:
                    self._health_monitor.record_failure("pumpportal", error)
                
                # Mark disconnected BEFORE closing to prevent race conditions
                self._is_connected = False
                if self._ws:
                    try:
                        await self._ws.close()
                    except Exception as close_err:
                        logger.warning("pumpportal_stale_close_error", error=str(close_err))
                
                # Trigger reconnect directly instead of relying on _process_messages
                if self._is_running:
                    logger.info("pumpportal_stale_triggering_reconnect")
                    asyncio.create_task(self._handle_stale_reconnect())
                break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("pumpportal_stale_watchdog_error", error=str(e))
        finally:
            logger.info("pumpportal_stale_watchdog_stopped")

    async def _handle_stale_reconnect(self) -> None:
        """Handle reconnection after stale feed detection."""
        async with self._reconnect_lock:
            if not self._is_running or self._is_connected:
                return  # Already reconnected or stopped
            try:
                await self._connect_with_retry()
            except Exception as e:
                logger.error("pumpportal_stale_reconnect_failed", error=str(e))
                self._is_running = False
    
    def _parse_message(self, data: dict) -> Optional[RawNewMintMessage | RawTradeMessage | RawMigrationMessage]:
        """Parse a PumpPortal message into typed event objects.
        
        Parse based on txType field:
        - "create" -> RawNewMintMessage
        - "buy"/"sell" -> RawTradeMessage  
        - "migrate" or absence of txType with pool field -> RawMigrationMessage
        
        Unknown/malformed messages: log warning, return None. Never raise.
        """
        try:
            if not isinstance(data, dict):
                logger.warning("pumpportal_parse_non_dict", data_type=type(data).__name__)
                return None
            
            tx_type = data.get("txType")
            
            # "create" -> RawNewMintMessage
            if tx_type == "create":
                return RawNewMintMessage(
                    signature=data.get("signature", ""),
                    mint=data.get("mint", ""),
                    name=data.get("name", ""),
                    symbol=data.get("symbol", ""),
                    uri=data.get("uri", ""),
                    bonding_curve_key=data.get("bondingCurveKey", ""),
                    trader_public_key=data.get("traderPublicKey", ""),
                    initial_buy=float(data.get("initialBuy", 0)),
                    sol_amount=float(data.get("solAmount", 0)),
                    v_tokens_in_bonding_curve=float(data.get("vTokensInBondingCurve", 0)),
                    v_sol_in_bonding_curve=float(data.get("vSolInBondingCurve", 0)),
                    market_cap_sol=float(data.get("marketCapSol", 0)),
                    pool=data.get("pool", ""),
                )
            
            # "buy"/"sell" -> RawTradeMessage
            if tx_type in ("buy", "sell"):
                return RawTradeMessage(
                    signature=data.get("signature", ""),
                    mint=data.get("mint", ""),
                    trader_public_key=data.get("traderPublicKey", ""),
                    tx_type=tx_type,
                    token_amount=float(data.get("tokenAmount", 0)),
                    sol_amount=float(data.get("solAmount", 0)),
                    v_tokens_in_bonding_curve=float(data.get("vTokensInBondingCurve", 0)),
                    v_sol_in_bonding_curve=float(data.get("vSolInBondingCurve", 0)),
                    market_cap_sol=float(data.get("marketCapSol", 0)),
                    pool=data.get("pool", ""),
                )
            
            # "migrate" or absence of txType with pool field -> RawMigrationMessage
            if tx_type == "migrate" or (tx_type is None and data.get("pool")):
                return RawMigrationMessage(
                    signature=data.get("signature", ""),
                    mint=data.get("mint", ""),
                    pool=data.get("pool", ""),
                )
            
            # Unknown txType — subscription ACKs and other control messages land here
            logger.debug(
                "pumpportal_unknown_tx_type",
                tx_type=tx_type,
                mint=data.get("mint"),
                signature=data.get("signature"),
            )
            return None
            
        except Exception as e:
            logger.error(
                "pumpportal_parse_error",
                error=str(e),
                error_type=type(e).__name__,
                data_preview=str(data)[:200] if data else None,
            )
            return None
    
    async def subscribe_new_tokens(self) -> None:
        """Send subscribeNewToken payload to WS."""
        self._want_new_tokens = True
        payload = {"method": "subscribeNewToken"}
        await self._send_subscription(payload)
        logger.info("pumpportal_subscribed_new_tokens")
    
    async def subscribe_migrations(self) -> None:
        """Send subscribeMigration payload to WS."""
        self._want_migrations = True
        payload = {"method": "subscribeMigration"}
        await self._send_subscription(payload)
        logger.info("pumpportal_subscribed_migrations")
    
    async def subscribe_token_trades(self, mints: List[str]) -> None:
        """Send subscribeTokenTrade for a list of mints."""
        self._token_trade_keys.update(mints)
        payload = {
            "method": "subscribeTokenTrade",
            "keys": mints,
        }
        await self._send_subscription(payload)
        logger.info("pumpportal_subscribed_token_trades", mint_count=len(mints))
    
    async def unsubscribe_token_trades(self, mints: List[str]) -> None:
        """Send unsubscribeTokenTrade for a list of mints."""
        self._token_trade_keys.difference_update(mints)
        payload = {
            "method": "unsubscribeTokenTrade",
            "keys": mints,
        }
        await self._send_subscription(payload)
        logger.info("pumpportal_unsubscribed_token_trades", mint_count=len(mints))
    
    async def disconnect(self) -> None:
        """Disconnect from WebSocket gracefully."""
        logger.info("pumpportal_disconnecting")
        self._is_running = False
        self._is_connected = False
        self._last_message_time = None

        if self._heartbeat_task and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        
        if self._ws_task and not self._ws_task.done():
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass

        if self._stale_watchdog_task and not self._stale_watchdog_task.done():
            self._stale_watchdog_task.cancel()
            try:
                await self._stale_watchdog_task
            except asyncio.CancelledError:
                pass
        
        if self._ws:
            try:
                await self._ws.close()
                logger.info("pumpportal_ws_closed")
            except Exception as e:
                logger.warning("pumpportal_ws_close_error", error=str(e))
            finally:
                self._ws = None
                self._heartbeat_task = None
        
        logger.info("pumpportal_disconnected")
