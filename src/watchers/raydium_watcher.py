"""Raydium watcher - subscribes to Raydium AMM program logs via Solana WSS."""

import asyncio
import json
import time
from dataclasses import dataclass
import websockets
import structlog
from solana.rpc.async_api import AsyncClient
from src.services.pubsub import EventBus
from src.domain.events import GraduationEvent, NewRaydiumPoolEvent
from src.infrastructure.helius_client import HeliusClient
from src.services.activity_store import ActivityStore
from src.utils.health import HealthMonitor

logger = structlog.get_logger(__name__)

RAYDIUM_AMM_V4_PROGRAM_ID = "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8"
RAYDIUM_PROGRAM_ID = RAYDIUM_AMM_V4_PROGRAM_ID
RAYDIUM_CPMM_PROGRAM_ID = "CPMMoo8L3F4NbTegBCKVNunggL7H1ZpdTHKxQB5qKP1C"
RAYDIUM_CLMM_PROGRAM_ID = "CAMMCzo5YL8w4VFF8KVHrK22GGUsp5VTaW7grrKgrWqK"
RAYDIUM_LAUNCHLAB_PROGRAM_ID = "LanMV9sAd7wArD4vJFi2qDdfnVhFxYSUg6eADduJ3uj"
PUMP_MIGRATION_ACCOUNT = "39azUYFWPz3VHgKCf3VChUwbpURdCHRxjWVowf5jUJjg"
WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT_MINT = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"
USD1_MINT = "USD1ttGY1N17NEEHLmELoaybftRBUSErhqYiQzvEmuB"
KNOWN_QUOTE_MINTS = {WSOL_MINT, USDC_MINT, USDT_MINT, USD1_MINT}
RAYDIUM_POOL_PROGRAM_IDS = {
    RAYDIUM_AMM_V4_PROGRAM_ID,
    RAYDIUM_CPMM_PROGRAM_ID,
    RAYDIUM_CLMM_PROGRAM_ID,
}


def _is_helius_rate_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "rate limit" in message
        or "rate_limited" in message
        or "cooling down" in message
        or "max usage reached" in message
    )


@dataclass
class PendingRaydiumDecode:
    signature: str
    program_id: str
    first_seen_at: float
    last_attempt_at: float = 0.0
    attempts: int = 0
    last_error: str = ""


@dataclass(frozen=True)
class RaydiumPoolDetails:
    mint: str
    pool_address: str
    quote_mint: str
    pool_base_token_account: str
    pool_quote_token_account: str


@dataclass(frozen=True)
class RaydiumPoolInitInstruction:
    accounts: list[str]
    program_id: str


class RaydiumWatcher:
    """
    Subscribes to Raydium AMM program logs via Solana WSS logsSubscribe.
    Detects new pools → classifies as Pump.fun graduation or organic Raydium.
    Publishes GraduationEvent (pump grad) or NewRaydiumPoolEvent (organic).
    """

    def __init__(
        self,
        wss_url: str,           # read from config/env
        rpc: AsyncClient,
        helius: HeliusClient,
        event_bus: EventBus,
        health_monitor: HealthMonitor | None = None,
        activity_store: ActivityStore | None = None,
        subscribe_clmm: bool = False,
        subscribe_launchlab: bool = True,
        decode_retry_backoff_seconds: float = 5.0,
        decode_retry_max_seconds: float = 180.0,
        decode_retry_max_attempts: int = 36,
    ):
        self.wss_url = wss_url
        self.rpc = rpc
        self.helius = helius
        self.event_bus = event_bus
        self._health_monitor = health_monitor
        self._activity_store = activity_store
        self._subscribe_clmm = subscribe_clmm
        self._subscribe_launchlab = subscribe_launchlab
        self._running = False
        self._websocket = None
        self._subscription_id = None
        self._subscription_programs: dict[int, str] = {}
        self._last_message_time: float | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._last_heartbeat_time: float | None = None
        self._heartbeat_interval_seconds = 20.0
        self._idle_ping_threshold_seconds = 30.0
        self._decode_retry_backoff_seconds = max(1.0, float(decode_retry_backoff_seconds))
        self._decode_retry_max_seconds = max(self._decode_retry_backoff_seconds, float(decode_retry_max_seconds))
        self._decode_retry_max_attempts = max(1, int(decode_retry_max_attempts))
        self._pending_decodes: dict[str, PendingRaydiumDecode] = {}
        self._decode_retry_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Connect and listen. Auto-reconnect on error. Runs until stop()."""
        self._running = True
        program_ids = [RAYDIUM_AMM_V4_PROGRAM_ID, RAYDIUM_CPMM_PROGRAM_ID]
        if self._subscribe_clmm:
            program_ids.append(RAYDIUM_CLMM_PROGRAM_ID)
        if self._subscribe_launchlab:
            program_ids.append(RAYDIUM_LAUNCHLAB_PROGRAM_ID)
        logger.info(
            "raydium_watcher_starting",
            program_ids=program_ids,
            subscribe_clmm=self._subscribe_clmm,
            subscribe_launchlab=self._subscribe_launchlab,
        )
        if self._decode_retry_task is None or self._decode_retry_task.done():
            self._decode_retry_task = asyncio.create_task(self._run_decode_retry_loop())

        attempt = 0
        while self._running:
            try:
                await self._connect_and_listen()
            except asyncio.CancelledError:
                logger.info("raydium_watcher_cancelled")
                break
            except Exception as e:
                logger.error("raydium_wss_connection_failed", error=str(e), attempt=attempt)
                if self._health_monitor:
                    self._health_monitor.record_failure("raydium", str(e))
                if self._running:
                    logger.info("raydium_watcher_reconnecting", delay_seconds=5)
                    logger.warning("raydium_wss_disconnected", reason=str(e), reconnect_in_seconds=5)
                    attempt += 1
                    await asyncio.sleep(5)

        if self._decode_retry_task:
            self._decode_retry_task.cancel()
            self._decode_retry_task = None
        logger.info("raydium_watcher_stopped")

    async def _connect_and_listen(self) -> None:
        """Establish WebSocket connection and listen for logs using raw websockets."""
        logger.info("raydium_watcher_connecting", wss_url=self.wss_url)
        self._subscription_id = None
        self._subscription_programs = {}

        async with websockets.connect(self.wss_url) as websocket:
            self._websocket = websocket
            logger.info("raydium_wss_connected", url=self.wss_url)
            if self._health_monitor:
                self._health_monitor.record_success("raydium")

            # Start Triton Ping Heartbeat
            self._heartbeat_task = asyncio.create_task(self._run_heartbeat())
            self._last_heartbeat_time = time.monotonic()

            # Manual logsSubscribe for each program
            pending_program_ids = [RAYDIUM_AMM_V4_PROGRAM_ID, RAYDIUM_CPMM_PROGRAM_ID]
            if self._subscribe_clmm:
                pending_program_ids.append(RAYDIUM_CLMM_PROGRAM_ID)
            if self._subscribe_launchlab:
                pending_program_ids.append(RAYDIUM_LAUNCHLAB_PROGRAM_ID)
            
            for i, program_id in enumerate(pending_program_ids):
                sub_query = {
                    "jsonrpc": "2.0",
                    "id": i + 1,
                    "method": "logsSubscribe",
                    "params": [
                        {"mentions": [program_id]},
                        {"commitment": "processed"}
                    ]
                }
                await websocket.send(json.dumps(sub_query))

            # Listen for messages
            async for raw_msg in websocket:
                if not self._running:
                    break
                
                self._last_message_time = time.monotonic()
                try:
                    data = json.loads(raw_msg)
                    if not isinstance(data, dict):
                        continue
                    
                    # Handle subscription confirmation
                    if "result" in data and isinstance(data["result"], int):
                        sub_id = data["result"]
                        # Map request id back to program if possible
                        req_id = data.get("id")
                        if req_id is not None and 1 <= req_id <= len(pending_program_ids):
                            prog_id = pending_program_ids[req_id - 1]
                            self._subscription_programs[sub_id] = prog_id
                            logger.info("raydium_watcher_subscribed", program_id=prog_id, subscription_id=sub_id)
                        continue

                    # Handle log notification
                    if data.get("method") == "logsNotification":
                        logger.debug("raydium_watcher_message_received")
                        self._last_message_time = time.monotonic()
                        await self._handle_log_message(data)
                        
                except Exception as e:
                    logger.error("raydium_watcher_handle_message_error", error=str(e))

        self._websocket = None
        self._subscription_id = None
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        self._last_heartbeat_time = None

    async def stop(self) -> None:
        """Graceful shutdown."""
        self._running = False
        logger.info("raydium_watcher_stopping")

        # This watcher also uses a plain `websockets` connection. Close the
        # socket directly instead of attempting client-specific unsubscribe helpers.
        if self._decode_retry_task:
            self._decode_retry_task.cancel()
            self._decode_retry_task = None
        if self._websocket:
            try:
                await asyncio.wait_for(self._websocket.close(), timeout=2.0)
                logger.info("raydium_watcher_ws_closed")
            except Exception as e:
                logger.warning("raydium_watcher_ws_close_error", error=str(e))
            finally:
                self._websocket = None
                self._subscription_id = None
                self._subscription_programs = {}
                self._last_message_time = None

    def get_feed_freshness(self) -> dict[str, float | None]:
        if self._last_message_time is None:
            return {"last_message_ago_s": None}
        age = max(0.0, time.monotonic() - self._last_message_time)
        return {"last_message_ago_s": round(age, 1)}

    async def _run_heartbeat(self) -> None:
        """Triton Whirligig requires an app-level ping/activity at least every 60s."""
        logger.debug("raydium_watcher_heartbeat_started")
        try:
            while self._running and self._websocket:
                if self._should_send_heartbeat():
                    ping_msg = json.dumps({"jsonrpc": "2.0", "method": "ping"})
                    await self._websocket.send(ping_msg)
                    self._last_heartbeat_time = time.monotonic()
                    logger.debug("raydium_watcher_heartbeat_ping_sent")
                await asyncio.sleep(self._heartbeat_interval_seconds)
        except Exception as e:
            logger.warning("raydium_watcher_heartbeat_error", error=str(e))

    def _should_send_heartbeat(self) -> bool:
        if self._last_message_time is None:
            return True
        return (time.monotonic() - self._last_message_time) >= self._idle_ping_threshold_seconds

    async def _handle_log_message(self, msg: dict) -> None:
        """
        Process one log message from logsSubscribe.
        1. Check if "initialize2" appears in logs (Raydium pool init)
        2. If yes: fetch transaction via helius.get_transaction(sig)
        3. Extract mint from transaction accounts
        4. Check if PUMP_MIGRATION_ACCOUNT in account_keys → GraduationEvent
        5. Else → NewRaydiumPoolEvent (organic)
        Log all errors, never raises.
        """
        try:
            if isinstance(msg, list):
                for item in msg:
                    await self._handle_log_message(item)
                return

            msg = self._normalize_ws_message(msg)
            # Extract signature from the message
            # Message format varies, but typically contains 'params' -> 'result' -> 'value' -> 'signature'
            if not isinstance(msg, dict):
                return

            params = msg.get('params') or {}
            if not isinstance(params, dict):
                return

            result = params.get('result') or {}
            if not isinstance(result, dict):
                return

            value = result.get('value') or {}
            if not isinstance(value, dict):
                return

            logs = value.get('logs') or []
            if not logs:
                return

            subscription_id = params.get("subscription")
            program_id = self._subscription_programs.get(subscription_id)
            if program_id is None:
                program_id = self._infer_program_id(logs)

            if not self._is_pool_init_log(logs, program_id):
                return

            signature = value.get('signature')
            logger.debug("raydium_log_received", signature=signature, program=program_id)
            if not signature:
                logger.error("raydium_log_parse_error", logs=logs[:3])
                return

            logger.info("raydium_watcher_pool_init_detected", signature=signature, program_id=program_id)
            processed = await self._process_pool_init_signature(signature, program_id)
            if processed is False:
                self._queue_pending_decode(signature, program_id, reason="initial_decode_failed")

        except Exception as e:
            logger.error("raydium_watcher_handle_log_error", error=str(e), error_type=type(e).__name__)
            # Never raises

    async def _run_decode_retry_loop(self) -> None:
        try:
            while self._running:
                await self._retry_pending_decodes()
                await asyncio.sleep(self._decode_retry_backoff_seconds)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.warning("raydium_watcher_decode_retry_loop_failed", error=str(e))

    def _queue_pending_decode(self, signature: str, program_id: str | None, *, reason: str) -> None:
        if not signature or not program_id:
            return
        now = time.time()
        existing = self._pending_decodes.get(signature)
        if existing is None:
            self._pending_decodes[signature] = PendingRaydiumDecode(
                signature=signature,
                program_id=program_id,
                first_seen_at=now,
                last_error=reason,
            )
            logger.info(
                "raydium_watcher_decode_queued",
                signature=signature,
                program_id=program_id,
                reason=reason,
            )
            return
        existing.last_error = reason

    async def _retry_pending_decodes(self) -> None:
        now = time.time()
        for signature, state in list(self._pending_decodes.items()):
            age = max(0.0, now - state.first_seen_at)
            if state.attempts >= self._decode_retry_max_attempts or age >= self._decode_retry_max_seconds:
                logger.warning(
                    "raydium_watcher_decode_expired",
                    signature=signature,
                    program_id=state.program_id,
                    attempts=state.attempts,
                    age_seconds=round(age, 2),
                    last_error=state.last_error,
                )
                self._pending_decodes.pop(signature, None)
                continue
            if state.last_attempt_at > 0.0 and (now - state.last_attempt_at) < self._decode_retry_backoff_seconds:
                continue
            state.last_attempt_at = now
            state.attempts += 1
            processed = await self._process_pool_init_signature(signature, state.program_id, retrying=True, attempt=state.attempts)
            if processed is not False:
                self._pending_decodes.pop(signature, None)

    async def _process_pool_init_signature(
        self,
        signature: str,
        program_id: str | None,
        *,
        retrying: bool = False,
        attempt: int = 0,
    ) -> bool:
        try:
            tx = await self.helius.get_transaction(signature)
        except Exception as e:
            logger.warning(
                "raydium_watcher_get_transaction_failed",
                signature=signature,
                program_id=program_id,
                retrying=retrying,
                attempt=attempt,
                error=str(e),
                rate_limited=_is_helius_rate_limit_error(e),
            )
            if _is_helius_rate_limit_error(e):
                return None
            return False

        if not isinstance(tx, dict):
            logger.warning(
                "raydium_watcher_transaction_missing",
                signature=signature,
                program_id=program_id,
                retrying=retrying,
                attempt=attempt,
            )
            return False

        meta = tx.get("meta", {}) if isinstance(tx, dict) else {}
        if isinstance(meta, dict) and meta.get("err") is not None:
            logger.info(
                "raydium_watcher_pool_init_skipped_failed_tx",
                signature=signature,
                program_id=program_id,
                retrying=retrying,
                attempt=attempt,
                error=meta.get("err"),
            )
            return True

        account_keys = self._extract_account_keys(tx)
        extraction_program_id = None if program_id == RAYDIUM_LAUNCHLAB_PROGRAM_ID else program_id
        pool_init_instruction, saw_raydium_instruction = self._extract_pool_init_instruction(
            tx,
            extraction_program_id,
        )
        if pool_init_instruction is None:
            if saw_raydium_instruction:
                logger.info(
                    "raydium_watcher_pool_init_skipped_non_init_instruction",
                    signature=signature,
                    program_id=program_id,
                    retrying=retrying,
                    attempt=attempt,
                )
                return True
            logger.warning(
                "raydium_watcher_instruction_extraction_failed",
                signature=signature,
                program_id=program_id,
                retrying=retrying,
                attempt=attempt,
            )
            return False

        raydium_accounts = pool_init_instruction.accounts
        raydium_program_id = pool_init_instruction.program_id
        details = self._extract_pool_details(raydium_accounts, raydium_program_id)
        if not details:
            logger.info(
                "raydium_watcher_pool_init_skipped_unsupported_pair",
                signature=signature,
                program_id=raydium_program_id,
                source_program_id=program_id,
                retrying=retrying,
                attempt=attempt,
                account_count=len(raydium_accounts),
            )
            return True
        mint = details.mint
        pool_address = details.pool_address

        is_pump_grad = self._is_pump_graduation(account_keys)

        if is_pump_grad:
            event = GraduationEvent(
                signature=signature,
                mint=mint,
                raydium_pool=pool_address,
                is_pump_migration=True,
            )
            await self.event_bus.publish("graduation", event)
            if self._activity_store is not None:
                await self._activity_store.record("raydium_graduation", mint)
            logger.info(
                "raydium_watcher_pump_graduation_published",
                mint=mint,
                pool=pool_address,
                signature=signature,
                retrying=retrying,
                attempt=attempt,
            )
        else:
            creator = account_keys[0] if len(account_keys) > 0 else ""
            event = NewRaydiumPoolEvent(
                mint=mint,
                pool_address=pool_address,
                creator=creator,
                quote_mint=details.quote_mint or None,
                pool_base_token_account=details.pool_base_token_account or None,
                pool_quote_token_account=details.pool_quote_token_account or None,
                pool_program=(
                    "raydium_clmm"
                    if raydium_program_id == RAYDIUM_CLMM_PROGRAM_ID
                    else "raydium_cpmm"
                    if raydium_program_id == RAYDIUM_CPMM_PROGRAM_ID
                    else "raydium_amm_v4"
                ),
            )
            await self.event_bus.publish("new_raydium_pool", event)
            if self._activity_store is not None:
                await self._activity_store.record("raydium_direct_pool", mint)
            logger.info(
                "raydium_watcher_organic_pool_published",
                mint=mint,
                pool=pool_address,
                signature=signature,
                retrying=retrying,
                attempt=attempt,
            )
        return True

    def _normalize_ws_message(self, msg):
        """Convert solana-py websocket return types into a plain dict for downstream parsing."""
        try:
            if isinstance(msg, list):
                if not msg:
                    return None
                # logsSubscribe recv() returns a list of solders Notification / SubscriptionResult objects.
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
        except Exception as e:
            logger.debug("raydium_watcher_normalize_failed", error=str(e), msg_type=type(msg).__name__)
        return msg

    def _extract_account_keys(self, tx: dict) -> list[str]:
        """Extract transaction-level account keys from a Helius getTransaction response."""
        if not isinstance(tx, dict):
            return []

        tx_data = tx.get("transaction", {})
        message = tx_data.get("message", {})
        keys = message.get("accountKeys", [])
        if not keys:
            keys = tx_data.get("accountKeys", [])
        resolved = [self._account_key_to_str(key) for key in keys if self._account_key_to_str(key)]

        # Versioned transactions can reference address lookup tables. Append them in the
        # same order Solana uses when resolving compiled instruction account indices.
        meta = tx.get("meta", {})
        loaded = meta.get("loadedAddresses", {}) if isinstance(meta, dict) else {}
        writable = loaded.get("writable", []) if isinstance(loaded, dict) else []
        readonly = loaded.get("readonly", []) if isinstance(loaded, dict) else []
        resolved.extend([self._account_key_to_str(key) for key in writable if self._account_key_to_str(key)])
        resolved.extend([self._account_key_to_str(key) for key in readonly if self._account_key_to_str(key)])
        return resolved

    def _extract_raydium_instruction_accounts(self, tx: dict, program_id: str | None = None) -> list[str]:
        """Resolve Raydium instruction accounts to pubkeys using the transaction message."""
        account_keys = self._extract_account_keys(tx)
        if not account_keys:
            return []

        for instruction in self._iter_transaction_instructions(tx):
            instruction_program_id = self._instruction_program_id(instruction, account_keys)
            if program_id is not None and instruction_program_id != program_id:
                continue

            resolved_accounts = self._resolve_instruction_accounts(instruction, account_keys)
            if resolved_accounts:
                return resolved_accounts

        logger.warning("raydium_watcher_raydium_instruction_missing")
        return []

    def _extract_pool_init_instruction(
        self,
        tx: dict,
        program_id: str | None = None,
    ) -> tuple[RaydiumPoolInitInstruction | None, bool]:
        """
        Return only Raydium instructions whose account shape matches pool creation.

        logsSubscribe is transaction-scoped: a routed swap can mention CPMM while
        another program logs `Instruction: Initialize`. Without this shape check,
        those swaps are retried as fake pool launches and waste RPC capacity.
        LaunchLab migrations create the destination AMM/CPMM pool by CPI, so inspect
        both top-level and inner transaction instructions.
        """
        account_keys = self._extract_account_keys(tx)
        if not account_keys:
            return None, False
        saw_raydium_instruction = False

        for instruction in self._iter_transaction_instructions(tx):
            instruction_program_id = self._instruction_program_id(instruction, account_keys)
            if program_id is not None and instruction_program_id != program_id:
                continue
            if program_id is None and instruction_program_id not in RAYDIUM_POOL_PROGRAM_IDS:
                continue

            saw_raydium_instruction = True
            resolved_accounts = self._resolve_instruction_accounts(instruction, account_keys)
            if self._looks_like_pool_init_instruction(resolved_accounts, instruction_program_id):
                return (
                    RaydiumPoolInitInstruction(
                        accounts=resolved_accounts,
                        program_id=instruction_program_id,
                    ),
                    saw_raydium_instruction,
                )

        return None, saw_raydium_instruction

    def _extract_pool_init_instruction_accounts(
        self,
        tx: dict,
        program_id: str | None = None,
    ) -> tuple[list[str], bool]:
        pool_init_instruction, saw_raydium_instruction = self._extract_pool_init_instruction(
            tx,
            program_id,
        )
        return (
            pool_init_instruction.accounts if pool_init_instruction is not None else [],
            saw_raydium_instruction,
        )

    def _iter_transaction_instructions(self, tx: dict) -> list[dict]:
        if not isinstance(tx, dict):
            return []

        tx_data = tx.get("transaction", {})
        message = tx_data.get("message", {}) if isinstance(tx_data, dict) else {}
        instructions = list(message.get("instructions", []) or [])

        meta = tx.get("meta", {})
        inner_groups = meta.get("innerInstructions", []) if isinstance(meta, dict) else []
        for group in inner_groups or []:
            if not isinstance(group, dict):
                continue
            instructions.extend(group.get("instructions", []) or [])

        return [instruction for instruction in instructions if isinstance(instruction, dict)]

    def _extract_pool_and_mint(
        self,
        instruction_accounts: list[str],
        program_id: str | None = None,
    ) -> tuple[str, str] | None:
        details = self._extract_pool_details(instruction_accounts, program_id)
        if details is None:
            return None
        return details.mint, details.pool_address

    def _extract_pool_details(
        self,
        instruction_accounts: list[str],
        program_id: str | None = None,
    ) -> RaydiumPoolDetails | None:
        """
        Extract the AMM account and non-quote token mint from Raydium initialize2 accounts.
        Instruction-local positions follow Raydium's Initialize2 account list.
        """
        if program_id == RAYDIUM_CLMM_PROGRAM_ID:
            return self._extract_clmm_pool_details(instruction_accounts)
        if program_id == RAYDIUM_CPMM_PROGRAM_ID:
            return self._extract_cpmm_pool_details(instruction_accounts)

        if len(instruction_accounts) <= 11:
            logger.warning("raydium_watcher_insufficient_instruction_accounts", count=len(instruction_accounts))
            return None

        pool_address = instruction_accounts[4]
        mint_a = instruction_accounts[8]
        mint_b = instruction_accounts[9]
        details = self._build_pool_details(
            pool_address=pool_address,
            mint_a=mint_a,
            mint_b=mint_b,
            vault_a=instruction_accounts[10],
            vault_b=instruction_accounts[11],
        )
        if details is None:
            logger.warning(
                "raydium_watcher_ambiguous_pair",
                mint_a=mint_a,
                mint_b=mint_b,
                pool_address=pool_address,
            )
            return None
        return details

    def _extract_clmm_pool_and_mint(self, instruction_accounts: list[str]) -> tuple[str, str] | None:
        details = self._extract_clmm_pool_details(instruction_accounts)
        if details is None:
            return None
        return details.mint, details.pool_address

    def _extract_clmm_pool_details(self, instruction_accounts: list[str]) -> RaydiumPoolDetails | None:
        """Resolve Raydium CLMM create_pool account order from the official IDL."""
        if len(instruction_accounts) <= 6:
            logger.warning("raydium_clmm_insufficient_instruction_accounts", count=len(instruction_accounts))
            return None

        pool_address = instruction_accounts[2]
        mint_a = instruction_accounts[3]
        mint_b = instruction_accounts[4]
        details = self._build_pool_details(
            pool_address=pool_address,
            mint_a=mint_a,
            mint_b=mint_b,
            vault_a=instruction_accounts[5],
            vault_b=instruction_accounts[6],
        )
        if details is None:
            logger.warning(
                "raydium_clmm_ambiguous_pair",
                mint_a=mint_a,
                mint_b=mint_b,
                pool_address=pool_address,
            )
            return None
        return details

    def _extract_cpmm_pool_and_mint(self, instruction_accounts: list[str]) -> tuple[str, str] | None:
        details = self._extract_cpmm_pool_details(instruction_accounts)
        if details is None:
            return None
        return details.mint, details.pool_address

    def _extract_cpmm_pool_details(self, instruction_accounts: list[str]) -> RaydiumPoolDetails | None:
        """Resolve Raydium CPMM initialize account order from the official IDL."""
        if len(instruction_accounts) <= 11:
            logger.warning("raydium_cpmm_insufficient_instruction_accounts", count=len(instruction_accounts))
            return None

        pool_address = instruction_accounts[3]
        mint_a = instruction_accounts[4]
        mint_b = instruction_accounts[5]
        details = self._build_pool_details(
            pool_address=pool_address,
            mint_a=mint_a,
            mint_b=mint_b,
            vault_a=instruction_accounts[10],
            vault_b=instruction_accounts[11],
        )
        if details is None:
            logger.warning(
                "raydium_cpmm_ambiguous_pair",
                mint_a=mint_a,
                mint_b=mint_b,
                pool_address=pool_address,
            )
            return None
        return details

    def _build_pool_details(
        self,
        *,
        pool_address: str,
        mint_a: str,
        mint_b: str,
        vault_a: str,
        vault_b: str,
    ) -> RaydiumPoolDetails | None:
        mint = self._select_token_mint(mint_a, mint_b)
        if not mint:
            return None
        if mint == mint_a:
            return RaydiumPoolDetails(
                mint=mint_a,
                pool_address=pool_address,
                quote_mint=mint_b,
                pool_base_token_account=vault_a,
                pool_quote_token_account=vault_b,
            )
        return RaydiumPoolDetails(
            mint=mint_b,
            pool_address=pool_address,
            quote_mint=mint_a,
            pool_base_token_account=vault_b,
            pool_quote_token_account=vault_a,
        )

    def _instruction_program_id(self, instruction: dict, account_keys: list[str]) -> str | None:
        if not isinstance(instruction, dict):
            return None

        program_id = instruction.get("programId")
        if isinstance(program_id, str):
            return program_id

        program_id_index = instruction.get("programIdIndex")
        if isinstance(program_id_index, int) and 0 <= program_id_index < len(account_keys):
            return account_keys[program_id_index]
        return None

    def _resolve_instruction_accounts(self, instruction: dict, account_keys: list[str]) -> list[str]:
        if not isinstance(instruction, dict):
            return []

        raw_accounts = instruction.get("accounts", [])
        resolved = []
        for account in raw_accounts:
            if isinstance(account, int):
                if 0 <= account < len(account_keys):
                    resolved.append(account_keys[account])
            else:
                account_str = self._account_key_to_str(account)
                if account_str:
                    resolved.append(account_str)
        return resolved

    def _account_key_to_str(self, key) -> str | None:
        if isinstance(key, str):
            return key
        if isinstance(key, dict):
            pubkey = key.get("pubkey")
            if isinstance(pubkey, str):
                return pubkey
        return None

    def _select_token_mint(self, mint_a: str, mint_b: str) -> str | None:
        if mint_a in KNOWN_QUOTE_MINTS and mint_b not in KNOWN_QUOTE_MINTS:
            return mint_b
        if mint_b in KNOWN_QUOTE_MINTS and mint_a not in KNOWN_QUOTE_MINTS:
            return mint_a
        if mint_a == mint_b:
            return mint_a
        return None

    def _looks_like_pool_init_instruction(
        self,
        instruction_accounts: list[str],
        program_id: str | None,
    ) -> bool:
        if program_id == RAYDIUM_CPMM_PROGRAM_ID:
            return len(instruction_accounts) >= 20
        if program_id == RAYDIUM_CLMM_PROGRAM_ID:
            return len(instruction_accounts) >= 7
        return len(instruction_accounts) >= 12

    def _infer_program_id(self, logs: list[str]) -> str | None:
        lowered = [log.lower() for log in logs if isinstance(log, str)]
        if any("initialize2" in log for log in lowered):
            return RAYDIUM_AMM_V4_PROGRAM_ID
        if any(self._is_exact_program_instruction(log, "initialize") for log in lowered):
            return RAYDIUM_CPMM_PROGRAM_ID
        if any(
            self._is_exact_program_instruction(log, "createpool")
            or self._is_exact_program_instruction(log, "create_pool")
            for log in lowered
        ):
            return RAYDIUM_CLMM_PROGRAM_ID
        if any("migrate" in log for log in lowered):
            return RAYDIUM_LAUNCHLAB_PROGRAM_ID
        return None

    def _is_pool_init_log(self, logs: list[str], program_id: str | None) -> bool:
        lowered = [log.lower() for log in logs if isinstance(log, str)]
        if program_id == RAYDIUM_LAUNCHLAB_PROGRAM_ID:
            return any("migrate" in log for log in lowered)
        if program_id == RAYDIUM_CLMM_PROGRAM_ID:
            return any(
                self._is_exact_program_instruction(log, "createpool")
                or self._is_exact_program_instruction(log, "create_pool")
                for log in lowered
            )
        if program_id == RAYDIUM_CPMM_PROGRAM_ID:
            return any(self._is_exact_program_instruction(log, "initialize") for log in lowered)
        return any("initialize2" in log for log in lowered)

    def _is_exact_program_instruction(self, log: str, instruction_name: str) -> bool:
        instruction = str(instruction_name or "").strip().lower()
        if not instruction:
            return False
        normalized = str(log or "").strip().lower()
        prefix = "program log: "
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):].strip()
        return normalized == f"instruction: {instruction}"

    def _is_pump_graduation(self, account_keys: list[str]) -> bool:
        """Returns True if PUMP_MIGRATION_ACCOUNT in account_keys."""
        return PUMP_MIGRATION_ACCOUNT in account_keys
