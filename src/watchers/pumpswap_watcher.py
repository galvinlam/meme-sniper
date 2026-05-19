"""PumpSwap watcher - subscribes to PumpSwap program logs via Solana WSS."""

import asyncio
import base64
import json
import struct
import time
from collections import deque
import websockets

import structlog
from solders.pubkey import Pubkey

from src.domain.events import NewPumpSwapPoolEvent
from src.domain.models import DetectionMode, SourcePlatform
from src.infrastructure.helius_client import HeliusClient
from src.services.activity_store import ActivityStore
from src.services.pubsub import EventBus
from src.utils.health import HealthMonitor
from src.utils.pumpswap_migration import (
    extract_initial_pool_state_from_transaction,
    select_token_mint as select_pumpswap_token_mint,
)

logger = structlog.get_logger(__name__)

PUMPSWAP_PROGRAM_ID = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"
PUMP_PROGRAM_ID = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
WSOL_MINT = "So11111111111111111111111111111111111111112"
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT_MINT = "Es9vMFrzaCERh3uH6b68A2YjS5nCTpuj949iFDUFxu3"
KNOWN_QUOTE_MINTS = {WSOL_MINT, USDC_MINT, USDT_MINT}
CREATE_POOL_EVENT_DISC = bytes([180, 135, 211, 12, 6, 106, 139, 254])


def _is_helius_rate_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "rate limit" in message
        or "rate_limited" in message
        or "cooling down" in message
        or "max usage reached" in message
    )


class PumpSwapWatcher:
    """Listen for direct PumpSwap `create_pool` launches via Solana logsSubscribe."""

    def __init__(
        self,
        wss_url: str,
        helius: HeliusClient,
        event_bus: EventBus,
        health_monitor: HealthMonitor | None = None,
        activity_store: ActivityStore | None = None,
    ):
        self.wss_url = wss_url
        self.helius = helius
        self.event_bus = event_bus
        self._health_monitor = health_monitor
        self._activity_store = activity_store
        self._running = False
        self._websocket = None
        self._subscription_id = None
        self._last_message_time: float | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._last_heartbeat_time: float | None = None
        self._heartbeat_interval_seconds = 20.0
        self._idle_ping_threshold_seconds = 30.0
        self._dedupe_ttl_seconds = 300.0
        self._recent_signatures: dict[str, float] = {}
        self._recent_pools: dict[str, float] = {}
        self._recent_mints: dict[str, float] = {}
        self._dedupe_gc_order: deque[tuple[float, str, str]] = deque()

    async def start(self) -> None:
        self._running = True
        logger.info("pumpswap_watcher_starting", program_id=PUMPSWAP_PROGRAM_ID)

        attempt = 0
        while self._running:
            try:
                await self._connect_and_listen()
            except asyncio.CancelledError:
                logger.info("pumpswap_watcher_cancelled")
                break
            except Exception as e:
                logger.error("pumpswap_wss_connection_failed", error=str(e), attempt=attempt)
                if self._health_monitor:
                    self._health_monitor.record_failure("pumpswap", str(e))
                if self._running:
                    logger.info("pumpswap_watcher_reconnecting", delay_seconds=5)
                    attempt += 1
                    await asyncio.sleep(5)

        logger.info("pumpswap_watcher_stopped")

    async def _connect_and_listen(self) -> None:
        logger.info("pumpswap_watcher_connecting", wss_url=self.wss_url)
        self._subscription_id = None

        async with websockets.connect(self.wss_url) as websocket:
            self._websocket = websocket
            logger.info("pumpswap_wss_connected", url=self.wss_url)
            if self._health_monitor:
                self._health_monitor.record_success("pumpswap")

            # Start heartbeat for Triton (Whirligig requires ping every 60s)
            self._heartbeat_task = asyncio.create_task(self._run_heartbeat())
            self._last_heartbeat_time = time.monotonic()

            # Manual logsSubscribe
            sub_query = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "logsSubscribe",
                "params": [
                    {"mentions": [PUMPSWAP_PROGRAM_ID]},
                    {"commitment": "processed"}
                ]
            }
            await websocket.send(json.dumps(sub_query))

            async for raw_msg in websocket:
                if not self._running:
                    break
                
                self._last_message_time = time.monotonic()
                try:
                    data = json.loads(raw_msg)
                    if not isinstance(data, dict):
                        continue
                    
                    if "result" in data and isinstance(data["result"], int):
                        self._subscription_id = data["result"]
                        logger.info("pumpswap_watcher_subscribed", 
                                    program_id=PUMPSWAP_PROGRAM_ID, 
                                    subscription_id=self._subscription_id)
                        continue

                    if data.get("method") == "logsNotification":
                        logger.debug("pumpswap_watcher_message_received")
                        self._last_message_time = time.monotonic()
                        await self._handle_log_message(data)
                        
                except Exception as e:
                    logger.error("pumpswap_watcher_handle_message_error", error=str(e))

        self._websocket = None
        self._subscription_id = None
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        self._last_heartbeat_time = None

    async def stop(self) -> None:
        self._running = False
        logger.info("pumpswap_watcher_stopping")

        # The websocket client here is a plain `websockets` connection, not a
        # typed Solana client, so explicit `logsUnsubscribe` helpers are not
        # available. Closing the socket is sufficient during shutdown.
        if self._websocket:
            try:
                await asyncio.wait_for(self._websocket.close(), timeout=2.0)
                logger.info("pumpswap_watcher_ws_closed")
            except Exception as e:
                logger.warning("pumpswap_watcher_ws_close_error", error=str(e))
            finally:
                self._websocket = None
                self._subscription_id = None
                self._last_message_time = None

    def get_feed_freshness(self) -> dict[str, float | None]:
        if self._last_message_time is None:
            return {"last_message_ago_s": None}
        age = max(0.0, time.monotonic() - self._last_message_time)
        return {"last_message_ago_s": round(age, 1)}

    def _should_send_heartbeat(self) -> bool:
        if self._last_message_time is None:
            return True
        return (time.monotonic() - self._last_message_time) >= self._idle_ping_threshold_seconds

    async def _run_heartbeat(self) -> None:
        """Triton Whirligig requires an app-level ping/activity at least every 60s."""
        logger.debug("pumpswap_watcher_heartbeat_started")
        try:
            while self._running and self._websocket:
                if self._should_send_heartbeat():
                    ping_msg = json.dumps({"jsonrpc": "2.0", "method": "ping"})
                    await self._websocket.send(ping_msg)
                    self._last_heartbeat_time = time.monotonic()
                    logger.debug("pumpswap_watcher_heartbeat_ping_sent")
                await asyncio.sleep(self._heartbeat_interval_seconds)
        except Exception as e:
            logger.warning("pumpswap_watcher_heartbeat_error", error=str(e))

    async def _handle_log_message(self, msg) -> None:
        msg = self._normalize_ws_message(msg)
        if not isinstance(msg, dict):
            return

        params = msg.get("params") or {}
        if not isinstance(params, dict):
            return

        result = params.get("result") or {}
        if not isinstance(result, dict):
            return

        value = result.get("value") or {}
        if not isinstance(value, dict):
            return

        logs = value.get("logs") or []
        if not logs:
            return

        has_create_pool = any(
            isinstance(log, str) and "instruction: createpool" in log.lower()
            for log in logs
        )
        if not has_create_pool:
            return

        signature = value.get("signature")
        if not signature:
            logger.error("pumpswap_log_parse_error", logs=logs[:3])
            return
        if self._is_duplicate_signature(signature):
            logger.debug("pumpswap_watcher_duplicate_signature_skipped", signature=signature)
            return

        logger.info("pumpswap_watcher_create_pool_detected", signature=signature)

        create_pool_event = self._extract_create_pool_event(logs)
        instruction_accounts: list[str] = []
        tx = await self._get_transaction_with_retry(signature)

        if not isinstance(tx, dict):
            logger.warning("pumpswap_watcher_transaction_missing", signature=signature)
            return

        pool_origin = self._classify_pool_origin(tx)
        instruction_accounts = self._extract_pumpswap_instruction_accounts(tx)
        parsed = self._extract_event_fields(create_pool_event)
        initial_pool_state = self._extract_initial_pool_state(create_pool_event, parsed[0] if parsed else None)
        recovered_pool_state = extract_initial_pool_state_from_transaction(tx)
        if parsed:
            parsed = self._merge_instruction_reserve_accounts(parsed, instruction_accounts)
        if not parsed:
            parsed = self._extract_pool_creator_mint_lp_and_reserves(instruction_accounts)
        if not parsed:
            unsupported_pair = self._unsupported_pair_details(create_pool_event, instruction_accounts)
            if unsupported_pair is not None:
                base_mint, quote_mint, pool_address = unsupported_pair
                if self._activity_store is not None:
                    await self._activity_store.record("pumpswap_unsupported_quote_pair")
                logger.info(
                    "pumpswap_watcher_unsupported_quote_pair",
                    signature=signature,
                    pool_address=pool_address,
                    base_mint=base_mint,
                    quote_mint=quote_mint,
                )
            else:
                logger.warning("pumpswap_watcher_pool_extraction_failed", signature=signature)
            return

        mint, pool_address, creator, lp_mint, pool_base_token_account, pool_quote_token_account = parsed
        if self._is_duplicate_pool_event(pool_address, mint):
            logger.info(
                "pumpswap_watcher_duplicate_pool_skipped",
                mint=mint,
                pool_address=pool_address,
                signature=signature,
            )
            return
        source_platform = (
            SourcePlatform.PUMPFUN if pool_origin == "pump_migration" else SourcePlatform.PUMPSWAP_DIRECT
        )
        detection_mode = (
            DetectionMode.GRADUATION if pool_origin == "pump_migration" else DetectionMode.DIRECT_POOL
        )
        event = NewPumpSwapPoolEvent(
            mint=mint,
            pool_address=pool_address,
            creator=creator,
            lp_mint=lp_mint or recovered_pool_state.get("lp_mint"),
            base_mint=initial_pool_state.get("base_mint") or recovered_pool_state.get("base_mint"),
            quote_mint=initial_pool_state.get("quote_mint") or recovered_pool_state.get("quote_mint"),
            pool_base_token_account=pool_base_token_account or recovered_pool_state.get("pool_base_token_account"),
            pool_quote_token_account=pool_quote_token_account or recovered_pool_state.get("pool_quote_token_account"),
            initial_sol_reserve=initial_pool_state.get("initial_sol_reserve") or recovered_pool_state.get("initial_sol_reserve"),
            initial_token_reserve=initial_pool_state.get("initial_token_reserve") or recovered_pool_state.get("initial_token_reserve"),
            token_decimals=initial_pool_state.get("token_decimals") or recovered_pool_state.get("token_decimals"),
            quote_decimals=initial_pool_state.get("quote_decimals") or recovered_pool_state.get("quote_decimals"),
            migration_timestamp=initial_pool_state.get("migration_timestamp") or recovered_pool_state.get("migration_timestamp"),
            pool_origin=pool_origin,
            signature=signature,
            source_platform=source_platform,
            detection_mode=detection_mode,
        )
        await self.event_bus.publish("new_pumpswap_pool", event)
        if self._activity_store is not None:
            if pool_origin == "pump_migration":
                await self._activity_store.record("pumpswap_migration", mint)
            else:
                await self._activity_store.record("pumpswap_direct_pool", mint)
        logger.info(
            "pumpswap_pool_published",
            mint=mint,
            pool=pool_address,
            pool_origin=pool_origin,
            signature=signature,
        )

    async def _get_transaction_with_retry(self, signature: str, max_attempts: int = 3) -> dict | None:
        for attempt in range(1, max_attempts + 1):
            try:
                tx = await self.helius.get_transaction(signature)
                if tx is not None:
                    return tx
                logger.info(
                    "pumpswap_watcher_transaction_not_ready",
                    signature=signature,
                    attempt=attempt,
                    max_attempts=max_attempts,
                )
            except Exception as e:
                logger.warning(
                    "pumpswap_watcher_get_transaction_failed",
                    signature=signature,
                    attempt=attempt,
                    error=str(e),
                )
                if _is_helius_rate_limit_error(e):
                    break

            if attempt < max_attempts:
                await asyncio.sleep(2)

        return None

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
        except Exception as e:
            logger.debug("pumpswap_watcher_normalize_failed", error=str(e), msg_type=type(msg).__name__)
        return msg

    def _extract_account_keys(self, tx: dict | None) -> list[str]:
        if not isinstance(tx, dict):
            return []

        tx_data = tx.get("transaction", {})
        message = tx_data.get("message", {})
        keys = message.get("accountKeys", [])
        if not keys:
            keys = tx_data.get("accountKeys", [])
        resolved = [self._account_key_to_str(key) for key in keys if self._account_key_to_str(key)]

        # Versioned transactions can reference address lookup tables. Append them in the same
        # order Solana uses when resolving instruction account indices.
        meta = tx.get("meta", {})
        loaded = meta.get("loadedAddresses", {}) if isinstance(meta, dict) else {}
        writable = loaded.get("writable", []) if isinstance(loaded, dict) else []
        readonly = loaded.get("readonly", []) if isinstance(loaded, dict) else []
        resolved.extend([self._account_key_to_str(key) for key in writable if self._account_key_to_str(key)])
        resolved.extend([self._account_key_to_str(key) for key in readonly if self._account_key_to_str(key)])
        return resolved

    def _extract_pumpswap_instruction_accounts(self, tx: dict | None) -> list[str]:
        account_keys = self._extract_account_keys(tx)
        if not account_keys:
            return []

        tx_data = tx.get("transaction", {})
        message = tx_data.get("message", {})
        instructions = message.get("instructions", [])

        for instruction in instructions:
            program_id = self._instruction_program_id(instruction, account_keys)
            if program_id != PUMPSWAP_PROGRAM_ID:
                continue

            resolved_accounts = self._resolve_instruction_accounts(instruction, account_keys)
            if resolved_accounts:
                return resolved_accounts

        meta = tx.get("meta", {})
        inner_blocks = meta.get("innerInstructions", []) if isinstance(meta, dict) else []
        for block in inner_blocks:
            block_instructions = block.get("instructions", []) if isinstance(block, dict) else []
            for instruction in block_instructions:
                program_id = self._instruction_program_id(instruction, account_keys)
                if program_id != PUMPSWAP_PROGRAM_ID:
                    continue

                resolved_accounts = self._resolve_instruction_accounts(instruction, account_keys)
                if resolved_accounts:
                    return resolved_accounts

        logger.warning("pumpswap_watcher_create_pool_instruction_missing")
        return []

    def _extract_pool_creator_mint_lp_and_reserves(
        self, instruction_accounts: list[str]
    ) -> tuple[str, str, str, str | None, str | None, str | None] | None:
        if len(instruction_accounts) <= 10:
            logger.warning(
                "pumpswap_watcher_insufficient_instruction_accounts",
                count=len(instruction_accounts),
            )
            return None

        pool_address = instruction_accounts[0]
        creator = instruction_accounts[2]
        base_mint = instruction_accounts[3]
        quote_mint = instruction_accounts[4]
        lp_mint = instruction_accounts[5] if len(instruction_accounts) > 5 else None
        pool_base_token_account = instruction_accounts[9] if len(instruction_accounts) > 9 else None
        pool_quote_token_account = instruction_accounts[10] if len(instruction_accounts) > 10 else None
        mint = self._select_token_mint(base_mint, quote_mint)
        if not mint:
            logger.warning(
                "pumpswap_watcher_ambiguous_pair",
                base_mint=base_mint,
                quote_mint=quote_mint,
                pool_address=pool_address,
            )
            return None
        return (
            mint,
            pool_address,
            creator,
            lp_mint,
            pool_base_token_account,
            pool_quote_token_account,
        )

    def _unsupported_pair_details(
        self,
        create_pool_event: dict | None,
        instruction_accounts: list[str],
    ) -> tuple[str, str, str | None] | None:
        if create_pool_event:
            base_mint = str(create_pool_event.get("base_mint") or "")
            quote_mint = str(create_pool_event.get("quote_mint") or "")
            pool_address = str(create_pool_event.get("pool") or "") or None
            if base_mint and quote_mint and self._select_token_mint(base_mint, quote_mint) is None:
                return base_mint, quote_mint, pool_address

        if len(instruction_accounts) > 4:
            base_mint = instruction_accounts[3]
            quote_mint = instruction_accounts[4]
            pool_address = instruction_accounts[0] if instruction_accounts else None
            if self._select_token_mint(base_mint, quote_mint) is None:
                return base_mint, quote_mint, pool_address
        return None

    def _extract_create_pool_event(self, logs: list[str]) -> dict | None:
        for log in logs:
            if not isinstance(log, str) or "Program data:" not in log:
                continue
            encoded = log.split("Program data: ", 1)[-1].strip()
            try:
                raw = base64.b64decode(encoded)
            except Exception:
                continue
            if not raw.startswith(CREATE_POOL_EVENT_DISC):
                continue
            try:
                return self._decode_create_pool_event(raw)
            except Exception as e:
                logger.warning("pumpswap_watcher_decode_create_pool_event_failed", error=str(e))
                return None
        return None

    def _decode_create_pool_event(self, data: bytes) -> dict:
        o = 8
        event = {
            "timestamp": struct.unpack_from("<q", data, o)[0],
        }
        o += 8
        event["index"] = struct.unpack_from("<H", data, o)[0]
        o += 2
        event["creator"] = str(Pubkey.from_bytes(data[o:o + 32]))
        o += 32
        event["base_mint"] = str(Pubkey.from_bytes(data[o:o + 32]))
        o += 32
        event["quote_mint"] = str(Pubkey.from_bytes(data[o:o + 32]))
        o += 32
        event["base_mint_decimals"] = data[o]
        o += 1
        event["quote_mint_decimals"] = data[o]
        o += 1
        numeric_fields = (
            "base_amount_in",
            "quote_amount_in",
            "pool_base_amount",
            "pool_quote_amount",
            "minimum_liquidity",
            "initial_lp_supply",
            "user_base_amount",
            "user_quote_amount",
            "lp_token_amount_out",
            "user_quote_reserves",
            "user_base_reserves",
            "pool_quote_reserves",
            "pool_base_reserves",
            "lp_mint_supply",
        )
        for field_name in numeric_fields:
            event[field_name] = struct.unpack_from("<Q", data, o)[0]
            o += 8
        event["pool"] = str(Pubkey.from_bytes(data[o:o + 32]))
        o += 32
        event["lp_mint"] = str(Pubkey.from_bytes(data[o:o + 32]))
        return event

    def _extract_event_fields(
        self, event: dict | None
    ) -> tuple[str, str, str, str | None, str | None, str | None] | None:
        if not event:
            return None
        base_mint = str(event.get("base_mint") or "")
        quote_mint = str(event.get("quote_mint") or "")
        mint = self._select_token_mint(base_mint, quote_mint)
        pool = str(event.get("pool") or "")
        creator = str(event.get("creator") or "")
        lp_mint = str(event.get("lp_mint") or "") or None
        if not mint or not pool or not creator:
            return None
        return (
            mint,
            pool,
            creator,
            lp_mint,
            None,
            None,
        )

    def _extract_initial_pool_state(self, event: dict | None, token_mint: str | None) -> dict:
        if not event or not token_mint:
            return {}

        base_mint = str(event.get("base_mint") or "")
        quote_mint = str(event.get("quote_mint") or "")
        base_decimals = int(event.get("base_mint_decimals") or 0)
        quote_decimals = int(event.get("quote_mint_decimals") or 0)
        pool_base_reserves = int(event.get("pool_base_reserves") or 0)
        pool_quote_reserves = int(event.get("pool_quote_reserves") or 0)
        if base_mint == token_mint:
            token_decimals = base_decimals
            token_reserve = pool_base_reserves / float(10**base_decimals) if base_decimals >= 0 else 0.0
            sol_reserve = self._normalize_quote_reserve(quote_mint, pool_quote_reserves, quote_decimals)
        elif quote_mint == token_mint:
            token_decimals = quote_decimals
            token_reserve = pool_quote_reserves / float(10**quote_decimals) if quote_decimals >= 0 else 0.0
            sol_reserve = self._normalize_quote_reserve(base_mint, pool_base_reserves, base_decimals)
        else:
            return {}

        return {
            "base_mint": base_mint or None,
            "quote_mint": quote_mint or None,
            "initial_sol_reserve": sol_reserve if sol_reserve > 0 else None,
            "initial_token_reserve": token_reserve if token_reserve > 0 else None,
            "token_decimals": token_decimals,
            "quote_decimals": quote_decimals,
            "migration_timestamp": float(event.get("timestamp") or time.time()),
        }

    def _normalize_quote_reserve(self, quote_mint: str, reserve_raw: int, decimals: int) -> float:
        if reserve_raw <= 0:
            return 0.0
        if quote_mint == WSOL_MINT:
            return reserve_raw / 1_000_000_000.0
        if decimals < 0:
            return 0.0
        return reserve_raw / float(10**decimals)

    def _merge_instruction_reserve_accounts(
        self,
        parsed: tuple[str, str, str, str | None, str | None, str | None],
        instruction_accounts: list[str],
    ) -> tuple[str, str, str, str | None, str | None, str | None]:
        merged = self._extract_pool_creator_mint_lp_and_reserves(instruction_accounts)
        if not merged:
            return parsed
        mint, pool, creator, lp_mint, base_acc, quote_acc = parsed
        _, _, _, merged_lp_mint, merged_base_acc, merged_quote_acc = merged
        return (
            mint,
            pool,
            creator,
            lp_mint or merged_lp_mint,
            merged_base_acc or base_acc,
            merged_quote_acc or quote_acc,
        )

    def _classify_pool_origin(self, tx: dict | None) -> str:
        programs = self._extract_program_ids(tx)
        if PUMPSWAP_PROGRAM_ID in programs and PUMP_PROGRAM_ID in programs:
            return "pump_migration"
        if PUMPSWAP_PROGRAM_ID in programs:
            return "manual_pool"
        return "unknown"

    def _extract_program_ids(self, tx: dict | None) -> set[str]:
        if not isinstance(tx, dict):
            return set()

        account_keys = self._extract_account_keys(tx)
        programs: set[str] = set()
        tx_data = tx.get("transaction", {})
        message = tx_data.get("message", {})
        for instruction in message.get("instructions", []):
            program_id = self._instruction_program_id(instruction, account_keys)
            if program_id:
                programs.add(program_id)
        meta = tx.get("meta", {})
        for block in meta.get("innerInstructions", []) if isinstance(meta, dict) else []:
            for instruction in block.get("instructions", []) if isinstance(block, dict) else []:
                program_id = self._instruction_program_id(instruction, account_keys)
                if program_id:
                    programs.add(program_id)
        return programs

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
        return select_pumpswap_token_mint(mint_a, mint_b)

    def _is_duplicate_signature(self, signature: str) -> bool:
        now = time.monotonic()
        self._gc_recent_dedupe(now)
        seen_at = self._recent_signatures.get(signature)
        if seen_at is not None and (now - seen_at) <= self._dedupe_ttl_seconds:
            return True
        self._remember_dedupe("signature", signature, now)
        return False

    def _is_duplicate_pool_event(self, pool_address: str, mint: str) -> bool:
        now = time.monotonic()
        self._gc_recent_dedupe(now)
        seen_pool = self._recent_pools.get(pool_address)
        seen_mint = self._recent_mints.get(mint)
        if (
            seen_pool is not None and (now - seen_pool) <= self._dedupe_ttl_seconds
        ) or (
            seen_mint is not None and (now - seen_mint) <= self._dedupe_ttl_seconds
        ):
            return True
        self._remember_dedupe("pool", pool_address, now)
        self._remember_dedupe("mint", mint, now)
        return False

    def _remember_dedupe(self, kind: str, value: str, now: float) -> None:
        if kind == "signature":
            self._recent_signatures[value] = now
        elif kind == "pool":
            self._recent_pools[value] = now
        elif kind == "mint":
            self._recent_mints[value] = now
        self._dedupe_gc_order.append((now, kind, value))

    def _gc_recent_dedupe(self, now: float | None = None) -> None:
        now = now if now is not None else time.monotonic()
        cutoff = now - self._dedupe_ttl_seconds
        while self._dedupe_gc_order and self._dedupe_gc_order[0][0] < cutoff:
            _timestamp, kind, value = self._dedupe_gc_order.popleft()
            if kind == "signature":
                cached = self._recent_signatures.get(value)
                if cached is not None and cached < cutoff:
                    self._recent_signatures.pop(value, None)
            elif kind == "pool":
                cached = self._recent_pools.get(value)
                if cached is not None and cached < cutoff:
                    self._recent_pools.pop(value, None)
            elif kind == "mint":
                cached = self._recent_mints.get(value)
                if cached is not None and cached < cutoff:
                    self._recent_mints.pop(value, None)
