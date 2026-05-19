"""Unit tests for PumpSwapWatcher."""

import json
import base64
import struct
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from solders.rpc.responses import parse_websocket_message
from solders.pubkey import Pubkey

from src.domain.events import NewPumpSwapPoolEvent
from src.domain.models import DetectionMode, SourcePlatform
from src.infrastructure.helius_client import HeliusClient
from src.services.pubsub import EventBus
from src.watchers.pumpswap_watcher import (
    PumpSwapWatcher,
    PUMPSWAP_PROGRAM_ID,
    PUMP_PROGRAM_ID,
    CREATE_POOL_EVENT_DISC,
    WSOL_MINT,
)


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def mock_helius():
    helius = MagicMock(spec=HeliusClient)
    helius.get_transaction = AsyncMock()
    return helius


@pytest.fixture
def watcher(event_bus, mock_helius):
    return PumpSwapWatcher(
        wss_url="wss://test.solana.com",
        helius=mock_helius,
        event_bus=event_bus,
    )


def build_pumpswap_create_pool_tx(*, account_keys=None, instruction_accounts=None):
    if account_keys is None:
        account_keys = [
            "pool_key",
            "global_config_key",
            "creator_key",
            "token_mint_key",
            WSOL_MINT,
            "lp_mint_key",
            "user_base_token_account",
            "user_quote_token_account",
            "user_pool_token_account",
            "pool_base_token_account",
            "pool_quote_token_account",
            "system_program_key",
            "token_2022_program_key",
            "base_token_program_key",
            "quote_token_program_key",
            "associated_token_program_key",
            "event_authority_key",
            "program_key",
        ]
    if instruction_accounts is None:
        instruction_accounts = list(range(18))

    return {
        "transaction": {
            "message": {
                "accountKeys": account_keys,
                "instructions": [
                    {
                        "programId": PUMPSWAP_PROGRAM_ID,
                        "accounts": instruction_accounts,
                    }
                ],
            }
        },
        "meta": {"loadedAddresses": {"writable": [], "readonly": []}},
    }


def build_pumpswap_create_pool_tx_with_balances():
    tx = build_pumpswap_create_pool_tx()
    tx["meta"]["postTokenBalances"] = [
        {
            "accountIndex": 9,
            "mint": "token_mint_key",
            "uiTokenAmount": {
                "uiAmount": 206_900_000.0,
                "decimals": 6,
                "amount": "206900000000000",
            },
            "owner": "pool_key",
        },
        {
            "accountIndex": 10,
            "mint": WSOL_MINT,
            "uiTokenAmount": {
                "uiAmount": 60.0,
                "decimals": 9,
                "amount": "60000000000",
            },
            "owner": "pool_key",
        },
    ]
    return tx


def build_pumpswap_migration_tx():
    tx = build_pumpswap_create_pool_tx()
    tx["transaction"]["message"]["instructions"].append(
        {
            "programId": PUMP_PROGRAM_ID,
            "accounts": [0],
        }
    )
    return tx


def build_create_pool_event_log():
    def pk(fill: int) -> bytes:
        return bytes(Pubkey.from_bytes(bytes([fill]) * 32))

    parts = [CREATE_POOL_EVENT_DISC]
    parts.append(struct.pack("<q", 1711550000))
    parts.append(struct.pack("<H", 7))
    parts.append(pk(1))
    parts.append(pk(2))
    parts.append(bytes(Pubkey.from_string(WSOL_MINT)))
    parts.append(bytes([6]))
    parts.append(bytes([9]))
    parts.extend(struct.pack("<Q", n) for n in [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    ])
    parts.append(pk(3))
    parts.append(pk(4))
    encoded = base64.b64encode(b"".join(parts)).decode()
    return f"Program data: {encoded}"


class TestPumpSwapWatcher:
    @pytest.mark.asyncio
    async def test_handle_log_message_with_create_pool_publishes_event(
        self, watcher, mock_helius, event_bus
    ):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)
        mock_helius.get_transaction.return_value = build_pumpswap_create_pool_tx()

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_ps",
                        "logs": ["Program log: Instruction: CreatePool", build_create_pool_event_log()],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_called_once_with("test_sig_ps")
        assert len(seen) == 1
        event = seen[0]
        assert isinstance(event, NewPumpSwapPoolEvent)
        assert event.mint == str(Pubkey.from_bytes(bytes([2]) * 32))
        assert event.pool_address == str(Pubkey.from_bytes(bytes([3]) * 32))
        assert event.creator == str(Pubkey.from_bytes(bytes([1]) * 32))
        assert event.lp_mint == str(Pubkey.from_bytes(bytes([4]) * 32))
        assert event.signature == "test_sig_ps"
        assert event.quote_mint == WSOL_MINT
        assert event.initial_sol_reserve == pytest.approx(12 / 1_000_000_000)
        assert event.initial_token_reserve == pytest.approx(13 / 1_000_000)
        assert event.token_decimals == 6

    @pytest.mark.asyncio
    async def test_handle_log_message_accepts_solana_ws_notification_objects(
        self, watcher, mock_helius, event_bus
    ):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)
        mock_helius.get_transaction.return_value = build_pumpswap_create_pool_tx()

        raw = (
            '{"jsonrpc":"2.0","method":"logsNotification","params":{"result":{"context":{"slot":123},'
            '"value":{"signature":"5h6xB4z2m7p8n9q1r2s3t4u5v6w7x8y9zA1B2C3D4E5F6G7H8J9K",'
            '"err":null,"logs":["Program log: Instruction: CreatePool","foo"]}},"subscription":42}}'
        )
        msg = parse_websocket_message(raw)

        await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_called_once()
        assert len(seen) == 1
        assert isinstance(seen[0], NewPumpSwapPoolEvent)

    @pytest.mark.asyncio
    async def test_handle_log_message_classifies_pump_migration(
        self, watcher, mock_helius, event_bus
    ):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)
        mock_helius.get_transaction.return_value = build_pumpswap_migration_tx()

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_ps",
                        "logs": ["Program log: Instruction: CreatePool", build_create_pool_event_log()],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        assert len(seen) == 1
        event = seen[0]
        assert event.pool_origin == "pump_migration"
        assert event.source_platform == SourcePlatform.PUMPFUN
        assert event.detection_mode == DetectionMode.GRADUATION

    @pytest.mark.asyncio
    async def test_handle_log_message_skips_duplicate_signature(
        self, watcher, mock_helius, event_bus
    ):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)
        mock_helius.get_transaction.return_value = build_pumpswap_create_pool_tx()

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "dup_sig_ps",
                        "logs": ["Program log: Instruction: CreatePool", build_create_pool_event_log()],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)
        await watcher._handle_log_message(msg)

        assert mock_helius.get_transaction.await_count == 1
        assert len(seen) == 1

    @pytest.mark.asyncio
    async def test_handle_log_message_skips_duplicate_pool_from_different_signature(
        self, watcher, mock_helius, event_bus
    ):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)
        mock_helius.get_transaction.return_value = build_pumpswap_create_pool_tx()

        msg_a = {
            "params": {
                "result": {
                    "value": {
                        "signature": "sig_a_ps",
                        "logs": ["Program log: Instruction: CreatePool", build_create_pool_event_log()],
                    }
                }
            }
        }
        msg_b = {
            "params": {
                "result": {
                    "value": {
                        "signature": "sig_b_ps",
                        "logs": ["Program log: Instruction: CreatePool", build_create_pool_event_log()],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg_a)
        await watcher._handle_log_message(msg_b)

        assert mock_helius.get_transaction.await_count == 2
        assert len(seen) == 1

    @pytest.mark.asyncio
    async def test_handle_log_message_uses_instruction_balance_fallback_when_event_log_missing(
        self, watcher, mock_helius, event_bus
    ):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)
        mock_helius.get_transaction.return_value = build_pumpswap_create_pool_tx_with_balances()

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_ps",
                        "logs": ["Program log: Instruction: CreatePool"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        assert len(seen) == 1
        event = seen[0]
        assert event.quote_mint == WSOL_MINT
        assert event.base_mint == "token_mint_key"
        assert event.pool_base_token_account == "pool_base_token_account"
        assert event.pool_quote_token_account == "pool_quote_token_account"
        assert event.initial_sol_reserve == pytest.approx(60.0)
        assert event.initial_token_reserve == pytest.approx(206_900_000.0)

    @pytest.mark.asyncio
    async def test_handle_log_message_without_create_pool_skips(self, watcher, mock_helius, event_bus):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_ps",
                        "logs": ["Program log: Instruction: Buy"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_not_called()
        assert seen == []

    def test_should_send_heartbeat_false_when_feed_is_recent(self, watcher):
        watcher._last_message_time = 100.0
        watcher._idle_ping_threshold_seconds = 30.0
        with patch("src.watchers.pumpswap_watcher.time.monotonic", return_value=120.0):
            assert watcher._should_send_heartbeat() is False

    def test_should_send_heartbeat_true_when_feed_is_idle(self, watcher):
        watcher._last_message_time = 100.0
        watcher._idle_ping_threshold_seconds = 30.0
        with patch("src.watchers.pumpswap_watcher.time.monotonic", return_value=131.0):
            assert watcher._should_send_heartbeat() is True

    @pytest.mark.asyncio
    async def test_run_heartbeat_sends_ping_when_idle(self, watcher):
        mock_ws = AsyncMock()
        watcher._websocket = mock_ws
        watcher._running = True
        watcher._last_message_time = 100.0
        watcher._idle_ping_threshold_seconds = 30.0
        watcher._heartbeat_interval_seconds = 0.01

        async def fake_sleep(_seconds):
            watcher._running = False

        with patch("src.watchers.pumpswap_watcher.time.monotonic", return_value=131.0),             patch("src.watchers.pumpswap_watcher.asyncio.sleep", AsyncMock(side_effect=fake_sleep)):
            await watcher._run_heartbeat()

        assert mock_ws.send.await_count >= 1
        assert json.loads(mock_ws.send.await_args.args[0]) == {"jsonrpc": "2.0", "method": "ping"}

    @pytest.mark.asyncio
    async def test_handle_log_message_skips_when_nested_payload_is_missing(self, watcher, mock_helius, event_bus):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)

        await watcher._handle_log_message({"params": None})
        await watcher._handle_log_message({"params": {"result": None}})
        await watcher._handle_log_message({"params": {"result": {"value": None}}})

        mock_helius.get_transaction.assert_not_called()
        assert seen == []

    @pytest.mark.asyncio
    async def test_handle_log_message_skips_when_transaction_lookup_returns_none(
        self, watcher, mock_helius, event_bus
    ):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)
        mock_helius.get_transaction.return_value = None

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_ps",
                        "logs": ["Program log: Instruction: CreatePool", build_create_pool_event_log()],
                    }
                }
            }
        }

        with patch("src.watchers.pumpswap_watcher.asyncio.sleep", AsyncMock()) as sleep_mock:
            await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_called_with("test_sig_ps")
        assert mock_helius.get_transaction.await_count == 3
        assert sleep_mock.await_count == 2
        assert seen == []

    @pytest.mark.asyncio
    async def test_handle_log_message_retries_transaction_lookup_after_indexing_delay(
        self, watcher, mock_helius, event_bus
    ):
        seen = []

        async def handler(event):
            seen.append(event)

        event_bus.subscribe("new_pumpswap_pool", handler)
        mock_helius.get_transaction = AsyncMock(side_effect=[None, None, build_pumpswap_create_pool_tx()])

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_ps",
                        "logs": ["Program log: Instruction: CreatePool", build_create_pool_event_log()],
                    }
                }
            }
        }

        with patch("src.watchers.pumpswap_watcher.asyncio.sleep", AsyncMock()) as sleep_mock:
            await watcher._handle_log_message(msg)

        assert mock_helius.get_transaction.await_count == 3
        assert sleep_mock.await_count == 2
        assert len(seen) == 1

    @pytest.mark.asyncio
    async def test_handle_log_message_does_not_retry_helius_rate_limit(
        self, watcher, mock_helius, event_bus
    ):
        event_bus.subscribe("new_pumpswap_pool", AsyncMock())
        mock_helius.get_transaction = AsyncMock(
            side_effect=Exception("Helius getTransaction failed: max usage reached")
        )

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "rate_limited_sig",
                        "logs": ["Program log: Instruction: CreatePool", build_create_pool_event_log()],
                    }
                }
            }
        }

        with patch("src.watchers.pumpswap_watcher.asyncio.sleep", AsyncMock()) as sleep_mock:
            await watcher._handle_log_message(msg)

        assert mock_helius.get_transaction.await_count == 1
        sleep_mock.assert_not_awaited()

    def test_extract_pool_creator_mint_lp_and_reserves(self, watcher):
        tx = build_pumpswap_create_pool_tx()
        instruction_accounts = watcher._extract_pumpswap_instruction_accounts(tx)
        parsed = watcher._extract_pool_creator_mint_lp_and_reserves(instruction_accounts)
        assert parsed == (
            "token_mint_key",
            "pool_key",
            "creator_key",
            "lp_mint_key",
            "pool_base_token_account",
            "pool_quote_token_account",
        )

    def test_extract_instruction_accounts_supports_loaded_addresses(self, watcher):
        tx = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        "creator_key",
                        "system_program",
                        PUMPSWAP_PROGRAM_ID,
                    ],
                    "instructions": [
                        {
                            "programIdIndex": 2,
                            "accounts": [3, 0, 4, 5, 6],
                        }
                    ],
                }
            },
            "meta": {
                "loadedAddresses": {
                    "writable": ["pool_key", "global_config"],
                    "readonly": ["token_mint_key", WSOL_MINT],
                }
            },
        }

        instruction_accounts = watcher._extract_pumpswap_instruction_accounts(tx)
        assert instruction_accounts == [
            "pool_key",
            "creator_key",
            "global_config",
            "token_mint_key",
            WSOL_MINT,
        ]

    def test_extract_instruction_accounts_supports_inner_instructions(self, watcher):
        tx = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        "creator_key",
                        "token_mint_key",
                        "pool_key",
                        "global_config",
                        WSOL_MINT,
                        PUMPSWAP_PROGRAM_ID,
                    ],
                    "instructions": [
                        {
                            "programIdIndex": 0,
                            "accounts": [1, 2],
                        }
                    ],
                }
            },
            "meta": {
                "loadedAddresses": {"writable": [], "readonly": []},
                "innerInstructions": [
                    {
                        "index": 0,
                        "instructions": [
                            {
                                "programIdIndex": 5,
                                "accounts": [2, 0, 3, 1, 4],
                            }
                        ],
                    }
                ],
            },
        }

        instruction_accounts = watcher._extract_pumpswap_instruction_accounts(tx)
        assert instruction_accounts == [
            "pool_key",
            "creator_key",
            "global_config",
            "token_mint_key",
            WSOL_MINT,
        ]

    def test_extract_pool_creator_mint_lp_and_reserves_returns_none_on_ambiguous_pair(self, watcher):
        tx = build_pumpswap_create_pool_tx(
            account_keys=[
                "pool_key",
                "global_config_key",
                "creator_key",
                "mint_a",
                "mint_b",
                "lp_mint_key",
            ],
            instruction_accounts=[0, 1, 2, 3, 4, 5],
        )
        instruction_accounts = watcher._extract_pumpswap_instruction_accounts(tx)
        assert watcher._extract_pool_creator_mint_lp_and_reserves(instruction_accounts) is None

    def test_extract_pool_creator_mint_lp_and_reserves_prefers_pump_suffix_heuristic(self, watcher):
        tx = build_pumpswap_create_pool_tx(
            account_keys=[
                "pool_key",
                "global_config_key",
                "creator_key",
                "mint_apump",
                "quote_token_like",
                "lp_mint_key",
                "user_base_token_account",
                "user_quote_token_account",
                "user_pool_token_account",
                "pool_base_token_account",
                "pool_quote_token_account",
                "system_program_key",
                "token_2022_program_key",
                "base_token_program_key",
                "quote_token_program_key",
                "associated_token_program_key",
                "event_authority_key",
                "program_key",
            ],
        )
        instruction_accounts = watcher._extract_pumpswap_instruction_accounts(tx)
        parsed = watcher._extract_pool_creator_mint_lp_and_reserves(instruction_accounts)
        assert parsed is not None
        assert parsed[0] == "mint_apump"
