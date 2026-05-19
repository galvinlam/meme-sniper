"""Unit tests for RaydiumWatcher."""

import json
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from solana.rpc.async_api import AsyncClient
from solders.rpc.responses import parse_websocket_message

from src.watchers.raydium_watcher import (
    RaydiumWatcher,
    RAYDIUM_PROGRAM_ID,
    RAYDIUM_CPMM_PROGRAM_ID,
    RAYDIUM_CLMM_PROGRAM_ID,
    RAYDIUM_LAUNCHLAB_PROGRAM_ID,
    PUMP_MIGRATION_ACCOUNT,
    WSOL_MINT,
    USDC_MINT,
    USD1_MINT,
)
from src.services.pubsub import EventBus
from src.domain.events import GraduationEvent, NewRaydiumPoolEvent


@pytest.fixture
def event_bus():
    """Create a real EventBus for testing."""
    return EventBus()


@pytest.fixture
def mock_rpc():
    """Create a mock AsyncClient."""
    return MagicMock(spec=AsyncClient)


@pytest.fixture
def mock_helius():
    """Create a mock HeliusClient."""
    helius = MagicMock()
    helius.get_transaction = AsyncMock()
    return helius


@pytest.fixture
def watcher(event_bus, mock_rpc, mock_helius):
    """Create a RaydiumWatcher with mock dependencies."""
    return RaydiumWatcher(
        wss_url="wss://test.solana.com",
        rpc=mock_rpc,
        helius=mock_helius,
        event_bus=event_bus,
    )


def build_raydium_initialize2_tx(
    *,
    account_keys=None,
    instruction_accounts=None,
    include_pump_migration=False,
):
    if account_keys is None:
        account_keys = [
            "fee_payer_key",
            "user_token_coin_key",
            "amm_account_key",
            "amm_open_orders_key",
            "lp_mint_key",
            "pool_coin_vault_key",
            "pool_pc_vault_key",
            "target_orders_key",
            "withdraw_queue_key",
            "user_token_pc_key",
            "user_lp_token_key",
            "system_program_key",
            "token_program_key",
            WSOL_MINT,
            "rent_program_key",
            "associated_token_program_key",
            "market_program_key",
            "market_account_key",
            "token_mint_key",
            "amm_authority_key",
            "random_key_20",
            "random_key_21",
        ]
    if include_pump_migration and PUMP_MIGRATION_ACCOUNT not in account_keys:
        account_keys = [*account_keys, PUMP_MIGRATION_ACCOUNT]
    if instruction_accounts is None:
        instruction_accounts = [12, 15, 11, 14, 2, 19, 3, 4, 13, 18, 5, 6, 8, 7, 20, 16, 17, 0, 1, 9, 10]

    return {
        "transaction": {
            "message": {
                "accountKeys": account_keys,
                "instructions": [
                    {
                        "programIdIndex": account_keys.index(RAYDIUM_PROGRAM_ID)
                        if RAYDIUM_PROGRAM_ID in account_keys
                        else None,
                        "programId": RAYDIUM_PROGRAM_ID,
                        "accounts": instruction_accounts,
                    }
                ],
            }
        }
    }


def build_raydium_clmm_create_pool_tx(
    *,
    account_keys=None,
    instruction_accounts=None,
    include_pump_migration=False,
    loaded_writable=None,
    loaded_readonly=None,
    err=None,
):
    if account_keys is None:
        account_keys = [
            "creator_key",
            "amm_config_key",
            "pool_state_key",
            "token_mint_key",
            WSOL_MINT,
            "token_0_vault",
            "token_1_vault",
            "observation_state",
            "tick_array_bitmap",
            "token_0_program",
            "token_1_program",
            "system_program",
            "rent_sysvar",
        ]
    if include_pump_migration and PUMP_MIGRATION_ACCOUNT not in account_keys:
        account_keys = [*account_keys, PUMP_MIGRATION_ACCOUNT]
    if instruction_accounts is None:
        instruction_accounts = list(range(len(account_keys)))

    return {
        "transaction": {
            "message": {
                "accountKeys": account_keys,
                "instructions": [
                    {
                        "programId": RAYDIUM_CLMM_PROGRAM_ID,
                        "accounts": instruction_accounts,
                    }
                ],
            }
        },
        "meta": {
            "loadedAddresses": {
                "writable": loaded_writable or [],
                "readonly": loaded_readonly or [],
            },
            "err": err,
        },
    }


def build_raydium_cpmm_initialize_tx(
    *,
    account_keys=None,
    instruction_accounts=None,
    include_pump_migration=False,
    err=None,
):
    if account_keys is None:
        account_keys = [
            "creator_key",
            "amm_config_key",
            "authority_key",
            "pool_state_key",
            "token_mint_key",
            USD1_MINT,
            "lp_mint_key",
            "creator_token_0",
            "creator_token_1",
            "creator_lp_token",
            "token_0_vault",
            "token_1_vault",
            "create_pool_fee",
            "observation_state",
            "token_program",
            "token_0_program",
            "token_1_program",
            "associated_token_program",
            "system_program",
            "rent_sysvar",
        ]
    if include_pump_migration and PUMP_MIGRATION_ACCOUNT not in account_keys:
        account_keys = [*account_keys, PUMP_MIGRATION_ACCOUNT]
    if instruction_accounts is None:
        instruction_accounts = list(range(len(account_keys)))

    return {
        "transaction": {
            "message": {
                "accountKeys": account_keys,
                "instructions": [
                    {
                        "programId": RAYDIUM_CPMM_PROGRAM_ID,
                        "accounts": instruction_accounts,
                    }
                ],
            }
        },
        "meta": {
            "err": err,
        },
    }


def build_launchlab_cpmm_migration_tx():
    tx = build_raydium_cpmm_initialize_tx()
    tx["transaction"]["message"]["instructions"] = [
        {
            "programId": RAYDIUM_LAUNCHLAB_PROGRAM_ID,
            "accounts": [0, 1, 3, 4, 5],
        }
    ]
    tx["meta"]["innerInstructions"] = [
        {
            "index": 0,
            "instructions": [
                {
                    "programId": RAYDIUM_CPMM_PROGRAM_ID,
                    "accounts": list(range(20)),
                }
            ],
        }
    ]
    return tx


class TestHandleLogMessage:
    """Tests for _handle_log_message method."""

    @pytest.mark.asyncio
    async def test_handle_log_message_with_initialize2_fetches_tx(self, watcher, mock_helius, event_bus):
        """Test that _handle_log_message() with 'initialize2' in logs fetches tx and publishes event."""
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("graduation", capture_event)

        mock_tx = build_raydium_initialize2_tx(include_pump_migration=True)
        mock_helius.get_transaction.return_value = mock_tx

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_123",
                        "logs": ["Program log: initialize2", "some other log"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        # Verify transaction was fetched
        mock_helius.get_transaction.assert_called_once_with("test_sig_123")

        # Verify event was published
        assert len(events_received) == 1
        event = events_received[0]
        assert isinstance(event, GraduationEvent)
        assert event.mint == "token_mint_key"
        assert event.raydium_pool == "amm_account_key"
        assert event.is_pump_migration is True

    @pytest.mark.asyncio
    async def test_handle_log_message_does_not_queue_decode_on_helius_rate_limit(
        self, watcher, mock_helius
    ):
        mock_helius.get_transaction = AsyncMock(
            side_effect=Exception("Helius getTransaction failed: All configured Helius API keys are cooling down")
        )

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "rate_limited_raydium_sig",
                        "logs": ["Program log: initialize2"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        assert mock_helius.get_transaction.await_count == 1
        assert watcher._pending_decodes == {}

    @pytest.mark.asyncio
    async def test_cpmm_pool_event_includes_quote_and_vault_accounts(self, watcher, mock_helius, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        mock_helius.get_transaction.return_value = build_raydium_cpmm_initialize_tx()

        await watcher._handle_log_message(
            {
                "params": {
                    "result": {
                        "value": {
                            "signature": "cpmm_sig",
                            "logs": ["Program log: Instruction: Initialize"],
                        }
                    }
                }
            }
        )

        assert len(events_received) == 1
        event = events_received[0]
        assert event.mint == "token_mint_key"
        assert event.quote_mint == USD1_MINT
        assert event.pool_base_token_account == "token_0_vault"
        assert event.pool_quote_token_account == "token_1_vault"

    @pytest.mark.asyncio
    async def test_handle_log_message_accepts_solana_ws_notification_objects(
        self, watcher, mock_helius, event_bus
    ):
        """Live solana-py websocket messages arrive as solders notification objects inside a list."""
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("graduation", capture_event)

        mock_tx = build_raydium_initialize2_tx(include_pump_migration=True)
        mock_helius.get_transaction.return_value = mock_tx

        raw = (
            '{"jsonrpc":"2.0","method":"logsNotification","params":{"result":{"context":{"slot":123},'
            '"value":{"signature":"5h6xB4z2m7p8n9q1r2s3t4u5v6w7x8y9zA1B2C3D4E5F6G7H8J9K",'
            '"err":null,"logs":["Program log: initialize2","foo"]}},"subscription":42}}'
        )
        msg = parse_websocket_message(raw)

        await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_called_once()
        assert len(events_received) == 1
        assert isinstance(events_received[0], GraduationEvent)

    @pytest.mark.asyncio
    async def test_handle_log_message_without_initialize2_skips(self, watcher, mock_helius, event_bus):
        """Test that _handle_log_message() without 'initialize2' skips and no event is published."""
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("graduation", capture_event)
        event_bus.subscribe("new_raydium_pool", capture_event)

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_123",
                        "logs": ["some other log", "Program log: swap"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        # Verify transaction was NOT fetched
        mock_helius.get_transaction.assert_not_called()

        # Verify no event was published
        assert len(events_received) == 0

    @pytest.mark.asyncio
    async def test_cpmm_log_filter_ignores_token_initialize_account(self, watcher, mock_helius, event_bus):
        """Token Program InitializeAccount logs in CPMM transactions are not pool inits."""
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        watcher._subscription_programs[42] = RAYDIUM_CPMM_PROGRAM_ID

        msg = {
            "params": {
                "subscription": 42,
                "result": {
                    "value": {
                        "signature": "cpmm_swap_sig",
                        "logs": [
                            "Program log: Instruction: SwapBaseInput",
                            "Program log: Instruction: InitializeAccount3",
                        ],
                    }
                },
            }
        }

        await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_not_called()
        assert events_received == []

    @pytest.mark.asyncio
    async def test_cpmm_routed_swap_with_unrelated_initialize_does_not_queue_decode(
        self, watcher, mock_helius, event_bus
    ):
        """A routed swap can mention CPMM while another program logs Initialize."""
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        mock_helius.get_transaction.return_value = build_raydium_cpmm_initialize_tx(
            instruction_accounts=list(range(13))
        )

        await watcher._handle_log_message(
            {
                "params": {
                    "result": {
                        "value": {
                            "signature": "routed_swap_sig",
                            "logs": ["Program log: Instruction: Initialize"],
                        }
                    }
                }
            }
        )

        mock_helius.get_transaction.assert_called_once_with("routed_swap_sig")
        assert events_received == []
        assert watcher._pending_decodes == {}

    @pytest.mark.asyncio
    async def test_cpmm_pool_init_uses_later_valid_raydium_instruction(
        self, watcher, mock_helius, event_bus
    ):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        tx = build_raydium_cpmm_initialize_tx()
        tx["transaction"]["message"]["instructions"].insert(
            0,
            {
                "programId": RAYDIUM_CPMM_PROGRAM_ID,
                "accounts": list(range(13)),
            },
        )
        mock_helius.get_transaction.return_value = tx

        await watcher._handle_log_message(
            {
                "params": {
                    "result": {
                        "value": {
                            "signature": "cpmm_init_after_swap_sig",
                            "logs": ["Program log: Instruction: Initialize"],
                        }
                    }
                }
            }
        )

        assert len(events_received) == 1
        assert events_received[0].mint == "token_mint_key"
        assert watcher._pending_decodes == {}

    @pytest.mark.asyncio
    async def test_cpmm_unsupported_pair_does_not_queue_decode(self, watcher, mock_helius, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        mock_helius.get_transaction.return_value = build_raydium_cpmm_initialize_tx(
            account_keys=[
                "creator_key",
                "amm_config_key",
                "authority_key",
                "pool_state_key",
                "token_mint_a",
                "token_mint_b",
                "lp_mint_key",
                "creator_token_0",
                "creator_token_1",
                "creator_lp_token",
                "token_0_vault",
                "token_1_vault",
                "create_pool_fee",
                "observation_state",
                "token_program",
                "token_0_program",
                "token_1_program",
                "associated_token_program",
                "system_program",
                "rent_sysvar",
            ]
        )

        await watcher._handle_log_message(
            {
                "params": {
                    "result": {
                        "value": {
                            "signature": "unsupported_pair_sig",
                            "logs": ["Program log: Instruction: Initialize"],
                        }
                    }
                }
            }
        )

        assert events_received == []
        assert watcher._pending_decodes == {}

    @pytest.mark.asyncio
    async def test_handle_log_message_with_clmm_create_pool_publishes_event(self, watcher, mock_helius, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        mock_helius.get_transaction.return_value = build_raydium_clmm_create_pool_tx()

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_cpmm",
                        "logs": ["Program log: Instruction: CreatePool"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_called_once_with("test_sig_cpmm")
        assert len(events_received) == 1
        event = events_received[0]
        assert isinstance(event, NewRaydiumPoolEvent)
        assert event.mint == "token_mint_key"
        assert event.pool_address == "pool_state_key"
        assert event.pool_program == "raydium_clmm"

    @pytest.mark.asyncio
    async def test_handle_log_message_with_cpmm_initialize_publishes_event(self, watcher, mock_helius, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        mock_helius.get_transaction.return_value = build_raydium_cpmm_initialize_tx()

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_cpmm_init",
                        "logs": ["Program log: Instruction: Initialize"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_called_once_with("test_sig_cpmm_init")
        assert len(events_received) == 1
        event = events_received[0]
        assert isinstance(event, NewRaydiumPoolEvent)
        assert event.mint == "token_mint_key"
        assert event.pool_address == "pool_state_key"
        assert event.pool_program == "raydium_cpmm"

    @pytest.mark.asyncio
    async def test_launchlab_migration_inner_cpmm_instruction_publishes_raydium_pool(
        self, watcher, mock_helius, event_bus
    ):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        watcher._subscription_programs[42] = RAYDIUM_LAUNCHLAB_PROGRAM_ID
        mock_helius.get_transaction.return_value = build_launchlab_cpmm_migration_tx()

        await watcher._handle_log_message(
            {
                "params": {
                    "subscription": 42,
                    "result": {
                        "value": {
                            "signature": "launchlab_migrate_sig",
                            "logs": ["Program log: Instruction: MigrateToCpswap"],
                        }
                    },
                }
            }
        )

        mock_helius.get_transaction.assert_called_once_with("launchlab_migrate_sig")
        assert len(events_received) == 1
        event = events_received[0]
        assert event.mint == "token_mint_key"
        assert event.pool_address == "pool_state_key"
        assert event.pool_program == "raydium_cpmm"

    @pytest.mark.asyncio
    async def test_handle_log_message_skips_failed_clmm_create_pool(self, watcher, mock_helius, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        mock_helius.get_transaction.return_value = build_raydium_clmm_create_pool_tx(
            err={"InstructionError": [0, {"Custom": 1}]}
        )

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "failed_sig_cpmm",
                        "logs": ["Program log: Instruction: CreatePool"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        mock_helius.get_transaction.assert_called_once_with("failed_sig_cpmm")
        assert len(events_received) == 0

    @pytest.mark.asyncio
    async def test_handle_log_message_skips_malformed_clmm_without_retry(self, watcher, mock_helius, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        mock_helius.get_transaction.return_value = build_raydium_clmm_create_pool_tx(
            instruction_accounts=[]
        )

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "retry_sig_cpmm",
                        "logs": ["Program log: Instruction: CreatePool"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        assert len(events_received) == 0
        assert watcher._pending_decodes == {}

    @pytest.mark.asyncio
    async def test_retry_pending_decode_publishes_clmm_pool_after_late_tx_resolution(self, watcher, mock_helius, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("new_raydium_pool", capture_event)
        mock_helius.get_transaction.side_effect = [None, build_raydium_clmm_create_pool_tx()]

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "retry_success_sig_cpmm",
                        "logs": ["Program log: Instruction: CreatePool"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)
        assert "retry_success_sig_cpmm" in watcher._pending_decodes

        with patch("src.watchers.raydium_watcher.time.time", return_value=1000.0):
            await watcher._retry_pending_decodes()

        assert len(events_received) == 1
        event = events_received[0]
        assert isinstance(event, NewRaydiumPoolEvent)
        assert event.mint == "token_mint_key"
        assert event.pool_address == "pool_state_key"
        assert "retry_success_sig_cpmm" not in watcher._pending_decodes

    @pytest.mark.asyncio
    async def test_handle_log_message_missing_signature_skips(self, watcher, mock_helius, event_bus):
        """Test that message without signature skips."""
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("graduation", capture_event)

        msg = {
            "params": {
                "result": {
                    "value": {
                        "logs": ["Program log: initialize2"],
                        # Missing signature
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        # Verify transaction was NOT fetched
        mock_helius.get_transaction.assert_not_called()
        assert len(events_received) == 0

    def test_should_send_heartbeat_false_when_feed_is_recent(self, watcher):
        watcher._last_message_time = 100.0
        watcher._idle_ping_threshold_seconds = 30.0
        with patch("src.watchers.raydium_watcher.time.monotonic", return_value=120.0):
            assert watcher._should_send_heartbeat() is False

    def test_should_send_heartbeat_true_when_feed_is_idle(self, watcher):
        watcher._last_message_time = 100.0
        watcher._idle_ping_threshold_seconds = 30.0
        with patch("src.watchers.raydium_watcher.time.monotonic", return_value=131.0):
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

        with patch("src.watchers.raydium_watcher.time.monotonic", return_value=131.0),             patch("src.watchers.raydium_watcher.asyncio.sleep", AsyncMock(side_effect=fake_sleep)):
            await watcher._run_heartbeat()

        assert mock_ws.send.await_count >= 1
        assert json.loads(mock_ws.send.await_args.args[0]) == {"jsonrpc": "2.0", "method": "ping"}

    @pytest.mark.asyncio
    async def test_handle_log_message_skips_when_nested_payload_is_missing(self, watcher, mock_helius, event_bus):
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("graduation", capture_event)
        event_bus.subscribe("new_raydium_pool", capture_event)

        await watcher._handle_log_message({"params": None})
        await watcher._handle_log_message({"params": {"result": None}})
        await watcher._handle_log_message({"params": {"result": {"value": None}}})

        mock_helius.get_transaction.assert_not_called()
        assert len(events_received) == 0


class TestIsPumpGraduation:
    """Tests for _is_pump_graduation method."""

    def test_is_pump_graduation_true_when_migration_account_present(self, watcher):
        """Test _is_pump_graduation() returns True when PUMP_MIGRATION_ACCOUNT in accounts."""
        account_keys = [
            "key1",
            "key2",
            PUMP_MIGRATION_ACCOUNT,
            "key4",
        ]
        assert watcher._is_pump_graduation(account_keys) is True

    def test_is_pump_graduation_false_when_migration_account_missing(self, watcher):
        """Test _is_pump_graduation() returns False when PUMP_MIGRATION_ACCOUNT not present."""
        account_keys = [
            "key1",
            "key2",
            "key3",  # Not the migration account
            "key4",
        ]
        assert watcher._is_pump_graduation(account_keys) is False


class TestExtractMintFromTx:
    """Tests for _extract_mint_from_tx method."""

    def test_extract_mint_from_tx_returns_correct_mint(self, watcher):
        """Resolve mint from Raydium instruction accounts and exclude quote mint."""
        tx = build_raydium_initialize2_tx()
        instruction_accounts = watcher._extract_raydium_instruction_accounts(tx)
        pool_and_mint = watcher._extract_pool_and_mint(instruction_accounts)
        assert pool_and_mint == ("token_mint_key", "amm_account_key")

    def test_extract_clmm_pool_and_mint_returns_correct_mint(self, watcher):
        tx = build_raydium_clmm_create_pool_tx()
        instruction_accounts = watcher._extract_raydium_instruction_accounts(tx, RAYDIUM_CLMM_PROGRAM_ID)
        pool_and_mint = watcher._extract_pool_and_mint(instruction_accounts, RAYDIUM_CLMM_PROGRAM_ID)
        assert pool_and_mint == ("token_mint_key", "pool_state_key")

    def test_extract_account_keys_includes_loaded_addresses_for_versioned_tx(self, watcher):
        tx = build_raydium_clmm_create_pool_tx(
            account_keys=["creator_key", "amm_config_key"],
            loaded_writable=["pool_state_key", "token_mint_key"],
            loaded_readonly=[WSOL_MINT],
        )

        account_keys = watcher._extract_account_keys(tx)

        assert account_keys == [
            "creator_key",
            "amm_config_key",
            "pool_state_key",
            "token_mint_key",
            WSOL_MINT,
        ]

    def test_extract_clmm_pool_and_mint_handles_usdt_quote(self, watcher):
        tx = build_raydium_clmm_create_pool_tx(
            account_keys=[
                "creator_key",
                "amm_config_key",
                "pool_state_key",
                "token_mint_key",
                "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",
                "token_0_vault",
                "token_1_vault",
                "observation_state",
                "tick_array_bitmap",
                "token_0_program",
                "token_1_program",
                "system_program",
                "rent_sysvar",
            ]
        )
        instruction_accounts = watcher._extract_raydium_instruction_accounts(tx, RAYDIUM_CLMM_PROGRAM_ID)
        pool_and_mint = watcher._extract_pool_and_mint(instruction_accounts, RAYDIUM_CLMM_PROGRAM_ID)
        assert pool_and_mint == ("token_mint_key", "pool_state_key")

    def test_extract_clmm_instruction_accounts_handles_loaded_address_indexes(self, watcher):
        tx = build_raydium_clmm_create_pool_tx(
            account_keys=["creator_key", "amm_config_key"],
            instruction_accounts=[0, 1, 2, 3, 4],
            loaded_writable=["pool_state_key", "token_mint_key"],
            loaded_readonly=[WSOL_MINT],
        )

        instruction_accounts = watcher._extract_raydium_instruction_accounts(tx, RAYDIUM_CLMM_PROGRAM_ID)

        assert instruction_accounts == [
            "creator_key",
            "amm_config_key",
            "pool_state_key",
            "token_mint_key",
            WSOL_MINT,
        ]

    def test_extract_cpmm_pool_and_mint_handles_usd1_quote(self, watcher):
        tx = build_raydium_cpmm_initialize_tx()
        instruction_accounts = watcher._extract_raydium_instruction_accounts(tx, RAYDIUM_CPMM_PROGRAM_ID)
        pool_and_mint = watcher._extract_pool_and_mint(instruction_accounts, RAYDIUM_CPMM_PROGRAM_ID)
        assert pool_and_mint == ("token_mint_key", "pool_state_key")

    def test_extract_mint_from_tx_handles_token_on_coin_side(self, watcher):
        """Choose the non-quote mint regardless of whether it is coin or pc."""
        account_keys = [
            "fee_payer_key",
            "user_token_coin_key",
            "amm_account_key",
            "amm_open_orders_key",
            "lp_mint_key",
            "pool_coin_vault_key",
            "pool_pc_vault_key",
            "target_orders_key",
            "withdraw_queue_key",
            "user_token_pc_key",
            "user_lp_token_key",
            "system_program_key",
            "token_program_key",
            "token_mint_key",
            "rent_program_key",
            "associated_token_program_key",
            "market_program_key",
            "market_account_key",
            USDC_MINT,
            "amm_authority_key",
            "random_key_20",
            "random_key_21",
        ]
        tx = build_raydium_initialize2_tx(account_keys=account_keys)
        instruction_accounts = watcher._extract_raydium_instruction_accounts(tx)
        pool_and_mint = watcher._extract_pool_and_mint(instruction_accounts)
        assert pool_and_mint == ("token_mint_key", "amm_account_key")

    def test_extract_mint_from_tx_returns_none_on_malformed_tx(self, watcher):
        """Instruction-based extraction returns no result on malformed tx."""
        # Test with None
        assert watcher._extract_raydium_instruction_accounts(None) == []

        # Test with empty dict
        assert watcher._extract_raydium_instruction_accounts({}) == []

        # Test with missing accountKeys / instructions
        assert watcher._extract_raydium_instruction_accounts({"transaction": {}}) == []

        # Test with insufficient instruction accounts
        tx = build_raydium_initialize2_tx(
            instruction_accounts=["token_program", "ata_program", "sys_program"]
        )
        assert watcher._extract_pool_and_mint(
            watcher._extract_raydium_instruction_accounts(tx)
        ) is None

    def test_extract_raydium_instruction_accounts_uses_instruction_local_order(self, watcher):
        """Instruction account order should win over raw transaction message order."""
        tx = {
            "transaction": {
                "message": {
                    "accountKeys": [
                        "fee_payer_key",
                        "noise_key_1",
                        "noise_key_2",
                        "token_program_key",
                        "ata_program_key",
                        "system_program_key",
                        "rent_program_key",
                        "amm_account_key",
                        "amm_authority_key",
                        "amm_open_orders_key",
                        "lp_mint_key",
                        "wsol_vault_key",
                        "token_vault_key",
                        "target_orders_key",
                        "amm_config_key",
                        "create_pool_fee_key",
                        "market_program_key",
                        "market_account_key",
                        "user_wallet_key",
                        "user_coin_key",
                        "user_pc_key",
                        "user_lp_key",
                        WSOL_MINT,
                        "token_mint_key",
                    ],
                    "instructions": [
                        {
                            "programId": RAYDIUM_PROGRAM_ID,
                            "accounts": [3, 4, 5, 6, 7, 8, 9, 10, 23, 22, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
                        }
                    ],
                }
            }
        }
        instruction_accounts = watcher._extract_raydium_instruction_accounts(tx)
        assert watcher._extract_pool_and_mint(instruction_accounts) == ("token_mint_key", "amm_account_key")


class TestEventPublishing:
    """Tests for event publishing scenarios."""

    @pytest.mark.asyncio
    async def test_pump_graduation_detected_publishes_graduation_event(self, watcher, mock_helius, event_bus):
        """Test Pump.fun grad detected → publishes GraduationEvent."""
        graduation_events = []
        raydium_events = []

        async def capture_graduation(event):
            graduation_events.append(event)

        async def capture_raydium(event):
            raydium_events.append(event)

        event_bus.subscribe("graduation", capture_graduation)
        event_bus.subscribe("new_raydium_pool", capture_raydium)

        mock_tx = build_raydium_initialize2_tx(include_pump_migration=True)
        mock_helius.get_transaction.return_value = mock_tx

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_pump",
                        "logs": ["Program log: initialize2"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        assert len(graduation_events) == 1
        assert len(raydium_events) == 0
        assert graduation_events[0].mint == "token_mint_key"
        assert graduation_events[0].raydium_pool == "amm_account_key"
        assert graduation_events[0].is_pump_migration is True

    @pytest.mark.asyncio
    async def test_organic_pool_detected_publishes_new_raydium_pool_event(self, watcher, mock_helius, event_bus):
        """Test Organic pool detected → publishes NewRaydiumPoolEvent."""
        graduation_events = []
        raydium_events = []

        async def capture_graduation(event):
            graduation_events.append(event)

        async def capture_raydium(event):
            raydium_events.append(event)

        event_bus.subscribe("graduation", capture_graduation)
        event_bus.subscribe("new_raydium_pool", capture_raydium)

        mock_tx = build_raydium_initialize2_tx()
        mock_helius.get_transaction.return_value = mock_tx

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_organic",
                        "logs": ["Program log: initialize2"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        assert len(graduation_events) == 0
        assert len(raydium_events) == 1
        event = raydium_events[0]
        assert isinstance(event, NewRaydiumPoolEvent)
        assert event.mint == "token_mint_key"
        assert event.creator == "fee_payer_key"
        assert event.pool_address == "amm_account_key"
        assert event.pool_program == "raydium_amm_v4"

    @pytest.mark.asyncio
    async def test_batched_notifications_process_all_items(self, watcher, mock_helius, event_bus):
        """If initialize2 is not the first batched message, it should still be processed."""
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("graduation", capture_event)

        mock_helius.get_transaction.return_value = build_raydium_initialize2_tx(include_pump_migration=True)
        messages = [
            {
                "params": {
                    "result": {
                        "value": {
                            "signature": "swap_sig",
                            "logs": ["Program log: swap"],
                        }
                    }
                }
            },
            {
                "params": {
                    "result": {
                        "value": {
                            "signature": "init_sig",
                            "logs": ["Program log: initialize2"],
                        }
                    }
                }
            },
        ]

        await watcher._handle_log_message(messages)

        mock_helius.get_transaction.assert_called_once_with("init_sig")
        assert len(events_received) == 1


class TestErrorHandling:
    """Tests for error handling."""

    @pytest.mark.asyncio
    async def test_helius_get_transaction_raises_logs_error_no_crash(self, watcher, mock_helius, event_bus):
        """Test helius.get_transaction raises → logs error, no crash."""
        mock_helius.get_transaction.side_effect = Exception("Helius API error")

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_error",
                        "logs": ["Program log: initialize2"],
                    }
                }
            }
        }

        # Should not raise
        await watcher._handle_log_message(msg)

        # Verify the method was called
        mock_helius.get_transaction.assert_called_once()

    @pytest.mark.asyncio
    async def test_missing_mint_skips_event_publication(self, watcher, mock_helius, event_bus):
        """Test Missing mint → skips event publication."""
        events_received = []

        async def capture_event(event):
            events_received.append(event)

        event_bus.subscribe("graduation", capture_event)
        event_bus.subscribe("new_raydium_pool", capture_event)

        mock_tx = {
            "transaction": {
                "message": {
                    "accountKeys": ["key0", "key1"],
                    "instructions": [],
                }
            }
        }
        mock_helius.get_transaction.return_value = mock_tx

        msg = {
            "params": {
                "result": {
                    "value": {
                        "signature": "test_sig_no_mint",
                        "logs": ["Program log: initialize2"],
                    }
                }
            }
        }

        await watcher._handle_log_message(msg)

        # Verify no events were published
        assert len(events_received) == 0


class TestStartStop:
    """Tests for start() and stop() methods."""

    @pytest.mark.asyncio
    async def test_stop_sets_running_false(self, watcher):
        """Test stop() sets _running to False."""
        watcher._running = True
        await watcher.stop()
        assert watcher._running is False
