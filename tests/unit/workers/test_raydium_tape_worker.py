import time
from collections import deque
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.events import NewRaydiumPoolEvent
from src.domain.models import DetectionMode, SourcePlatform, TradeVenue
from src.workers.raydium_tape_worker import RaydiumTapeState, RaydiumTapeTrade, RaydiumTapeWorker


WSOL_MINT = "So11111111111111111111111111111111111111112"


@pytest.mark.asyncio
async def test_on_new_pool_starts_supported_quote_monitor():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = RaydiumTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._subscribe_pool = AsyncMock()
    worker._subscribe_pool_accounts = AsyncMock()

    await worker._on_new_pool(
        NewRaydiumPoolEvent(
            mint="mint1",
            pool_address="pool1",
            creator="creator",
            quote_mint=WSOL_MINT,
            pool_base_token_account="base_vault",
            pool_quote_token_account="quote_vault",
        )
    )

    assert "pool1" in worker._monitors
    assert worker._monitors["pool1"].pool_base_token_account == "base_vault"
    assert worker._monitors["pool1"].pool_quote_token_account == "quote_vault"
    tape_store.upsert_snapshot.assert_awaited_once()
    worker._subscribe_pool.assert_awaited_once_with("pool1")
    worker._subscribe_pool_accounts.assert_awaited_once()


@pytest.mark.asyncio
async def test_apply_swap_transaction_writes_raydium_tape_snapshot():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.publish = AsyncMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = RaydiumTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    state = RaydiumTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint=WSOL_MINT,
        pool_base_token_account="base_vault",
        pool_quote_token_account="quote_vault",
        source_platform=SourcePlatform.RAYDIUM_DIRECT.value,
        trade_venue=TradeVenue.RAYDIUM.value,
        detection_mode=DetectionMode.DIRECT_POOL.value,
        current_quote_reserve=50.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=time.time() + 60.0,
        reserve_stream_expires_at=time.time() + 60.0,
    )

    tx = {
        "blockTime": 1_000,
        "transaction": {
            "message": {
                "accountKeys": [
                    "signer",
                    "pool1",
                    "base_vault",
                    "quote_vault",
                ]
            }
        },
        "meta": {
            "preTokenBalances": [
                {
                    "accountIndex": 2,
                    "mint": "mint1",
                    "owner": "pool1",
                    "uiTokenAmount": {"amount": "1000000000000", "decimals": 6},
                },
                {
                    "accountIndex": 3,
                    "mint": WSOL_MINT,
                    "owner": "pool1",
                    "uiTokenAmount": {"amount": "50000000000", "decimals": 9},
                },
            ],
            "postTokenBalances": [
                {
                    "accountIndex": 2,
                    "mint": "mint1",
                    "owner": "pool1",
                    "uiTokenAmount": {"amount": "900000000000", "decimals": 6},
                },
                {
                    "accountIndex": 3,
                    "mint": WSOL_MINT,
                    "owner": "pool1",
                    "uiTokenAmount": {"amount": "52000000000", "decimals": 9},
                },
            ],
        },
    }

    await worker._apply_swap_transaction(state, "sig1", tx)

    snapshot = tape_store.upsert_snapshot.await_args.args[1]
    assert snapshot["_market_data_source"] == "raydium_tape"
    assert snapshot["liq_usd"] == pytest.approx(10_400.0)
    assert snapshot["volume_m5"] == pytest.approx(200.0)
    assert snapshot["m5_buys"] == 1
    assert snapshot["m5_buyers"] == 1
    assert snapshot["price_usd"] == pytest.approx((52.0 / 900_000.0) * 100.0)


def test_window_metrics_capture_buy_sell_volume_dominance():
    worker = RaydiumTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=MagicMock(),
        event_bus=MagicMock(),
        tape_store=MagicMock(),
    )
    now = time.time()
    trades = deque(
        [
            RaydiumTapeTrade(now - 4, "A", "BUY", 4.0, 400.0, 1.0),
            RaydiumTapeTrade(now - 3, "B", "BUY", 2.0, 200.0, 1.1),
            RaydiumTapeTrade(now - 2, "C", "SELL", 1.0, 100.0, 1.0),
            RaydiumTapeTrade(now - 1, "D", "SELL", 1.0, 50.0, 0.98),
        ]
    )

    metrics = worker._window_metrics(trades, now=now, window_seconds=60.0)

    assert metrics["buy_volume_usd"] == pytest.approx(600.0)
    assert metrics["sell_volume_usd"] == pytest.approx(150.0)
    assert metrics["buy_sell_volume_ratio"] == pytest.approx(4.0)
