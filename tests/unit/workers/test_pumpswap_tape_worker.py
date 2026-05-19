"""Unit tests for PumpSwapTapeWorker."""

import asyncio
import json
import time
from collections import deque
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.events import NewPumpSwapPoolEvent, PumpSwapObservationCompletedEvent
from src.domain.models import DetectionMode, SourcePlatform, TradeVenue, TokenCandidate
from src.services.candidate_store import CandidateRecord, CandidateStatus
from src.services.hotlist_store import HotlistEntry, HotlistStatus
import src.workers.pumpswap_tape_worker as pumpswap_tape_module
from src.workers.pumpswap_tape_worker import TapeTrade, PumpSwapTapeState, PumpSwapTapeWorker


@pytest.mark.asyncio
async def test_connect_and_listen_dispatches_each_received_message(monkeypatch):
    class FakeWebSocket:
        def __init__(self):
            self.recv_count = 0
            self.send = AsyncMock()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def recv(self):
            self.recv_count += 1
            if self.recv_count == 1:
                return json.dumps({"id": 1, "result": 7})
            raise asyncio.CancelledError

    helius = MagicMock()
    state_store = MagicMock()
    event_bus = MagicMock()
    tape_store = MagicMock()
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._subscribe_existing_monitors = AsyncMock()
    worker._handle_ws_message = AsyncMock()
    worker._running = True
    monkeypatch.setattr(pumpswap_tape_module.websockets, "connect", lambda *_, **__: FakeWebSocket())

    with pytest.raises(asyncio.CancelledError):
        await worker._connect_and_listen()

    worker._handle_ws_message.assert_awaited_once_with({"id": 1, "result": 7})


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

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._subscribe_pool = AsyncMock()

    event = NewPumpSwapPoolEvent(
        mint="mint1",
        pool_address="pool1",
        creator="creator",
        quote_mint="So11111111111111111111111111111111111111112",
        initial_sol_reserve=60.0,
        initial_token_reserve=1_000_000.0,
        source_platform=SourcePlatform.PUMPFUN,
        trade_venue=TradeVenue.PUMPSWAP,
        detection_mode=DetectionMode.GRADUATION,
    )

    await worker._on_new_pool(event)

    assert "pool1" in worker._monitors
    tape_store.upsert_snapshot.assert_awaited_once()
    worker._subscribe_pool.assert_awaited_once_with("pool1")


@pytest.mark.asyncio
async def test_on_new_pool_skips_direct_pool_when_tape_disabled():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._subscribe_pool = AsyncMock()

    event = NewPumpSwapPoolEvent(
        mint="mint1",
        pool_address="pool1",
        creator="creator",
        quote_mint="So11111111111111111111111111111111111111112",
        initial_sol_reserve=60.0,
        initial_token_reserve=1_000_000.0,
        source_platform=SourcePlatform.PUMPSWAP_DIRECT,
        trade_venue=TradeVenue.PUMPSWAP,
        detection_mode=DetectionMode.DIRECT_POOL,
    )

    await worker._on_new_pool(event)

    assert worker._monitors == {}
    tape_store.upsert_snapshot.assert_not_awaited()
    worker._subscribe_pool.assert_not_awaited()


@pytest.mark.asyncio
async def test_direct_pool_audit_snapshot_includes_candidate_source_detail():
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    tape_store = MagicMock()
    tape_store.append_direct_pool_audit_snapshot = AsyncMock()
    candidate_store = MagicMock()
    candidate = TokenCandidate(
        mint="mint1",
        source_platform=SourcePlatform.PUMPSWAP_DIRECT,
        trade_venue=TradeVenue.PUMPSWAP,
        detection_mode=DetectionMode.DIRECT_POOL,
        source_detail="direct_pool_creator_controls_lp",
    )
    candidate_store.get = AsyncMock(
        return_value=CandidateRecord(candidate=candidate, status=CandidateStatus.MOMENTUM_TRACKING)
    )

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=state_store,
        event_bus=MagicMock(),
        tape_store=tape_store,
        candidate_store=candidate_store,
        enable_direct_pool_tape=True,
        direct_pool_audit_enabled=True,
    )
    state = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform=str(SourcePlatform.PUMPSWAP_DIRECT),
        trade_venue=str(TradeVenue.PUMPSWAP),
        detection_mode=str(DetectionMode.DIRECT_POOL),
        observed_at=time.time() - 45.0,
    )

    await worker._maybe_append_direct_pool_audit_snapshot(
        state,
        {
            "updated_at": time.time(),
            "liq_usd": 120_000.0,
            "price_usd": 0.00006,
        },
    )

    snapshot = tape_store.append_direct_pool_audit_snapshot.await_args.args[1]
    assert snapshot["source_detail"] == "direct_pool_creator_controls_lp"
    assert state.source_detail == "direct_pool_creator_controls_lp"


@pytest.mark.asyncio
async def test_direct_pool_audit_source_detail_can_downgrade_after_lp_check_resolves():
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    tape_store = MagicMock()
    tape_store.append_direct_pool_audit_snapshot = AsyncMock()
    candidate_store = MagicMock()
    candidate = TokenCandidate(
        mint="mint1",
        source_platform=SourcePlatform.PUMPSWAP_DIRECT,
        trade_venue=TradeVenue.PUMPSWAP,
        detection_mode=DetectionMode.DIRECT_POOL,
        source_detail="direct_pool_creator_controls_lp",
    )
    candidate_store.get = AsyncMock(
        return_value=CandidateRecord(candidate=candidate, status=CandidateStatus.MOMENTUM_TRACKING)
    )

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=state_store,
        event_bus=MagicMock(),
        tape_store=tape_store,
        candidate_store=candidate_store,
        enable_direct_pool_tape=True,
        direct_pool_audit_enabled=True,
    )
    state = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform=str(SourcePlatform.PUMPSWAP_DIRECT),
        trade_venue=str(TradeVenue.PUMPSWAP),
        detection_mode=str(DetectionMode.DIRECT_POOL),
        observed_at=time.time() - 45.0,
        source_detail="direct_pool",
        last_source_detail_refresh_at=time.time() - 30.0,
    )

    await worker._maybe_append_direct_pool_audit_snapshot(
        state,
        {
            "updated_at": time.time(),
            "liq_usd": 120_000.0,
            "price_usd": 0.00006,
        },
    )

    snapshot = tape_store.append_direct_pool_audit_snapshot.await_args.args[1]
    assert snapshot["source_detail"] == "direct_pool_creator_controls_lp"
    assert state.source_detail == "direct_pool_creator_controls_lp"


@pytest.mark.asyncio
async def test_account_notifications_use_mint_to_orient_swapped_pool_accounts():
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=state_store,
        event_bus=MagicMock(),
        tape_store=tape_store,
    )
    state = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        current_quote_reserve=10.0,
        current_token_reserve=1_000_000.0,
        reserve_stream_expires_at=time.time() + 60.0,
    )
    worker._monitors["pool1"] = state
    worker._account_subscription_to_target[1] = ("pool1", True)
    worker._account_subscription_to_target[2] = ("pool1", False)

    await worker._handle_account_notification(
        {
            "method": "accountNotification",
            "params": {
                "subscription": 1,
                "result": {
                    "value": {
                        "data": {
                            "parsed": {
                                "info": {
                                    "mint": "mint1",
                                    "tokenAmount": {"uiAmount": 900_000.0},
                                }
                            }
                        }
                    }
                },
            },
        }
    )
    await worker._handle_account_notification(
        {
            "method": "accountNotification",
            "params": {
                "subscription": 2,
                "result": {
                    "value": {
                        "data": {
                            "parsed": {
                                "info": {
                                    "mint": "So11111111111111111111111111111111111111112",
                                    "tokenAmount": {"uiAmount": 12.0},
                                }
                            }
                        }
                    }
                },
            },
        }
    )

    assert state.current_token_reserve == pytest.approx(900_000.0)
    assert state.current_quote_reserve == pytest.approx(12.0)
    latest_snapshot = tape_store.upsert_snapshot.await_args.args[1]
    assert latest_snapshot["liq_usd"] == pytest.approx(2_400.0)
    assert latest_snapshot["price_usd"] == pytest.approx(12.0 / 900_000.0 * 100.0)


@pytest.mark.asyncio
async def test_seed_existing_monitors_from_candidate_and_hotlist():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()
    candidate_store = MagicMock()
    hotlist_store = MagicMock()

    candidate_store.get_by_status = AsyncMock(
        side_effect=[
            [
                CandidateRecord(
                    candidate=TokenCandidate(
                        mint="cand-mint",
                        pool_address="cand-pool",
                        source_platform=SourcePlatform.PUMPFUN,
                        trade_venue=TradeVenue.PUMPSWAP,
                        detection_mode=DetectionMode.GRADUATION,
                        initial_pool_sol_reserve=60.0,
                        initial_token_reserve=1_000_000.0,
                    ),
                    status=CandidateStatus.HARD_FILTERED,
                )
            ],
            [],
            [],
        ]
    )
    hotlist_store.get_all_monitoring = AsyncMock(
        return_value=[
            HotlistEntry(
                mint="hot-mint",
                source="pump_grad",
                t_added=time.time(),
                pool_address="hot-pool",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.GRADUATION,
                status=HotlistStatus.ACTIVE,
                pool_base_reserve_raw=2_000_000_000_000,
                pool_quote_reserve_raw=80_000_000_000,
            )
        ]
    )
    hotlist_store.get_all_active = AsyncMock(return_value=[])

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
        candidate_store=candidate_store,
        hotlist_store=hotlist_store,
    )
    worker._subscribe_pool = AsyncMock()

    await worker._seed_existing_monitors()

    assert "cand-pool" in worker._monitors
    assert "hot-pool" in worker._monitors
    assert worker._monitors["cand-pool"].quote_mint == "So11111111111111111111111111111111111111112"
    assert worker._monitors["hot-pool"].quote_mint == "So11111111111111111111111111111111111111112"
    assert tape_store.upsert_snapshot.await_count == 2


@pytest.mark.asyncio
async def test_seed_existing_monitors_skips_stale_entries():
    now = time.time()
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()
    candidate_store = MagicMock()
    hotlist_store = MagicMock()

    candidate_store.get_by_status = AsyncMock(
        side_effect=[
            [
                CandidateRecord(
                    candidate=TokenCandidate(
                        mint="old-cand",
                        pool_address="old-cand-pool",
                        detected_at=now - 600.0,
                        source_platform=SourcePlatform.PUMPFUN,
                        trade_venue=TradeVenue.PUMPSWAP,
                        detection_mode=DetectionMode.GRADUATION,
                        initial_pool_sol_reserve=60.0,
                        initial_token_reserve=1_000_000.0,
                    ),
                    status=CandidateStatus.HARD_FILTERED,
                )
            ],
            [],
            [],
        ]
    )
    hotlist_store.get_all_monitoring = AsyncMock(
        return_value=[
            HotlistEntry(
                mint="old-hot",
                source="pump_grad",
                t_added=now - 900.0,
                pool_address="old-hot-pool",
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.GRADUATION,
                status=HotlistStatus.ACTIVE,
                pool_base_reserve_raw=2_000_000_000_000,
                pool_quote_reserve_raw=80_000_000,
            )
        ]
    )
    hotlist_store.get_all_active = AsyncMock(return_value=[])

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
        candidate_store=candidate_store,
        hotlist_store=hotlist_store,
        seed_candidate_max_age_seconds=180.0,
        seed_hotlist_max_age_seconds=300.0,
    )
    worker._subscribe_pool = AsyncMock()

    await worker._seed_existing_monitors()

    assert worker._monitors == {}
    tape_store.upsert_snapshot.assert_not_awaited()
    worker._subscribe_pool.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_ws_message_skips_transaction_when_stream_window_expired():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._get_transaction_with_retry = AsyncMock()
    worker._subscription_to_pool[7] = "pool1"
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        current_quote_reserve=60.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=time.time() - 1.0,
    )

    await worker._handle_ws_message(
        {
            "method": "logsNotification",
            "params": {
                "subscription": 7,
                "result": {
                    "value": {
                        "signature": "sig1",
                    }
                },
            },
        }
    )

    worker._get_transaction_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_ws_message_skips_transaction_when_fetch_cap_reached():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
        max_transaction_fetches_per_monitor=2,
    )
    worker._get_transaction_with_retry = AsyncMock()
    worker._subscription_to_pool[7] = "pool1"
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        current_quote_reserve=60.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=time.time() + 10.0,
        transaction_fetches_used=2,
    )

    await worker._handle_ws_message(
        {
            "method": "logsNotification",
            "params": {
                "subscription": 7,
                "result": {
                    "value": {
                        "signature": "sig1",
                    }
                },
            },
        }
    )

    worker._get_transaction_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_direct_pool_uses_its_own_higher_fetch_cap():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
        max_transaction_fetches_per_monitor=2,
        direct_pool_max_transaction_fetches_per_monitor=5,
        direct_pool_initial_dense_transaction_fetches=5,
        direct_pool_dense_fetch_window_seconds=0.0,
    )
    worker._get_transaction_with_retry = AsyncMock(return_value={})
    worker._subscription_to_pool[7] = "pool1"
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpswap_direct",
        trade_venue="pumpswap",
        detection_mode="direct_pool",
        current_quote_reserve=60.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=time.time() + 10.0,
        transaction_fetches_used=2,
    )

    await worker._handle_ws_message(
        {
            "method": "logsNotification",
            "params": {
                "subscription": 7,
                "result": {
                    "value": {
                        "signature": "sig1",
                    }
                },
            },
        }
    )

    worker._get_transaction_with_retry.assert_awaited_once()


@pytest.mark.asyncio
async def test_direct_pool_rate_limits_fetches_after_dense_phase():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
        direct_pool_dense_fetch_window_seconds=0.0,
        direct_pool_initial_dense_transaction_fetches=2,
        direct_pool_sample_min_fetch_interval_seconds=5.0,
    )
    worker._get_transaction_with_retry = AsyncMock()
    worker._subscription_to_pool[7] = "pool1"
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpswap_direct",
        trade_venue="pumpswap",
        detection_mode="direct_pool",
        current_quote_reserve=60.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=time.time() + 10.0,
        transaction_fetches_used=2,
        last_transaction_fetch_at=time.time(),
    )

    await worker._handle_ws_message(
        {
            "method": "logsNotification",
            "params": {
                "subscription": 7,
                "result": {
                    "value": {
                        "signature": "sig1",
                    }
                },
            },
        }
    )

    worker._get_transaction_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_direct_pool_keeps_dense_fetch_when_state_is_promising():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
        direct_pool_dense_fetch_window_seconds=0.0,
        direct_pool_initial_dense_transaction_fetches=2,
        direct_pool_sample_min_fetch_interval_seconds=30.0,
    )
    worker._get_transaction_with_retry = AsyncMock(return_value={})
    worker._subscription_to_pool[7] = "pool1"
    now = time.time()
    state = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpswap_direct",
        trade_venue="pumpswap",
        detection_mode="direct_pool",
        current_quote_reserve=60.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=now + 10.0,
        transaction_fetches_used=50,
        last_transaction_fetch_at=now,
    )
    state.trades = deque(
        [
            TapeTrade(now - 30 + i, f"buyer{i}", "BUY", 1.0, 200.0, 1.0 + i * 0.01)
            for i in range(80)
        ]
    )
    worker._monitors["pool1"] = state

    await worker._handle_ws_message(
        {
            "method": "logsNotification",
            "params": {
                "subscription": 7,
                "result": {
                    "value": {
                        "signature": "sig1",
                    }
                },
            },
        }
    )

    worker._get_transaction_with_retry.assert_awaited_once()


@pytest.mark.asyncio
async def test_handle_ws_message_detects_remove_and_stops_monitors():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    event_bus.publish = AsyncMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()
    tape_store.delete_snapshot = AsyncMock()
    candidate_store = MagicMock()
    candidate_store.get = AsyncMock(
        return_value=CandidateRecord(
            candidate=TokenCandidate(mint="mint1"),
            status=CandidateStatus.DETECTED,
        )
    )
    candidate_store.update_status = AsyncMock()
    hotlist_store = MagicMock()
    hotlist_store.get = AsyncMock(
        return_value=HotlistEntry(
            mint="mint1",
            source="direct_pumpswap",
            t_added=time.time(),
            status=HotlistStatus.ACTIVE,
            source_platform=SourcePlatform.PUMPSWAP_DIRECT,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.DIRECT_POOL,
        )
    )
    hotlist_store.evict_removed_pool = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
        candidate_store=candidate_store,
        hotlist_store=hotlist_store,
    )
    worker._unsubscribe_pool = AsyncMock()
    worker._subscription_to_pool[7] = "pool1"
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpswap_direct",
        trade_venue="pumpswap",
        detection_mode="direct_pool",
        stream_expires_at=time.time() + 10.0,
    )

    await worker._handle_ws_message(
        {
            "method": "logsNotification",
            "params": {
                "subscription": 7,
                "result": {
                    "value": {
                        "signature": "sig-remove",
                        "logs": ["Program log: Instruction: Remove"],
                    }
                },
            },
        }
    )

    assert "pool1" not in worker._monitors
    worker._unsubscribe_pool.assert_awaited_once_with("pool1")
    tape_store.delete_snapshot.assert_awaited_once_with("mint1")
    candidate_store.update_status.assert_awaited_once()
    hotlist_store.evict_removed_pool.assert_awaited_once_with(
        "mint1",
        pool_address="pool1",
        signature="sig-remove",
    )
    event_bus.publish.assert_awaited_once()
    args, _ = event_bus.publish.await_args
    assert args[0] == "pumpswap_pool_removed"
    assert args[1].mint == "mint1"


@pytest.mark.asyncio
async def test_account_notification_updates_reserves_without_transaction_fetch():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._get_transaction_with_retry = AsyncMock()
    worker._account_subscription_to_target[11] = ("pool1", True)
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        pool_base_token_account="base_acc",
        pool_quote_token_account="quote_acc",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        current_quote_reserve=60.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=time.time() + 10.0,
        reserve_stream_expires_at=time.time() + 10.0,
    )

    await worker._handle_ws_message(
        {
            "method": "accountNotification",
            "params": {
                "subscription": 11,
                "result": {
                    "value": {
                        "data": {
                            "parsed": {
                                "info": {
                                    "tokenAmount": {
                                        "amount": "65000000000",
                                        "decimals": 9,
                                    }
                                }
                            }
                        }
                    }
                },
            },
        }
    )

    assert worker._monitors["pool1"].current_quote_reserve == pytest.approx(65.0)
    worker._get_transaction_with_retry.assert_not_awaited()
    tape_store.upsert_snapshot.assert_awaited()


@pytest.mark.asyncio
async def test_observation_complete_keeps_graduation_monitor_active():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._unsubscribe_logs = AsyncMock()
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        pool_base_token_account="base_acc",
        pool_quote_token_account="quote_acc",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        current_quote_reserve=60.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=time.time() + 10.0,
        reserve_stream_expires_at=time.time() + 30.0,
    )

    await worker._on_observation_completed(
        PumpSwapObservationCompletedEvent(
            mint="mint1",
            pool_address="pool1",
            trade_count=5,
            classification="developing_breakout",
        )
    )

    assert worker._monitors["pool1"].stream_expires_at > time.time()
    worker._unsubscribe_logs.assert_not_awaited()


@pytest.mark.asyncio
async def test_observation_complete_keeps_graduation_logs_active_for_tradeable_window():
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=state_store,
        event_bus=MagicMock(),
        tape_store=MagicMock(),
    )
    worker._unsubscribe_logs = AsyncMock()
    stream_expires_at = time.time() + 600.0
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        pool_base_token_account="base_acc",
        pool_quote_token_account="quote_acc",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        current_quote_reserve=60.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=stream_expires_at,
        reserve_stream_expires_at=time.time() + 600.0,
    )

    await worker._on_observation_completed(
        PumpSwapObservationCompletedEvent(
            mint="mint1",
            pool_address="pool1",
            trade_count=5,
            classification="developing_breakout",
        )
    )

    assert worker._monitors["pool1"].stream_expires_at == pytest.approx(stream_expires_at)
    worker._unsubscribe_logs.assert_not_awaited()


@pytest.mark.asyncio
async def test_observation_complete_keeps_direct_pool_logs_active():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._unsubscribe_logs = AsyncMock()
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        detection_mode="direct_pool",
        stream_expires_at=time.time() + 120.0,
    )

    await worker._on_observation_completed(
        PumpSwapObservationCompletedEvent(
            mint="mint1",
            pool_address="pool1",
            trade_count=0,
            classification="thin_initial_activity",
        )
    )

    worker._unsubscribe_logs.assert_not_awaited()
    assert worker._monitors["pool1"].stream_expires_at > time.time()


def test_graduation_uses_longer_default_stream_windows():
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=MagicMock(),
        event_bus=MagicMock(),
        tape_store=MagicMock(),
    )

    assert worker._stream_window_seconds("graduation") >= 900.0
    assert worker._reserve_stream_window_seconds("graduation") >= 900.0


def test_graduation_sampling_keeps_logs_after_dense_fetch_phase():
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=MagicMock(),
        event_bus=MagicMock(),
        tape_store=MagicMock(),
        max_transaction_fetches_per_monitor=500,
        graduation_initial_dense_transaction_fetches=40,
        graduation_sample_min_fetch_interval_seconds=3.0,
    )
    state = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        stream_expires_at=time.time() + 600.0,
        transaction_fetches_used=40,
        last_transaction_fetch_at=time.time(),
    )

    should_fetch, stop_logs = worker._should_fetch_transaction(state)

    assert should_fetch is False
    assert stop_logs is False


def test_graduation_sampling_fetches_after_sample_interval():
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=MagicMock(),
        event_bus=MagicMock(),
        tape_store=MagicMock(),
        max_transaction_fetches_per_monitor=500,
        graduation_initial_dense_transaction_fetches=40,
        graduation_sample_min_fetch_interval_seconds=3.0,
    )
    state = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpfun",
        trade_venue="pumpswap",
        detection_mode="graduation",
        stream_expires_at=time.time() + 600.0,
        transaction_fetches_used=40,
        last_transaction_fetch_at=time.time() - 4.0,
    )

    should_fetch, stop_logs = worker._should_fetch_transaction(state)

    assert should_fetch is True
    assert stop_logs is False


@pytest.mark.asyncio
async def test_expire_monitors_keeps_direct_pool_alive_after_reserve_stream_expires():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._unsubscribe_pool = AsyncMock()
    worker._unsubscribe_account = AsyncMock()
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        pool_base_token_account="base_acc",
        pool_quote_token_account="quote_acc",
        detection_mode="direct_pool",
        last_update_at=time.time(),
        stream_expires_at=time.time() + 120.0,
        reserve_stream_expires_at=time.time() - 1.0,
        lease_expires_at=time.time() + 300.0,
    )

    await worker._expire_monitors()

    assert "pool1" in worker._monitors
    worker._unsubscribe_pool.assert_not_awaited()
    assert worker._unsubscribe_account.await_count == 2


@pytest.mark.asyncio
async def test_expire_monitors_removes_monitor_when_logs_and_reserve_streams_expire():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
    )
    worker._unsubscribe_pool = AsyncMock()
    worker._unsubscribe_account = AsyncMock()
    worker._monitors["pool1"] = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        pool_base_token_account="base_acc",
        pool_quote_token_account="quote_acc",
        detection_mode="graduation",
        last_update_at=time.time(),
        stream_expires_at=time.time() - 1.0,
        reserve_stream_expires_at=time.time() - 1.0,
        lease_expires_at=time.time() + 300.0,
    )

    await worker._expire_monitors()

    assert "pool1" not in worker._monitors
    worker._unsubscribe_pool.assert_awaited_once_with("pool1")


@pytest.mark.asyncio
async def test_direct_pool_uses_longer_reserve_stream_window():
    helius = MagicMock()
    state_store = MagicMock()
    state_store.get_sol_price = AsyncMock(return_value={"usd": 100.0})
    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.unsubscribe = MagicMock()
    tape_store = MagicMock()
    tape_store.upsert_snapshot = AsyncMock()

    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=helius,
        state_store=state_store,
        event_bus=event_bus,
        tape_store=tape_store,
        direct_pool_live_stream_window_seconds=900.0,
        direct_pool_reserve_stream_window_seconds=900.0,
        reserve_stream_window_seconds=45.0,
    )
    before = time.time()

    await worker._ensure_monitor(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        source_platform="pumpswap_direct",
        trade_venue="pumpswap",
        detection_mode="direct_pool",
        initial_quote_reserve=60.0,
        initial_token_reserve=1_000_000.0,
        observed_at=before,
        lease_seconds=900.0,
        pool_base_token_account="base_acc",
        pool_quote_token_account="quote_acc",
    )

    state = worker._monitors["pool1"]
    assert state.stream_expires_at >= before + 899.0
    assert state.reserve_stream_expires_at >= before + 899.0


def test_window_metrics_capture_signer_churn():
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=MagicMock(),
        event_bus=MagicMock(),
        tape_store=MagicMock(),
    )
    now = time.time()
    trades = deque(
        [
            TapeTrade(now - 4, "A", "BUY", 1.0, 100.0, 1.0),
            TapeTrade(now - 3, "A", "SELL", 1.0, 100.0, 1.0),
            TapeTrade(now - 2, "B", "BUY", 1.0, 100.0, 1.1),
            TapeTrade(now - 1, "C", "BUY", 1.0, 100.0, 1.2),
        ]
    )

    metrics = worker._window_metrics(trades, now=now, window_seconds=60.0)

    assert metrics["unique_trader_count"] == 3
    assert metrics["two_sided_signer_ratio"] > 0.3
    assert metrics["same_signer_flip_ratio"] > 0.0
    assert metrics["top_signer_trade_share"] >= 0.5


def test_should_fetch_transaction_respects_worker_global_throttle():
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=MagicMock(),
        event_bus=MagicMock(),
        tape_store=MagicMock(),
        transaction_global_min_interval_seconds=2.0,
    )
    state = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
    )
    worker._last_transaction_fetch_at = time.time()

    assert worker._should_fetch_transaction(state) == (False, False)


@pytest.mark.asyncio
async def test_logs_activity_survives_transaction_global_throttle():
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=MagicMock(),
        event_bus=MagicMock(),
        tape_store=MagicMock(),
        transaction_global_min_interval_seconds=2.0,
    )
    now = time.time()
    state = PumpSwapTapeState(
        mint="mint1",
        pool_address="pool1",
        quote_mint="So11111111111111111111111111111111111111112",
        current_quote_reserve=10.0,
        current_token_reserve=1_000_000.0,
        stream_expires_at=now + 60.0,
    )
    worker._monitors["pool1"] = state
    worker._subscription_to_pool[7] = "pool1"
    worker._last_transaction_fetch_at = now

    await worker._handle_ws_message(
        {
            "method": "logsNotification",
            "params": {
                "subscription": 7,
                "result": {
                    "value": {
                        "signature": "sig1",
                        "logs": ["Program log: Instruction: Buy"],
                    }
                },
            },
        }
    )

    snapshot = worker._build_snapshot(state, quote_price_usd=100.0)
    assert snapshot["log_event_count_m5"] == 1
    assert snapshot["log_buy_count_m5"] == 1
    assert snapshot["m5_buys"] == 0
    assert snapshot["decoded_trade_count_m5"] == 0
    assert snapshot["tape_decode_coverage_ratio"] == 0.0
    assert snapshot["tape_coverage_quality"] == "log_only"


def test_window_metrics_capture_buy_sell_volume_dominance():
    worker = PumpSwapTapeWorker(
        wss_url="ws://example",
        helius=MagicMock(),
        state_store=MagicMock(),
        event_bus=MagicMock(),
        tape_store=MagicMock(),
    )
    now = time.time()
    trades = deque(
        [
            TapeTrade(now - 4, "A", "BUY", 4.0, 400.0, 1.0),
            TapeTrade(now - 3, "B", "BUY", 2.0, 200.0, 1.1),
            TapeTrade(now - 2, "C", "SELL", 1.0, 100.0, 1.0),
            TapeTrade(now - 1, "D", "SELL", 1.0, 50.0, 0.98),
        ]
    )

    metrics = worker._window_metrics(trades, now=now, window_seconds=60.0)

    assert metrics["buy_volume_usd"] == pytest.approx(600.0)
    assert metrics["sell_volume_usd"] == pytest.approx(150.0)
    assert metrics["buy_sell_volume_ratio"] == pytest.approx(4.0)
