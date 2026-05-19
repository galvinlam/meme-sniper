"""
meme-hunter — Application Entrypoint

Wires all components and manages lifecycle.
Graceful shutdown on SIGINT/SIGTERM.
"""
import asyncio
import os
import signal
import structlog

from src.config.manager import ConfigManager, ConfigError
from src.infrastructure.valkey_client import ValkeyClient
from src.infrastructure.dexscreener_client import DexScreenerClient
from src.infrastructure.geckoterminal_client import GeckoTerminalClient
from src.infrastructure.helius_client import HeliusClient
from src.infrastructure.rotating_solana_rpc_client import RotatingSolanaRpcClient
from src.infrastructure.pumpportal_client import PumpPortalClient
from src.services.pubsub import EventBus
from src.services.pre_watchlist_store import PreWatchlistStore
from src.services.watchlist_store import WatchlistStore
from src.services.hotlist_store import HotlistStore
from src.services.candidate_store import CandidateStore
from src.services.activity_store import ActivityStore
from src.services.pumpswap_tape_store import PumpSwapTapeStore
from src.services.raydium_tape_store import RaydiumTapeStore
from src.watchers.pumpportal_watcher import PumpPortalWatcher
from src.watchers.pumpswap_watcher import PumpSwapWatcher
from src.watchers.raydium_watcher import RaydiumWatcher
from src.workers.candidate_ingest_worker import CandidateIngestWorker
from src.workers.candidate_hard_filter_worker import CandidateHardFilterWorker
from src.workers.candidate_quality_worker import CandidateQualityWorker
from src.workers.candidate_momentum_worker import CandidateMomentumWorker
from src.workers.candidate_signal_worker import CandidateSignalWorker
from src.workers.pumpswap_migration_observer_worker import PumpSwapMigrationObserverWorker
from src.workers.pumpswap_tape_worker import PumpSwapTapeWorker
from src.workers.raydium_tape_worker import RaydiumTapeWorker
from src.workers.aggressive_spike_worker import AggressiveSpikeWorker
from src.workers.pre_watchlist_worker import PreWatchlistWorker
from src.workers.watchlist_momentum_worker import WatchlistMomentumWorker
from src.workers.hotlist_momentum_worker import HotlistMomentumWorker
from src.workers.signaled_tracking_worker import SignaledTrackingWorker
from src.workers.graduation_router import GraduationRouter
from src.workers.signal_publisher import SignalPublisher
from src.workers.aggressive_spike_signal_publisher import AggressiveSpikeSignalPublisher
from src.workers.signal_update_publisher import SignalUpdatePublisher
from src.workers.engine_status_worker import EngineStatusWorker
from src.workers.health_worker import HealthWorker
from src.workers.sol_price_worker import SolPriceWorker
from src.infrastructure.yahoo_client import YahooClient
from src.state.store import StateStore
from src.services.ledger import Ledger
from src.services.market_snapshot_service import MarketSnapshotService
from src.services.signal_quality_store import SignalQualityStore
from src.utils.health import HealthMonitor
from src.workers.signal_quality_worker import SignalQualityWorker

logger = structlog.get_logger(__name__)

BOT_ID = os.environ.get("BOT_ID", "SE")
COMPONENT_STOP_TIMEOUT_SECONDS = 5.0
TASK_SHUTDOWN_TIMEOUT_SECONDS = 10.0

BOOTSTRAP_DEFAULTS = {
    "pumpswap_direct_force_disabled": "true",
    "enable_pumpswap_direct_audit_retention": "true",
    "enable_pumpswap_direct_evaluation": "false",
    "enable_pumpswap_direct_trading": "false",
    "enable_pumpswap_direct_signal_emission": "false",
    "pumpswap_direct_audit_window_seconds": "900.0",
    "candidate_momentum_direct_pool_scalp_audit_min_age_seconds_pumpswap": "25.0",
    "candidate_momentum_direct_pool_scalp_audit_min_liq_usd_pumpswap": "70000.0",
    "candidate_momentum_direct_pool_scalp_audit_min_total_trades_pumpswap": "18",
    "candidate_momentum_direct_pool_scalp_audit_min_m5_buys_pumpswap": "6",
    "candidate_momentum_direct_pool_scalp_audit_min_m5_buyers_pumpswap": "6",
    "candidate_momentum_direct_pool_scalp_audit_min_unique_traders_pumpswap": "6",
    "candidate_momentum_direct_pool_scalp_audit_min_buy_pressure_ratio_pumpswap": "0.80",
    "candidate_momentum_direct_pool_scalp_audit_min_buy_volume_share_pumpswap": "0.72",
    "candidate_momentum_direct_pool_scalp_audit_min_buy_sell_volume_ratio_pumpswap": "2.0",
    "candidate_momentum_direct_pool_scalp_audit_min_tape_volume_m5_usd_pumpswap": "25.0",
    "candidate_momentum_direct_pool_scalp_audit_min_price_change_m1_pumpswap": "5.0",
    "candidate_momentum_direct_pool_scalp_audit_min_price_change_m5_pumpswap": "0.0",
    "enable_transaction_rpc": "false",
    "transaction_rpc_http": "",
    "transaction_rpc_max_attempts": "2",
    "transaction_rpc_retry_backoff_seconds": "0.5",
    "transaction_missing_cache_ttl_seconds": "0.75",
    "pumpswap_tape_transaction_global_min_interval_seconds": "1.0",
    "pumpswap_tape_transaction_rate_limit_cooldown_seconds": "30.0",
}


async def _resolve_solana_wss_url(cfg: ConfigManager) -> str:
    configured = (await cfg.get("solana_wss_url") or "").strip()
    if configured:
        return configured
    return "wss://api.mainnet-beta.solana.com"


async def _resolve_transaction_rpc_http(cfg: ConfigManager) -> tuple[bool, str, str]:
    """Resolve the non-Helius transaction fallback RPC.

    Legacy config uses Triton-specific names. Keep that fallback so live
    deployments continue working, but prefer provider-neutral config.
    """
    transaction_rpc_enabled = await cfg.get_bool("enable_transaction_rpc", default=False)
    transaction_rpc_http = (await cfg.get("transaction_rpc_http") or "").strip()
    if transaction_rpc_enabled and transaction_rpc_http:
        return True, transaction_rpc_http, "transaction_rpc_http"

    legacy_triton_enabled = await cfg.get_bool("enable_triton_rpc", default=False)
    legacy_triton_http = (await cfg.get("triton_rpc_http") or "").strip()
    if legacy_triton_enabled and legacy_triton_http:
        return True, legacy_triton_http, "triton_rpc_http"

    return False, "", ""


class Application:
    """
    Orchestrates full application lifecycle.

    Startup order:
    1. Valkey connect
    2. ConfigManager load + bootstrap defaults (write-on-miss)
    3. Instantiate all clients and stores
    4. Instantiate watchers and workers
    5. Start GraduationRouter (subscribes to events)
    6. Start background tasks: watchers + workers
    7. Log "application_ready"
    8. Wait for shutdown signal (SIGINT / SIGTERM)

    Shutdown order (reverse):
    1. Signal workers/watchers to stop
    2. Cancel background tasks
    3. Close clients
    4. Log "application_stopped"
    """

    def __init__(self):
        self._tasks: list[asyncio.Task] = []
        self._valkey: ValkeyClient | None = None
        self._rpc: RotatingSolanaRpcClient | None = None
        self._dex: DexScreenerClient | None = None
        self._gecko: GeckoTerminalClient | None = None
        self._helius: HeliusClient | None = None
        self._cfg: ConfigManager | None = None
        # Workers / watchers that need explicit stop()
        self._stoppable = []

    async def run(self) -> None:
        """Main entry point. Sets up signal handlers, runs until shutdown."""
        loop = asyncio.get_running_loop()
        shutdown_event = asyncio.Event()

        def _handle(sig):
            logger.info("shutdown_signal_received", signal=sig.name)
            shutdown_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _handle, sig)

        try:
            await self._startup()
            logger.info("application_ready", bot_id=BOT_ID)
            await shutdown_event.wait()
        except ConfigError as e:
            logger.error("application_config_error", error=str(e))
            raise SystemExit(1)
        except Exception as e:
            logger.error("application_startup_failed", error=str(e))
            raise
        finally:
            await self._shutdown()

    async def _startup(self) -> None:
        # 1. Health monitor (created first — passed into all clients)
        health_monitor = HealthMonitor()

        # 2. Valkey
        self._valkey = ValkeyClient()
        await self._valkey.connect()

        # 3. ConfigManager
        self._cfg = ConfigManager(self._valkey.client, bot_id=BOT_ID)

        # Bootstrap safe defaults (write-on-miss — never clobbers live overrides)
        bootstrap_defaults = {
            "enable_transaction_rpc": "false",
            "transaction_rpc_http": "",
            "transaction_rpc_max_attempts": "2",
            "transaction_rpc_retry_backoff_seconds": "0.5",
            "transaction_missing_cache_ttl_seconds": "0.75",
            "enable_triton_rpc": "false",
            "triton_rpc_http": "",   # Set in Valkey/env to enable Helius fallback
            "helius_rpm": "240",
            "helius_burst": "30",
            "helius_rate_limit_cooldown_seconds": "60.0",
            "solana_wss_url": "",    # Central Solana WSS endpoint (optional if derivable from Helius key)
            "enable_pumpswap_direct_audit_retention": "true",
            "enable_pumpswap_direct_pool_tape": "false",
            "enable_pumpportal": "false",
            "enable_mint_watch_pipeline": "false",
            "use_watchlist_context": "false",
            "raydium_subscribe_clmm": "true",
            "raydium_subscribe_launchlab": "true",
            "pre_watchlist_liq_gate_usd": "3000.0",
            "watchlist_max_size": "800",
            "watchlist_ttl_seconds": "21600",
            "watchlist_momentum_interval_seconds": "30",
            "candidate_max_size": "2000",
            "candidate_ttl_seconds": "21600",
            "candidate_hard_filter_interval_seconds": "15",
            "candidate_quality_interval_seconds": "20",
            "candidate_momentum_interval_seconds": "5",
            "candidate_min_liq_usd_pumpswap": "10000.0",
            "candidate_min_liq_usd_raydium": "12000.0",
            "candidate_grace_min_liq_usd_pumpswap": "2000.0",
            "candidate_grace_window_seconds_pumpswap": "120.0",
            "candidate_grace_min_liq_usd_raydium": "4000.0",
            "candidate_grace_window_seconds_raydium": "120.0",
            "candidate_min_initial_pool_sol_reserve_pumpswap": "60.0",
            "candidate_migration_observation_min_seconds_pumpswap": "5.0",
            "candidate_migration_observation_max_seconds_pumpswap": "15.0",
            "candidate_migration_observation_direct_pool_min_seconds_pumpswap": "5.0",
            "candidate_migration_observation_direct_pool_max_seconds_pumpswap": "15.0",
            "candidate_migration_observation_min_swaps_pumpswap": "5",
            "candidate_migration_observation_max_swaps_pumpswap": "20",
            "candidate_migration_observation_immediate_dump_sell_ratio_pumpswap": "0.15",
            "candidate_migration_observation_large_buy_ratio_first_3_pumpswap": "0.10",
            "pumpswap_migration_observer_transaction_max_attempts": "24",
            "pumpswap_migration_observer_transaction_retry_backoff_seconds": "5.0",
            "pumpswap_migration_observer_pending_initial_reserve_max_wait_seconds": "180.0",
            "pumpswap_tape_snapshot_ttl_seconds": "14400",
            "pumpswap_tape_snapshot_max_age_seconds": "300.0",
            "pumpswap_direct_pool_tape_snapshot_max_age_seconds": "180.0",
            "pumpswap_tape_max_monitor_age_seconds": "7200.0",
            "pumpswap_tape_inactive_timeout_seconds": "900.0",
            "pumpswap_tape_live_stream_window_seconds": "900.0",
            "pumpswap_tape_reserve_stream_window_seconds": "900.0",
            "pumpswap_tape_seed_hotlist_max_age_seconds": "900.0",
            "pumpswap_tape_max_transaction_fetches_per_monitor": "500",
            "pumpswap_tape_graduation_initial_dense_transaction_fetches": "40",
            "pumpswap_tape_graduation_sample_min_fetch_interval_seconds": "3.0",
            "pumpswap_tape_direct_pool_live_stream_window_seconds": "900.0",
            "pumpswap_tape_direct_pool_reserve_stream_window_seconds": "900.0",
            "pumpswap_tape_direct_pool_max_transaction_fetches_per_monitor": "5000",
            "pumpswap_tape_direct_pool_dense_fetch_window_seconds": "90.0",
            "pumpswap_tape_direct_pool_initial_dense_transaction_fetches": "40",
            "pumpswap_tape_direct_pool_sample_min_fetch_interval_seconds": "3.0",
            "pumpswap_tape_direct_pool_promote_dense_min_volume_m5_usd": "10000.0",
            "pumpswap_tape_direct_pool_promote_dense_min_m5_buys": "70",
            "pumpswap_tape_direct_pool_promote_dense_min_m5_buyers": "35",
            "pumpswap_tape_direct_pool_promote_dense_min_buy_pressure_ratio": "0.64",
            "pumpswap_tape_transaction_global_min_interval_seconds": "1.0",
            "pumpswap_tape_transaction_rate_limit_cooldown_seconds": "30.0",
            "pumpswap_direct_audit_window_seconds": "900.0",
            "pumpswap_direct_audit_sample_interval_seconds": "2.0",
            "candidate_momentum_threshold_pumpswap": "70.0",
            "candidate_momentum_threshold_raydium": "65.0",
            "candidate_momentum_min_trades_pumpswap": "12",
            "candidate_momentum_min_trades_raydium": "10",
            "candidate_momentum_volume_norm_pumpswap": "12000.0",
            "candidate_momentum_volume_norm_raydium": "20000.0",
            "candidate_momentum_liq_norm_pumpswap": "20000.0",
            "candidate_momentum_liq_norm_raydium": "35000.0",
            "candidate_momentum_fresh_migration_window_seconds_pumpswap": "300.0",
            "candidate_momentum_breakout_min_score_pumpswap": "78.0",
            "candidate_momentum_breakout_min_observation_score_pumpswap": "0.50",
            "candidate_momentum_breakout_min_m5_buys_pumpswap": "45",
            "candidate_momentum_breakout_min_m5_buyers_pumpswap": "30",
            "candidate_momentum_breakout_min_buy_pressure_ratio_pumpswap": "0.60",
            "candidate_momentum_breakout_min_buyer_breadth_ratio_pumpswap": "0.34",
            "candidate_momentum_breakout_min_volume_acceleration_pumpswap": "0.75",
            "candidate_momentum_breakout_max_price_change_m5_pumpswap": "30.0",
            "candidate_momentum_direct_pool_max_two_sided_signer_ratio_pumpswap": "0.35",
            "candidate_momentum_direct_pool_max_same_signer_flip_ratio_pumpswap": "0.18",
            "candidate_momentum_direct_pool_max_top_signer_trade_share_pumpswap": "0.30",
            "candidate_momentum_direct_pool_active_tracking_max_age_seconds_pumpswap": "90.0",
            "candidate_momentum_blowoff_watch_min_price_change_m5_pumpswap": "25.0",
            "candidate_momentum_blowoff_recovery_min_score_pumpswap": "76.0",
            "candidate_momentum_blowoff_recovery_min_buy_pressure_ratio_pumpswap": "0.62",
            "candidate_momentum_blowoff_recovery_min_buyer_breadth_ratio_pumpswap": "0.38",
            "candidate_momentum_blowoff_recovery_min_volume_acceleration_pumpswap": "0.75",
            "candidate_momentum_low_cadence_refresh_seconds_pumpswap": "180.0",
            "candidate_momentum_low_cadence_min_liq_usd_pumpswap": "15000.0",
            "candidate_momentum_low_cadence_min_initial_pool_sol_reserve_pumpswap": "35.0",
            "candidate_momentum_low_cadence_min_score_pumpswap": "12.0",
            "candidate_momentum_low_cadence_min_buy_pressure_ratio_pumpswap": "0.52",
            "candidate_momentum_low_cadence_min_m5_buys_pumpswap": "20",
            "candidate_momentum_low_cadence_min_volume_m5_usd_pumpswap": "5000.0",
            "candidate_momentum_low_cadence_min_price_change_m5_pumpswap": "-12.0",
            "candidate_momentum_active_tracking_max_age_seconds_pumpswap": "3600.0",
            "candidate_momentum_active_tracking_min_score_pumpswap": "45.0",
            "candidate_momentum_active_tracking_min_price_change_m5_pumpswap": "10.0",
            "candidate_momentum_stale_tracking_max_age_seconds_pumpswap": "5400.0",
            "candidate_momentum_stale_tracking_max_score_pumpswap": "35.0",
            "candidate_momentum_stale_tracking_max_price_change_m5_pumpswap": "8.0",
            "candidate_signal_interval_seconds": "2",
            "candidate_signal_threshold_pumpswap": "82.0",
            "candidate_signal_threshold_pumpswap_direct": "84.0",
            "candidate_signal_threshold_pumpswap_breakout": "82.0",
            "candidate_signal_threshold_raydium": "78.0",
            "candidate_signal_threshold_raydium_direct": "82.0",
            "candidate_signal_min_age_seconds_pumpswap_direct": "25.0",
            "candidate_signal_min_age_seconds_pumpswap_direct_pending": "180.0",
            "candidate_signal_min_age_seconds_raydium_direct": "90.0",
            "enable_raydium_direct_signal_emission": "true",
            "aggressive_spike_enabled": "false",
            "aggressive_spike_trigger_after_seconds": "90",
            "aggressive_spike_max_watch_seconds": "300",
            "aggressive_spike_below_open_skip_after_seconds": "60",
            "aggressive_spike_price_run_multiple": "1.40",
            "aggressive_spike_min_buy_pressure_ratio": "0.55",
            "aggressive_spike_min_unique_buyers": "15",
            "aggressive_spike_max_single_sell_pct": "0.12",
            "aggressive_spike_max_mc_to_liq": "25.0",
            "aggressive_spike_momentum_60s_ratio": "1.02",
            "aggressive_spike_position_size_pct": "0.25",
            "aggressive_spike_stop_loss_pct": "0.25",
            "aggressive_spike_tp1_pct": "0.10",
            "aggressive_spike_trailing_stop_pct": "0.08",
            "aggressive_spike_max_hold_seconds": "900",
            "aggressive_spike_transaction_max_attempts": "3",
            "aggressive_spike_transaction_retry_backoff_seconds": "2.0",
            "aggressive_spike_reconnect_delay_seconds": "5.0",
            "aggressive_spike_heartbeat_interval_seconds": "20.0",
            "aggressive_spike_idle_ping_threshold_seconds": "30.0",
            "aggressive_spike_enabled_quote_mints": "So11111111111111111111111111111111111111112",
            "aggressive_spike_signal_channel": "SE:aggressive_spike_signals",
            "aggressive_spike_min_sol_price_age_seconds": "120.0",
            "aggressive_spike_skip_on_missing_sol_price": "true",
            "hotlist_market_cache_max_age_seconds": "45",
            "hotlist_stale_market_data_expiry_seconds": "1800",
            "hotlist_direct_pool_stale_market_data_expiry_seconds": "300",
            "pumpswap_direct_pending_recheck_interval_seconds": "20.0",
            "pumpswap_direct_pending_timeout_seconds": "180.0",
            "token_authority_recheck_attempts": "5",
            "token_authority_recheck_delay_seconds": "2.0",
            "signal_quality_interval_seconds": "300",
            "signal_quality_latest_snapshot_max_age_seconds": "120",
            "signaled_tracking_interval_seconds": "60",
            "signaled_tracking_ttl_seconds": "4500",
            "signaled_tracking_slow_runner_ttl_seconds": "10800",
            "signaled_tracking_min_liq_usd": "5000.0",
            "signaled_tracking_max_inactive_cycles": "3",
            "hotlist_max_size": "100",
            "hotlist_ttl_seconds": "7200",
            "hotlist_momentum_interval_seconds": "12",
            "hotlist_signal_threshold": "75.0",
            "hotlist_signal_min_liq_usd": "20000.0",
            "hotlist_signal_min_m5_buys": "10",
            "hotlist_signal_min_m5_buyers": "8",
            "hotlist_signal_min_volume_m5_usd": "1000.0",
            "hotlist_signal_min_m5_buys_no_context": "12",
            "hotlist_signal_min_m5_buyers_no_context": "8",
            "hotlist_signal_min_volume_m5_usd_no_context": "1500.0",
            "hotlist_signal_min_cycles_no_context_pumpswap": "4",
            "hotlist_dead_flow_min_cycles": "6",
            "hotlist_dead_flow_max_price_change_m5": "1.5",
            "hotlist_dead_flow_max_price_change_m15": "5.0",
            "hotlist_dead_flow_max_volume_m5_over_liq_ratio": "0.10",
            "hotlist_dead_flow_max_volume_m15_over_liq_ratio": "0.40",
            "hotlist_dead_flow_max_volume_acceleration": "0.85",
            "hotlist_dead_flow_max_maturity_delta": "0.0",
            "hotlist_m1_volume_cliff_collapse_ratio": "0.10",
            "hotlist_m1_volume_cliff_persistence_buckets": "2",
            "hotlist_m1_volume_cliff_lookback_buckets": "3",
            "hotlist_m1_volume_cliff_min_peak_volume_usd": "8000.0",
            "hotlist_no_context_persistence_min_signal_cycles": "6",
            "hotlist_no_context_persistence_min_maturity_score": "60.0",
            "hotlist_direct_pool_min_liq_usd": "20000.0",
            "hotlist_direct_pool_min_persistence_cycles": "2",
            "hotlist_direct_pool_min_buyer_breadth_ratio": "0.30",
            "hotlist_direct_pool_min_volume_m15_over_m5_ratio": "1.0",
            "hotlist_direct_pool_min_volume_m5_usd": "10000.0",
            "hotlist_direct_pool_min_volume_m15_usd": "30000.0",
            "hotlist_direct_pool_min_m5_buys": "70",
            "hotlist_direct_pool_min_m5_buyers": "35",
            "hotlist_direct_pool_min_buy_pressure_ratio": "0.64",
            "hotlist_direct_pool_min_momentum_score": "60.0",
            "hotlist_direct_pool_min_volume_acceleration": "0.85",
            "hotlist_direct_pool_grind_min_volume_m5_usd": "6000.0",
            "hotlist_direct_pool_grind_min_volume_m15_usd": "30000.0",
            "hotlist_direct_pool_grind_min_m5_buys": "50",
            "hotlist_direct_pool_grind_min_m5_buyers": "30",
            "hotlist_direct_pool_grind_min_buy_pressure_ratio": "0.68",
            "hotlist_direct_pool_grind_min_buyer_breadth_ratio": "0.34",
            "hotlist_direct_pool_grind_min_momentum_score": "55.0",
            "hotlist_direct_pool_grind_min_volume_acceleration": "0.55",
            "hotlist_direct_pool_grind_max_negative_price_change_m5": "-2.0",
            "hotlist_direct_pool_max_two_sided_signer_ratio": "0.35",
            "hotlist_direct_pool_max_same_signer_flip_ratio": "0.18",
            "hotlist_direct_pool_max_top_signer_trade_share": "0.30",
            "hotlist_raydium_direct_min_age_seconds": "300.0",
            "hotlist_raydium_direct_max_age_seconds": "0.0",
            "hotlist_raydium_direct_min_liq_usd": "60000.0",
            "hotlist_raydium_direct_min_maturity_score": "55.0",
            "hotlist_raydium_direct_min_persistence_cycles": "4",
            "hotlist_raydium_direct_min_buyer_breadth_ratio": "0.28",
            "hotlist_raydium_direct_min_volume_m15_over_m5_ratio": "2.2",
            "hotlist_raydium_direct_max_volume_m15_over_m5_ratio": "8.0",
            "hotlist_raydium_direct_min_volume_confirmation_usd": "60000.0",
            "hotlist_raydium_direct_min_m5_buys": "45",
            "hotlist_raydium_direct_min_m5_buyers": "35",
            "hotlist_raydium_direct_min_m5_total_trades": "90",
            "hotlist_raydium_direct_min_buy_pressure_ratio": "0.50",
            "hotlist_raydium_direct_min_momentum_score": "42.0",
            "hotlist_raydium_direct_min_volume_acceleration": "0.0",
            "hotlist_raydium_direct_min_price_change_m5": "0.5",
            "hotlist_raydium_direct_min_price_change_m15": "0.0",
            "hotlist_raydium_direct_max_price_change_m15": "25.0",
            "hotlist_raydium_direct_max_price_change_m5_share_of_m15": "0.35",
            "hotlist_raydium_direct_max_price_change_m5": "12.0",
            "hotlist_raydium_direct_steady_climb_window_seconds": "600.0",
            "hotlist_raydium_direct_steady_climb_max_negative_price_change_m1": "-1.0",
            "hotlist_direct_pool_sellability_max_failures": "3",
            "hotlist_direct_pool_sellability_min_base_raw": "1",
            "hotlist_grad_bootstrap_bonus": "7.0",
            "hotlist_max_cycles": "240",
            "hotlist_dormant_cold_after_seconds": "900.0",
            "hotlist_pumpswap_grad_min_watch_seconds": "900",
            "hotlist_pumpswap_grad_early_spike_max_age_seconds": "1800",
            "hotlist_pumpswap_grad_max_cycles": "360",
            "hotlist_raydium_direct_screening_max_cycles": "90",
            "hotlist_pumpswap_grad_reactivation_min_conviction": "40.0",
            "hotlist_pumpswap_grad_reactivation_min_maturity_score": "45.0",
            "hotlist_pumpswap_grad_reactivation_min_volume_m15_usd": "15000.0",
            "hotlist_pumpswap_grad_reactivation_min_buyer_breadth_ratio": "0.35",
            "hotlist_pumpswap_grad_reactivation_min_maturity_delta": "4.0",
            "hotlist_pumpswap_grad_zero_liq_warmup_seconds": "300.0",
            "hotlist_tradeability_min_liq_usd": "10000.0",
            "hotlist_tradeability_min_volume_m5_usd": "10000.0",
            "hotlist_tradeability_min_m5_buyers": "35",
            "hotlist_tradeability_min_buy_pressure_ratio": "0.58",
            "hotlist_tradeability_min_buyer_breadth_ratio": "0.28",
            "hotlist_tradeability_floor_min_score": "68.0",
            "hotlist_tradeability_floor_max_score": "80.0",
            "hotlist_tradeability_floor_min_price_change_m5": "4.0",
            "hotlist_tradeability_floor_max_price_change_m5": "35.0",
            "hotlist_tradeability_floor_maturity_ceiling": "55.0",
            "hotlist_tradeability_floor_eligibility_min_buy_pressure_ratio": "0.70",
            "hotlist_tradeability_floor_eligibility_min_volume_acceleration": "0.9",
            "hotlist_tradeability_floor_eligibility_min_maturity_delta": "3.0",
            "hotlist_tradeability_floor_max_uplift": "0.0",
            "hotlist_mature_tradeability_floor": "0.0",
            "hotlist_signal_current_tape_min_momentum_score": "45.0",
            "hotlist_signal_current_tape_min_structure_score": "55.0",
            "hotlist_premium_current_tape_min_momentum_score": "52.0",
            "hotlist_premium_current_tape_min_structure_score": "60.0",
            "hotlist_broad_continuation_signal_threshold": "74.0",
            "hotlist_broad_continuation_min_momentum_score": "60.0",
            "hotlist_broad_continuation_min_volume_acceleration": "0.90",
            "hotlist_broad_continuation_min_buy_pressure_ratio": "0.68",
            "hotlist_broad_continuation_min_buyer_breadth_ratio": "0.60",
            "hotlist_broad_sponsorship_signal_threshold": "68.0",
            "hotlist_broad_sponsorship_min_momentum_score": "60.0",
            "hotlist_broad_sponsorship_min_volume_acceleration": "0.50",
            "hotlist_broad_sponsorship_min_buy_pressure_ratio": "0.76",
            "hotlist_broad_sponsorship_min_buyer_breadth_ratio": "0.66",
            "hotlist_broad_sponsorship_min_maturity_score": "52.0",
            "hotlist_broad_sponsorship_min_volume_m15_usd": "60000.0",
            "hotlist_broad_sponsorship_max_negative_price_change_m5": "-2.5",
            "hotlist_broad_sponsorship_bonus_max": "8.0",
            "hotlist_early_breakout_min_conviction": "72.0",
            "hotlist_early_breakout_min_shadow_breakout_score": "78.0",
            "hotlist_early_breakout_min_momentum_score": "68.0",
            "hotlist_early_breakout_min_buy_pressure_ratio": "0.82",
            "hotlist_early_breakout_min_buyer_breadth_ratio": "0.70",
            "hotlist_early_breakout_min_maturity_score": "65.0",
            "hotlist_early_breakout_max_price_change_m5": "20.0",
            "hotlist_momentum_signal_min_momentum_score": "55.0",
            "hotlist_momentum_signal_min_volume_acceleration": "0.75",
            "hotlist_momentum_signal_min_buy_pressure_ratio": "0.62",
            "hotlist_momentum_signal_min_buyer_breadth_ratio": "0.45",
            "hotlist_momentum_signal_min_maturity_score": "45.0",
            "hotlist_momentum_signal_min_maturity_delta": "0.0",
            "hotlist_standard_continuation_max_price_change_m5_for_late_entry": "25.0",
            "hotlist_ascending_m1_volume_min_step_ratio": "0.10",
            "hotlist_ascending_m1_volume_min_volume_m5_usd": "8000.0",
            "hotlist_ascending_m1_volume_min_m5_buys": "90",
            "hotlist_ascending_m1_volume_min_m5_buyers": "75",
            "hotlist_ascending_m1_volume_min_buy_pressure_ratio": "0.60",
            "hotlist_ascending_m1_volume_min_buyer_breadth_ratio": "0.45",
            "hotlist_ascending_m1_volume_max_price_change_m5": "30.0",
            "hotlist_ascending_m1_volume_fast_track_conviction_gap": "2.0",
            "hotlist_late_continuation_min_buy_pressure_ratio": "0.60",
            "hotlist_late_continuation_min_buyer_breadth_ratio": "0.46",
            "hotlist_late_continuation_min_maturity_delta": "0.0",
            "hotlist_arming_tradeability_min_score": "70.0",
            "hotlist_arming_conviction_min": "62.0",
            "hotlist_arming_refresh_slots": "12",
            "conviction_w_liq": "10.0",
            "conviction_w_buy": "30.0",
            "conviction_w_buyer_breadth": "25.0",
            "conviction_w_vol": "30.0",
            "conviction_w_boost": "5.0",
            "conviction_liq_threshold": "100000.0",
            "conviction_buyer_breadth_target": "0.30",
            "conviction_churn_penalty_max": "20.0",
            "conviction_no_context_w_liq": "20.0",
            "conviction_no_context_w_buy": "20.0",
            "conviction_no_context_w_buyer_breadth": "30.0",
            "conviction_no_context_w_vol": "30.0",
            "conviction_no_context_quality_bonus": "5.0",
            "conviction_no_context_quality_min_liq_usd": "40000.0",
            "conviction_no_context_quality_min_volume_m5_usd": "20000.0",
            "conviction_no_context_quality_min_m5_buyers": "75",
            "conviction_no_context_quality_min_buyer_breadth": "0.35",
            "conviction_no_context_blowoff_penalty_max": "15.0",
            "conviction_no_context_blowoff_price_change_m5": "500.0",
            "conviction_no_context_blowoff_buy_pressure_max": "0.70",
            "conviction_no_context_blowoff_buyer_breadth_max": "0.65",
            "conviction_no_context_persistence_threshold": "70.0",
            "conviction_no_context_persistence_cycles": "2",
            "organic_min_lp_burn_pct": "0.90",
            **BOOTSTRAP_DEFAULTS,
        }
        await self._cfg.bootstrap(bootstrap_defaults)
        await self._log_runtime_config_drift(
            defaults=bootstrap_defaults,
            keys=[
                "candidate_signal_min_age_seconds_pumpswap_direct",
                "hotlist_direct_pool_min_volume_m15_usd",
                "hotlist_direct_pool_grind_min_volume_m15_usd",
                "hotlist_direct_pool_min_liq_usd",
                "candidate_momentum_direct_pool_scalp_audit_min_age_seconds_pumpswap",
            ],
        )

        # 4. Required config — abend if missing
        helius_rpc_http = await self._cfg.require("helius_rpc_http")
        solana_wss_url = await _resolve_solana_wss_url(self._cfg)

        transaction_rpc_enabled, transaction_rpc_http, transaction_rpc_source = (
            await _resolve_transaction_rpc_http(self._cfg)
        )
        if transaction_rpc_enabled:
            logger.info("transaction_rpc_enabled", source=transaction_rpc_source)
        else:
            logger.info("transaction_rpc_disabled")
        pumpportal_enabled = await self._cfg.get_bool("enable_pumpportal", default=False)
        mint_watch_pipeline_enabled = await self._cfg.get_bool("enable_mint_watch_pipeline", default=False)
        pumpportal_subscribe_new_tokens = await self._cfg.get_bool(
            "pumpportal_subscribe_new_tokens",
            default=(pumpportal_enabled and mint_watch_pipeline_enabled),
        )
        use_watchlist_context = await self._cfg.get_bool("use_watchlist_context", default=False)
        raydium_subscribe_clmm = await self._cfg.get_bool("raydium_subscribe_clmm", default=True)
        raydium_subscribe_launchlab = await self._cfg.get_bool(
            "raydium_subscribe_launchlab",
            default=True,
        )
        enable_pumpswap_direct_evaluation = await self._cfg.get_bool(
            "enable_pumpswap_direct_evaluation",
            default=True,
        )
        enable_pumpswap_direct_trading = await self._cfg.get_bool(
            "enable_pumpswap_direct_trading",
            default=False,
        )
        enable_pumpswap_direct_signal_emission = await self._cfg.get_bool(
            "enable_pumpswap_direct_signal_emission",
            default=False,
        )
        enable_pumpswap_direct_audit_retention = await self._cfg.get_bool(
            "enable_pumpswap_direct_audit_retention",
            default=True,
        )
        if await self._cfg.get_bool("pumpswap_direct_force_disabled", default=True):
            enable_pumpswap_direct_evaluation = bool(enable_pumpswap_direct_audit_retention)
            enable_pumpswap_direct_trading = False
            enable_pumpswap_direct_signal_emission = False
        elif enable_pumpswap_direct_audit_retention:
            enable_pumpswap_direct_evaluation = True
        enable_raydium_direct_signal_emission = await self._cfg.get_bool(
            "enable_raydium_direct_signal_emission",
            default=True,
        )
        gecko_signal_proxy_url = await self._cfg.get("geckoterminal_signal_proxy_url")
        if not gecko_signal_proxy_url:
            gecko_signal_proxy_url = await self._cfg.get("geckoterminal_proxy_url")

        # 5. Clients
        self._dex = DexScreenerClient(config=self._cfg, health_monitor=health_monitor)
        self._gecko = GeckoTerminalClient(
            config=self._cfg,
            proxy_url=gecko_signal_proxy_url,
            client_name="geckoterminal",
            health_monitor=health_monitor,
        )
        helius = HeliusClient(
            config_manager=self._cfg,
            rpm=await self._cfg.get_int("helius_rpm", default=240),
            burst=await self._cfg.get_int("helius_burst", default=30),
            triton_rpc_http=(
                transaction_rpc_http
                if transaction_rpc_enabled and transaction_rpc_source == "triton_rpc_http"
                else ""
            ),
            triton_enabled=transaction_rpc_enabled and transaction_rpc_source == "triton_rpc_http",
            transaction_rpc_http=transaction_rpc_http,
            transaction_rpc_enabled=transaction_rpc_enabled,
            transaction_triton_max_attempts=await self._cfg.get_int(
                "transaction_rpc_max_attempts",
                default=2,
            ),
            transaction_triton_retry_backoff_seconds=await self._cfg.get_float(
                "transaction_rpc_retry_backoff_seconds",
                default=0.5,
            ),
            missing_transaction_cache_ttl_seconds=await self._cfg.get_float(
                "transaction_missing_cache_ttl_seconds",
                default=0.75,
            ),
            health_monitor=health_monitor,
            helius_rate_limit_cooldown_seconds=await self._cfg.get_float(
                "helius_rate_limit_cooldown_seconds",
                default=60.0,
            ),
        )
        self._helius = helius
        self._rpc = RotatingSolanaRpcClient(helius, endpoint_uri=helius_rpc_http)
        pumpportal_client = None
        if pumpportal_enabled:
            pumpportal_client = PumpPortalClient(config_manager=self._cfg, health_monitor=health_monitor)

        # 6. Event bus
        event_bus = EventBus()

        # 7. Stores
        pre_watchlist_store = PreWatchlistStore(self._valkey)
        watchlist_store = WatchlistStore(
            self._valkey,
            max_size=await self._cfg.get_int("watchlist_max_size", default=800),
            ttl_seconds=await self._cfg.get_int("watchlist_ttl_seconds", default=21600),
        )
        candidate_store = CandidateStore(
            self._valkey,
            max_size=await self._cfg.get_int("candidate_max_size", default=2000),
            ttl_seconds=await self._cfg.get_int("candidate_ttl_seconds", default=21600),
        )
        activity_store = ActivityStore(self._valkey)
        signal_quality_store = SignalQualityStore(self._valkey)
        hotlist_store = HotlistStore(
            self._valkey,
            max_size=await self._cfg.get_int("hotlist_max_size", default=100),
            ttl_seconds=await self._cfg.get_int("hotlist_ttl_seconds", default=3600),
        )

        # 8. Watchers
        pumpportal_watcher = None
        if pumpportal_client is not None:
            pumpportal_watcher = PumpPortalWatcher(
                client=pumpportal_client,
                event_bus=event_bus,
                activity_store=activity_store,
                subscribe_new_tokens=pumpportal_subscribe_new_tokens,
                subscribe_migrations=True,
            )
        pumpswap_watcher = PumpSwapWatcher(
            wss_url=solana_wss_url,
            helius=helius,
            event_bus=event_bus,
            health_monitor=health_monitor,
            activity_store=activity_store,
        )
        raydium_watcher = RaydiumWatcher(
            wss_url=solana_wss_url,
            rpc=self._rpc,
            helius=helius,
            event_bus=event_bus,
            health_monitor=health_monitor,
            activity_store=activity_store,
            subscribe_clmm=raydium_subscribe_clmm,
            subscribe_launchlab=raydium_subscribe_launchlab,
        )

        # 9. Workers
        candidate_ingest_worker = CandidateIngestWorker(
            event_bus=event_bus,
            candidate_store=candidate_store,
            activity_store=activity_store,
        )
        candidate_hard_filter_worker = CandidateHardFilterWorker(
            candidate_store=candidate_store,
            valkey=self._valkey,
            interval_seconds=float(
                await self._cfg.get_int("candidate_hard_filter_interval_seconds", default=15)
            ),
            min_liq_usd_pumpswap=await self._cfg.get_float("candidate_min_liq_usd_pumpswap", default=10_000.0),
            min_liq_usd_raydium=await self._cfg.get_float("candidate_min_liq_usd_raydium", default=12_000.0),
            grace_min_liq_usd_pumpswap=await self._cfg.get_float("candidate_grace_min_liq_usd_pumpswap", default=2_000.0),
            grace_window_seconds_pumpswap=await self._cfg.get_float("candidate_grace_window_seconds_pumpswap", default=120.0),
            grace_min_liq_usd_raydium=await self._cfg.get_float("candidate_grace_min_liq_usd_raydium", default=4_000.0),
            grace_window_seconds_raydium=await self._cfg.get_float("candidate_grace_window_seconds_raydium", default=120.0),
            min_initial_pool_sol_reserve_pumpswap=await self._cfg.get_float(
                "candidate_min_initial_pool_sol_reserve_pumpswap",
                default=60.0,
            ),
            migration_observation_max_wait_seconds_pumpswap=(
                await self._cfg.get_float(
                    "candidate_migration_observation_direct_pool_max_seconds_pumpswap",
                    default=15.0,
                )
            ) + 4.0,
        )
        pumpswap_migration_observer_worker = PumpSwapMigrationObserverWorker(
            wss_url=solana_wss_url,
            helius=helius,
            event_bus=event_bus,
            candidate_store=candidate_store,
            min_initial_sol_reserve=await self._cfg.get_float(
                "candidate_min_initial_pool_sol_reserve_pumpswap",
                default=60.0,
            ),
            min_observation_seconds=await self._cfg.get_float(
                "candidate_migration_observation_min_seconds_pumpswap",
                default=5.0,
            ),
            max_observation_seconds=await self._cfg.get_float(
                "candidate_migration_observation_max_seconds_pumpswap",
                default=15.0,
            ),
            direct_pool_min_observation_seconds=await self._cfg.get_float(
                "candidate_migration_observation_direct_pool_min_seconds_pumpswap",
                default=5.0,
            ),
            direct_pool_max_observation_seconds=await self._cfg.get_float(
                "candidate_migration_observation_direct_pool_max_seconds_pumpswap",
                default=15.0,
            ),
            min_swaps=await self._cfg.get_int(
                "candidate_migration_observation_min_swaps_pumpswap",
                default=5,
            ),
            max_swaps=await self._cfg.get_int(
                "candidate_migration_observation_max_swaps_pumpswap",
                default=20,
            ),
            immediate_dump_sell_ratio_first_10=await self._cfg.get_float(
                "candidate_migration_observation_immediate_dump_sell_ratio_pumpswap",
                default=0.15,
            ),
            large_buy_ratio_first_3=await self._cfg.get_float(
                "candidate_migration_observation_large_buy_ratio_first_3_pumpswap",
                default=0.10,
            ),
            transaction_max_attempts=await self._cfg.get_int(
                "pumpswap_migration_observer_transaction_max_attempts",
                default=24,
            ),
            transaction_retry_backoff_seconds=await self._cfg.get_float(
                "pumpswap_migration_observer_transaction_retry_backoff_seconds",
                default=5.0,
            ),
            pending_initial_reserve_max_wait_seconds=await self._cfg.get_float(
                "pumpswap_migration_observer_pending_initial_reserve_max_wait_seconds",
                default=180.0,
            ),
        )
        candidate_quality_worker = CandidateQualityWorker(
            candidate_store=candidate_store,
            interval_seconds=float(
                await self._cfg.get_int("candidate_quality_interval_seconds", default=20)
            ),
        )
        state_store = StateStore(self._valkey)
        pumpswap_tape_store = PumpSwapTapeStore(
            self._valkey,
            ttl_seconds=await self._cfg.get_int("pumpswap_tape_snapshot_ttl_seconds", default=14400),
        )
        raydium_tape_store = RaydiumTapeStore(
            self._valkey,
            ttl_seconds=await self._cfg.get_int("raydium_tape_snapshot_ttl_seconds", default=14400),
        )
        market_snapshot_service = MarketSnapshotService(
            gecko_client=self._gecko,
            dex_client=self._dex,
            tape_store=pumpswap_tape_store,
            raydium_tape_store=raydium_tape_store,
            cache_ttl_seconds=await self._cfg.get_float(
                "market_snapshot_service_cache_ttl_seconds",
                default=10.0,
            ),
            refresh_interval_seconds=await self._cfg.get_float(
                "market_snapshot_service_refresh_interval_seconds",
                default=5.0,
            ),
            gecko_high_priority_cap=await self._cfg.get_int(
                "market_snapshot_service_gecko_high_priority_cap",
                default=4,
            ),
            gecko_medium_priority_cap=await self._cfg.get_int(
                "market_snapshot_service_gecko_medium_priority_cap",
                default=1,
            ),
            gecko_rate_limit_cooldown_seconds=await self._cfg.get_float(
                "market_snapshot_service_gecko_rate_limit_cooldown_seconds",
                default=90.0,
            ),
        )
        pumpswap_tape_worker = PumpSwapTapeWorker(
            wss_url=solana_wss_url,
            helius=helius,
            state_store=state_store,
            event_bus=event_bus,
            tape_store=pumpswap_tape_store,
            candidate_store=candidate_store,
            hotlist_store=hotlist_store,
            max_monitor_age_seconds=await self._cfg.get_float("pumpswap_tape_max_monitor_age_seconds", default=7200.0),
            inactive_timeout_seconds=await self._cfg.get_float("pumpswap_tape_inactive_timeout_seconds", default=900.0),
            live_stream_window_seconds=await self._cfg.get_float("pumpswap_tape_live_stream_window_seconds", default=900.0),
            direct_pool_live_stream_window_seconds=await self._cfg.get_float(
                "pumpswap_tape_direct_pool_live_stream_window_seconds",
                default=900.0,
            ),
            direct_pool_reserve_stream_window_seconds=await self._cfg.get_float(
                "pumpswap_tape_direct_pool_reserve_stream_window_seconds",
                default=900.0,
            ),
            reserve_stream_window_seconds=await self._cfg.get_float("pumpswap_tape_reserve_stream_window_seconds", default=900.0),
            seed_candidate_max_age_seconds=await self._cfg.get_float("pumpswap_tape_seed_candidate_max_age_seconds", default=30.0),
            seed_hotlist_max_age_seconds=await self._cfg.get_float("pumpswap_tape_seed_hotlist_max_age_seconds", default=900.0),
            max_transaction_fetches_per_monitor=await self._cfg.get_int("pumpswap_tape_max_transaction_fetches_per_monitor", default=500),
            graduation_initial_dense_transaction_fetches=await self._cfg.get_int(
                "pumpswap_tape_graduation_initial_dense_transaction_fetches",
                default=40,
            ),
            graduation_sample_min_fetch_interval_seconds=await self._cfg.get_float(
                "pumpswap_tape_graduation_sample_min_fetch_interval_seconds",
                default=3.0,
            ),
            direct_pool_max_transaction_fetches_per_monitor=await self._cfg.get_int(
                "pumpswap_tape_direct_pool_max_transaction_fetches_per_monitor",
                default=5000,
            ),
            direct_pool_dense_fetch_window_seconds=await self._cfg.get_float(
                "pumpswap_tape_direct_pool_dense_fetch_window_seconds",
                default=90.0,
            ),
            direct_pool_initial_dense_transaction_fetches=await self._cfg.get_int(
                "pumpswap_tape_direct_pool_initial_dense_transaction_fetches",
                default=40,
            ),
            direct_pool_sample_min_fetch_interval_seconds=await self._cfg.get_float(
                "pumpswap_tape_direct_pool_sample_min_fetch_interval_seconds",
                default=3.0,
            ),
            direct_pool_promote_dense_min_volume_m5_usd=await self._cfg.get_float(
                "pumpswap_tape_direct_pool_promote_dense_min_volume_m5_usd",
                default=10_000.0,
            ),
            direct_pool_promote_dense_min_m5_buys=await self._cfg.get_int(
                "pumpswap_tape_direct_pool_promote_dense_min_m5_buys",
                default=70,
            ),
            direct_pool_promote_dense_min_m5_buyers=await self._cfg.get_int(
                "pumpswap_tape_direct_pool_promote_dense_min_m5_buyers",
                default=35,
            ),
            direct_pool_promote_dense_min_buy_pressure_ratio=await self._cfg.get_float(
                "pumpswap_tape_direct_pool_promote_dense_min_buy_pressure_ratio",
                default=0.64,
            ),
            transaction_global_min_interval_seconds=await self._cfg.get_float(
                "pumpswap_tape_transaction_global_min_interval_seconds",
                default=1.0,
            ),
            transaction_rate_limit_cooldown_seconds=await self._cfg.get_float(
                "pumpswap_tape_transaction_rate_limit_cooldown_seconds",
                default=30.0,
            ),
            enable_direct_pool_tape=await self._cfg.get_bool(
                "enable_pumpswap_direct_pool_tape",
                default=False,
            ) or enable_pumpswap_direct_audit_retention,
            direct_pool_audit_enabled=enable_pumpswap_direct_audit_retention,
            direct_pool_audit_window_seconds=await self._cfg.get_float(
                "pumpswap_direct_audit_window_seconds",
                default=900.0,
            ),
            direct_pool_audit_sample_interval_seconds=await self._cfg.get_float(
                "pumpswap_direct_audit_sample_interval_seconds",
                default=2.0,
            ),
        )
        raydium_tape_worker = RaydiumTapeWorker(
            wss_url=solana_wss_url,
            helius=helius,
            state_store=state_store,
            event_bus=event_bus,
            tape_store=raydium_tape_store,
            max_monitor_age_seconds=await self._cfg.get_float("raydium_tape_max_monitor_age_seconds", default=7200.0),
            inactive_timeout_seconds=await self._cfg.get_float("raydium_tape_inactive_timeout_seconds", default=900.0),
            new_pool_lease_seconds=await self._cfg.get_float("raydium_tape_new_pool_lease_seconds", default=1800.0),
            live_stream_window_seconds=await self._cfg.get_float("raydium_tape_live_stream_window_seconds", default=1800.0),
            reserve_stream_window_seconds=await self._cfg.get_float("raydium_tape_reserve_stream_window_seconds", default=1800.0),
            max_transaction_fetches_per_monitor=await self._cfg.get_int(
                "raydium_tape_max_transaction_fetches_per_monitor",
                default=5000,
            ),
            sample_min_fetch_interval_seconds=await self._cfg.get_float(
                "raydium_tape_sample_min_fetch_interval_seconds",
                default=1.0,
            ),
            transaction_max_attempts=await self._cfg.get_int("raydium_tape_transaction_max_attempts", default=1),
            transaction_retry_backoff_seconds=await self._cfg.get_float(
                "raydium_tape_transaction_retry_backoff_seconds",
                default=0.0,
            ),
        )
        candidate_momentum_worker = CandidateMomentumWorker(
            candidate_store=candidate_store,
            market_client=self._dex,
            fallback_client=self._gecko,
            market_snapshot_service=market_snapshot_service,
            tape_store=pumpswap_tape_store,
            tape_snapshot_max_age_seconds=await self._cfg.get_float("pumpswap_tape_snapshot_max_age_seconds", default=300.0),
            direct_pool_tape_snapshot_max_age_seconds=await self._cfg.get_float(
                "pumpswap_direct_pool_tape_snapshot_max_age_seconds",
                default=180.0,
            ),
            interval_seconds=float(
                await self._cfg.get_int("candidate_momentum_interval_seconds", default=5)
            ),
            threshold_pumpswap=await self._cfg.get_float("candidate_momentum_threshold_pumpswap", default=70.0),
            threshold_raydium=await self._cfg.get_float("candidate_momentum_threshold_raydium", default=65.0),
            min_trades_pumpswap=await self._cfg.get_int("candidate_momentum_min_trades_pumpswap", default=12),
            min_trades_raydium=await self._cfg.get_int("candidate_momentum_min_trades_raydium", default=10),
            volume_norm_pumpswap=await self._cfg.get_float("candidate_momentum_volume_norm_pumpswap", default=12_000.0),
            volume_norm_raydium=await self._cfg.get_float("candidate_momentum_volume_norm_raydium", default=20_000.0),
            liq_norm_pumpswap=await self._cfg.get_float("candidate_momentum_liq_norm_pumpswap", default=20_000.0),
            liq_norm_raydium=await self._cfg.get_float("candidate_momentum_liq_norm_raydium", default=35_000.0),
            grace_min_liq_usd_raydium=await self._cfg.get_float("candidate_grace_min_liq_usd_raydium", default=4_000.0),
            grace_window_seconds_raydium=await self._cfg.get_float("candidate_grace_window_seconds_raydium", default=120.0),
            fresh_migration_window_seconds_pumpswap=await self._cfg.get_float(
                "candidate_momentum_fresh_migration_window_seconds_pumpswap",
                default=300.0,
            ),
            breakout_min_score_pumpswap=await self._cfg.get_float(
                "candidate_momentum_breakout_min_score_pumpswap",
                default=78.0,
            ),
            breakout_min_observation_score_pumpswap=await self._cfg.get_float(
                "candidate_momentum_breakout_min_observation_score_pumpswap",
                default=0.50,
            ),
            breakout_min_m5_buys_pumpswap=await self._cfg.get_int(
                "candidate_momentum_breakout_min_m5_buys_pumpswap",
                default=45,
            ),
            breakout_min_m5_buyers_pumpswap=await self._cfg.get_int(
                "candidate_momentum_breakout_min_m5_buyers_pumpswap",
                default=30,
            ),
            breakout_min_buy_pressure_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_breakout_min_buy_pressure_ratio_pumpswap",
                default=0.60,
            ),
            breakout_min_buyer_breadth_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_breakout_min_buyer_breadth_ratio_pumpswap",
                default=0.34,
            ),
            breakout_min_volume_acceleration_pumpswap=await self._cfg.get_float(
                "candidate_momentum_breakout_min_volume_acceleration_pumpswap",
                default=0.75,
            ),
            breakout_max_price_change_m5_pumpswap=await self._cfg.get_float(
                "candidate_momentum_breakout_max_price_change_m5_pumpswap",
                default=30.0,
            ),
            direct_pool_max_two_sided_signer_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_max_two_sided_signer_ratio_pumpswap",
                default=0.35,
            ),
            direct_pool_max_same_signer_flip_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_max_same_signer_flip_ratio_pumpswap",
                default=0.18,
            ),
            direct_pool_max_top_signer_trade_share_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_max_top_signer_trade_share_pumpswap",
                default=0.30,
            ),
            direct_pool_active_tracking_max_age_seconds_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_active_tracking_max_age_seconds_pumpswap",
                default=90.0,
            ),
            direct_pool_scalp_audit_min_age_seconds_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_scalp_audit_min_age_seconds_pumpswap",
                default=25.0,
            ),
            direct_pool_scalp_audit_min_liq_usd_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_scalp_audit_min_liq_usd_pumpswap",
                default=70_000.0,
            ),
            direct_pool_scalp_audit_min_total_trades_pumpswap=await self._cfg.get_int(
                "candidate_momentum_direct_pool_scalp_audit_min_total_trades_pumpswap",
                default=18,
            ),
            direct_pool_scalp_audit_min_m5_buys_pumpswap=await self._cfg.get_int(
                "candidate_momentum_direct_pool_scalp_audit_min_m5_buys_pumpswap",
                default=6,
            ),
            direct_pool_scalp_audit_min_m5_buyers_pumpswap=await self._cfg.get_int(
                "candidate_momentum_direct_pool_scalp_audit_min_m5_buyers_pumpswap",
                default=6,
            ),
            direct_pool_scalp_audit_min_unique_traders_pumpswap=await self._cfg.get_int(
                "candidate_momentum_direct_pool_scalp_audit_min_unique_traders_pumpswap",
                default=6,
            ),
            direct_pool_scalp_audit_min_buy_pressure_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_scalp_audit_min_buy_pressure_ratio_pumpswap",
                default=0.80,
            ),
            direct_pool_scalp_audit_min_buy_volume_share_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_scalp_audit_min_buy_volume_share_pumpswap",
                default=0.72,
            ),
            direct_pool_scalp_audit_min_buy_sell_volume_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_scalp_audit_min_buy_sell_volume_ratio_pumpswap",
                default=2.0,
            ),
            direct_pool_scalp_audit_min_tape_volume_m5_usd_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_scalp_audit_min_tape_volume_m5_usd_pumpswap",
                default=25.0,
            ),
            direct_pool_scalp_audit_min_price_change_m1_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_scalp_audit_min_price_change_m1_pumpswap",
                default=5.0,
            ),
            direct_pool_scalp_audit_min_price_change_m5_pumpswap=await self._cfg.get_float(
                "candidate_momentum_direct_pool_scalp_audit_min_price_change_m5_pumpswap",
                default=0.0,
            ),
            blowoff_watch_min_price_change_m5_pumpswap=await self._cfg.get_float(
                "candidate_momentum_blowoff_watch_min_price_change_m5_pumpswap",
                default=25.0,
            ),
            blowoff_recovery_min_score_pumpswap=await self._cfg.get_float(
                "candidate_momentum_blowoff_recovery_min_score_pumpswap",
                default=76.0,
            ),
            blowoff_recovery_min_buy_pressure_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_blowoff_recovery_min_buy_pressure_ratio_pumpswap",
                default=0.62,
            ),
            blowoff_recovery_min_buyer_breadth_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_blowoff_recovery_min_buyer_breadth_ratio_pumpswap",
                default=0.38,
            ),
            blowoff_recovery_min_volume_acceleration_pumpswap=await self._cfg.get_float(
                "candidate_momentum_blowoff_recovery_min_volume_acceleration_pumpswap",
                default=0.75,
            ),
            low_cadence_refresh_seconds_pumpswap=await self._cfg.get_float(
                "candidate_momentum_low_cadence_refresh_seconds_pumpswap",
                default=180.0,
            ),
            low_cadence_min_liq_usd_pumpswap=await self._cfg.get_float(
                "candidate_momentum_low_cadence_min_liq_usd_pumpswap",
                default=15_000.0,
            ),
            low_cadence_min_initial_pool_sol_reserve_pumpswap=await self._cfg.get_float(
                "candidate_momentum_low_cadence_min_initial_pool_sol_reserve_pumpswap",
                default=35.0,
            ),
            low_cadence_min_score_pumpswap=await self._cfg.get_float(
                "candidate_momentum_low_cadence_min_score_pumpswap",
                default=12.0,
            ),
            low_cadence_min_buy_pressure_ratio_pumpswap=await self._cfg.get_float(
                "candidate_momentum_low_cadence_min_buy_pressure_ratio_pumpswap",
                default=0.52,
            ),
            low_cadence_min_m5_buys_pumpswap=await self._cfg.get_int(
                "candidate_momentum_low_cadence_min_m5_buys_pumpswap",
                default=20,
            ),
            low_cadence_min_volume_m5_usd_pumpswap=await self._cfg.get_float(
                "candidate_momentum_low_cadence_min_volume_m5_usd_pumpswap",
                default=5_000.0,
            ),
            low_cadence_min_price_change_m5_pumpswap=await self._cfg.get_float(
                "candidate_momentum_low_cadence_min_price_change_m5_pumpswap",
                default=-12.0,
            ),
            active_tracking_max_age_seconds_pumpswap=await self._cfg.get_float(
                "candidate_momentum_active_tracking_max_age_seconds_pumpswap",
                default=180.0,
            ),
            active_tracking_min_score_pumpswap=await self._cfg.get_float(
                "candidate_momentum_active_tracking_min_score_pumpswap",
                default=45.0,
            ),
            active_tracking_min_price_change_m5_pumpswap=await self._cfg.get_float(
                "candidate_momentum_active_tracking_min_price_change_m5_pumpswap",
                default=10.0,
            ),
            stale_tracking_max_age_seconds_pumpswap=await self._cfg.get_float(
                "candidate_momentum_stale_tracking_max_age_seconds_pumpswap",
                default=900.0,
            ),
            stale_tracking_max_score_pumpswap=await self._cfg.get_float(
                "candidate_momentum_stale_tracking_max_score_pumpswap",
                default=35.0,
            ),
            stale_tracking_max_price_change_m5_pumpswap=await self._cfg.get_float(
                "candidate_momentum_stale_tracking_max_price_change_m5_pumpswap",
                default=8.0,
            ),
        )
        candidate_signal_worker = CandidateSignalWorker(
            candidate_store=candidate_store,
            event_bus=event_bus,
            hotlist_store=hotlist_store,
            interval_seconds=float(
                await self._cfg.get_int("candidate_signal_interval_seconds", default=2)
            ),
            signal_threshold_pumpswap=await self._cfg.get_float("candidate_signal_threshold_pumpswap", default=82.0),
            signal_threshold_pumpswap_direct=await self._cfg.get_float(
                "candidate_signal_threshold_pumpswap_direct",
                default=84.0,
            ),
            signal_threshold_pumpswap_breakout=await self._cfg.get_float(
                "candidate_signal_threshold_pumpswap_breakout",
                default=82.0,
            ),
            signal_threshold_raydium=await self._cfg.get_float("candidate_signal_threshold_raydium", default=78.0),
            signal_threshold_raydium_direct=await self._cfg.get_float("candidate_signal_threshold_raydium_direct", default=82.0),
            enable_pumpswap_direct_signal_emission=enable_pumpswap_direct_signal_emission,
            enable_raydium_direct_signal_emission=enable_raydium_direct_signal_emission,
            min_age_seconds_pumpswap_direct=await self._cfg.get_float(
                "candidate_signal_min_age_seconds_pumpswap_direct",
                default=25.0,
            ),
            min_age_seconds_pumpswap_direct_pending=await self._cfg.get_float(
                "candidate_signal_min_age_seconds_pumpswap_direct_pending",
                default=180.0,
            ),
            min_age_seconds_raydium_direct=await self._cfg.get_float("candidate_signal_min_age_seconds_raydium_direct", default=90.0),
        )
        aggressive_spike_enabled = await self._cfg.get_bool("aggressive_spike_enabled", default=False)
        graduation_router = GraduationRouter(
            event_bus=event_bus,
            pre_watchlist_store=pre_watchlist_store,
            watchlist_store=watchlist_store,
            hotlist_store=hotlist_store,
            candidate_store=candidate_store,
            rpc=self._rpc,
            min_lp_burn_pct=await self._cfg.get_float("organic_min_lp_burn_pct", default=0.90),
            use_watchlist_context=use_watchlist_context,
            enable_pumpswap_direct_evaluation=enable_pumpswap_direct_evaluation,
            enable_pumpswap_direct_trading=enable_pumpswap_direct_trading,
            token_authority_recheck_attempts=await self._cfg.get_int(
                "token_authority_recheck_attempts",
                default=5,
            ),
            token_authority_recheck_delay_seconds=await self._cfg.get_float(
                "token_authority_recheck_delay_seconds",
                default=2.0,
            ),
            pumpswap_direct_pending_recheck_interval_seconds=await self._cfg.get_float(
                "pumpswap_direct_pending_recheck_interval_seconds",
                default=20.0,
            ),
            pumpswap_direct_pending_timeout_seconds=await self._cfg.get_float(
                "pumpswap_direct_pending_timeout_seconds",
                default=180.0,
            ),
        )
        pre_watchlist_worker = None
        watchlist_momentum_worker = None
        if mint_watch_pipeline_enabled:
            pre_watchlist_worker = PreWatchlistWorker(
                event_bus=event_bus,
                pre_watchlist_store=pre_watchlist_store,
                watchlist_store=watchlist_store,
                hotlist_store=hotlist_store,
                dex_client=self._dex,
                activity_store=activity_store,
                liq_gate_usd=await self._cfg.get_float("pre_watchlist_liq_gate_usd", default=3000.0),
            )
            watchlist_momentum_worker = WatchlistMomentumWorker(
                watchlist_store=watchlist_store,
                hotlist_store=hotlist_store,
                dex_client=self._dex,
                valkey=self._valkey,
                rpc=self._rpc,
                interval_seconds=float(
                    await self._cfg.get_int("watchlist_momentum_interval_seconds", default=30)
                ),
            )
        hotlist_momentum_kwargs = dict(
            hotlist_store=hotlist_store,
            fallback_client=self._dex,
            tape_store=pumpswap_tape_store,
            rpc=self._rpc,
            event_bus=event_bus,
            interval_seconds=float(
                await self._cfg.get_int("hotlist_momentum_interval_seconds", default=12)
            ),
            signal_threshold=await self._cfg.get_float("hotlist_signal_threshold", default=75.0),
            signal_min_liq_usd=await self._cfg.get_float("hotlist_signal_min_liq_usd", default=20_000.0),
            signal_min_m5_buys=await self._cfg.get_int("hotlist_signal_min_m5_buys", default=10),
            signal_min_m5_buyers=await self._cfg.get_int("hotlist_signal_min_m5_buyers", default=8),
            signal_min_volume_m5_usd=await self._cfg.get_float("hotlist_signal_min_volume_m5_usd", default=1_000.0),
            signal_min_m5_buys_no_context=await self._cfg.get_int("hotlist_signal_min_m5_buys_no_context", default=12),
            signal_min_m5_buyers_no_context=await self._cfg.get_int("hotlist_signal_min_m5_buyers_no_context", default=8),
            signal_min_volume_m5_usd_no_context=await self._cfg.get_float("hotlist_signal_min_volume_m5_usd_no_context", default=1_500.0),
            signal_min_cycles_no_context_pumpswap=await self._cfg.get_int("hotlist_signal_min_cycles_no_context_pumpswap", default=4),
            dead_flow_min_cycles=await self._cfg.get_int("hotlist_dead_flow_min_cycles", default=6),
            dead_flow_max_price_change_m5=await self._cfg.get_float("hotlist_dead_flow_max_price_change_m5", default=1.5),
            dead_flow_max_price_change_m15=await self._cfg.get_float("hotlist_dead_flow_max_price_change_m15", default=5.0),
            dead_flow_max_volume_m5_over_liq_ratio=await self._cfg.get_float("hotlist_dead_flow_max_volume_m5_over_liq_ratio", default=0.10),
            dead_flow_max_volume_m15_over_liq_ratio=await self._cfg.get_float("hotlist_dead_flow_max_volume_m15_over_liq_ratio", default=0.40),
            dead_flow_max_volume_acceleration=await self._cfg.get_float("hotlist_dead_flow_max_volume_acceleration", default=0.85),
            dead_flow_max_maturity_delta=await self._cfg.get_float("hotlist_dead_flow_max_maturity_delta", default=0.0),
            m1_volume_cliff_collapse_ratio=await self._cfg.get_float("hotlist_m1_volume_cliff_collapse_ratio", default=0.10),
            m1_volume_cliff_persistence_buckets=await self._cfg.get_int("hotlist_m1_volume_cliff_persistence_buckets", default=2),
            m1_volume_cliff_lookback_buckets=await self._cfg.get_int("hotlist_m1_volume_cliff_lookback_buckets", default=3),
            m1_volume_cliff_min_peak_volume_usd=await self._cfg.get_float("hotlist_m1_volume_cliff_min_peak_volume_usd", default=8_000.0),
            no_context_persistence_min_signal_cycles=await self._cfg.get_int("hotlist_no_context_persistence_min_signal_cycles", default=6),
            no_context_persistence_min_maturity_score=await self._cfg.get_float("hotlist_no_context_persistence_min_maturity_score", default=60.0),
            direct_pool_min_liq_usd=await self._cfg.get_float("hotlist_direct_pool_min_liq_usd", default=20_000.0),
            direct_pool_min_persistence_cycles=await self._cfg.get_int("hotlist_direct_pool_min_persistence_cycles", default=2),
            direct_pool_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_direct_pool_min_buyer_breadth_ratio", default=0.30),
            direct_pool_min_volume_m15_over_m5_ratio=await self._cfg.get_float("hotlist_direct_pool_min_volume_m15_over_m5_ratio", default=1.0),
            direct_pool_min_volume_m5_usd=await self._cfg.get_float("hotlist_direct_pool_min_volume_m5_usd", default=10_000.0),
            direct_pool_min_volume_m15_usd=await self._cfg.get_float("hotlist_direct_pool_min_volume_m15_usd", default=30_000.0),
            direct_pool_min_m5_buys=await self._cfg.get_int("hotlist_direct_pool_min_m5_buys", default=70),
            direct_pool_min_m5_buyers=await self._cfg.get_int("hotlist_direct_pool_min_m5_buyers", default=35),
            direct_pool_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_direct_pool_min_buy_pressure_ratio", default=0.64),
            direct_pool_min_momentum_score=await self._cfg.get_float("hotlist_direct_pool_min_momentum_score", default=60.0),
            direct_pool_min_volume_acceleration=await self._cfg.get_float("hotlist_direct_pool_min_volume_acceleration", default=0.85),
            direct_pool_grind_min_volume_m5_usd=await self._cfg.get_float("hotlist_direct_pool_grind_min_volume_m5_usd", default=6_000.0),
            direct_pool_grind_min_volume_m15_usd=await self._cfg.get_float("hotlist_direct_pool_grind_min_volume_m15_usd", default=30_000.0),
            direct_pool_grind_min_m5_buys=await self._cfg.get_int("hotlist_direct_pool_grind_min_m5_buys", default=50),
            direct_pool_grind_min_m5_buyers=await self._cfg.get_int("hotlist_direct_pool_grind_min_m5_buyers", default=30),
            direct_pool_grind_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_direct_pool_grind_min_buy_pressure_ratio", default=0.68),
            direct_pool_grind_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_direct_pool_grind_min_buyer_breadth_ratio", default=0.34),
            direct_pool_grind_min_momentum_score=await self._cfg.get_float("hotlist_direct_pool_grind_min_momentum_score", default=55.0),
            direct_pool_grind_min_volume_acceleration=await self._cfg.get_float("hotlist_direct_pool_grind_min_volume_acceleration", default=0.55),
            direct_pool_grind_max_negative_price_change_m5=await self._cfg.get_float("hotlist_direct_pool_grind_max_negative_price_change_m5", default=-2.0),
            direct_pool_max_two_sided_signer_ratio=await self._cfg.get_float(
                "hotlist_direct_pool_max_two_sided_signer_ratio",
                default=0.35,
            ),
            direct_pool_max_same_signer_flip_ratio=await self._cfg.get_float(
                "hotlist_direct_pool_max_same_signer_flip_ratio",
                default=0.18,
            ),
            direct_pool_max_top_signer_trade_share=await self._cfg.get_float(
                "hotlist_direct_pool_max_top_signer_trade_share",
                default=0.30,
            ),
            raydium_direct_min_age_seconds=await self._cfg.get_float("hotlist_raydium_direct_min_age_seconds", default=300.0),
            raydium_direct_max_age_seconds=await self._cfg.get_float("hotlist_raydium_direct_max_age_seconds", default=0.0),
            raydium_direct_min_liq_usd=await self._cfg.get_float("hotlist_raydium_direct_min_liq_usd", default=60_000.0),
            raydium_direct_min_maturity_score=await self._cfg.get_float("hotlist_raydium_direct_min_maturity_score", default=55.0),
            raydium_direct_min_persistence_cycles=await self._cfg.get_int("hotlist_raydium_direct_min_persistence_cycles", default=4),
            raydium_direct_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_raydium_direct_min_buyer_breadth_ratio", default=0.28),
            raydium_direct_min_volume_m15_over_m5_ratio=await self._cfg.get_float("hotlist_raydium_direct_min_volume_m15_over_m5_ratio", default=2.2),
            raydium_direct_max_volume_m15_over_m5_ratio=await self._cfg.get_float("hotlist_raydium_direct_max_volume_m15_over_m5_ratio", default=8.0),
            raydium_direct_min_volume_confirmation_usd=await self._cfg.get_float("hotlist_raydium_direct_min_volume_confirmation_usd", default=60_000.0),
            raydium_direct_min_m5_buys=await self._cfg.get_int("hotlist_raydium_direct_min_m5_buys", default=45),
            raydium_direct_min_m5_buyers=await self._cfg.get_int("hotlist_raydium_direct_min_m5_buyers", default=35),
            raydium_direct_min_m5_total_trades=await self._cfg.get_int("hotlist_raydium_direct_min_m5_total_trades", default=90),
            raydium_direct_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_raydium_direct_min_buy_pressure_ratio", default=0.50),
            raydium_direct_min_momentum_score=await self._cfg.get_float("hotlist_raydium_direct_min_momentum_score", default=42.0),
            raydium_direct_min_volume_acceleration=await self._cfg.get_float("hotlist_raydium_direct_min_volume_acceleration", default=0.0),
            raydium_direct_min_price_change_m5=await self._cfg.get_float("hotlist_raydium_direct_min_price_change_m5", default=0.5),
            raydium_direct_min_price_change_m15=await self._cfg.get_float("hotlist_raydium_direct_min_price_change_m15", default=0.0),
            raydium_direct_max_price_change_m15=await self._cfg.get_float("hotlist_raydium_direct_max_price_change_m15", default=25.0),
            raydium_direct_max_price_change_m5_share_of_m15=await self._cfg.get_float("hotlist_raydium_direct_max_price_change_m5_share_of_m15", default=0.35),
            raydium_direct_max_price_change_m5=await self._cfg.get_float("hotlist_raydium_direct_max_price_change_m5", default=12.0),
            raydium_direct_steady_climb_window_seconds=await self._cfg.get_float(
                "hotlist_raydium_direct_steady_climb_window_seconds", default=600.0
            ),
            raydium_direct_steady_climb_max_negative_price_change_m1=await self._cfg.get_float(
                "hotlist_raydium_direct_steady_climb_max_negative_price_change_m1",
                default=-1.0,
            ),
            direct_pool_sellability_max_failures=await self._cfg.get_int("hotlist_direct_pool_sellability_max_failures", default=3),
            direct_pool_sellability_min_base_raw=await self._cfg.get_int("hotlist_direct_pool_sellability_min_base_raw", default=1),
            graduated_before_screening_bonus=await self._cfg.get_float("hotlist_grad_bootstrap_bonus", default=7.0),
            max_cycles=await self._cfg.get_int("hotlist_max_cycles", default=120),
            pumpswap_grad_min_watch_seconds=await self._cfg.get_float("hotlist_pumpswap_grad_min_watch_seconds", default=900.0),
            pumpswap_grad_early_spike_max_age_seconds=await self._cfg.get_float(
                "hotlist_pumpswap_grad_early_spike_max_age_seconds",
                default=1800.0,
            ),
            pumpswap_grad_max_cycles=await self._cfg.get_int("hotlist_pumpswap_grad_max_cycles", default=360),
            pumpswap_grad_reactivation_min_conviction=await self._cfg.get_float("hotlist_pumpswap_grad_reactivation_min_conviction", default=40.0),
            pumpswap_grad_reactivation_min_maturity_score=await self._cfg.get_float("hotlist_pumpswap_grad_reactivation_min_maturity_score", default=45.0),
            pumpswap_grad_reactivation_min_volume_m15_usd=await self._cfg.get_float("hotlist_pumpswap_grad_reactivation_min_volume_m15_usd", default=15_000.0),
            pumpswap_grad_reactivation_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_pumpswap_grad_reactivation_min_buyer_breadth_ratio", default=0.35),
            pumpswap_grad_reactivation_min_maturity_delta=await self._cfg.get_float("hotlist_pumpswap_grad_reactivation_min_maturity_delta", default=4.0),
            pumpswap_grad_zero_liq_warmup_seconds=await self._cfg.get_float("hotlist_pumpswap_grad_zero_liq_warmup_seconds", default=300.0),
            dormant_cold_after_seconds=await self._cfg.get_float("hotlist_dormant_cold_after_seconds", default=900.0),
            raydium_direct_screening_max_cycles=await self._cfg.get_int("hotlist_raydium_direct_screening_max_cycles", default=90),
            late_continuation_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_late_continuation_min_buy_pressure_ratio", default=0.60),
            late_continuation_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_late_continuation_min_buyer_breadth_ratio", default=0.46),
            late_continuation_min_maturity_delta=await self._cfg.get_float("hotlist_late_continuation_min_maturity_delta", default=0.0),
            tradeability_min_liq_usd=await self._cfg.get_float("hotlist_tradeability_min_liq_usd", default=10_000.0),
            tradeability_min_volume_m5_usd=await self._cfg.get_float("hotlist_tradeability_min_volume_m5_usd", default=10_000.0),
            tradeability_min_m5_buyers=await self._cfg.get_int("hotlist_tradeability_min_m5_buyers", default=35),
            tradeability_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_tradeability_min_buy_pressure_ratio", default=0.58),
            tradeability_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_tradeability_min_buyer_breadth_ratio", default=0.28),
            tradeability_floor_min_score=await self._cfg.get_float("hotlist_tradeability_floor_min_score", default=68.0),
            tradeability_floor_max_score=await self._cfg.get_float("hotlist_tradeability_floor_max_score", default=80.0),
            tradeability_floor_min_price_change_m5=await self._cfg.get_float("hotlist_tradeability_floor_min_price_change_m5", default=4.0),
            tradeability_floor_max_price_change_m5=await self._cfg.get_float("hotlist_tradeability_floor_max_price_change_m5", default=35.0),
            tradeability_floor_maturity_ceiling=await self._cfg.get_float("hotlist_tradeability_floor_maturity_ceiling", default=55.0),
            tradeability_floor_eligibility_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_tradeability_floor_eligibility_min_buy_pressure_ratio", default=0.70),
            tradeability_floor_eligibility_min_volume_acceleration=await self._cfg.get_float("hotlist_tradeability_floor_eligibility_min_volume_acceleration", default=0.9),
            tradeability_floor_eligibility_min_maturity_delta=await self._cfg.get_float("hotlist_tradeability_floor_eligibility_min_maturity_delta", default=3.0),
            tradeability_floor_max_uplift=await self._cfg.get_float("hotlist_tradeability_floor_max_uplift", default=0.0),
            mature_tradeability_floor=await self._cfg.get_float("hotlist_mature_tradeability_floor", default=0.0),
            signal_current_tape_min_momentum_score=await self._cfg.get_float("hotlist_signal_current_tape_min_momentum_score", default=45.0),
            signal_current_tape_min_structure_score=await self._cfg.get_float("hotlist_signal_current_tape_min_structure_score", default=55.0),
            premium_current_tape_min_momentum_score=await self._cfg.get_float("hotlist_premium_current_tape_min_momentum_score", default=52.0),
            premium_current_tape_min_structure_score=await self._cfg.get_float("hotlist_premium_current_tape_min_structure_score", default=60.0),
            broad_continuation_signal_threshold=await self._cfg.get_float("hotlist_broad_continuation_signal_threshold", default=74.0),
            broad_continuation_min_momentum_score=await self._cfg.get_float("hotlist_broad_continuation_min_momentum_score", default=60.0),
            broad_continuation_min_volume_acceleration=await self._cfg.get_float("hotlist_broad_continuation_min_volume_acceleration", default=0.90),
            broad_continuation_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_broad_continuation_min_buy_pressure_ratio", default=0.68),
            broad_continuation_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_broad_continuation_min_buyer_breadth_ratio", default=0.60),
            broad_sponsorship_signal_threshold=await self._cfg.get_float("hotlist_broad_sponsorship_signal_threshold", default=64.0),
            broad_sponsorship_min_momentum_score=await self._cfg.get_float("hotlist_broad_sponsorship_min_momentum_score", default=52.0),
            broad_sponsorship_min_volume_acceleration=await self._cfg.get_float("hotlist_broad_sponsorship_min_volume_acceleration", default=0.25),
            broad_sponsorship_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_broad_sponsorship_min_buy_pressure_ratio", default=0.70),
            broad_sponsorship_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_broad_sponsorship_min_buyer_breadth_ratio", default=0.58),
            broad_sponsorship_min_maturity_score=await self._cfg.get_float("hotlist_broad_sponsorship_min_maturity_score", default=42.0),
            broad_sponsorship_min_volume_m15_usd=await self._cfg.get_float("hotlist_broad_sponsorship_min_volume_m15_usd", default=35_000.0),
            broad_sponsorship_max_negative_price_change_m5=await self._cfg.get_float("hotlist_broad_sponsorship_max_negative_price_change_m5", default=-4.0),
            broad_sponsorship_bonus_max=await self._cfg.get_float("hotlist_broad_sponsorship_bonus_max", default=12.0),
            early_breakout_min_conviction=await self._cfg.get_float("hotlist_early_breakout_min_conviction", default=72.0),
            early_breakout_min_shadow_breakout_score=await self._cfg.get_float("hotlist_early_breakout_min_shadow_breakout_score", default=78.0),
            early_breakout_min_momentum_score=await self._cfg.get_float("hotlist_early_breakout_min_momentum_score", default=68.0),
            early_breakout_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_early_breakout_min_buy_pressure_ratio", default=0.82),
            early_breakout_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_early_breakout_min_buyer_breadth_ratio", default=0.70),
            early_breakout_min_maturity_score=await self._cfg.get_float("hotlist_early_breakout_min_maturity_score", default=65.0),
            early_breakout_max_price_change_m5=await self._cfg.get_float("hotlist_early_breakout_max_price_change_m5", default=20.0),
            momentum_signal_min_momentum_score=await self._cfg.get_float("hotlist_momentum_signal_min_momentum_score", default=55.0),
            momentum_signal_min_volume_acceleration=await self._cfg.get_float("hotlist_momentum_signal_min_volume_acceleration", default=0.75),
            momentum_signal_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_momentum_signal_min_buy_pressure_ratio", default=0.62),
            momentum_signal_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_momentum_signal_min_buyer_breadth_ratio", default=0.45),
            momentum_signal_min_maturity_score=await self._cfg.get_float("hotlist_momentum_signal_min_maturity_score", default=45.0),
            momentum_signal_min_maturity_delta=await self._cfg.get_float("hotlist_momentum_signal_min_maturity_delta", default=0.0),
            standard_continuation_max_price_change_m5_for_late_entry=await self._cfg.get_float("hotlist_standard_continuation_max_price_change_m5_for_late_entry", default=25.0),
            ascending_m1_volume_min_step_ratio=await self._cfg.get_float("hotlist_ascending_m1_volume_min_step_ratio", default=0.10),
            ascending_m1_volume_min_volume_m5_usd=await self._cfg.get_float("hotlist_ascending_m1_volume_min_volume_m5_usd", default=8_000.0),
            ascending_m1_volume_min_m5_buys=await self._cfg.get_int("hotlist_ascending_m1_volume_min_m5_buys", default=90),
            ascending_m1_volume_min_m5_buyers=await self._cfg.get_int("hotlist_ascending_m1_volume_min_m5_buyers", default=75),
            ascending_m1_volume_min_buy_pressure_ratio=await self._cfg.get_float("hotlist_ascending_m1_volume_min_buy_pressure_ratio", default=0.60),
            ascending_m1_volume_min_buyer_breadth_ratio=await self._cfg.get_float("hotlist_ascending_m1_volume_min_buyer_breadth_ratio", default=0.45),
            ascending_m1_volume_max_price_change_m5=await self._cfg.get_float("hotlist_ascending_m1_volume_max_price_change_m5", default=30.0),
            ascending_m1_volume_fast_track_conviction_gap=await self._cfg.get_float("hotlist_ascending_m1_volume_fast_track_conviction_gap", default=2.0),
            arming_tradeability_min_score=await self._cfg.get_float("hotlist_arming_tradeability_min_score", default=70.0),
            arming_conviction_min=await self._cfg.get_float("hotlist_arming_conviction_min", default=62.0),
            arming_refresh_slots=await self._cfg.get_int("hotlist_arming_refresh_slots", default=12),
            market_cache_max_age_seconds=await self._cfg.get_float("hotlist_market_cache_max_age_seconds", default=45.0),
            stale_market_data_expiry_seconds=await self._cfg.get_float(
                "hotlist_stale_market_data_expiry_seconds",
                default=1800.0,
            ),
            direct_pool_stale_market_data_expiry_seconds=await self._cfg.get_float(
                "hotlist_direct_pool_stale_market_data_expiry_seconds",
                default=300.0,
            ),
            w_liq=await self._cfg.get_float("conviction_w_liq", default=10.0),
            w_buy=await self._cfg.get_float("conviction_w_buy", default=30.0),
            w_buyer_breadth=await self._cfg.get_float("conviction_w_buyer_breadth", default=25.0),
            w_vol=await self._cfg.get_float("conviction_w_vol", default=30.0),
            w_boost=await self._cfg.get_float("conviction_w_boost", default=5.0),
            liq_threshold=await self._cfg.get_float("conviction_liq_threshold", default=100_000.0),
            buyer_breadth_target=await self._cfg.get_float("conviction_buyer_breadth_target", default=0.30),
            churn_penalty_max=await self._cfg.get_float("conviction_churn_penalty_max", default=20.0),
            no_context_w_liq=await self._cfg.get_float("conviction_no_context_w_liq", default=20.0),
            no_context_w_buy=await self._cfg.get_float("conviction_no_context_w_buy", default=20.0),
            no_context_w_buyer_breadth=await self._cfg.get_float("conviction_no_context_w_buyer_breadth", default=30.0),
            no_context_w_vol=await self._cfg.get_float("conviction_no_context_w_vol", default=30.0),
            no_context_quality_bonus=await self._cfg.get_float("conviction_no_context_quality_bonus", default=5.0),
            no_context_quality_min_liq_usd=await self._cfg.get_float("conviction_no_context_quality_min_liq_usd", default=40_000.0),
            no_context_quality_min_volume_m5_usd=await self._cfg.get_float("conviction_no_context_quality_min_volume_m5_usd", default=20_000.0),
            no_context_quality_min_m5_buyers=await self._cfg.get_int("conviction_no_context_quality_min_m5_buyers", default=75),
            no_context_quality_min_buyer_breadth=await self._cfg.get_float("conviction_no_context_quality_min_buyer_breadth", default=0.35),
            no_context_blowoff_penalty_max=await self._cfg.get_float("conviction_no_context_blowoff_penalty_max", default=15.0),
            no_context_blowoff_price_change_m5=await self._cfg.get_float("conviction_no_context_blowoff_price_change_m5", default=500.0),
            no_context_blowoff_buy_pressure_max=await self._cfg.get_float("conviction_no_context_blowoff_buy_pressure_max", default=0.70),
            no_context_blowoff_buyer_breadth_max=await self._cfg.get_float("conviction_no_context_blowoff_buyer_breadth_max", default=0.65),
            no_context_persistence_threshold=await self._cfg.get_float("conviction_no_context_persistence_threshold", default=70.0),
            no_context_persistence_cycles=await self._cfg.get_int("conviction_no_context_persistence_cycles", default=2),
            enable_pumpswap_direct_signal_emission=enable_pumpswap_direct_signal_emission,
            enable_raydium_direct_signal_emission=enable_raydium_direct_signal_emission,
        )
        hotlist_momentum_worker = HotlistMomentumWorker(
            market_client=self._gecko,
            market_snapshot_service=market_snapshot_service,
            **hotlist_momentum_kwargs,
        )
        signal_tracking_scorer = HotlistMomentumWorker(
            market_client=self._gecko,
            market_snapshot_service=market_snapshot_service,
            **hotlist_momentum_kwargs,
        )

        # 10. Ledger + SignalPublisher
        ledger = Ledger(valkey=self._valkey)
        signal_publisher = SignalPublisher(
            valkey=self._valkey,
            event_bus=event_bus,
            ledger=ledger,
            hotlist_store=hotlist_store,
        )
        aggressive_spike_signal_publisher = None
        aggressive_spike_worker = None
        if aggressive_spike_enabled:
            aggressive_spike_signal_publisher = AggressiveSpikeSignalPublisher(
                valkey=self._valkey,
                event_bus=event_bus,
                channel=await self._cfg.get("aggressive_spike_signal_channel") or "SE:aggressive_spike_signals",
                ledger=ledger,
                hotlist_store=hotlist_store,
            )
            aggressive_spike_worker = AggressiveSpikeWorker(
                wss_url=solana_wss_url,
                helius=helius,
                state_store=state_store,
                event_bus=event_bus,
                enabled=True,
                trigger_after_seconds=await self._cfg.get_float("aggressive_spike_trigger_after_seconds", default=90.0),
                max_watch_seconds=await self._cfg.get_float("aggressive_spike_max_watch_seconds", default=300.0),
                below_open_skip_after_seconds=await self._cfg.get_float("aggressive_spike_below_open_skip_after_seconds", default=60.0),
                price_run_multiple=await self._cfg.get_float("aggressive_spike_price_run_multiple", default=1.40),
                min_buy_pressure_ratio=await self._cfg.get_float("aggressive_spike_min_buy_pressure_ratio", default=0.55),
                min_unique_buyers=await self._cfg.get_int("aggressive_spike_min_unique_buyers", default=15),
                max_single_sell_pct=await self._cfg.get_float("aggressive_spike_max_single_sell_pct", default=0.12),
                max_mc_to_liq=await self._cfg.get_float("aggressive_spike_max_mc_to_liq", default=25.0),
                momentum_60s_ratio=await self._cfg.get_float("aggressive_spike_momentum_60s_ratio", default=1.02),
                position_size_pct=await self._cfg.get_float("aggressive_spike_position_size_pct", default=0.25),
                stop_loss_pct=await self._cfg.get_float("aggressive_spike_stop_loss_pct", default=0.25),
                tp1_pct=await self._cfg.get_float("aggressive_spike_tp1_pct", default=0.10),
                trailing_stop_pct=await self._cfg.get_float("aggressive_spike_trailing_stop_pct", default=0.08),
                max_hold_seconds=await self._cfg.get_int("aggressive_spike_max_hold_seconds", default=900),
                transaction_max_attempts=await self._cfg.get_int("aggressive_spike_transaction_max_attempts", default=3),
                transaction_retry_backoff_seconds=await self._cfg.get_float("aggressive_spike_transaction_retry_backoff_seconds", default=2.0),
                reconnect_delay_seconds=await self._cfg.get_float("aggressive_spike_reconnect_delay_seconds", default=5.0),
                heartbeat_interval_seconds=await self._cfg.get_float("aggressive_spike_heartbeat_interval_seconds", default=20.0),
                idle_ping_threshold_seconds=await self._cfg.get_float("aggressive_spike_idle_ping_threshold_seconds", default=30.0),
                enabled_quote_mints={
                    mint.strip()
                    for mint in (await self._cfg.get("aggressive_spike_enabled_quote_mints") or "So11111111111111111111111111111111111111112").split(",")
                    if mint.strip()
                },
                min_sol_price_age_seconds=await self._cfg.get_float("aggressive_spike_min_sol_price_age_seconds", default=120.0),
                skip_on_missing_sol_price=await self._cfg.get_bool("aggressive_spike_skip_on_missing_sol_price", default=True),
            )
        signal_update_publisher = SignalUpdatePublisher(
            valkey=self._valkey,
            event_bus=event_bus,
        )

        # 11. Start event subscribers (graduation router + signal publisher)
        await graduation_router.start()
        await signal_publisher.start()
        if aggressive_spike_signal_publisher is not None:
            await aggressive_spike_signal_publisher.start()
        await signal_update_publisher.start()
        await candidate_ingest_worker.start()

        # 12. SOL price worker (Yahoo Finance → StateStore → Valkey sol:price:usd)
        yahoo_client = YahooClient(symbol="SOL-USD")
        sol_price_worker = SolPriceWorker(
            yahoo_client=yahoo_client,
            state_store=state_store,
            poll_seconds=60,
        )

        # 13. Health worker
        health_worker = HealthWorker(monitor=health_monitor, interval_seconds=60.0)
        signal_quality_worker = SignalQualityWorker(
            ledger=ledger,
            quality_store=signal_quality_store,
            market_client=self._gecko,
            fallback_client=self._dex,
            market_snapshot_service=market_snapshot_service,
            tape_store=pumpswap_tape_store,
            interval_seconds=float(
                await self._cfg.get_int("signal_quality_interval_seconds", default=300)
            ),
            latest_snapshot_max_age_seconds=await self._cfg.get_float(
                "signal_quality_latest_snapshot_max_age_seconds",
                default=120.0,
            ),
            tape_snapshot_max_age_seconds=await self._cfg.get_float(
                "pumpswap_tape_snapshot_max_age_seconds",
                default=45.0,
            ),
        )
        signaled_tracking_worker = SignaledTrackingWorker(
            hotlist_store=hotlist_store,
            scorer=signal_tracking_scorer,
            event_bus=event_bus,
            health_monitor=health_monitor,
            quality_store=signal_quality_store,
            market_snapshot_service=market_snapshot_service,
            interval_seconds=float(
                await self._cfg.get_int("signaled_tracking_interval_seconds", default=60)
            ),
            tracking_ttl_seconds=await self._cfg.get_float("signaled_tracking_ttl_seconds", default=4500.0),
            slow_runner_tracking_ttl_seconds=await self._cfg.get_float(
                "signaled_tracking_slow_runner_ttl_seconds",
                default=10_800.0,
            ),
            min_liq_usd=await self._cfg.get_float("signaled_tracking_min_liq_usd", default=5_000.0),
            max_inactive_cycles=await self._cfg.get_int("signaled_tracking_max_inactive_cycles", default=3),
            market_cache_max_age_seconds=await self._cfg.get_float(
                "hotlist_market_cache_max_age_seconds",
                default=45.0,
            ),
        )
        engine_status_worker = EngineStatusWorker(
            valkey=self._valkey,
            health_monitor=health_monitor,
            pre_watchlist_store=pre_watchlist_store,
            watchlist_store=watchlist_store,
            hotlist_store=hotlist_store,
            ledger=ledger,
            activity_store=activity_store,
            candidate_store=candidate_store,
            feed_sources={
                "pumpswap": pumpswap_watcher,
                "raydium": raydium_watcher,
                **({"pumpportal": pumpportal_client} if pumpportal_client is not None else {}),
            },
            features={
                "pumpportal_enabled": pumpportal_enabled,
                "mint_watch_pipeline_enabled": mint_watch_pipeline_enabled,
                "pumpportal_subscribe_new_tokens": pumpportal_subscribe_new_tokens,
                "use_watchlist_context": use_watchlist_context,
                "raydium_subscribe_clmm": raydium_subscribe_clmm,
                "raydium_subscribe_launchlab": raydium_subscribe_launchlab,
                "pumpswap_direct_audit_retention_enabled": enable_pumpswap_direct_audit_retention,
                "pumpswap_direct_evaluation_enabled": enable_pumpswap_direct_evaluation,
                "pumpswap_direct_trading_enabled": enable_pumpswap_direct_trading,
                "pumpswap_direct_signal_emission_enabled": enable_pumpswap_direct_signal_emission,
            },
            interval_seconds=60.0,
        )

        # 14. Register stoppables (in shutdown order)
        self._stoppable = [
            pumpswap_watcher,
            raydium_watcher,
            pumpswap_tape_worker,
            raydium_tape_worker,
            hotlist_momentum_worker,
            signal_publisher,
            signal_update_publisher,
            candidate_ingest_worker,
            pumpswap_migration_observer_worker,
            candidate_hard_filter_worker,
            candidate_quality_worker,
            candidate_momentum_worker,
            candidate_signal_worker,
            graduation_router,
            signaled_tracking_worker,
            signal_quality_worker,
            engine_status_worker,
            health_worker,
        ]
        if pumpportal_watcher is not None:
            self._stoppable.insert(0, pumpportal_watcher)
        if pre_watchlist_worker is not None:
            self._stoppable.insert(3, pre_watchlist_worker)
        if watchlist_momentum_worker is not None:
            self._stoppable.insert(4, watchlist_momentum_worker)
        if aggressive_spike_signal_publisher is not None:
            self._stoppable.insert(4 if pre_watchlist_worker is None else 5, aggressive_spike_signal_publisher)
        if aggressive_spike_worker is not None:
            self._stoppable.insert(11 if aggressive_spike_signal_publisher is None else 12, aggressive_spike_worker)

        # 15. Launch background tasks
        self._tasks = [
            asyncio.create_task(market_snapshot_service.start(), name="market_snapshot_service"),
            asyncio.create_task(pumpswap_watcher.start(), name="pumpswap_watcher"),
            asyncio.create_task(raydium_watcher.start(), name="raydium_watcher"),
            asyncio.create_task(pumpswap_tape_worker.start(), name="pumpswap_tape_worker"),
            asyncio.create_task(raydium_tape_worker.start(), name="raydium_tape_worker"),
            asyncio.create_task(candidate_hard_filter_worker.start(), name="candidate_hard_filter_worker"),
            asyncio.create_task(
                pumpswap_migration_observer_worker.start(),
                name="pumpswap_migration_observer_worker",
            ),
            asyncio.create_task(candidate_quality_worker.start(), name="candidate_quality_worker"),
            asyncio.create_task(candidate_momentum_worker.start(), name="candidate_momentum_worker"),
            asyncio.create_task(candidate_signal_worker.start(), name="candidate_signal_worker"),
            asyncio.create_task(hotlist_momentum_worker.start(), name="hotlist_momentum_worker"),
            asyncio.create_task(signaled_tracking_worker.start(), name="signaled_tracking_worker"),
            asyncio.create_task(sol_price_worker.run(), name="sol_price_worker"),
            asyncio.create_task(health_worker.start(), name="health_worker"),
            asyncio.create_task(signal_quality_worker.start(), name="signal_quality_worker"),
            asyncio.create_task(engine_status_worker.start(), name="engine_status_worker"),
        ]
        if pumpportal_watcher is not None:
            self._tasks.insert(0, asyncio.create_task(pumpportal_watcher.start(), name="pumpportal_watcher"))
        if pre_watchlist_worker is not None:
            self._tasks.insert(3, asyncio.create_task(pre_watchlist_worker.start(), name="pre_watchlist_worker"))
        if watchlist_momentum_worker is not None:
            self._tasks.insert(7 if pre_watchlist_worker is not None else 6, asyncio.create_task(watchlist_momentum_worker.start(), name="watchlist_momentum_worker"))
        if aggressive_spike_worker is not None:
            self._tasks.insert(8 if watchlist_momentum_worker is not None else 7, asyncio.create_task(aggressive_spike_worker.start(), name="aggressive_spike_worker"))
        logger.info("application_tasks_started", count=len(self._tasks))

    async def _log_runtime_config_drift(self, *, defaults: dict[str, str], keys: list[str]) -> None:
        if self._cfg is None:
            return
        for key in keys:
            expected = defaults.get(key)
            if expected is None:
                continue
            live_value = await self._cfg.get(key)
            if live_value is None:
                continue
            if str(live_value) != str(expected):
                logger.warning(
                    "runtime_config_override_detected",
                    key=key,
                    default_value=str(expected),
                    live_value=str(live_value),
                    env_key=f"{BOT_ID}_{key.upper()}",
                    valkey_key=f"{BOT_ID}:config:{key}",
                )

    async def _shutdown(self) -> None:
        logger.info("application_shutting_down")

        # Stop all stoppables gracefully
        for component in reversed(self._stoppable):
            try:
                await asyncio.wait_for(
                    component.stop(),
                    timeout=COMPONENT_STOP_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "component_stop_timeout",
                    component=type(component).__name__,
                    timeout_seconds=COMPONENT_STOP_TIMEOUT_SECONDS,
                )
            except Exception as e:
                logger.warning("component_stop_error",
                               component=type(component).__name__, error=str(e))

        # Cancel background tasks
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._tasks, return_exceptions=True),
                    timeout=TASK_SHUTDOWN_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                pending = [task.get_name() for task in self._tasks if not task.done()]
                logger.warning(
                    "application_task_shutdown_timeout",
                    timeout_seconds=TASK_SHUTDOWN_TIMEOUT_SECONDS,
                    pending_tasks=pending,
                )

        # Close external clients
        if self._rpc:
            await self._rpc.close()
        if self._dex:
            try:
                await self._dex.close()
            except Exception:
                pass
        if self._gecko:
            try:
                await self._gecko.close()
            except Exception:
                pass
        if self._helius:
            try:
                await self._helius.close()
            except Exception:
                pass
        if self._valkey:
            try:
                logger.info("valkey_shutdown_start")
                await self._valkey.disconnect()
                logger.info("valkey_shutdown_complete")
            except Exception as e:
                logger.warning("valkey_shutdown_error", error=str(e))

        logger.info("application_stopped", bot_id=BOT_ID)


if __name__ == "__main__":
    import logging
    import structlog

    _log_level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    _log_level = getattr(logging, _log_level_name, logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        level=_log_level,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(_log_level),
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
    )
    asyncio.run(Application().run())
