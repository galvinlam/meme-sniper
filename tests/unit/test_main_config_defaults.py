import pytest

from src.main import (
    BOOTSTRAP_DEFAULTS,
    _resolve_solana_wss_url,
    _resolve_transaction_rpc_http,
)


class _StubConfig:
    def __init__(self, values: dict[str, str]):
        self.values = values

    async def get(self, key: str):
        return self.values.get(key)

    async def get_bool(self, key: str, default: bool = False):
        value = self.values.get(key)
        if value is None:
            return default
        return str(value).strip().lower() in {"1", "true", "yes", "on"}


def test_pumpswap_direct_defaults_are_disabled():
    assert BOOTSTRAP_DEFAULTS["pumpswap_direct_force_disabled"] == "true"
    assert BOOTSTRAP_DEFAULTS["enable_pumpswap_direct_audit_retention"] == "true"
    assert BOOTSTRAP_DEFAULTS["enable_pumpswap_direct_evaluation"] == "false"
    assert BOOTSTRAP_DEFAULTS["enable_pumpswap_direct_trading"] == "false"
    assert BOOTSTRAP_DEFAULTS["enable_pumpswap_direct_signal_emission"] == "false"
    assert BOOTSTRAP_DEFAULTS["pumpswap_direct_audit_window_seconds"] == "900.0"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_age_seconds_pumpswap"] == "25.0"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_liq_usd_pumpswap"] == "70000.0"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_total_trades_pumpswap"] == "18"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_m5_buys_pumpswap"] == "6"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_m5_buyers_pumpswap"] == "6"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_unique_traders_pumpswap"] == "6"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_buy_pressure_ratio_pumpswap"] == "0.80"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_tape_volume_m5_usd_pumpswap"] == "25.0"
    assert BOOTSTRAP_DEFAULTS["candidate_momentum_direct_pool_scalp_audit_min_price_change_m1_pumpswap"] == "5.0"
    assert BOOTSTRAP_DEFAULTS["enable_transaction_rpc"] == "false"
    assert BOOTSTRAP_DEFAULTS["transaction_rpc_http"] == ""
    assert BOOTSTRAP_DEFAULTS["transaction_rpc_max_attempts"] == "2"
    assert BOOTSTRAP_DEFAULTS["transaction_rpc_retry_backoff_seconds"] == "0.5"
    assert BOOTSTRAP_DEFAULTS["transaction_missing_cache_ttl_seconds"] == "0.75"
    assert BOOTSTRAP_DEFAULTS["pumpswap_tape_transaction_global_min_interval_seconds"] == "1.0"
    assert BOOTSTRAP_DEFAULTS["pumpswap_tape_transaction_rate_limit_cooldown_seconds"] == "30.0"


@pytest.mark.asyncio
async def test_solana_wss_prefers_explicit_free_wss_over_derived_provider_url():
    cfg = _StubConfig(
        {
            "solana_wss_url": "wss://api.mainnet-beta.solana.com",
            "helius_api_key": "helius-key",
            "helius_rpc_http": "https://mainnet.helius-rpc.com/?api-key=helius-key",
        }
    )

    assert await _resolve_solana_wss_url(cfg) == "wss://api.mainnet-beta.solana.com"


@pytest.mark.asyncio
async def test_solana_wss_defaults_to_free_public_endpoint_when_unset():
    cfg = _StubConfig(
        {
            "solana_wss_url": "",
            "helius_api_key": "helius-key",
            "helius_rpc_http": "https://mainnet.helius-rpc.com/?api-key=helius-key",
        }
    )

    assert await _resolve_solana_wss_url(cfg) == "wss://api.mainnet-beta.solana.com"


@pytest.mark.asyncio
async def test_transaction_rpc_prefers_generic_config_over_legacy_triton():
    cfg = _StubConfig(
        {
            "enable_transaction_rpc": "true",
            "transaction_rpc_http": "https://api.mainnet-beta.solana.com",
            "enable_triton_rpc": "true",
            "triton_rpc_http": "https://triton.rpc.example",
        }
    )

    enabled, url, source = await _resolve_transaction_rpc_http(cfg)

    assert enabled is True
    assert url == "https://api.mainnet-beta.solana.com"
    assert source == "transaction_rpc_http"


@pytest.mark.asyncio
async def test_transaction_rpc_falls_back_to_legacy_triton_config():
    cfg = _StubConfig(
        {
            "enable_transaction_rpc": "false",
            "transaction_rpc_http": "",
            "enable_triton_rpc": "true",
            "triton_rpc_http": "https://triton.rpc.example",
        }
    )

    enabled, url, source = await _resolve_transaction_rpc_http(cfg)

    assert enabled is True
    assert url == "https://triton.rpc.example"
    assert source == "triton_rpc_http"
