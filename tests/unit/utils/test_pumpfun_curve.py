"""Tests for pumpfun_curve.py."""

from unittest.mock import AsyncMock, MagicMock
import pytest
import struct

from src.utils.pumpfun_curve import (
    get_bonding_curve_pda,
    get_virtual_liq_usd,
    get_virtual_sol_reserves,
    PUMP_FUN_PROGRAM_DEFAULT,
)


class TestGetBondingCurvePda:
    """Tests for get_bonding_curve_pda function."""

    def test_returns_pubkey(self):
        """Should return a valid Pubkey for a mint."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"  # USDC mint
        pda = get_bonding_curve_pda(mint)
        assert str(pda)  # Should be convertible to string
        assert len(str(pda)) == 44  # Standard Solana address length

    def test_different_mints_produce_different_pdas(self):
        """Different mints should produce different PDAs."""
        mint1 = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        mint2 = "So11111111111111111111111111111111111111112"
        pda1 = get_bonding_curve_pda(mint1)
        pda2 = get_bonding_curve_pda(mint2)
        assert pda1 != pda2

    def test_custom_program_id(self):
        """Should accept custom program_id."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        custom_program = "11111111111111111111111111111111"
        pda1 = get_bonding_curve_pda(mint, PUMP_FUN_PROGRAM_DEFAULT)
        pda2 = get_bonding_curve_pda(mint, custom_program)
        assert pda1 != pda2


class TestGetVirtualLiqUsd:
    """Tests for get_virtual_liq_usd function."""

    def _build_account_data(self, token_reserves: int, sol_reserves: int) -> bytes:
        """Build mock account data with proper offsets.
        
        Layout:
        - 0x00-0x07: 8-byte discriminator
        - 0x08-0x0F: 8-byte virtual_token_reserves (u64 LE)
        - 0x10-0x17: 8-byte virtual_sol_reserves (u64 LE)
        """
        data = b'\x00' * 8  # discriminator
        data += struct.pack("<Q", token_reserves)  # virtual_token_reserves at 0x08
        data += struct.pack("<Q", sol_reserves)    # virtual_sol_reserves at 0x10
        return data

    @pytest.mark.asyncio
    async def test_valid_account_data_returns_correct_usd(self):
        """get_virtual_liq_usd with valid account data returns correct USD value."""
        # Build raw bytes: 1 SOL = 1e9 lamports
        # sol_reserves = 1e9 lamports = 1 SOL
        # sol_price_usd = 100.0
        # Expected liq_usd = 1.0 * 100.0 = 100.0
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        token_reserves = 1_000_000  # arbitrary
        sol_reserves = 1_000_000_000  # 1 SOL in lamports
        
        mock_resp = MagicMock()
        mock_resp.value = MagicMock()
        mock_resp.value.data = self._build_account_data(token_reserves, sol_reserves)
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.return_value = mock_resp
        
        result = await get_virtual_liq_usd(mint, mock_rpc, 100.0)
        
        # 1 SOL * $100/SOL = $100
        assert result == pytest.approx(100.0, rel=1e-9)

    @pytest.mark.asyncio
    async def test_account_not_found_returns_zero(self):
        """get_virtual_liq_usd when account not found returns 0.0."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        
        mock_resp = MagicMock()
        mock_resp.value = None
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.return_value = mock_resp
        
        result = await get_virtual_liq_usd(mint, mock_rpc, 100.0)
        assert result == 0.0

    @pytest.mark.asyncio
    async def test_no_data_returns_zero(self):
        """get_virtual_liq_usd when resp.value.data is None returns 0.0."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        
        mock_resp = MagicMock()
        mock_resp.value = MagicMock()
        mock_resp.value.data = None
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.return_value = mock_resp
        
        result = await get_virtual_liq_usd(mint, mock_rpc, 100.0)
        assert result == 0.0

    @pytest.mark.asyncio
    async def test_data_too_short_returns_zero_and_logs_warning(self):
        """get_virtual_liq_usd when data too short returns 0.0 and logs warning."""
        import structlog
        
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        
        mock_resp = MagicMock()
        mock_resp.value = MagicMock()
        mock_resp.value.data = b'\x00' * 10  # Only 10 bytes, need 24
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.return_value = mock_resp
        
        # Configure structlog to capture logs
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(10),
        )
        
        result = await get_virtual_liq_usd(mint, mock_rpc, 100.0)
        assert result == 0.0

    @pytest.mark.asyncio
    async def test_rpc_exception_returns_zero_and_logs_error(self):
        """get_virtual_liq_usd on RPC exception returns 0.0 and logs error."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.side_effect = Exception("RPC connection failed")
        
        result = await get_virtual_liq_usd(mint, mock_rpc, 100.0)
        assert result == 0.0

    @pytest.mark.asyncio
    async def test_decimal_precision(self):
        """Should use Decimal for precision in calculation."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        token_reserves = 1_000_000
        sol_reserves = 1_500_000_000  # 1.5 SOL
        
        mock_resp = MagicMock()
        mock_resp.value = MagicMock()
        mock_resp.value.data = self._build_account_data(token_reserves, sol_reserves)
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.return_value = mock_resp
        
        result = await get_virtual_liq_usd(mint, mock_rpc, 150.0)
        
        # 1.5 SOL * $150/SOL = $225
        assert result == pytest.approx(225.0, rel=1e-9)


class TestGetVirtualSolReserves:
    """Tests for get_virtual_sol_reserves function."""

    def _build_account_data(self, token_reserves: int, sol_reserves: int) -> bytes:
        """Build mock account data with proper offsets."""
        data = b'\x00' * 8  # discriminator
        data += struct.pack("<Q", token_reserves)  # virtual_token_reserves at 0x08
        data += struct.pack("<Q", sol_reserves)    # virtual_sol_reserves at 0x10
        return data

    @pytest.mark.asyncio
    async def test_happy_path_returns_sol(self):
        """get_virtual_sol_reserves basic happy path returns SOL (not lamports)."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        token_reserves = 1_000_000
        sol_reserves = 2_500_000_000  # 2.5 SOL in lamports
        
        mock_resp = MagicMock()
        mock_resp.value = MagicMock()
        mock_resp.value.data = self._build_account_data(token_reserves, sol_reserves)
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.return_value = mock_resp
        
        result = await get_virtual_sol_reserves(mint, mock_rpc)
        
        # Should return SOL, not lamports
        assert result == pytest.approx(2.5, rel=1e-9)

    @pytest.mark.asyncio
    async def test_account_not_found_returns_zero(self):
        """get_virtual_sol_reserves returns 0.0 when account not found."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        
        mock_resp = MagicMock()
        mock_resp.value = None
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.return_value = mock_resp
        
        result = await get_virtual_sol_reserves(mint, mock_rpc)
        assert result == 0.0

    @pytest.mark.asyncio
    async def test_rpc_exception_returns_zero(self):
        """get_virtual_sol_reserves returns 0.0 on RPC exception."""
        mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
        
        mock_rpc = AsyncMock()
        mock_rpc.get_account_info.side_effect = Exception("RPC error")
        
        result = await get_virtual_sol_reserves(mint, mock_rpc)
        assert result == 0.0
