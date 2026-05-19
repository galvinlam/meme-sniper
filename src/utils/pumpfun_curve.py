"""PumpFun bonding curve virtual liquidity reader."""

import struct
from decimal import Decimal

import structlog
from solana.rpc.async_api import AsyncClient
from solders.pubkey import Pubkey

logger = structlog.get_logger(__name__)

# Read from ConfigManager key "pump_fun_program_id" — fallback to this default
PUMP_FUN_PROGRAM_DEFAULT = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"


def get_bonding_curve_pda(mint: str, program_id: str = PUMP_FUN_PROGRAM_DEFAULT) -> Pubkey:
    """Derive the bonding curve PDA for a mint."""
    mint_pk = Pubkey.from_string(mint)
    pump_program = Pubkey.from_string(program_id)
    pda, _ = Pubkey.find_program_address(
        [b"bonding-curve", bytes(mint_pk)],
        pump_program,
    )
    return pda


async def get_virtual_liq_usd(
    mint: str,
    rpc: AsyncClient,
    sol_price_usd: float,
    program_id: str = PUMP_FUN_PROGRAM_DEFAULT,
) -> float:
    """
    Compute PumpFun virtual liquidity in USD from bonding curve account.

    Returns 0.0 if:
    - Account not found (token graduated or doesn't exist)
    - Data too short
    - Any RPC error

    Data layout (offsets into raw account data):
    - 0x08 (8): virtual_token_reserves u64 LE
    - 0x10 (16): virtual_sol_reserves u64 LE
    """
    try:
        pda = get_bonding_curve_pda(mint, program_id)
        resp = await rpc.get_account_info(pda)

        if not resp.value or not resp.value.data:
            logger.debug("pumpfun_curve_no_account", mint=mint)
            return 0.0

        data = resp.value.data
        if len(data) < 0x18:  # need at least 24 bytes
            logger.warning("pumpfun_curve_data_too_short", mint=mint, length=len(data))
            return 0.0

        virtual_sol_offset = 0x10
        virtual_sol_lamports = struct.unpack("<Q", data[virtual_sol_offset:virtual_sol_offset + 8])[0]
        virtual_sol = virtual_sol_lamports / 1e9

        liq_usd = float(Decimal(str(virtual_sol)) * Decimal(str(sol_price_usd)))
        logger.debug("pumpfun_curve_liq_usd", mint=mint, virtual_sol=virtual_sol, liq_usd=liq_usd)
        return liq_usd

    except Exception as e:
        logger.error("pumpfun_curve_error", mint=mint, error=str(e))
        return 0.0


async def get_virtual_sol_reserves(
    mint: str,
    rpc: AsyncClient,
    program_id: str = PUMP_FUN_PROGRAM_DEFAULT,
) -> float:
    """Returns raw virtual SOL reserves (not USD). Returns 0.0 on any error."""
    try:
        pda = get_bonding_curve_pda(mint, program_id)
        resp = await rpc.get_account_info(pda)

        if not resp.value or not resp.value.data:
            logger.debug("pumpfun_curve_no_account", mint=mint)
            return 0.0

        data = resp.value.data
        if len(data) < 0x18:  # need at least 24 bytes
            logger.warning("pumpfun_curve_data_too_short", mint=mint, length=len(data))
            return 0.0

        virtual_sol_offset = 0x10
        virtual_sol_lamports = struct.unpack("<Q", data[virtual_sol_offset:virtual_sol_offset + 8])[0]
        virtual_sol = virtual_sol_lamports / 1e9

        logger.debug("pumpfun_curve_sol_reserves", mint=mint, virtual_sol=virtual_sol)
        return virtual_sol

    except Exception as e:
        logger.error("pumpfun_curve_error", mint=mint, error=str(e))
        return 0.0
