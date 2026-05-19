"""SOL/USD price polling worker — refreshes every poll_seconds."""
import asyncio
import structlog
from src.infrastructure.yahoo_client import YahooClient, YahooClientError
# StateStore imported lazily to avoid circular imports at type-check time
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.state.store import StateStore

logger = structlog.get_logger(__name__)

class SolPriceWorker:
    def __init__(self, yahoo_client: YahooClient, state_store: "StateStore", poll_seconds: int = 60):
        self._yahoo = yahoo_client
        self._store = state_store
        self._poll_seconds = poll_seconds

    async def run(self) -> None:
        logger.info("sol_price_worker_starting", poll_seconds=self._poll_seconds)
        try:
            while True:
                await self._fetch_and_store()
                await asyncio.sleep(self._poll_seconds)
        except asyncio.CancelledError:
            logger.info("sol_price_worker_stopped")
            raise

    async def _fetch_and_store(self) -> None:
        try:
            price_data = await self._yahoo.fetch_price()
            await self._store.set_sol_price(
                usd=price_data["usd"],
                change_60m=price_data["change_60m"],
                change_24h=price_data["change_24h"],
            )
            logger.info("sol_price_stored", usd=price_data["usd"])
        except YahooClientError as e:
            logger.error("sol_price_fetch_failed", error=str(e))
        except Exception as e:
            logger.error("sol_price_unexpected_error", error=str(e))
