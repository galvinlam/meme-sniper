"""PumpPortal watcher - thin wrapper around PumpPortalClient."""

import structlog
from src.infrastructure.pumpportal_client import (
    PumpPortalClient,
    RawNewMintMessage,
    RawMigrationMessage,
)
from src.services.pubsub import EventBus
from src.domain.events import NewMintEvent, GraduationEvent
from src.domain.candidate_factory import canonical_pool_address
from src.domain.models import SourcePlatform, TradeVenue, DetectionMode
from src.services.activity_store import ActivityStore
from src.utils.health import HealthReporter

logger = structlog.get_logger(__name__)


class PumpPortalWatcher:
    """
    Subscribes to PumpPortal WSS feed.
    Translates raw messages → NewMintEvent / GraduationEvent.
    Publishes to EventBus.
    Reports health.
    """

    def __init__(
        self,
        client: PumpPortalClient,
        event_bus: EventBus,
        activity_store: ActivityStore | None = None,
        subscribe_new_tokens: bool = True,
        subscribe_migrations: bool = True,
    ):
        self.client = client
        self.event_bus = event_bus
        self.activity_store = activity_store
        self.subscribe_new_tokens = subscribe_new_tokens
        self.subscribe_migrations = subscribe_migrations
        self._running = False
        self._health_reporter = HealthReporter("pumpportal_watcher")

    async def start(self) -> None:
        """Connect and start listening. Runs until stop() called. Auto-reconnects on error."""
        self._running = True
        self.client.subscribe(self._on_message)
        try:
            await self.client.connect()
            if self.subscribe_new_tokens:
                await self.client.subscribe_new_tokens()
            if self.subscribe_migrations:
                await self.client.subscribe_migrations()
            self._health_reporter.report_healthy()
            logger.info(
                "pumpportal_watcher_started",
                subscribe_new_tokens=self.subscribe_new_tokens,
                subscribe_migrations=self.subscribe_migrations,
            )
        except Exception as e:
            self._health_reporter.report_unhealthy()
            logger.error("pumpportal_watcher_start_failed", error=str(e))
            raise

    async def stop(self) -> None:
        """Graceful shutdown."""
        self._running = False
        self.client.unsubscribe(self._on_message)
        await self.client.disconnect()
        self._health_reporter.report_unhealthy()
        logger.info("pumpportal_watcher_stopped")

    async def _on_message(self, message) -> None:
        """Route message to appropriate handler."""
        if isinstance(message, RawNewMintMessage):
            await self._handle_new_mint(message)
        elif isinstance(message, RawMigrationMessage):
            await self._handle_migration(message)
        else:
            # Ignore trade messages for now
            pass

    async def _handle_new_mint(self, raw: RawNewMintMessage) -> None:
        """
        Parse raw new mint message → NewMintEvent → publish.
        Fields to extract: mint, metadata_uri (or uri), name, symbol.
        Log: logger.info("new_mint_received", mint=..., name=...)
        Skip if mint is missing. Never raises.
        """
        try:
            if not raw.mint:
                logger.warning("new_mint_missing_mint", raw_signature=raw.signature)
                return

            event = NewMintEvent(
                signature=raw.signature,
                mint=raw.mint,
                name=raw.name,
                symbol=raw.symbol,
                uri=raw.uri,
                bonding_curve_key=raw.bonding_curve_key,
                trader_public_key=raw.trader_public_key,
                initial_buy=raw.initial_buy,
                sol_amount=raw.sol_amount,
                v_tokens_in_bonding_curve=raw.v_tokens_in_bonding_curve,
                v_sol_in_bonding_curve=raw.v_sol_in_bonding_curve,
                market_cap_sol=raw.market_cap_sol,
                pool=raw.pool,
            )

            await self.event_bus.publish("new_mint", event)
            if self.activity_store is not None:
                await self.activity_store.record("pumpportal_new_mint", raw.mint)
            logger.info("new_mint_received", mint=raw.mint, name=raw.name, symbol=raw.symbol)
        except Exception as e:
            logger.warning("handle_new_mint_error", error=str(e), mint=getattr(raw, 'mint', None))
            # Never raises

    async def _handle_migration(self, raw: RawMigrationMessage) -> None:
        """
        Parse raw migration message → GraduationEvent → publish.
        Fields to extract: mint, pool_address (or equivalent).
        Log: logger.info("graduation_received", mint=...)
        Skip if mint is missing. Never raises.
        """
        try:
            if not raw.mint:
                logger.warning("graduation_missing_mint", raw_signature=raw.signature)
                return

            event = GraduationEvent(
                signature=raw.signature,
                mint=raw.mint,
                raydium_pool=canonical_pool_address(raw.pool),
                is_pump_migration=True,  # PumpPortal migration
                source_platform=SourcePlatform.PUMPFUN,
                trade_venue=TradeVenue.PUMPSWAP,
                detection_mode=DetectionMode.GRADUATION,
            )

            await self.event_bus.publish("graduation", event)
            if self.activity_store is not None:
                await self.activity_store.record("pumpportal_graduation", raw.mint)
            logger.info("graduation_received", mint=raw.mint, pool=raw.pool)
        except Exception as e:
            logger.warning("handle_migration_error", error=str(e), mint=getattr(raw, 'mint', None))
            # Never raises
