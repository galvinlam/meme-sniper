"""Valkey client wrapper for async Redis/Valkey operations.

ValkeyClient wraps valkey.asyncio and provides:
- Connection management with configurable params
- Health check via ping()
- Raw client access for direct use by other components
- Logging of all connection events
"""

import os
import gc
import asyncio
from typing import Optional

from valkey.asyncio import Valkey

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ValkeyClient:
    """Async Valkey client wrapper.
    
    Reads connection params from environment:
    - SE_VALKEY_HOST (default: localhost)
    - SE_VALKEY_PORT (default: 6379)
    - SE_VALKEY_PASS (default: None)
    
    Usage:
        client = ValkeyClient()
        await client.connect()
        raw_client = client.client  # Access raw Valkey instance
        await client.disconnect()
    """
    
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        password: Optional[str] = None,
    ):
        """Initialize ValkeyClient.
        
        Args:
            host: Valkey host. Defaults to SE_VALKEY_HOST env var or localhost.
            port: Valkey port. Defaults to SE_VALKEY_PORT env var or 6379.
            password: Valkey password. Defaults to SE_VALKEY_PASS env var or None.
        """
        self._host = host or os.environ.get("SE_VALKEY_HOST", "localhost")
        self._port = port or int(os.environ.get("SE_VALKEY_PORT", "6379"))
        self._password = password or os.environ.get("SE_VALKEY_PASS") or None
        self._client: Optional[Valkey] = None
        self._logger = logger.bind(
            host=self._host,
            port=self._port,
        )
    
    @property
    def client(self) -> Valkey:
        """Get the raw Valkey client instance.
        
        Returns:
            The underlying Valkey client.
            
        Raises:
            RuntimeError: If not connected.
        """
        if self._client is None:
            raise RuntimeError("ValkeyClient not connected. Call connect() first.")
        return self._client
    
    async def connect(self) -> None:
        """Connect to Valkey.
        
        Logs connection attempt and success.
        """
        self._logger.info("valkey_connecting")
        try:
            self._client = Valkey(
                host=self._host,
                port=self._port,
                password=self._password,
                decode_responses=True,
            )
            # Verify connection with ping
            await self.ping()
            self._logger.info("valkey_connected")
        except Exception as e:
            self._logger.error("valkey_connection_failed", error=str(e))
            raise
    
    async def disconnect(self) -> None:
        """Disconnect from Valkey.
        
        Logs disconnection. Safe to call even if not connected.
        """
        if self._client is not None:
            self._logger.info("valkey_disconnecting")
            client = self._client
            self._client = None
            pool = client.connection_pool
            try:
                # Explicitly close the client and its pool before the event loop shuts down.
                await client.aclose(close_connection_pool=True)
            except AttributeError:
                await client.close(close_connection_pool=True)
            finally:
                try:
                    await pool.disconnect(inuse_connections=True)
                except Exception:
                    pass
                try:
                    pool.reset()
                except Exception:
                    pass
                gc.collect()
                await asyncio.sleep(0)
            self._logger.info("valkey_disconnected")
    
    async def ping(self) -> bool:
        """Ping Valkey to verify connectivity.
        
        Returns:
            True if ping succeeds, False otherwise.
        """
        if self._client is None:
            return False
        try:
            result = await self._client.ping()
            return result is True
        except Exception as e:
            self._logger.warning("valkey_ping_failed", error=str(e))
            return False
