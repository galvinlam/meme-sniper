"""Configuration manager with live Valkey reads and environment precedence.

Adapted from ConfigClient + ConfigManager patterns.

Design rules:
- Config precedence: Env var (SE_<KEY>) → Valkey ({bot_id}:config:{key}) → Error (ConfigError)
- No hardcoded values - every threshold comes from ConfigManager
- Write-on-miss bootstrap: ConfigManager writes defaults to Valkey only if key doesn't exist
- All config reads are live - no in-process caching
- Type coercion based on settings schema
"""

import os
from typing import List, Optional, TypeVar

from valkey.asyncio import Valkey

from src.utils.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


class ConfigError(Exception):
    """Raised when a configuration key is missing from both environment and Valkey."""
    pass


class ConfigManager:
    """Configuration manager with live Valkey reads and environment precedence.
    
    Precedence:
    1. Environment variable (SE_{KEY})
    2. Valkey store ({bot_id}:config:{key})
    3. ABEND - raises ConfigError if not found in either source
    
    NO CACHING: Every method call performs a direct read.
    WRITE-ON-MISS: Bootstrap only writes if key doesn't exist (SETNX semantics).
    
    Args:
        valkey: Async Valkey client instance
        bot_id: Bot identifier prefix for Valkey keys (default: "meme-hunter")
    """
    
    def __init__(self, valkey: Valkey, bot_id: str = "meme-hunter"):
        self._valkey = valkey
        self._bot_id = bot_id
        self._prefix = f"{bot_id}:config"
        self._env_prefix = f"{bot_id.upper().replace('-', '_')}_"
    
    def _get_env_key(self, key: str) -> str:
        """Convert config key to environment variable name.
        
        Args:
            key: Config key (e.g. "valkey_host")
            
        Returns:
            Environment variable name (e.g. "MEME_HUNTER_VALKEY_HOST")
        """
        return f"{self._env_prefix}{key.upper()}"
    
    def _get_valkey_key(self, key: str) -> str:
        """Convert config key to Valkey key format.
        
        Args:
            key: Config key (e.g. "valkey_host")
            
        Returns:
            Valkey key (e.g. "meme-hunter:config:valkey_host")
        """
        return f"{self._prefix}:{key.lower()}"
    
    async def _get_raw(self, key: str) -> Optional[str]:
        """Get raw config value from environment or Valkey.
        
        Precedence:
        1. Environment variable (SE_{KEY})
        2. Valkey ({bot_id}:config:{key})
        
        Args:
            key: Config key to retrieve
            
        Returns:
            Raw string value or None if not found
        """
        # Check environment variable first
        env_key = self._get_env_key(key)
        env_value = os.environ.get(env_key)
        if env_value is not None:
            logger.debug("config_from_env", key=key, env_key=env_key)
            return env_value
        
        # Fall back to Valkey
        valkey_key = self._get_valkey_key(key)
        valkey_value = await self._valkey.get(valkey_key)
        if valkey_value is not None:
            logger.debug("config_from_valkey", key=key, valkey_key=valkey_key)
            # Handle both bytes and string returns
            if isinstance(valkey_value, bytes):
                return valkey_value.decode("utf-8")
            return str(valkey_value)
        
        return None
    
    async def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Get configuration value as string.
        
        Args:
            key: Config key to retrieve
            default: Default value if key not found
            
        Returns:
            Config value as string, or default if not found
        """
        value = await self._get_raw(key)
        if value is None:
            return default
        return value
    
    async def get_int(self, key: str, default: Optional[int] = None) -> int:
        """Get configuration value as integer.
        
        Args:
            key: Config key to retrieve
            default: Default value if key not found
            
        Returns:
            Config value as int, or default if not found (0 if default is None)
            
        Raises:
            ConfigError: If value cannot be parsed as int
        """
        value = await self._get_raw(key)
        if value is None:
            if default is not None:
                return default
            raise ConfigError(
                f"Config key '{key}' not found in environment ({self._get_env_key(key)}) "
                f"or Valkey ({self._get_valkey_key(key)})"
            )
        try:
            return int(value)
        except ValueError as e:
            raise ConfigError(
                f"Config key '{key}' value '{value}' cannot be parsed as int"
            ) from e
    
    async def get_float(self, key: str, default: Optional[float] = None) -> float:
        """Get configuration value as float.
        
        Args:
            key: Config key to retrieve
            default: Default value if key not found
            
        Returns:
            Config value as float, or default if not found (0.0 if default is None)
            
        Raises:
            ConfigError: If value cannot be parsed as float
        """
        value = await self._get_raw(key)
        if value is None:
            if default is not None:
                return default
            raise ConfigError(
                f"Config key '{key}' not found in environment ({self._get_env_key(key)}) "
                f"or Valkey ({self._get_valkey_key(key)})"
            )
        try:
            return float(value)
        except ValueError as e:
            raise ConfigError(
                f"Config key '{key}' value '{value}' cannot be parsed as float"
            ) from e
    
    async def get_bool(self, key: str, default: Optional[bool] = None) -> bool:
        """Get configuration value as boolean.
        
        Truthy values: "true", "1", "yes", "on" (case-insensitive)
        Falsy values: "false", "0", "no", "off" (case-insensitive)
        
        Args:
            key: Config key to retrieve
            default: Default value if key not found
            
        Returns:
            Config value as bool, or default if not found (False if default is None)
            
        Raises:
            ConfigError: If value cannot be parsed as bool
        """
        value = await self._get_raw(key)
        if value is None:
            if default is not None:
                return default
            raise ConfigError(
                f"Config key '{key}' not found in environment ({self._get_env_key(key)}) "
                f"or Valkey ({self._get_valkey_key(key)})"
            )
        
        value_lower = value.lower().strip()
        
        if value_lower in ("true", "1", "yes", "on"):
            return True
        if value_lower in ("false", "0", "no", "off"):
            return False
        
        raise ConfigError(
            f"Config key '{key}' value '{value}' cannot be parsed as bool. "
            "Expected: true/false, 1/0, yes/no, on/off"
        )
    
    async def get_list(self, key: str, delimiter: str = ",") -> List[str]:
        """Get configuration value as list of strings.
        
        Splits the raw value by delimiter and strips whitespace from each element.
        Empty strings are filtered out.
        
        Args:
            key: Config key to retrieve
            delimiter: String delimiter for splitting (default: ",")
            
        Returns:
            List of config values as strings
            
        Raises:
            ConfigError: If key not found
        """
        value = await self._get_raw(key)
        if value is None:
            raise ConfigError(
                f"Config key '{key}' not found in environment ({self._get_env_key(key)}) "
                f"or Valkey ({self._get_valkey_key(key)})"
            )
        if not value.strip():
            return []
        
        items = [item.strip() for item in value.split(delimiter)]
        return [item for item in items if item]  # Filter empty strings
    
    async def require(self, key: str) -> str:
        """Get required configuration value.
        
        Args:
            key: Config key to retrieve
            
        Returns:
            Config value as string
            
        Raises:
            ConfigError: If key not found in environment or Valkey
        """
        value = await self._get_raw(key)
        if value is None:
            raise ConfigError(
                f"Config key '{key}' not found in environment ({self._get_env_key(key)}) "
                f"or Valkey ({self._get_valkey_key(key)})"
            )
        return value
    
    async def bootstrap(self, defaults: dict[str, str]) -> None:
        """Write default configuration values to Valkey (write-on-miss only).
        
        Uses SETNX semantics - only writes if the key doesn't already exist.
        This prevents overwriting live config changes on restart.
        
        Args:
            defaults: Dictionary of config key -> default value mappings
        """
        for key, value in defaults.items():
            valkey_key = self._get_valkey_key(key)
            # Check if key exists
            exists = await self._valkey.exists(valkey_key)
            if not exists:
                await self._valkey.set(valkey_key, str(value))
                logger.info("config_bootstrapped", key=key, valkey_key=valkey_key)
            else:
                logger.debug("config_already_exists", key=key, valkey_key=valkey_key)
