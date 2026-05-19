"""Valkey key schema and key builder functions.

Pure constants / key-builder functions. No I/O.

Key patterns from PLANNING.md:
- SOL Price: sol:price:*
- Watchlist: watchlist:{mint}
- Hotlist: hotlist:{mint}
- Signaled: signaled (SET)
"""

# SOL Price keys
SOL_PRICE_USD = "sol:price:usd"
SOL_PRICE_CHANGE_60M = "sol:price:change_60m"
SOL_PRICE_CHANGE_24H = "sol:price:change_24h"
SOL_PRICE_UPDATED_AT = "sol:price:updated_at"

# Index keys (SETs of mint addresses)
WATCHLIST_SET = "watchlist"
HOTLIST_SET = "hotlist"
SIGNALED_SET = "signaled"


def watchlist_key(mint: str) -> str:
    """Build Valkey key for watchlist entry.
    
    Args:
        mint: Token mint address
        
    Returns:
        Valkey key like "watchlist:{mint}"
    """
    return f"watchlist:{mint}"


def hotlist_key(mint: str) -> str:
    """Build Valkey key for hotlist entry.
    
    Args:
        mint: Token mint address
        
    Returns:
        Valkey key like "hotlist:{mint}"
    """
    return f"hotlist:{mint}"


def config_key(bot_id: str, key: str) -> str:
    """Build Valkey key for configuration value.
    
    Args:
        bot_id: Bot identifier prefix
        key: Config key name
        
    Returns:
        Valkey key like "{bot_id}:config:{key}"
    """
    return f"{bot_id}:config:{key.lower()}"