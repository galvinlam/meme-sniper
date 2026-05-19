"""Structured logging configuration for meme-hunter.

Configure structlog with:
- JSON renderer in production (detect via SE_LOG_FORMAT=json)
- Console renderer in dev (default)
- Shared get_logger convenience wrapper
- Include bot_id in every log record if set
"""

import os
import sys

import structlog


def configure_logging() -> None:
    """Configure structlog with appropriate renderers based on environment."""
    is_json_format = os.environ.get("SE_LOG_FORMAT", "").lower() == "json"
    
    # Get bot_id from environment for log context
    bot_id = os.environ.get("BOT_ID") or os.environ.get("SE_BOT_ID", "meme-hunter")
    
    # Base processors shared between all formats
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.ExtraAdder(),
    ]
    
    # Add bot_id to log context if set
    def add_bot_id(
        logger: structlog.types.WrappedLogger,
        _method_name: str,
        event_dict: structlog.types.EventDict,
    ) -> structlog.types.EventDict:
        """Add bot_id to every log record."""
        event_dict["bot_id"] = bot_id
        return event_dict
    
    if is_json_format:
        # Production: JSON renderer for structured logging
        structlog.configure(
            processors=shared_processors
            + [
                add_bot_id,
                structlog.processors.dict_tracebacks,
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(20),  # INFO level
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(),
            cache_logger_on_first_use=False,
        )
    else:
        # Development: Console renderer with colors
        structlog.configure(
            processors=shared_processors
            + [
                add_bot_id,
                structlog.dev.ConsoleRenderer(
                    colors=sys.stdout.isatty(),
                    exception_formatter=structlog.dev.rich_traceback,
                ),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(20),  # INFO level
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(),
            cache_logger_on_first_use=False,
        )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Get a structlog logger instance.
    
    Args:
        name: Logger name, typically __name__ from the calling module.
        
    Returns:
        A configured structlog logger.
    """
    return structlog.get_logger(name)


# Auto-configure on import
configure_logging()
