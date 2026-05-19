"""Simple in-process async pub/sub bus for decoupled event dispatch.

Usage:
    bus = EventBus()
    
    async def handle_mint(event: NewMintEvent):
        ...
    
    bus.subscribe("new_mint", handle_mint)
    await bus.publish("new_mint", event)
"""

import asyncio
from collections import defaultdict
from typing import Any, Callable, Coroutine

import structlog

logger = structlog.get_logger(__name__)

EventHandler = Callable[[Any], Coroutine]


class EventBus:
    """Async in-process event bus.
    
    Usage:
        bus = EventBus()
        
        async def handle_mint(event: NewMintEvent):
            ...
        
        bus.subscribe("new_mint", handle_mint)
        await bus.publish("new_mint", event)
    """
    
    def __init__(self):
        self._handlers: dict[str, list[EventHandler]] = defaultdict(list)
        logger.debug("event_bus_initialized")
    
    def subscribe(self, topic: str, handler: EventHandler) -> None:
        """Subscribe a handler to a topic.
        
        Args:
            topic: The topic to subscribe to (plain string)
            handler: Async callback function to call when events are published
        """
        if handler not in self._handlers[topic]:
            self._handlers[topic].append(handler)
            logger.debug(
                "event_bus_subscribed",
                topic=topic,
                handler=handler.__name__,
                subscriber_count=len(self._handlers[topic]),
            )
    
    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        """Unsubscribe a handler from a topic.
        
        Args:
            topic: The topic to unsubscribe from
            handler: The handler to remove
        """
        if topic in self._handlers and handler in self._handlers[topic]:
            self._handlers[topic].remove(handler)
            logger.debug(
                "event_bus_unsubscribed",
                topic=topic,
                handler=handler.__name__,
                subscriber_count=len(self._handlers[topic]),
            )
            # Clean up empty topic lists
            if not self._handlers[topic]:
                del self._handlers[topic]
    
    async def publish(self, topic: str, event: Any) -> None:
        """Publish an event to all subscribers of a topic.
        
        Calls all handlers for the topic concurrently using asyncio.gather
        with return_exceptions=True. Logs each exception individually,
        but never propagates errors.
        
        Args:
            topic: The topic to publish to
            event: The event data to send to handlers
        """
        handlers = self._handlers.get(topic, [])
        
        if not handlers:
            logger.debug("event_bus_no_subscribers", topic=topic)
            return
        
        logger.debug(
            "event_bus_publishing",
            topic=topic,
            handler_count=len(handlers),
            event_type=type(event).__name__,
        )
        
        # Call all handlers concurrently
        results = await asyncio.gather(
            *[self._safe_call(handler, event) for handler in handlers],
            return_exceptions=True,
        )
        
        # Log any errors
        for handler, result in zip(handlers, results):
            if isinstance(result, Exception):
                logger.error(
                    "event_bus_handler_error",
                    topic=topic,
                    handler=handler.__name__,
                    error=str(result),
                    error_type=type(result).__name__,
                )
    
    async def _safe_call(self, handler: EventHandler, event: Any) -> Any:
        """Safely call a handler, catching any exceptions."""
        try:
            return await handler(event)
        except Exception as e:
            return e
    
    @property
    def topic_count(self) -> int:
        """Get the number of topics with subscribers."""
        return len(self._handlers)
    
    def subscriber_count(self, topic: str) -> int:
        """Get the number of subscribers for a topic."""
        return len(self._handlers.get(topic, []))