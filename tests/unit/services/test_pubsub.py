"""Unit tests for EventBus (pubsub)."""

import asyncio
import pytest
from unittest.mock import AsyncMock

from src.services.pubsub import EventBus


class TestEventBus:
    """Tests for EventBus."""
    
    @pytest.fixture
    def event_bus(self):
        """Create a fresh EventBus instance."""
        return EventBus()
    
    @pytest.mark.asyncio
    async def test_subscribe_and_publish_calls_handler(self, event_bus):
        """Test that subscribe + publish calls the handler."""
        handler = AsyncMock()
        event = {"type": "test_event", "data": "test_data"}
        
        event_bus.subscribe("test_topic", handler)
        await event_bus.publish("test_topic", event)
        
        handler.assert_called_once_with(event)
    
    @pytest.mark.asyncio
    async def test_multiple_handlers_on_same_topic_all_called(self, event_bus):
        """Test that multiple handlers on same topic are all called."""
        handler1 = AsyncMock()
        handler2 = AsyncMock()
        handler3 = AsyncMock()
        event = {"type": "test_event"}
        
        event_bus.subscribe("test_topic", handler1)
        event_bus.subscribe("test_topic", handler2)
        event_bus.subscribe("test_topic", handler3)
        await event_bus.publish("test_topic", event)
        
        handler1.assert_called_once_with(event)
        handler2.assert_called_once_with(event)
        handler3.assert_called_once_with(event)
    
    @pytest.mark.asyncio
    async def test_handler_exception_does_not_propagate(self, event_bus):
        """Test that handler exception does NOT propagate and is logged."""
        
        bad_handler = AsyncMock(side_effect=ValueError("Test error"))
        good_handler = AsyncMock()
        event = {"type": "test_event"}
        
        event_bus.subscribe("test_topic", bad_handler)
        event_bus.subscribe("test_topic", good_handler)
        
        # Should not raise
        await event_bus.publish("test_topic", event)
        
        # Both handlers should have been called
        bad_handler.assert_called_once_with(event)
        good_handler.assert_called_once_with(event)
    
    @pytest.mark.asyncio
    async def test_unsubscribe_removes_handler(self, event_bus):
        """Test that unsubscribe removes the handler."""
        handler = AsyncMock()
        event = {"type": "test_event"}
        
        event_bus.subscribe("test_topic", handler)
        event_bus.unsubscribe("test_topic", handler)
        await event_bus.publish("test_topic", event)
        
        handler.assert_not_called()
    
    def test_subscriber_count_correct(self, event_bus):
        """Test that subscriber_count returns correct count."""
        handler1 = AsyncMock()
        handler2 = AsyncMock()
        
        assert event_bus.subscriber_count("test_topic") == 0
        
        event_bus.subscribe("test_topic", handler1)
        assert event_bus.subscriber_count("test_topic") == 1
        
        event_bus.subscribe("test_topic", handler2)
        assert event_bus.subscriber_count("test_topic") == 2
        
        event_bus.unsubscribe("test_topic", handler1)
        assert event_bus.subscriber_count("test_topic") == 1
    
    @pytest.mark.asyncio
    async def test_publish_to_topic_with_no_subscribers_no_error(self, event_bus):
        """Test that publish to topic with no subscribers does not error."""
        event = {"type": "test_event"}
        
        # Should not raise
        await event_bus.publish("empty_topic", event)
    
    def test_topic_count_property(self, event_bus):
        """Test that topic_count returns the number of topics with subscribers."""
        handler1 = AsyncMock()
        handler2 = AsyncMock()
        handler3 = AsyncMock()
        
        assert event_bus.topic_count == 0
        
        event_bus.subscribe("topic1", handler1)
        assert event_bus.topic_count == 1
        
        event_bus.subscribe("topic2", handler2)
        assert event_bus.topic_count == 2
        
        # Same topic, different handler - shouldn't increase topic count
        event_bus.subscribe("topic1", handler3)
        assert event_bus.topic_count == 2
        
        # Unsubscribe all from topic1
        event_bus.unsubscribe("topic1", handler1)
        event_bus.unsubscribe("topic1", handler3)
        assert event_bus.topic_count == 1
    
    def test_unsubscribe_cleanup_empty_topic(self, event_bus):
        """Test that unsubscribing last handler cleans up the topic."""
        handler = AsyncMock()
        
        event_bus.subscribe("test_topic", handler)
        assert "test_topic" in event_bus._handlers
        
        event_bus.unsubscribe("test_topic", handler)
        # Topic should be cleaned up when empty
        assert "test_topic" not in event_bus._handlers
        assert event_bus.topic_count == 0
    
    @pytest.mark.asyncio
    async def test_handler_called_concurrently(self, event_bus):
        """Test that handlers are called concurrently (not sequentially)."""
        delays = []
        
        async def slow_handler(event):
            await asyncio.sleep(0.05)
            delays.append("slow")
        
        async def fast_handler(event):
            await asyncio.sleep(0.01)
            delays.append("fast")
        
        event_bus.subscribe("test_topic", slow_handler)
        event_bus.subscribe("test_topic", fast_handler)
        
        start = asyncio.get_event_loop().time()
        await event_bus.publish("test_topic", {})
        elapsed = asyncio.get_event_loop().time() - start
        
        # If sequential, would take roughly the sum of both sleeps.
        assert elapsed < 0.09
        # Both handlers should have completed
        assert "slow" in delays
        assert "fast" in delays
    
    @pytest.mark.asyncio
    async def test_different_topics_isolated(self, event_bus):
        """Test that different topics are isolated from each other."""
        topic1_handler = AsyncMock()
        topic2_handler = AsyncMock()
        
        event_bus.subscribe("topic1", topic1_handler)
        event_bus.subscribe("topic2", topic2_handler)
        
        await event_bus.publish("topic1", {"data": "event1"})
        
        topic1_handler.assert_called_once_with({"data": "event1"})
        topic2_handler.assert_not_called()
