"""Tests for domain events."""

import time


from src.domain.events import (
    NewMintEvent,
    GraduationEvent,
    PreWatchlistAddedEvent,
    WatchlistPromotedEvent,
    HotlistEnteredEvent,
    SignalEmittedEvent,
    DiscardedEvent,
    NewRaydiumPoolEvent,
    TokenCandidateDetectedEvent,
)
from src.domain.models import (
    PreWatchlistEntry,
    WatchlistEntry,
    HotlistEntry,
    BuySignal,
    SocialLinks,
    TokenCandidate,
    SourcePlatform,
    TradeVenue,
    DetectionMode,
)


class TestNewMintEvent:
    """Tests for NewMintEvent."""
    
    def test_instantiation(self):
        """Test that NewMintEvent can be instantiated with all required fields."""
        event = NewMintEvent(
            signature="sig123",
            mint="mint123",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            bonding_curve_key="bc_key",
            trader_public_key="trader123",
            initial_buy=1000.0,
            sol_amount=1.5,
            v_tokens_in_bonding_curve=1000000.0,
            v_sol_in_bonding_curve=20.0,
            market_cap_sol=5000.0,
            pool="pump",
        )
        
        assert event.signature == "sig123"
        assert event.mint == "mint123"
        assert event.name == "Test Token"
        assert event.symbol == "TEST"
        assert event.uri == "ipfs://test"
        assert event.bonding_curve_key == "bc_key"
        assert event.trader_public_key == "trader123"
        assert event.initial_buy == 1000.0
        assert event.sol_amount == 1.5
        assert event.v_tokens_in_bonding_curve == 1000000.0
        assert event.v_sol_in_bonding_curve == 20.0
        assert event.market_cap_sol == 5000.0
        assert event.pool == "pump"
    
    def test_received_at_default(self):
        """Test that received_at defaults to current time."""
        before = time.time()
        event = NewMintEvent(
            signature="sig123",
            mint="mint123",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            bonding_curve_key="bc_key",
            trader_public_key="trader123",
            initial_buy=1000.0,
            sol_amount=1.5,
            v_tokens_in_bonding_curve=1000000.0,
            v_sol_in_bonding_curve=20.0,
            market_cap_sol=5000.0,
            pool="pump",
        )
        after = time.time()
        
        assert before <= event.received_at <= after


class TestGraduationEvent:
    """Tests for GraduationEvent."""
    
    def test_instantiation_without_pre_watchlist(self):
        """Test that GraduationEvent can be instantiated without pre_watchlist_entry."""
        event = GraduationEvent(
            signature="sig456",
            mint="mint456",
            raydium_pool="pool789",
            is_pump_migration=True,
        )
        
        assert event.signature == "sig456"
        assert event.mint == "mint456"
        assert event.raydium_pool == "pool789"
        assert event.is_pump_migration is True
        assert event.pre_watchlist_entry is None
        assert event.source_platform == SourcePlatform.PUMPFUN
        assert event.trade_venue == TradeVenue.RAYDIUM
        assert event.detection_mode == DetectionMode.GRADUATION
    
    def test_instantiation_with_pre_watchlist(self):
        """Test that GraduationEvent can be instantiated with pre_watchlist_entry."""
        watchlist_entry = WatchlistEntry(
            mint="mint456",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(twitter="https://twitter.com/test"),
            discovered_at=time.time() - 3600,
            promoted_at=time.time() - 1800,
            liq_usd=5000.0,
            social_score=40.0,
            liq_score=50.0,
            prescore=45.0,
        )
        
        event = GraduationEvent(
            signature="sig456",
            mint="mint456",
            raydium_pool="pool789",
            is_pump_migration=False,
            pre_watchlist_entry=watchlist_entry,
        )
        
        assert event.pre_watchlist_entry == watchlist_entry
        assert event.pre_watchlist_entry.mint == "mint456"
    
    def test_received_at_default(self):
        """Test that received_at defaults to current time."""
        before = time.time()
        event = GraduationEvent(
            signature="sig456",
            mint="mint456",
            raydium_pool="pool789",
            is_pump_migration=True,
        )
        after = time.time()
        
        assert before <= event.received_at <= after


class TestNewRaydiumPoolEvent:
    def test_defaults_include_normalized_taxonomy(self):
        event = NewRaydiumPoolEvent(
            mint="mint789",
            pool_address="pool123",
            creator="creator456",
        )

        assert event.source_platform == SourcePlatform.RAYDIUM_DIRECT
        assert event.trade_venue == TradeVenue.RAYDIUM
        assert event.detection_mode == DetectionMode.DIRECT_POOL


class TestTokenCandidateDetectedEvent:
    def test_wraps_normalized_candidate(self):
        candidate = TokenCandidate(
            mint="mintabc",
            source_platform=SourcePlatform.PUMPFUN,
            trade_venue=TradeVenue.PUMPSWAP,
            detection_mode=DetectionMode.BONDING,
        )

        event = TokenCandidateDetectedEvent(candidate=candidate)

        assert event.candidate == candidate
        assert event.candidate.trade_venue == TradeVenue.PUMPSWAP


class TestPreWatchlistAddedEvent:
    """Tests for PreWatchlistAddedEvent."""
    
    def test_instantiation(self):
        """Test that PreWatchlistAddedEvent can be instantiated."""
        entry = PreWatchlistEntry(
            mint="mint789",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            discovered_at=time.time(),
            bonding_curve_key="bc_key",
            v_sol_in_bonding_curve=10.5,
            market_cap_sol=1000.0,
            initial_buy_sol=1.0,
        )
        
        event = PreWatchlistAddedEvent(entry=entry)
        
        assert event.entry == entry
        assert event.entry.mint == "mint789"
    
    def test_added_at_default(self):
        """Test that added_at defaults to current time."""
        entry = PreWatchlistEntry(
            mint="mint789",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            discovered_at=time.time(),
            bonding_curve_key="bc_key",
            v_sol_in_bonding_curve=10.5,
            market_cap_sol=1000.0,
            initial_buy_sol=1.0,
        )
        
        before = time.time()
        event = PreWatchlistAddedEvent(entry=entry)
        after = time.time()
        
        assert before <= event.added_at <= after


class TestWatchlistPromotedEvent:
    """Tests for WatchlistPromotedEvent."""
    
    def test_instantiation_defaults(self):
        """Test that WatchlistPromotedEvent uses correct defaults."""
        entry = WatchlistEntry(
            mint="mint999",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            discovered_at=time.time() - 3600,
            promoted_at=time.time(),
            liq_usd=5000.0,
            social_score=40.0,
            liq_score=50.0,
            prescore=45.0,
        )
        
        event = WatchlistPromotedEvent(entry=entry)
        
        assert event.entry == entry
        assert event.from_pre_watchlist is True  # Default value
    
    def test_instantiation_from_graduation(self):
        """Test WatchlistPromotedEvent when not from pre-watchlist."""
        entry = WatchlistEntry(
            mint="mint999",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            discovered_at=time.time() - 3600,
            promoted_at=time.time(),
            liq_usd=5000.0,
            social_score=40.0,
            liq_score=50.0,
            prescore=45.0,
        )
        
        event = WatchlistPromotedEvent(entry=entry, from_pre_watchlist=False)
        
        assert event.from_pre_watchlist is False
    
    def test_promoted_at_default(self):
        """Test that promoted_at defaults to current time."""
        entry = WatchlistEntry(
            mint="mint999",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            discovered_at=time.time() - 3600,
            promoted_at=time.time(),
            liq_usd=5000.0,
            social_score=40.0,
            liq_score=50.0,
            prescore=45.0,
        )
        
        before = time.time()
        event = WatchlistPromotedEvent(entry=entry)
        after = time.time()
        
        assert before <= event.promoted_at <= after


class TestHotlistEnteredEvent:
    """Tests for HotlistEnteredEvent."""
    
    def test_instantiation_from_graduation(self):
        """Test HotlistEnteredEvent from graduation source."""
        entry = HotlistEntry(
            mint="mint111",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            entered_at=time.time(),
            liq_usd=10000.0,
            prescore=75.0,
        )
        
        event = HotlistEnteredEvent(entry=entry, source="graduation")
        
        assert event.entry == entry
        assert event.source == "graduation"
    
    def test_instantiation_from_watchlist(self):
        """Test HotlistEnteredEvent from watchlist_promotion source."""
        entry = HotlistEntry(
            mint="mint111",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            entered_at=time.time(),
            liq_usd=10000.0,
            prescore=75.0,
        )
        
        event = HotlistEnteredEvent(entry=entry, source="watchlist_promotion")
        
        assert event.source == "watchlist_promotion"
    
    def test_entered_at_default(self):
        """Test that entered_at defaults to current time."""
        entry = HotlistEntry(
            mint="mint111",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            entered_at=time.time(),
            liq_usd=10000.0,
            prescore=75.0,
        )
        
        before = time.time()
        event = HotlistEnteredEvent(entry=entry, source="graduation")
        after = time.time()
        
        assert before <= event.entered_at <= after


class TestSignalEmittedEvent:
    """Tests for SignalEmittedEvent."""
    
    def test_instantiation(self):
        """Test that SignalEmittedEvent can be instantiated."""
        signal = BuySignal(
            mint="mint222",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(twitter="https://twitter.com/test"),
            signal_at=time.time(),
            liq_usd=15000.0,
            momentum_score=85.0,
            conviction=0.92,
            source="hotlist_momentum",
        )
        
        event = SignalEmittedEvent(signal=signal)
        
        assert event.signal == signal
        assert event.signal.mint == "mint222"
    
    def test_emitted_at_default(self):
        """Test that emitted_at defaults to current time."""
        signal = BuySignal(
            mint="mint222",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            signal_at=time.time(),
            liq_usd=15000.0,
            momentum_score=85.0,
            conviction=0.92,
            source="hotlist_momentum",
        )
        
        before = time.time()
        event = SignalEmittedEvent(signal=signal)
        after = time.time()
        
        assert before <= event.emitted_at <= after


class TestDiscardedEvent:
    """Tests for DiscardedEvent."""
    
    def test_instantiation_pre_watchlist(self):
        """Test DiscardedEvent for pre_watchlist stage."""
        event = DiscardedEvent(
            mint="mint333",
            stage="pre_watchlist",
            reason="no_social_after_grace",
        )
        
        assert event.mint == "mint333"
        assert event.stage == "pre_watchlist"
        assert event.reason == "no_social_after_grace"
    
    def test_instantiation_watchlist(self):
        """Test DiscardedEvent for watchlist stage."""
        event = DiscardedEvent(
            mint="mint444",
            stage="watchlist",
            reason="expired",
        )
        
        assert event.stage == "watchlist"
        assert event.reason == "expired"
    
    def test_instantiation_hotlist(self):
        """Test DiscardedEvent for hotlist stage."""
        event = DiscardedEvent(
            mint="mint555",
            stage="hotlist",
            reason="score_too_low",
        )
        
        assert event.stage == "hotlist"
        assert event.reason == "score_too_low"
    
    def test_discarded_at_default(self):
        """Test that discarded_at defaults to current time."""
        before = time.time()
        event = DiscardedEvent(
            mint="mint333",
            stage="pre_watchlist",
            reason="no_social_after_grace",
        )
        after = time.time()
        
        assert before <= event.discarded_at <= after
