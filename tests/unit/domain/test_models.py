"""Tests for domain models."""

import time

from src.domain.models import (
    SocialLinks,
    PreWatchlistEntry,
    WatchlistEntry,
    HotlistEntry,
    BuySignal,
    TokenStage,
    DiscardReason,
)


class TestSocialLinks:
    """Tests for SocialLinks model."""
    
    def test_has_any_all_empty(self):
        """has_any returns False when all fields are None."""
        socials = SocialLinks()
        assert socials.has_any is False
    
    def test_has_any_with_twitter(self):
        """has_any returns True when twitter is set."""
        socials = SocialLinks(twitter="https://twitter.com/test")
        assert socials.has_any is True
    
    def test_has_any_with_telegram(self):
        """has_any returns True when telegram is set."""
        socials = SocialLinks(telegram="https://t.me/test")
        assert socials.has_any is True
    
    def test_has_any_with_website(self):
        """has_any returns True when website is set."""
        socials = SocialLinks(website="https://test.com")
        assert socials.has_any is True
    
    def test_has_any_with_all(self):
        """has_any returns True when all fields are set."""
        socials = SocialLinks(
            twitter="https://twitter.com/test",
            telegram="https://t.me/test",
            website="https://test.com",
        )
        assert socials.has_any is True
    
    def test_score_empty(self):
        """score returns 0 when no socials."""
        socials = SocialLinks()
        assert socials.score == 0.0
    
    def test_score_twitter_only(self):
        """score returns 40 for twitter only."""
        socials = SocialLinks(twitter="https://twitter.com/test")
        assert socials.score == 40.0
    
    def test_score_telegram_only(self):
        """score returns 35 for telegram only."""
        socials = SocialLinks(telegram="https://t.me/test")
        assert socials.score == 35.0
    
    def test_score_website_only(self):
        """score returns 25 for website only."""
        socials = SocialLinks(website="https://test.com")
        assert socials.score == 25.0
    
    def test_score_twitter_and_telegram(self):
        """score returns 75 for twitter + telegram."""
        socials = SocialLinks(
            twitter="https://twitter.com/test",
            telegram="https://t.me/test",
        )
        assert socials.score == 75.0
    
    def test_score_twitter_and_website(self):
        """score returns 65 for twitter + website."""
        socials = SocialLinks(
            twitter="https://twitter.com/test",
            website="https://test.com",
        )
        assert socials.score == 65.0
    
    def test_score_telegram_and_website(self):
        """score returns 60 for telegram + website."""
        socials = SocialLinks(
            telegram="https://t.me/test",
            website="https://test.com",
        )
        assert socials.score == 60.0
    
    def test_score_all_socials(self):
        """score returns 100 for all socials."""
        socials = SocialLinks(
            twitter="https://twitter.com/test",
            telegram="https://t.me/test",
            website="https://test.com",
        )
        assert socials.score == 100.0


class TestPreWatchlistEntry:
    """Tests for PreWatchlistEntry model."""
    
    def test_age_seconds(self):
        """age_seconds returns elapsed time since discovery."""
        now = time.time()
        entry = PreWatchlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            discovered_at=now - 60,  # 60 seconds ago
            bonding_curve_key="bc_key",
            v_sol_in_bonding_curve=10.5,
            market_cap_sol=1000.0,
            initial_buy_sol=1.0,
        )
        
        age = entry.age_seconds
        assert age >= 60.0
        assert age < 65.0  # Allow some tolerance
    
    def test_liq_pass_true(self):
        """liq_pass returns True when liquidity exceeds threshold."""
        entry = PreWatchlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            discovered_at=time.time(),
            bonding_curve_key="bc_key",
            v_sol_in_bonding_curve=10.5,
            market_cap_sol=1000.0,
            initial_buy_sol=1.0,
            liq_usd=5000.0,
        )
        
        assert entry.liq_pass(min_liq_gate=3000.0) is True
        assert entry.liq_pass(min_liq_gate=5000.0) is False  # Equal is not greater
    
    def test_liq_pass_false(self):
        """liq_pass returns False when liquidity below threshold."""
        entry = PreWatchlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            discovered_at=time.time(),
            bonding_curve_key="bc_key",
            v_sol_in_bonding_curve=10.5,
            market_cap_sol=1000.0,
            initial_buy_sol=1.0,
            liq_usd=1000.0,
        )
        
        assert entry.liq_pass(min_liq_gate=3000.0) is False
    
    def test_social_pass_true(self):
        """social_pass returns True when social_checked is True."""
        entry = PreWatchlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            discovered_at=time.time(),
            bonding_curve_key="bc_key",
            v_sol_in_bonding_curve=10.5,
            market_cap_sol=1000.0,
            initial_buy_sol=1.0,
            social_checked=True,
        )
        
        assert entry.social_pass is True
    
    def test_social_pass_false(self):
        """social_pass returns False when social_checked is False."""
        entry = PreWatchlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            discovered_at=time.time(),
            bonding_curve_key="bc_key",
            v_sol_in_bonding_curve=10.5,
            market_cap_sol=1000.0,
            initial_buy_sol=1.0,
            social_checked=False,
        )
        
        assert entry.social_pass is False
    
    def test_default_values(self):
        """Test default field values."""
        entry = PreWatchlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            uri="ipfs://test",
            discovered_at=time.time(),
            bonding_curve_key="bc_key",
            v_sol_in_bonding_curve=10.5,
            market_cap_sol=1000.0,
            initial_buy_sol=1.0,
        )
        
        assert entry.check_count == 0
        assert entry.last_checked_at is None
        assert entry.social_checked is False
        assert entry.socials == SocialLinks()
        assert entry.liq_usd == 0.0
        assert entry.has_raydium_pair is False


class TestWatchlistEntry:
    """Tests for WatchlistEntry model."""
    
    def test_basic_creation(self):
        """Test creating a WatchlistEntry with required fields."""
        socials = SocialLinks(twitter="https://twitter.com/test")
        entry = WatchlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            socials=socials,
            discovered_at=time.time() - 3600,
            promoted_at=time.time(),
            liq_usd=5000.0,
            social_score=40.0,
            liq_score=50.0,
            prescore=45.0,
        )
        
        assert entry.mint == "test_mint"
        assert entry.name == "Test Token"
        assert entry.symbol == "TEST"
        assert entry.socials == socials
        assert entry.liq_usd == 5000.0
        assert entry.social_score == 40.0
        assert entry.liq_score == 50.0
        assert entry.prescore == 45.0
    
    def test_default_extended_fields(self):
        """Test default values for extended fields."""
        entry = WatchlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            discovered_at=time.time(),
            promoted_at=time.time(),
            liq_usd=5000.0,
            social_score=40.0,
            liq_score=50.0,
            prescore=45.0,
        )
        
        assert entry.v_sol_in_bonding_curve == 0.0
        assert entry.buy_count == 0
        assert entry.sell_count == 0
        assert entry.unique_buyers == 0
        assert entry.volume_sol == 0.0


class TestHotlistEntry:
    """Tests for HotlistEntry model."""
    
    def test_basic_creation(self):
        """Test creating a HotlistEntry with required fields."""
        socials = SocialLinks(
            twitter="https://twitter.com/test",
            telegram="https://t.me/test",
        )
        entry = HotlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            socials=socials,
            entered_at=time.time(),
            liq_usd=10000.0,
            prescore=75.0,
        )
        
        assert entry.mint == "test_mint"
        assert entry.name == "Test Token"
        assert entry.symbol == "TEST"
        assert entry.socials == socials
        assert entry.liq_usd == 10000.0
        assert entry.prescore == 75.0
    
    def test_default_scoring_fields(self):
        """Test default values for scoring fields."""
        entry = HotlistEntry(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            entered_at=time.time(),
            liq_usd=10000.0,
            prescore=75.0,
        )
        
        assert entry.momentum_score == 0.0
        assert entry.score_cycles == 0
        assert entry.last_scored_at is None


class TestBuySignal:
    """Tests for BuySignal model."""
    
    def test_creation(self):
        """Test creating a BuySignal."""
        socials = SocialLinks(
            twitter="https://twitter.com/test",
            website="https://test.com",
        )
        signal = BuySignal(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            socials=socials,
            signal_at=time.time(),
            liq_usd=15000.0,
            momentum_score=85.0,
            conviction=0.92,
            source="hotlist_momentum",
        )
        
        assert signal.mint == "test_mint"
        assert signal.name == "Test Token"
        assert signal.symbol == "TEST"
        assert signal.socials == socials
        assert signal.liq_usd == 15000.0
        assert signal.momentum_score == 85.0
        assert signal.conviction == 0.92
        assert signal.source == "hotlist_momentum"
    
    def test_source_graduation_fast_path(self):
        """Test creating a signal with graduation fast path source."""
        signal = BuySignal(
            mint="test_mint",
            name="Test Token",
            symbol="TEST",
            socials=SocialLinks(),
            signal_at=time.time(),
            liq_usd=20000.0,
            momentum_score=90.0,
            conviction=0.95,
            source="graduation_fast_path",
        )
        
        assert signal.source == "graduation_fast_path"


class TestTokenStage:
    """Tests for TokenStage enum."""
    
    def test_enum_values(self):
        """Test that all enum values are correct."""
        assert TokenStage.PRE_WATCHLIST == "pre_watchlist"
        assert TokenStage.WATCHLIST == "watchlist"
        assert TokenStage.HOTLIST == "hotlist"
        assert TokenStage.SIGNALED == "signaled"
        assert TokenStage.DISCARDED == "discarded"


class TestDiscardReason:
    """Tests for DiscardReason enum."""
    
    def test_enum_values(self):
        """Test that all enum values are correct."""
        assert DiscardReason.RAYDIUM_PAIR_EXISTS == "raydium_pair_exists"
        assert DiscardReason.NO_SOCIAL_AFTER_GRACE == "no_social_after_grace"
        assert DiscardReason.LOW_LIQUIDITY_AFTER_GRACE == "low_liquidity_after_grace"
        assert DiscardReason.WHALE_CONCENTRATION == "whale_concentration"
        assert DiscardReason.RUG_DETECTED == "rug_detected"
        assert DiscardReason.SCORE_TOO_LOW == "score_too_low"
        assert DiscardReason.EXPIRED == "expired"
