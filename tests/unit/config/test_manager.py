"""Unit tests for ConfigManager.

Tests all ConfigManager methods with fakeredis for Valkey mocking.
Tests error paths, type coercion, and config precedence.
"""


import pytest
import fakeredis.aioredis

from src.config.manager import ConfigManager, ConfigError


@pytest.fixture
async def fake_valkey():
    """Create a fake Valkey client for testing."""
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield fake_redis
    await fake_redis.flushall()
    await fake_redis.aclose()


@pytest.fixture
def config_manager(fake_valkey) -> ConfigManager:
    """Create a ConfigManager instance with fake Valkey."""
    return ConfigManager(valkey=fake_valkey, bot_id="test-bot")


class TestConfigManagerGet:
    """Tests for ConfigManager.get() method."""
    
    async def test_get_from_env(self, config_manager: ConfigManager, monkeypatch):
        """Test that environment variables take precedence."""
        monkeypatch.setenv("TEST_BOT_MY_KEY", "env_value")
        
        result = await config_manager.get("my_key")
        
        assert result == "env_value"
    
    async def test_get_from_valkey(self, config_manager: ConfigManager, fake_valkey):
        """Test reading from Valkey when env var not set."""
        await fake_valkey.set("test-bot:config:my_key", "valkey_value")
        
        result = await config_manager.get("my_key")
        
        assert result == "valkey_value"
    
    async def test_get_returns_default_when_missing(self, config_manager: ConfigManager):
        """Test that default is returned when key not found."""
        result = await config_manager.get("missing_key", default="default_value")
        
        assert result == "default_value"
    
    async def test_get_returns_none_when_missing_no_default(
        self, config_manager: ConfigManager
    ):
        """Test that None is returned when key not found and no default."""
        result = await config_manager.get("missing_key")
        
        assert result is None
    
    async def test_get_env_takes_precedence_over_valkey(
        self, config_manager: ConfigManager, fake_valkey, monkeypatch
    ):
        """Test that env var takes precedence over Valkey value."""
        monkeypatch.setenv("TEST_BOT_MY_KEY", "env_value")
        await fake_valkey.set("test-bot:config:my_key", "valkey_value")
        
        result = await config_manager.get("my_key")
        
        assert result == "env_value"


class TestConfigManagerGetInt:
    """Tests for ConfigManager.get_int() method."""
    
    async def test_get_int_from_env(self, config_manager: ConfigManager, monkeypatch):
        """Test reading int from environment."""
        monkeypatch.setenv("TEST_BOT_PORT", "8080")
        
        result = await config_manager.get_int("port")
        
        assert result == 8080
        assert isinstance(result, int)
    
    async def test_get_int_from_valkey(self, config_manager: ConfigManager, fake_valkey):
        """Test reading int from Valkey."""
        await fake_valkey.set("test-bot:config:port", "9090")
        
        result = await config_manager.get_int("port")
        
        assert result == 9090
    
    async def test_get_int_with_default(self, config_manager: ConfigManager):
        """Test get_int returns default when key missing."""
        result = await config_manager.get_int("missing", default=100)
        
        assert result == 100
    
    async def test_get_int_raises_when_missing_no_default(
        self, config_manager: ConfigManager
    ):
        """Test get_int raises ConfigError when key missing and no default."""
        with pytest.raises(ConfigError) as exc_info:
            await config_manager.get_int("missing")
        
        assert "missing" in str(exc_info.value)
        assert "not found" in str(exc_info.value).lower()
    
    async def test_get_int_raises_on_invalid_value(
        self, config_manager: ConfigManager, fake_valkey
    ):
        """Test get_int raises ConfigError on non-numeric value."""
        await fake_valkey.set("test-bot:config:port", "not_a_number")
        
        with pytest.raises(ConfigError) as exc_info:
            await config_manager.get_int("port")
        
        assert "cannot be parsed as int" in str(exc_info.value)


class TestConfigManagerGetFloat:
    """Tests for ConfigManager.get_float() method."""
    
    async def test_get_float_from_env(self, config_manager: ConfigManager, monkeypatch):
        """Test reading float from environment."""
        monkeypatch.setenv("TEST_BOT_THRESHOLD", "3.14")
        
        result = await config_manager.get_float("threshold")
        
        assert result == 3.14
        assert isinstance(result, float)
    
    async def test_get_float_from_valkey(self, config_manager: ConfigManager, fake_valkey):
        """Test reading float from Valkey."""
        await fake_valkey.set("test-bot:config:threshold", "2.718")
        
        result = await config_manager.get_float("threshold")
        
        assert result == 2.718
    
    async def test_get_float_with_default(self, config_manager: ConfigManager):
        """Test get_float returns default when key missing."""
        result = await config_manager.get_float("missing", default=1.5)
        
        assert result == 1.5
    
    async def test_get_float_raises_when_missing_no_default(
        self, config_manager: ConfigManager
    ):
        """Test get_float raises ConfigError when key missing and no default."""
        with pytest.raises(ConfigError) as exc_info:
            await config_manager.get_float("missing")
        
        assert "missing" in str(exc_info.value)


class TestConfigManagerGetBool:
    """Tests for ConfigManager.get_bool() method."""
    
    @pytest.mark.parametrize(
        "value,expected",
        [
            ("true", True),
            ("True", True),
            ("TRUE", True),
            ("1", True),
            ("yes", True),
            ("on", True),
            ("false", False),
            ("False", False),
            ("FALSE", False),
            ("0", False),
            ("no", False),
            ("off", False),
        ],
    )
    async def test_get_bool_parses_truthy_values(
        self, config_manager: ConfigManager, fake_valkey, value, expected
    ):
        """Test parsing of various boolean string representations."""
        await fake_valkey.set("test-bot:config:flag", value)
        
        result = await config_manager.get_bool("flag")
        
        assert result == expected
    
    async def test_get_bool_with_default_true(self, config_manager: ConfigManager):
        """Test get_bool returns default when key missing."""
        result = await config_manager.get_bool("missing", default=True)
        
        assert result is True
    
    async def test_get_bool_raises_on_invalid_value(
        self, config_manager: ConfigManager, fake_valkey
    ):
        """Test get_bool raises ConfigError on invalid boolean string."""
        await fake_valkey.set("test-bot:config:flag", "invalid")
        
        with pytest.raises(ConfigError) as exc_info:
            await config_manager.get_bool("flag")
        
        assert "cannot be parsed as bool" in str(exc_info.value)


class TestConfigManagerGetList:
    """Tests for ConfigManager.get_list() method."""
    
    async def test_get_list_splits_by_comma(self, config_manager: ConfigManager, fake_valkey):
        """Test that list is split by comma delimiter."""
        await fake_valkey.set("test-bot:config:items", "a,b,c")
        
        result = await config_manager.get_list("items")
        
        assert result == ["a", "b", "c"]
    
    async def test_get_list_strips_whitespace(self, config_manager: ConfigManager, fake_valkey):
        """Test that whitespace is stripped from list items."""
        await fake_valkey.set("test-bot:config:items", " a , b , c ")
        
        result = await config_manager.get_list("items")
        
        assert result == ["a", "b", "c"]
    
    async def test_get_list_custom_delimiter(self, config_manager: ConfigManager, fake_valkey):
        """Test custom delimiter."""
        await fake_valkey.set("test-bot:config:items", "a|b|c")
        
        result = await config_manager.get_list("items", delimiter="|")
        
        assert result == ["a", "b", "c"]
    
    async def test_get_list_filters_empty_strings(self, config_manager: ConfigManager, fake_valkey):
        """Test that empty strings are filtered out."""
        await fake_valkey.set("test-bot:config:items", "a,,c")
        
        result = await config_manager.get_list("items")
        
        assert result == ["a", "c"]
    
    async def test_get_list_returns_empty_for_empty_value(
        self, config_manager: ConfigManager, fake_valkey
    ):
        """Test empty list returned for empty string value."""
        await fake_valkey.set("test-bot:config:items", "")
        
        result = await config_manager.get_list("items")
        
        assert result == []
    
    async def test_get_list_raises_when_missing(self, config_manager: ConfigManager):
        """Test get_list raises ConfigError when key missing."""
        with pytest.raises(ConfigError) as exc_info:
            await config_manager.get_list("missing")
        
        assert "missing" in str(exc_info.value)


class TestConfigManagerRequire:
    """Tests for ConfigManager.require() method."""
    
    async def test_require_returns_value(self, config_manager: ConfigManager, fake_valkey):
        """Test require returns value when key exists."""
        await fake_valkey.set("test-bot:config:required_key", "value")
        
        result = await config_manager.require("required_key")
        
        assert result == "value"
    
    async def test_require_raises_when_missing(self, config_manager: ConfigManager):
        """Test require raises ConfigError when key missing."""
        with pytest.raises(ConfigError) as exc_info:
            await config_manager.require("missing_key")
        
        assert "missing_key" in str(exc_info.value)
        assert "not found" in str(exc_info.value).lower()


class TestConfigManagerBootstrap:
    """Tests for ConfigManager.bootstrap() method."""
    
    async def test_bootstrap_writes_missing_keys(
        self, config_manager: ConfigManager, fake_valkey
    ):
        """Test bootstrap writes keys that don't exist."""
        defaults = {"key1": "value1", "key2": "value2"}
        
        await config_manager.bootstrap(defaults)
        
        assert await fake_valkey.get("test-bot:config:key1") == "value1"
        assert await fake_valkey.get("test-bot:config:key2") == "value2"
    
    async def test_bootstrap_skips_existing_keys(
        self, config_manager: ConfigManager, fake_valkey
    ):
        """Test bootstrap skips keys that already exist."""
        await fake_valkey.set("test-bot:config:key1", "existing_value")
        defaults = {"key1": "new_value", "key2": "value2"}
        
        await config_manager.bootstrap(defaults)
        
        # key1 should keep existing value
        assert await fake_valkey.get("test-bot:config:key1") == "existing_value"
        # key2 should be written
        assert await fake_valkey.get("test-bot:config:key2") == "value2"
    
    async def test_bootstrap_empty_defaults(self, config_manager: ConfigManager, fake_valkey):
        """Test bootstrap with empty defaults dict."""
        await config_manager.bootstrap({})
        
        # Should not raise, just do nothing
        assert True