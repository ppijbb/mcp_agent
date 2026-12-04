from types import SimpleNamespace

from srcs.core.config import loader


def test_environment_config_overrides_base(monkeypatch):
    base_config = {
        "app_name": "mcp-agent",
        "logging": {"level": "INFO"},
        "security": {"allowed_hosts": ["*"]},
    }
    development_config = {
        "logging": {"level": "DEBUG"},
        "security": {"allowed_hosts": ["dev.local"]},
    }

    def fake_load_config_file(path):
        if path.name == "base.yaml":
            return base_config
        if path.name == "development.yaml":
            return development_config
        return {}

    monkeypatch.setenv("MCP_ENV", "development")
    monkeypatch.setattr(loader, "_load_config_file", fake_load_config_file)
    monkeypatch.setattr(loader, "_config", None)
    monkeypatch.setattr(loader, "AppConfig", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(loader, "_load_secrets_from_env", lambda config: None)

    config = loader.load_config()

    assert config.logging["level"] == "DEBUG"
    assert config.security["allowed_hosts"] == ["dev.local"]
    assert config.app_name == "mcp-agent"
    assert config.environment == "development"
