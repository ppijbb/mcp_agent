"""Tests for environment-aware configuration loading."""

import yaml

from srcs.core.config import loader


def _write_config(path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_environment_config_overrides_base_config(monkeypatch, tmp_path):
    """Environment-specific values should win while base-only values survive."""
    base_config = {
        "logging": {"level": "INFO", "retention": "7 days"},
        "mcp_servers": {
            "github": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-github"],
                "enabled": False,
            }
        },
    }
    env_config = {
        "logging": {"level": "DEBUG"},
        "mcp_servers": {"github": {"enabled": True}},
    }

    _write_config(tmp_path / "base.yaml", base_config)
    _write_config(tmp_path / "development.yaml", env_config)

    monkeypatch.setattr(loader, "_config", None)
    monkeypatch.setattr(loader, "_config_path", tmp_path)
    monkeypatch.setenv("MCP_ENV", "development")

    config = loader.load_config()

    assert config.logging.level == "DEBUG"
    assert config.logging.retention == "7 days"
    assert config.mcp_servers["github"].enabled is True
    assert config.mcp_servers["github"].command == "npx"
    assert config.mcp_servers["github"].args == [
        "-y",
        "@modelcontextprotocol/server-github",
    ]
