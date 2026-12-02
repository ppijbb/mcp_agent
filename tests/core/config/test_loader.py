"""
Tests for the configuration loader.
"""
import os
import tempfile
import unittest
from pathlib import Path

from srcs.core.config import loader


BASE_CONFIG = """
app_name: "TestApp"
logging:
  level: "INFO"
cache:
  ttl: 3600
security:
  encryption_key: "${TEST_ENCRYPTION_KEY}"
  allowed_hosts:
    - "*"
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "server-github"]
    enabled: false
    env:
      GITHUB_TOKEN: "${TEST_GITHUB_TOKEN}"
"""


class TestConfigLoader(unittest.TestCase):
    def setUp(self):
        self._original_config = loader._config
        self._original_path = loader._config_path
        self._original_env = os.environ.get("MCP_ENV")

        self.tmpdir = tempfile.TemporaryDirectory()
        loader._config = None
        loader._config_path = Path(self.tmpdir.name)

    def tearDown(self):
        loader._config = self._original_config
        loader._config_path = self._original_path
        self.tmpdir.cleanup()

        if self._original_env is None:
            os.environ.pop("MCP_ENV", None)
        else:
            os.environ["MCP_ENV"] = self._original_env

    def _write(self, name, content):
        (loader._config_path / name).write_text(content, encoding="utf-8")

    def test_environment_config_overrides_base(self):
        self._write("base.yaml", BASE_CONFIG)
        self._write(
            "development.yaml",
            """
logging:
  level: "DEBUG"
mcp_servers:
  github:
    enabled: true
""",
        )
        os.environ["MCP_ENV"] = "development"

        config = loader.load_config()

        self.assertEqual(config.logging.level, "DEBUG")
        self.assertTrue(config.mcp_servers["github"].enabled)
        # Base-only values must still be preserved.
        self.assertEqual(config.cache.ttl, 3600)
        self.assertEqual(config.environment, "development")

    def test_environment_variables_are_expanded_everywhere(self):
        self._write(
            "base.yaml",
            BASE_CONFIG.replace(
                "cache:\n  ttl: 3600",
                'cache:\n  ttl: 3600\n  redis_url: "${TEST_REDIS_URL}"',
            ),
        )
        os.environ["MCP_ENV"] = "development"
        original_encryption_key = os.environ.pop("ENCRYPTION_KEY", None)
        os.environ["TEST_ENCRYPTION_KEY"] = "secret-key"
        os.environ["TEST_REDIS_URL"] = "redis://localhost:6379/0"
        os.environ["TEST_GITHUB_TOKEN"] = "gh-token"

        try:
            config = loader.load_config()
        finally:
            for name in (
                "TEST_ENCRYPTION_KEY",
                "TEST_REDIS_URL",
                "TEST_GITHUB_TOKEN",
            ):
                os.environ.pop(name, None)
            if original_encryption_key is not None:
                os.environ["ENCRYPTION_KEY"] = original_encryption_key

        self.assertEqual(config.security.encryption_key, "secret-key")
        self.assertEqual(config.cache.redis_url, "redis://localhost:6379/0")
        self.assertEqual(
            config.mcp_servers["github"].env["GITHUB_TOKEN"], "gh-token"
        )

    def test_missing_environment_variables_keep_placeholder(self):
        self._write("base.yaml", BASE_CONFIG)
        os.environ["MCP_ENV"] = "development"
        os.environ.pop("TEST_GITHUB_TOKEN", None)

        config = loader.load_config()

        self.assertEqual(
            config.mcp_servers["github"].env["GITHUB_TOKEN"],
            "${TEST_GITHUB_TOKEN}",
        )


if __name__ == "__main__":
    unittest.main()
