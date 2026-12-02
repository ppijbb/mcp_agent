"""
Tests for the common agent interface and runner.
"""
import asyncio
import unittest

from srcs.common.agent_interface import (
    AgentExecutionResult,
    AgentMetadata,
    AgentRunner,
    AgentStatus,
    AgentType,
    BaseAgent,
)


class DummyAgent(BaseAgent):
    """Minimal agent implementation used by the tests."""

    def __init__(self, success: bool = True):
        metadata = AgentMetadata(
            agent_id="dummy",
            agent_name="Dummy Agent",
            agent_type=AgentType.CUSTOM_AGENT,
        )
        super().__init__(metadata)
        self.success = success

    async def execute(self, input_data):
        return AgentExecutionResult(
            success=self.success,
            data={"echo": input_data},
            error=None if self.success else "boom",
        )

    def get_capabilities(self):
        return []

    def validate_input(self, input_data):
        return True


class TestAgentRunner(unittest.TestCase):
    def test_get_status_returns_current_status(self):
        agent = DummyAgent()
        self.assertEqual(agent.get_status(), AgentStatus.IDLE)

    def test_run_records_execution_time_and_status(self):
        agent = DummyAgent()
        result = asyncio.run(AgentRunner(agent).run({"value": 1}))

        self.assertTrue(result.success)
        self.assertGreaterEqual(result.execution_time, 0.0)
        self.assertEqual(agent.get_status(), AgentStatus.COMPLETED)

    def test_run_marks_error_status_on_failure(self):
        agent = DummyAgent(success=False)
        result = asyncio.run(AgentRunner(agent).run({}))

        self.assertFalse(result.success)
        self.assertEqual(agent.get_status(), AgentStatus.ERROR)

    def test_run_sync_executes_agent(self):
        agent = DummyAgent()
        result = AgentRunner(agent).run_sync({})

        self.assertTrue(result.success)
        self.assertEqual(agent.get_status(), AgentStatus.COMPLETED)


if __name__ == "__main__":
    unittest.main()
