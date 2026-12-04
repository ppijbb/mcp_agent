"""Tests for the common agent interface."""

from srcs.common.agent_interface import (
    AgentExecutionResult,
    AgentMetadata,
    AgentStatus,
    AgentType,
    BaseAgent,
)


class DummyAgent(BaseAgent):
    async def execute(self, input_data):
        return AgentExecutionResult(success=True)

    def get_capabilities(self):
        return []

    def validate_input(self, input_data):
        return True


def test_get_status_returns_current_status():
    agent = DummyAgent(
        AgentMetadata(
            agent_id="test-agent",
            agent_name="Test Agent",
            agent_type=AgentType.CUSTOM_AGENT,
        )
    )

    assert agent.get_status() is AgentStatus.IDLE

    agent.status = AgentStatus.RUNNING
    assert agent.get_status() is AgentStatus.RUNNING
