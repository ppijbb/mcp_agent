"""
공통 Agent 인터페이스 및 메타데이터 정의

모든 agent 타입에 대한 표준 인터페이스를 제공합니다.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, Optional, List
from datetime import datetime
import asyncio


class AgentType(Enum):
    """Enumeration of agent types supported by the system."""
    MCP_AGENT = "mcp_agent"
    LANGGRAPH_AGENT = "langgraph_agent"
    CRON_AGENT = "cron_agent"
    SPARKLEFORGE_AGENT = "sparkleforge_agent"
    CREWAI_AGENT = "crewai_agent"
    CUSTOM_AGENT = "custom_agent"


class AgentStatus(Enum):
    """Enumeration of possible agent execution states."""
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class AgentMetadata:
    """Metadata container for agent information and configuration."""
    agent_id: str
    agent_name: str
    agent_type: AgentType
    description: str = ""
    version: str = "1.0.0"
    author: str = ""
    capabilities: List[str] = field(default_factory=list)
    requirements: List[str] = field(default_factory=list)
    entry_point: Optional[str] = None
    config_schema: Optional[Dict[str, Any]] = None
    a2a_endpoint: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """Convert agent metadata to dictionary representation."""
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "agent_type": self.agent_type.value,
            "description": self.description,
            "version": self.version,
            "author": self.author,
            "capabilities": self.capabilities,
            "requirements": self.requirements,
            "entry_point": self.entry_point,
            "config_schema": self.config_schema,
            "a2a_endpoint": self.a2a_endpoint,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class AgentExecutionResult:
    """Container for agent execution results and status information."""
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """Convert execution result to dictionary representation."""
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "execution_time": self.execution_time,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }


class BaseAgent(ABC):
    """모든 Agent의 기본 추상 클래스"""

    def __init__(self, metadata: AgentMetadata):
        self.metadata = metadata
        self.status = AgentStatus.IDLE
        self.current_result: Optional[AgentExecutionResult] = None

    @abstractmethod
    async def execute(self, input_data: Dict[str, Any]) -> AgentExecutionResult:
        """
        Agent 실행 (비동기)

        Args:
            input_data: 입력 데이터

        Returns:
            AgentExecutionResult: 실행 결과
        """

    def execute_sync(self, input_data: Dict[str, Any]) -> AgentExecutionResult:
        """
        Agent 실행 (동기)

        Args:
            input_data: 입력 데이터

        Returns:
            AgentExecutionResult: 실행 결과

        Note:
            Creates a new event loop for synchronous execution.
            Properly closes the loop in the finally block to prevent leaks.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(self.execute(input_data))
            return result
        except Exception as e:
            return AgentExecutionResult(
                success=False,
                error=str(e),
                metadata={"agent_id": self.metadata.agent_id}
            )
        finally:
            loop.close()
            asyncio.set_event_loop(None)

    @abstractmethod
    def get_capabilities(self) -> List[str]:
        """Return list of agent capabilities."""

    @abstractmethod
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Validate input data for agent execution."""

    def get_status(self) -> AgentStatus:
        """Return current agent status."""
        return self.status

    def get_metadata(self) -> AgentMetadata:
        """Return agent metadata."""
        return self.metadata


class AgentRunner:
    """Agent 실행을 위한 러너 클래스"""

    def __init__(self, agent: BaseAgent):
        self.agent = agent

    async def run(self, input_data: Dict[str, Any]) -> AgentExecutionResult:
        """
        Agent 실행

        Args:
            input_data: 입력 데이터

        Returns:
            AgentExecutionResult: 실행 결과
        """
        if not self.agent.validate_input(input_data):
            return AgentExecutionResult(
                success=False,
                error="Invalid input data",
                metadata={"agent_id": self.agent.metadata.agent_id}
            )

        self.agent.status = AgentStatus.RUNNING
        start_time = datetime.now()

        try:
            result = await self.agent.execute(input_data)
            execution_time = (datetime.now() - start_time).total_seconds()
            if not result.execution_time:
                result.execution_time = execution_time
            self.agent.current_result = result
            self.agent.status = AgentStatus.COMPLETED if result.success else AgentStatus.ERROR
            return result
        except Exception as e:
            self.agent.status = AgentStatus.ERROR
            execution_time = (datetime.now() - start_time).total_seconds()
            return AgentExecutionResult(
                success=False,
                error=str(e),
                execution_time=execution_time,
                metadata={"agent_id": self.agent.metadata.agent_id}
            )

    def run_sync(self, input_data: Dict[str, Any]) -> AgentExecutionResult:
        """
        Agent 실행 (동기)

        Args:
            input_data: 입력 데이터

        Returns:
            AgentExecutionResult: 실행 결과

        Note:
            Creates a new event loop for synchronous execution.
            Properly closes the loop in the finally block to prevent leaks.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self.run(input_data))
        except Exception as e:
            return AgentExecutionResult(
                success=False,
                error=str(e),
                metadata={"agent_id": self.agent.metadata.agent_id}
            )
        finally:
            loop.close()
            asyncio.set_event_loop(None)
