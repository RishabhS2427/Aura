from pathlib import Path

from agents.agent import AgentAction
from memory.memory import MemoryStore
from runtime.agent_runtime import (
    AgentRuntime,
)
from security.guard import (
    SecurityGuard,
)
from security.policy import (
    SecurityPolicy,
)
from skills.registry import (
    SkillRegistry,
)
from tools.default_tools import (
    register_default_tools,
)
from tools.registry import (
    ToolRegistry,
)


def create_runtime(
    root: str,
) -> AgentRuntime:
    tools = ToolRegistry()

    register_default_tools(
        registry=tools,
        filesystem_root=root,
    )

    policy = SecurityPolicy(
        allowed_tools=frozenset({
            "calculator",
            "current_utc_time",
            "read_file",
            "write_file",
        }),
        allowed_skills=frozenset(),
        allow_memory_read=True,
        allow_memory_write=True,
    )

    return AgentRuntime(
        memory=MemoryStore(),
        skills=SkillRegistry(),
        tools=tools,
        security_guard=SecurityGuard(
            policy
        ),
    )


def test_calculator_tool(
    tmp_path,
) -> None:
    runtime = create_runtime(
        str(tmp_path)
    )

    result = runtime.execute(
        AgentAction(
            action_type="tool",
            name="calculator",
            arguments={
                "expression": "25 * 4",
            },
        )
    )

    assert result.error is None
    assert result.result == 100


def test_file_tools(
    tmp_path,
) -> None:
    runtime = create_runtime(
        str(tmp_path)
    )

    write_result = runtime.execute(
        AgentAction(
            action_type="tool",
            name="write_file",
            arguments={
                "relative_path": "test.txt",
                "content": "Hello AURA",
            },
        )
    )

    assert write_result.error is None

    read_result = runtime.execute(
        AgentAction(
            action_type="tool",
            name="read_file",
            arguments={
                "relative_path": "test.txt",
            },
        )
    )

    assert read_result.error is None
    assert read_result.result == "Hello AURA"


def test_file_escape_is_blocked(
    tmp_path,
) -> None:
    runtime = create_runtime(
        str(tmp_path)
    )

    result = runtime.execute(
        AgentAction(
            action_type="tool",
            name="read_file",
            arguments={
                "relative_path": "../secret.txt",
            },
        )
    )

    assert result.result is None
    assert result.error is not None