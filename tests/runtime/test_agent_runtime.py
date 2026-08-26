from agents.agent import AgentAction
from memory.memory import MemoryStore
from runtime.agent_runtime import AgentRuntime
from skills.examples import arithmetic
from skills.registry import SkillRegistry
from skills.skill import SkillDefinition
from tools.examples import add
from tools.registry import ToolRegistry
from tools.tool import ToolDefinition
from security.guard import SecurityGuard
from security.policy import SecurityPolicy

def create_runtime() -> AgentRuntime:
    memory = MemoryStore()

    tools = ToolRegistry()

    tools.register(
        ToolDefinition(
            name="add",
            description="Add two numbers.",
            parameters={},
            function=add,
        )
    )

    skills = SkillRegistry()

    skills.register(
        SkillDefinition(
            name="arithmetic",
            description="Perform arithmetic.",
            function=arithmetic,
        )
    )
    policy = SecurityPolicy(
        allowed_tools=frozenset({
            "add",
        }),
        allowed_skills=frozenset({
            "arithmetic",
        }),
        allow_memory_read=True,
        allow_memory_write=True,
    )

    return AgentRuntime(
        memory=memory,
        skills=skills,
        tools=tools,
        security_guard=SecurityGuard(
            policy
        ),
    )


def test_agent_executes_tool() -> None:
    runtime = create_runtime()

    action = AgentAction(
        action_type="tool",
        name="add",
        arguments={
            "a": 10,
            "b": 20,
        },
    )

    result = runtime.execute(action)

    assert result.error is None
    assert result.result == 30


def test_agent_executes_skill() -> None:
    runtime = create_runtime()

    action = AgentAction(
        action_type="skill",
        name="arithmetic",
        arguments={
            "operation": "multiply",
            "a": 4,
            "b": 5,
        },
    )

    result = runtime.execute(action)

    assert result.error is None
    assert result.result == 20


def test_agent_uses_memory() -> None:
    runtime = create_runtime()

    set_action = AgentAction(
        action_type="memory_set",
        name="preferred_language",
        arguments={
            "value": "Hindi",
        },
    )

    set_result = runtime.execute(
        set_action
    )

    assert set_result.error is None

    get_action = AgentAction(
        action_type="memory_get",
        name="preferred_language",
        arguments={},
    )

    get_result = runtime.execute(
        get_action
    )

    assert get_result.error is None
    assert get_result.result == "Hindi"


def test_unknown_action_returns_error() -> None:
    runtime = create_runtime()

    action = AgentAction(
        action_type="unknown",
        name="something",
        arguments={},
    )

    result = runtime.execute(action)

    assert result.error is not None

def test_disallowed_tool_is_blocked() -> None:
    runtime = create_runtime()

    action = AgentAction(
        action_type="tool",
        name="shell",
        arguments={
            "command": "rm -rf /",
        },
    )

    result = runtime.execute(action)

    assert result.result is None
    assert result.error is not None

def test_disallowed_skill_is_blocked() -> None:
    runtime = create_runtime()

    action = AgentAction(
        action_type="skill",
        name="dangerous_skill",
        arguments={},
    )

    result = runtime.execute(action)

    assert result.result is None
    assert result.error is not None