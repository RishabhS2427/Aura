from agents.agent import AgentAction
from memory.memory import MemoryStore
from runtime.agent_runtime import (
    AgentRuntime,
)
from runtime.voice_runtime import (
    VoiceRuntime,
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
from tools.examples import add
from tools.registry import (
    ToolRegistry,
)
from tools.tool import (
    ToolDefinition,
)


def create_runtime() -> AgentRuntime:
    tools = ToolRegistry()

    tools.register(
        ToolDefinition(
            name="add",
            description="Add numbers.",
            parameters={},
            function=add,
        )
    )

    policy = SecurityPolicy(
        allowed_tools=frozenset(
            {"add"}
        ),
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


def test_voice_runtime() -> None:
    runtime = create_runtime()

    voice_runtime = VoiceRuntime(
        runtime
    )

    action = AgentAction(
        action_type="tool",
        name="add",
        arguments={
            "a": 10,
            "b": 20,
        },
    )

    response = voice_runtime.handle_action(
        action
    )

    assert response == "30"