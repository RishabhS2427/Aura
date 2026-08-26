from agents.agent import AgentAction
from memory.memory import MemoryStore
from runtime.agent_loop import AgentLoop
from runtime.agent_runtime import AgentRuntime
from skills.registry import SkillRegistry
from tools.examples import add
from tools.registry import ToolRegistry
from tools.tool import ToolDefinition


def test_agent_loop_executes_actions() -> None:
    tools = ToolRegistry()

    tools.register(
        ToolDefinition(
            name="add",
            description="Add numbers.",
            parameters={},
            function=add,
        )
    )

    runtime = AgentRuntime(
        memory=MemoryStore(),
        skills=SkillRegistry(),
        tools=tools,
    )

    loop = AgentLoop(runtime)

    actions = [
        AgentAction(
            action_type="tool",
            name="add",
            arguments={
                "a": 2,
                "b": 3,
            },
        ),
        AgentAction(
            action_type="memory_set",
            name="last_result",
            arguments={
                "value": "5",
            },
        ),
    ]

    results = loop.run(actions)

    assert len(results) == 2
    assert results[0].result == 5
    assert results[1].error is None


def test_agent_loop_stops_on_error() -> None:
    runtime = AgentRuntime(
        memory=MemoryStore(),
        skills=SkillRegistry(),
        tools=ToolRegistry(),
    )

    loop = AgentLoop(runtime)

    actions = [
        AgentAction(
            action_type="unknown",
            name="bad",
            arguments={},
        ),
        AgentAction(
            action_type="memory_set",
            name="should_not_run",
            arguments={
                "value": "x",
            },
        ),
    ]

    results = loop.run(actions)

    assert len(results) == 1
    assert results[0].error is not None