import pytest

from agents.agent import AgentAction
from agents.planner import AgentPlanner
from memory.memory import MemoryStore
from runtime.agent_loop import AgentLoop
from runtime.agent_runtime import AgentRuntime
from runtime.planning_runtime import PlanningRuntime
from security.guard import SecurityGuard
from security.policy import SecurityPolicy
from skills.registry import SkillRegistry
from tools.registry import ToolRegistry
from tools.examples import add
from tools.registry import ToolRegistry
from tools.tool import ToolDefinition


def create_runtime() -> AgentRuntime:
    policy = SecurityPolicy(
        allowed_tools=frozenset(),
        allowed_skills=frozenset(),
        allow_memory_read=True,
        allow_memory_write=True,
    )

    return AgentRuntime(
        memory=MemoryStore(),
        skills=SkillRegistry(),
        tools=ToolRegistry(),
        security_guard=SecurityGuard(
            policy
        ),
    )


def test_planning_runtime() -> None:
    runtime = create_runtime()

    def planner_function(
        prompt,
        context,
    ):
        return [
            AgentAction(
                action_type="memory_set",
                name="last_prompt",
                arguments={
                    "value": prompt,
                },
            )
        ]

    planner = AgentPlanner(
        planner_function
    )

    agent_loop = AgentLoop(runtime)

    planning_runtime = PlanningRuntime(
        planner=planner,
        agent_loop=agent_loop,
    )

    results = planning_runtime.run(
        "Hello AURA"
    )

    assert len(results) == 1
    assert results[0].error is None

    memory = runtime.memory.get(
        "last_prompt"
    )

    assert memory is not None
    assert memory.value == "Hello AURA"


def test_plan_action_limit_is_enforced() -> None:
    runtime = create_runtime()

    def planner_function(
        prompt,
        context,
    ):
        return [
            AgentAction(
                action_type="memory_set",
                name="value",
                arguments={
                    "value": str(index),
                },
            )
            for index in range(5)
        ]

    planner = AgentPlanner(
        planner_function
    )

    planning_runtime = PlanningRuntime(
        planner=planner,
        agent_loop=AgentLoop(runtime),
        max_actions=3,
    )

    with pytest.raises(ValueError):
        planning_runtime.run(
            "too many actions"
        )

def test_planner_can_select_tool() -> None:
    tools = ToolRegistry()

    tools.register(
        ToolDefinition(
            name="add",
            description="Add two numbers.",
            parameters={},
            function=add,
        )
    )

    policy = SecurityPolicy(
        allowed_tools=frozenset({"add"}),
        allowed_skills=frozenset(),
        allow_memory_read=True,
        allow_memory_write=True,
    )

    runtime = AgentRuntime(
        memory=MemoryStore(),
        skills=SkillRegistry(),
        tools=tools,
        security_guard=SecurityGuard(
            policy
        ),
    )

    def planner_function(
        prompt,
        context,
    ):
        return [
            AgentAction(
                action_type="tool",
                name="add",
                arguments={
                    "a": 25,
                    "b": 4,
                },
            )
        ]

    planning_runtime = PlanningRuntime(
        planner=AgentPlanner(
            planner_function
        ),
        agent_loop=AgentLoop(runtime),
    )

    results = planning_runtime.run(
        "Calculate 25 *? Actually add 25 and 4."
    )

    assert len(results) == 1
    assert results[0].error is None
    assert results[0].result == 29