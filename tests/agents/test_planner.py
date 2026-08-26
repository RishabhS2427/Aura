import pytest

from agents.agent import AgentAction
from agents.planner import (
    AgentPlan,
    AgentPlanner,
)


def test_agent_plan() -> None:
    plan = AgentPlan(
        actions=[
            AgentAction(
                action_type="memory_get",
                name="name",
                arguments={},
            )
        ]
    )

    assert len(plan.actions) == 1


def test_planner_creates_plan() -> None:
    def planner_function(
        prompt,
        context,
    ):
        return [
            AgentAction(
                action_type="memory_get",
                name="name",
                arguments={},
            )
        ]

    planner = AgentPlanner(
        planner_function
    )

    plan = planner.create_plan(
        prompt="What is my name?"
    )

    assert len(plan.actions) == 1
    assert (
        plan.actions[0].action_type
        == "memory_get"
    )


def test_empty_prompt_is_rejected() -> None:
    planner = AgentPlanner(
        lambda prompt, context: []
    )

    with pytest.raises(ValueError):
        planner.create_plan("")


def test_invalid_planner_result_is_rejected() -> None:
    planner = AgentPlanner(
        lambda prompt, context: "invalid"
    )

    with pytest.raises(TypeError):
        planner.create_plan("Hello")
        