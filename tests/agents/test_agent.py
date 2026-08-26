import pytest

from agents.agent import (
    AgentAction,
)


def test_agent_action() -> None:
    action = AgentAction(
        action_type="tool",
        name="add",
        arguments={
            "a": 2,
            "b": 3,
        },
    )

    assert action.action_type == "tool"
    assert action.name == "add"
    assert action.arguments["a"] == 2


def test_empty_action_type_is_rejected() -> None:
    with pytest.raises(ValueError):
        AgentAction(
            action_type="",
            name="add",
            arguments={},
        )


def test_empty_action_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        AgentAction(
            action_type="tool",
            name="",
            arguments={},
        )