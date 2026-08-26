import pytest

from tools.call import ToolCall, ToolResult
from tools.examples import add, multiply
from tools.registry import ToolRegistry
from tools.tool import ToolDefinition


def create_registry() -> ToolRegistry:
    registry = ToolRegistry()

    registry.register(
        ToolDefinition(
            name="add",
            description="Add two integers.",
            parameters={
                "type": "object",
                "properties": {
                    "a": {
                        "type": "integer",
                    },
                    "b": {
                        "type": "integer",
                    },
                },
                "required": [
                    "a",
                    "b",
                ],
            },
            function=add,
        )
    )

    registry.register(
        ToolDefinition(
            name="multiply",
            description="Multiply two integers.",
            parameters={
                "type": "object",
                "properties": {
                    "a": {
                        "type": "integer",
                    },
                    "b": {
                        "type": "integer",
                    },
                },
                "required": [
                    "a",
                    "b",
                ],
            },
            function=multiply,
        )
    )

    return registry


def test_tool_definition() -> None:
    tool = ToolDefinition(
        name="add",
        description="Add numbers.",
        parameters={},
        function=add,
    )

    assert tool.name == "add"
    assert callable(tool.function)


def test_empty_tool_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        ToolDefinition(
            name="",
            description="Add numbers.",
            parameters={},
            function=add,
        )


def test_tool_registry_registration() -> None:
    registry = create_registry()

    assert "add" in registry.list_tools()
    assert "multiply" in registry.list_tools()


def test_duplicate_tool_registration_is_rejected() -> None:
    registry = create_registry()

    with pytest.raises(ValueError):
        registry.register(
            ToolDefinition(
                name="add",
                description="Another add tool.",
                parameters={},
                function=add,
            )
        )


def test_tool_execution() -> None:
    registry = create_registry()

    result = registry.execute(
        "add",
        {
            "a": 2,
            "b": 3,
        },
    )

    assert result == 5


def test_multiple_tools() -> None:
    registry = create_registry()

    assert registry.execute(
        "add",
        {
            "a": 2,
            "b": 3,
        },
    ) == 5

    assert registry.execute(
        "multiply",
        {
            "a": 2,
            "b": 3,
        },
    ) == 6


def test_unknown_tool_is_rejected() -> None:
    registry = create_registry()

    with pytest.raises(KeyError):
        registry.execute(
            "unknown",
            {},
        )


def test_tool_call() -> None:
    call = ToolCall(
        tool_name="add",
        arguments={
            "a": 2,
            "b": 3,
        },
    )

    assert call.tool_name == "add"
    assert call.arguments["a"] == 2


def test_tool_result() -> None:
    result = ToolResult(
        tool_name="add",
        result=5,
    )

    assert result.tool_name == "add"
    assert result.result == 5