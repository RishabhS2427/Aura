from runtime.tool_executor import (
    ToolExecutor,
)
from tools.call import ToolCall
from tools.examples import add
from tools.registry import ToolRegistry
from tools.tool import ToolDefinition


def test_tool_executor() -> None:
    registry = ToolRegistry()

    registry.register(
        ToolDefinition(
            name="add",
            description="Add numbers.",
            parameters={},
            function=add,
        )
    )

    executor = ToolExecutor(
        registry
    )

    call = ToolCall(
        tool_name="add",
        arguments={
            "a": 10,
            "b": 20,
        },
    )

    result = executor.execute(call)

    assert result.tool_name == "add"
    assert result.result == 30
