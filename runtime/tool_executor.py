from typing import Any, Dict

from tools.call import ToolCall, ToolResult
from tools.registry import ToolRegistry


class ToolExecutor:
    """
    Executes model-requested tools through the registry.
    """

    def __init__(
        self,
        registry: ToolRegistry,
    ) -> None:
        self.registry = registry

    def execute(
        self,
        call: ToolCall,
    ) -> ToolResult:
        result = self.registry.execute(
            call.tool_name,
            call.arguments,
        )

        return ToolResult(
            tool_name=call.tool_name,
            result=result,
        )