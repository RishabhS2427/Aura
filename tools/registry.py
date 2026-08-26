from typing import Any, Dict

from tools.tool import ToolDefinition


class ToolRegistry:
    """
    Stores and executes AURA tools.
    """

    def __init__(self) -> None:
        self._tools: Dict[
            str,
            ToolDefinition,
        ] = {}

    def register(
        self,
        tool: ToolDefinition,
    ) -> None:
        name = tool.name.strip()

        if name in self._tools:
            raise ValueError(
                "Tool already registered: {}".format(
                    name
                )
            )

        self._tools[name] = tool

    def get(
        self,
        name: str,
    ) -> ToolDefinition:
        name = name.strip()

        if name not in self._tools:
            raise KeyError(
                "Unknown tool: {}".format(
                    name
                )
            )

        return self._tools[name]

    def list_tools(self) -> Dict[
        str,
        ToolDefinition,
    ]:
        return dict(self._tools)

    def execute(
        self,
        name: str,
        arguments: Dict[str, Any],
    ) -> Any:
        if not isinstance(arguments, dict):
            raise TypeError(
                "Tool arguments must be a dictionary."
            )

        tool = self.get(name)

        return tool.function(
            **arguments
        )