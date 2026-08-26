from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class ToolCall:
    """
    A model-requested tool invocation.
    """

    tool_name: str
    arguments: Dict[str, Any]

    def __post_init__(self) -> None:
        if not self.tool_name.strip():
            raise ValueError(
                "tool_name cannot be empty."
            )

        if not isinstance(
            self.arguments,
            dict,
        ):
            raise TypeError(
                "arguments must be a dictionary."
            )

@dataclass(frozen=True)
class ToolResult:
    """
    Result returned after executing a tool.
    """

    tool_name: str
    result: Any