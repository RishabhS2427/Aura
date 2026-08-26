from dataclasses import dataclass
from typing import Any, Callable, Dict


@dataclass(frozen=True)
class ToolDefinition:
    """
    Definition of a callable AURA tool.
    """

    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable[..., Any]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError(
                "Tool name cannot be empty."
            )

        if not self.description.strip():
            raise ValueError(
                "Tool description cannot be empty."
            )

        if not isinstance(self.parameters, dict):
            raise TypeError(
                "Tool parameters must be a dictionary."
            )

        if not callable(self.function):
            raise TypeError(
                "Tool function must be callable."
            )