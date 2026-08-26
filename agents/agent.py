from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class AgentAction:
    """
    One action selected by the agent.
    """

    action_type: str
    name: str
    arguments: Dict[str, Any]

    def __post_init__(self) -> None:
        if not self.action_type.strip():
            raise ValueError(
                "action_type cannot be empty."
            )

        if not self.name.strip():
            raise ValueError(
                "name cannot be empty."
            )

        if not isinstance(self.arguments, dict):
            raise TypeError(
                "arguments must be a dictionary."
            )


@dataclass(frozen=True)
class AgentResult:
    """
    Result of executing an agent action.
    """

    action: AgentAction
    result: Any
    error: Optional[str] = None