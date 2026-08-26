from dataclasses import dataclass
from typing import FrozenSet


@dataclass(frozen=True)
class SecurityPolicy:
    """
    Defines what actions AURA is allowed to execute.
    """

    allowed_tools: FrozenSet[str]
    allowed_skills: FrozenSet[str]
    allow_memory_read: bool = True
    allow_memory_write: bool = True

    def is_tool_allowed(
        self,
        name: str,
    ) -> bool:
        return name in self.allowed_tools

    def is_skill_allowed(
        self,
        name: str,
    ) -> bool:
        return name in self.allowed_skills