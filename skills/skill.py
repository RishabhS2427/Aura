from dataclasses import dataclass
from typing import Any, Callable, Dict


@dataclass(frozen=True)
class SkillDefinition:
    """
    Definition of an AURA skill.
    """

    name: str
    description: str
    function: Callable[..., Any]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError(
                "Skill name cannot be empty."
            )

        if not self.description.strip():
            raise ValueError(
                "Skill description cannot be empty."
            )

        if not callable(self.function):
            raise TypeError(
                "Skill function must be callable."
            )