from dataclasses import dataclass
from typing import Any, Callable, Dict


@dataclass(frozen=True)
class WorkerDefinition:
    """
    Definition of a specialized AURA worker.
    """

    name: str
    description: str
    function: Callable[..., Any]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError(
                "Worker name cannot be empty."
            )

        if not self.description.strip():
            raise ValueError(
                "Worker description cannot be empty."
            )

        if not callable(self.function):
            raise TypeError(
                "Worker function must be callable."
            )