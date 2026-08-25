from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class InstructionExample:
    """
    One instruction-tuning example.
    """

    instruction: str
    response: str
    language_code: str
    context: str = ""

    def __post_init__(self) -> None:
        if not self.instruction.strip():
            raise ValueError(
                "instruction cannot be empty."
            )

        if not self.response.strip():
            raise ValueError(
                "response cannot be empty."
            )

        if not self.language_code.strip():
            raise ValueError(
                "language_code cannot be empty."
            )

    def format_prompt(self) -> str:
        """
        Convert the example into the text representation
        used by the model.
        """
        parts: List[str] = [
            "<|instruction|>",
            self.instruction.strip(),
        ]

        if self.context.strip():
            parts.extend(
                [
                    "<|context|>",
                    self.context.strip(),
                ]
            )

        parts.extend(
            [
                "<|response|>",
                self.response.strip(),
            ]
        )

        return "\n".join(parts)