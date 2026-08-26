from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class ConversationTurn:
    """
    One message in a conversation.
    """

    role: str
    content: str

    def __post_init__(self) -> None:
        if not self.role.strip():
            raise ValueError(
                "role cannot be empty."
            )

        if not self.content.strip():
            raise ValueError(
                "content cannot be empty."
            )


@dataclass(frozen=True)
class ConversationExample:
    """
    A complete conversation example.
    """

    turns: List[ConversationTurn]
    language_code: str

    def __post_init__(self) -> None:
        if not self.turns:
            raise ValueError(
                "Conversation must contain at least one turn."
            )

        if not self.language_code.strip():
            raise ValueError(
                "language_code cannot be empty."
            )

    def format_text(self) -> str:
        """
        Convert the conversation into the training text
        representation.
        """
        parts: List[str] = []

        for turn in self.turns:
            parts.append(
                "<|{}|>".format(
                    turn.role.strip().lower()
                )
            )
            parts.append(
                turn.content.strip()
            )

        return "\n".join(parts)