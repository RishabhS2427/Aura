from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class ConversationMessage:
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


@dataclass
class Conversation:
    conversation_id: str
    system_prompt: str = ""
    messages: List[ConversationMessage] = field(
        default_factory=list
    )

    def add_message(
        self,
        role: str,
        content: str,
    ) -> None:
        self.messages.append(
            ConversationMessage(
                role=role,
                content=content,
            )
        )


class ConversationManager:
    """
    Manages conversation history and builds model context.
    """

    def __init__(
        self,
        max_messages: int = 20,
    ) -> None:
        if max_messages <= 0:
            raise ValueError(
                "max_messages must be greater than 0."
            )

        self.max_messages = max_messages
        self._conversations = {}

    def create(
        self,
        conversation_id: str,
        system_prompt: str = "",
    ) -> Conversation:
        if not conversation_id.strip():
            raise ValueError(
                "conversation_id cannot be empty."
            )

        if conversation_id in self._conversations:
            raise ValueError(
                "Conversation already exists: {}".format(
                    conversation_id
                )
            )

        conversation = Conversation(
            conversation_id=conversation_id,
            system_prompt=system_prompt,
        )

        self._conversations[
            conversation_id
        ] = conversation

        return conversation

    def get(
        self,
        conversation_id: str,
    ) -> Conversation:
        if conversation_id not in self._conversations:
            raise KeyError(
                "Conversation not found: {}".format(
                    conversation_id
                )
            )

        return self._conversations[
            conversation_id
        ]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
    ) -> None:
        conversation = self.get(
            conversation_id
        )

        conversation.add_message(
            role=role,
            content=content,
        )

        if len(
            conversation.messages
        ) > self.max_messages:
            conversation.messages = (
                conversation.messages[
                    -self.max_messages:
                ]
            )

    def build_prompt(
        self,
        conversation_id: str,
    ) -> str:
        conversation = self.get(
            conversation_id
        )

        parts = []

        if conversation.system_prompt.strip():
            parts.extend(
                [
                    "<|system|>",
                    conversation.system_prompt.strip(),
                ]
            )

        for message in conversation.messages:
            parts.extend(
                [
                    "<|{}|>".format(
                        message.role
                    ),
                    message.content,
                ]
            )

            if message.role == "assistant":
                parts.append("<|end|>")

        parts.append("<|assistant|>")

        # Conversation training represents assistant content on
        # the line immediately following this marker.
        return "\n".join(parts) + "\n"

    def remove(
        self,
        conversation_id: str,
    ) -> None:
        self._conversations.pop(
            conversation_id,
            None,
        )

    def clear(self) -> None:
        self._conversations.clear()
