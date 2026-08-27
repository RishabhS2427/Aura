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

            if turn.role.strip().lower() == "assistant":
                parts.append("<|end|>")

        return "\n".join(parts)

    def response_mask(
            self,
            tokenizer,
    ) -> List[bool]:
        """
        Return a token-level mask where tokens overlapping
        assistant response content are True.

        The complete conversation is tokenized once so that
        BPE merges across turn boundaries are handled correctly.
        """

        formatted_parts: List[str] = []
        response_ranges = []

        current_char_offset = 0

        for index, turn in enumerate(
                self.turns
        ):
            role = turn.role.strip().lower()
            content = turn.content.strip()

            marker = "<|{}|>\n".format(role)

            formatted_parts.append(marker)
            current_char_offset += len(marker)

            content_start = current_char_offset

            formatted_parts.append(content)

            content_end = (
                    content_start + len(content)
            )

            current_char_offset = content_end

            if role == "assistant":
                end_marker = "\n<|end|>"

                formatted_parts.append(end_marker)
                current_char_offset += len(end_marker)

                response_ranges.append(
                    (
                        content_start,
                        current_char_offset,
                    )
                )

            if index < len(self.turns) - 1:
                formatted_parts.append("\n")
                current_char_offset += 1

        formatted_text = "".join(
            formatted_parts
        )

        token_ids = tokenizer.encode(
            formatted_text
        )

        encoded_bytes = formatted_text.encode(
            "utf-8"
        )

        response_byte_ranges = []

        for start, end in response_ranges:
            byte_start = len(
                formatted_text[:start].encode("utf-8")
            )

            byte_end = len(
                formatted_text[:end].encode("utf-8")
            )

            response_byte_ranges.append(
                (
                    byte_start,
                    byte_end,
                )
            )

        mask: List[bool] = []

        byte_offset = 0

        for token_id in token_ids:
            token = tokenizer.vocabulary.get_token(
                token_id
            )

            token_start = byte_offset
            token_end = (
                    byte_offset + len(token)
            )

            overlaps_response = any(
                token_start < response_end
                and token_end > response_start
                for response_start, response_end
                in response_byte_ranges
            )

            mask.append(
                overlaps_response
            )

            byte_offset = token_end

        if byte_offset != len(encoded_bytes):
            raise ValueError(
                "Token byte lengths do not match "
                "encoded conversation length."
            )

        return mask
