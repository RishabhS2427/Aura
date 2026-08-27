
from __future__ import annotations


class ByteEncoder:
    """
    The first building block of AURA's tokenizer.

    It converts Unicode text -> UTF-8 bytes -> integer IDs,
    and integer IDs back -> UTF-8 text.
    """

    VOCAB_SIZE = 256

    def encode(self, text: str) -> list[int]:
        """
        Convert text into UTF-8 byte IDs.

        Example:
            "A" -> [65]
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        data = text.encode("utf-8")

        return list(data)

    def decode(self, token_ids: list[int]) -> str:
        """
        Convert byte IDs back into UTF-8 text.
        """
        if not isinstance(token_ids, list):
            raise TypeError("token_ids must be a list")

        for token_id in token_ids:
            if not 0 <= token_id <= 255:
                raise ValueError(
                    f"Invalid byte token ID: {token_id}. "
                    "Byte IDs must be between 0 and 255."
                )

        data = bytes(token_ids)

        # During autoregressive generation, a byte-level model can
        # produce an incomplete UTF-8 sequence. Decoding must remain
        # total so a malformed candidate cannot crash the chat runtime.
        return data.decode(
            "utf-8",
            errors="replace",
        )
