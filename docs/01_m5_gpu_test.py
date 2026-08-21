class ByteEncoder:
    """
    Converts Unicode text to UTF-8 byte IDs
    and converts byte IDs back to text.
    """

    VOCAB_SIZE = 256

    def encode(self, text: str) -> list:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        return list(text.encode("utf-8"))

    def decode(self, token_ids: list) -> str:
        if not isinstance(token_ids, list):
            raise TypeError("token_ids must be a list")

        for token_id in token_ids:
            if not isinstance(token_id, int):
                raise TypeError("token IDs must be integers")

            if not 0 <= token_id <= 255:
                raise ValueError(
                    f"Invalid byte token ID: {token_id}"
                )

        return bytes(token_ids).decode("utf-8")