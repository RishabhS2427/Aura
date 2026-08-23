class Vocabulary:
    """
    Maps tokenizer tokens to integer IDs
    and integer IDs back to token byte sequences.
    """

    BYTE_VOCAB_SIZE = 256

    BOS_TOKEN = b"<|bos|>"
    EOS_TOKEN = b"<|eos|>"
    PAD_TOKEN = b"<|pad|>"

    def __init__(self) -> None:
        self.token_to_id = {}
        self.id_to_token = {}

        self._initialize_byte_tokens()
        self._initialize_special_tokens()

    def _initialize_byte_tokens(self) -> None:
        """Add all 256 possible byte values."""
        for value in range(self.BYTE_VOCAB_SIZE):
            self.add_token(bytes([value]))

    def _initialize_special_tokens(self) -> None:
        """Add special tokens used by the model."""
        self.add_token(self.BOS_TOKEN)
        self.add_token(self.EOS_TOKEN)
        self.add_token(self.PAD_TOKEN)

    def add_token(self, token: bytes) -> int:
        """Add a token if it does not already exist."""
        if token in self.token_to_id:
            return self.token_to_id[token]

        token_id = len(self.token_to_id)

        self.token_to_id[token] = token_id
        self.id_to_token[token_id] = token

        return token_id

    def get_id(self, token: bytes) -> int:
        return self.token_to_id[token]

    def get_token(self, token_id: int) -> bytes:
        return self.id_to_token[token_id]

    @property
    def size(self) -> int:
        return len(self.token_to_id)

    def add_merged_token(
        self,
        first_token_id: int,
        second_token_id: int,
        new_token_id: int,
    ) -> None:
        """
        Create a new token by concatenating the bytes
        represented by two existing tokens.
        """
        first_token = self.get_token(first_token_id)
        second_token = self.get_token(second_token_id)

        merged_token = first_token + second_token

        self.token_to_id[merged_token] = new_token_id
        self.id_to_token[new_token_id] = merged_token