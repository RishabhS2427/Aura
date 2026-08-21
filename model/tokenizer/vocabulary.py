class Vocabulary:
    """
    Maps tokenizer tokens to integer IDs
    and integer IDs back to tokens.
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
        """Add tokens used by the model itself."""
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