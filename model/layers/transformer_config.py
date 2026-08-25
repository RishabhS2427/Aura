from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    """
    Configuration for AURA's Transformer language model.
    """

    vocab_size: int
    max_seq_len: int

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    ff_dim: int = 1024

    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(
                "vocab_size must be greater than 0."
            )

        if self.max_seq_len <= 0:
            raise ValueError(
                "max_seq_len must be greater than 0."
            )

        if self.d_model <= 0:
            raise ValueError(
                "d_model must be greater than 0."
            )

        if self.n_heads <= 0:
            raise ValueError(
                "n_heads must be greater than 0."
            )

        if self.n_layers <= 0:
            raise ValueError(
                "n_layers must be greater than 0."
            )

        if self.ff_dim <= 0:
            raise ValueError(
                "ff_dim must be greater than 0."
            )

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(
                "dropout must be in the range [0, 1)."
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def tiny(
            cls,
            vocab_size: int,
    ) -> "TransformerConfig":
        """
        Configuration for AURA's first tiny runnable model.
        """
        return cls(
            vocab_size=vocab_size,
            max_seq_len=128,
            d_model=128,
            n_heads=4,
            n_layers=4,
            ff_dim=512,
            dropout=0.0,
        )