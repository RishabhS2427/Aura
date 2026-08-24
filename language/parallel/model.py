from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelTextPair:
    """
    A Romanized/native text pair for a language.
    """

    language_code: str
    romanized: str
    native: str

    def __post_init__(self) -> None:
        if not self.language_code:
            raise ValueError(
                "language_code cannot be empty."
            )

        if not self.romanized:
            raise ValueError(
                "romanized text cannot be empty."
            )

        if not self.native:
            raise ValueError(
                "native text cannot be empty."
            )