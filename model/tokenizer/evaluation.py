from dataclasses import dataclass
from typing import Dict, Iterable, List


@dataclass(frozen=True)
class TokenizationMetrics:
    language_code: str
    sample_count: int
    total_characters: int
    total_tokens: int

    @property
    def characters_per_token(self) -> float:
        if self.total_tokens == 0:
            return 0.0

        return (
            self.total_characters
            / self.total_tokens
        )

    @property
    def tokens_per_character(self) -> float:
        if self.total_characters == 0:
            return 0.0

        return (
            self.total_tokens
            / self.total_characters
        )


class TokenizerEvaluator:
    """
    Evaluates tokenizer efficiency for a language.
    """

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer

    def evaluate(
        self,
        language_code: str,
        samples: Iterable[str],
    ) -> TokenizationMetrics:
        sample_list = list(samples)

        total_characters = sum(
            len(sample)
            for sample in sample_list
        )

        total_tokens = sum(
            len(self._tokenizer.encode(sample))
            for sample in sample_list
        )

        return TokenizationMetrics(
            language_code=language_code,
            sample_count=len(sample_list),
            total_characters=total_characters,
            total_tokens=total_tokens,
        )