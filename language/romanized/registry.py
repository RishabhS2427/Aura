from typing import Dict, Optional

from language.romanized.base import RomanizedNormalizer
from language.romanized.hindi import HindiRomanizedNormalizer
from language.romanized.marathi import MarathiRomanizedNormalizer


class RomanizedNormalizerRegistry:
    """
    Stores language-specific Romanized normalizers.
    """

    def __init__(self) -> None:
        self._normalizers: Dict[
            str,
            RomanizedNormalizer
        ] = {}

        self.register(HindiRomanizedNormalizer())
        self.register(MarathiRomanizedNormalizer())\

    def register(
        self,
        normalizer: RomanizedNormalizer,
    ) -> None:
        self._normalizers[
            normalizer.language_code
        ] = normalizer

    def get(
        self,
        language_code: str,
    ) -> Optional[RomanizedNormalizer]:
        return self._normalizers.get(
            language_code.lower()
        )