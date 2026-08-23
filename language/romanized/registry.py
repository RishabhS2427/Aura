from typing import Dict, List, Optional

from language.romanized.base import RomanizedNormalizer
from language.romanized.hindi import HindiRomanizedNormalizer
from language.romanized.marathi import MarathiRomanizedNormalizer


class RomanizedNormalizerRegistry:
    """
    Registry of all available Romanized-language normalizers.
    """

    def __init__(self) -> None:
        self._normalizers: Dict[str, RomanizedNormalizer] = {}

        self._register_default_normalizers()

    def _register_default_normalizers(self) -> None:
        """
        Register all built-in normalizers.
        """
        normalizers: List[RomanizedNormalizer] = [
            HindiRomanizedNormalizer(),
            MarathiRomanizedNormalizer(),
        ]

        for normalizer in normalizers:
            self.register(normalizer)

    def register(
        self,
        normalizer: RomanizedNormalizer,
    ) -> None:
        language_code = normalizer.language_code.lower()

        if language_code in self._normalizers:
            raise ValueError(
                "Normalizer already registered for language: "
                + language_code
            )

        self._normalizers[language_code] = normalizer

    def get(
        self,
        language_code: str,
    ) -> Optional[RomanizedNormalizer]:
        return self._normalizers.get(
            language_code.lower()
        )

    def supported_languages(self) -> List[str]:
        """
        Return all registered language codes.
        """
        return sorted(self._normalizers.keys())