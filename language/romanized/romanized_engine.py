import re
import unicodedata
from typing import Dict, Optional


WORD_PATTERN = re.compile(
    r"[A-Za-zÀ-ÿĀ-ž]+(?:'[A-Za-zÀ-ÿĀ-ž]+)?|[^A-Za-zÀ-ÿĀ-ž]+"
)


class RomanizedNormalizerEngine:
    """
    Generic engine for normalizing Romanized language text.

    Language-specific knowledge is supplied through external
    mapping and alias data.
    """

    def __init__(
        self,
        language_code: str,
        script: str,
        mapping: Dict[str, str],
        aliases: Optional[Dict[str, str]] = None,
    ) -> None:
        if not isinstance(language_code, str):
            raise TypeError("language_code must be a string")

        if not isinstance(script, str):
            raise TypeError("script must be a string")

        if not isinstance(mapping, dict):
            raise TypeError("mapping must be a dictionary")

        if aliases is not None and not isinstance(aliases, dict):
            raise TypeError("aliases must be a dictionary")

        if not language_code.strip():
            raise ValueError("language_code cannot be empty.")

        if not script.strip():
            raise ValueError("script cannot be empty.")

        self.language_code = language_code.strip().lower()
        self.script = script.strip()

        self.mapping = {
            str(key).strip().lower(): str(value)
            for key, value in mapping.items()
        }

        self.aliases = {
            str(key).strip().lower(): str(value).strip().lower()
            for key, value in (aliases or {}).items()
        }

    @staticmethod
    def _normalize_romanized_word(word: str) -> str:
        """
        Normalize a Romanized word before dictionary lookup.

        Examples:
            KYA -> kya
            kyā -> kya
            KYÁ -> kya
        """
        normalized = unicodedata.normalize(
            "NFKD",
            word,
        )

        normalized = "".join(
            character
            for character in normalized
            if not unicodedata.combining(character)
        )

        return normalized.lower()

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text:
            return text

        parts = WORD_PATTERN.findall(text)
        result = []

        for part in parts:
            if part.isalpha():
                normalized_word = self._normalize_romanized_word(
                    part
                )

                canonical_word = self.aliases.get(
                    normalized_word,
                    normalized_word,
                )

                result.append(
                    self.mapping.get(
                        canonical_word,
                        part,
                    )
                )
            else:
                result.append(part)

        return "".join(result)
def normalize(self, text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text:
        return text

    parts = WORD_PATTERN.findall(text)
    result = []

    for part in parts:
        if part.isalpha():
            normalized_word = self._normalize_romanized_word(
                part
            )

            canonical_word = self.aliases.get(
                normalized_word,
                normalized_word,
            )

            result.append(
                self.mapping.get(
                    canonical_word,
                    part,
                )
            )
        else:
            result.append(part)

    return "".join(result)