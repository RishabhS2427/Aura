import re
import unicodedata
from typing import Dict, Optional
from language.romanized.phonetic import (
    normalize_phonetic,
)
from language.romanized.normalization_result import (
    NormalizationResult,
)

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
            normalization_rules: Optional[Dict[str, bool]] = None,
            phonetic_rules: Optional[Dict[str, bool]] = None,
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
        self.normalization_rules = (
                normalization_rules or {}
        )
        self.phonetic_rules = phonetic_rules or {}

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
                normalized_word = (
                    self._normalize_romanized_word(part)
                )

                normalized_word = (
                    self._apply_normalization_rules(
                        normalized_word
                    )
                )

                normalized_word = self._apply_phonetic_rules(
                    normalized_word
                )

                canonical_word = self._resolve_alias(
                    normalized_word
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

    def _resolve_alias(self, word: str) -> str:
        """
        Resolve an alias chain until the canonical word is reached.
        """
        current = word
        visited = set()

        while current in self.aliases:
            if current in visited:
                raise ValueError(
                    "Alias cycle detected for language '{}': {}".format(
                        self.language_code,
                        current,
                    )
                )

            visited.add(current)
            current = self.aliases[current]

        return current

    def _apply_normalization_rules(
            self,
            word: str,
    ) -> str:
        result = word

        if self.normalization_rules.get(
                "collapse_repeated_vowels",
                False,
        ):
            result = self._collapse_repeated_vowels(result)

        return result

    @staticmethod
    def _collapse_repeated_vowels(
            word: str,
    ) -> str:
        vowels = {
            "a",
            "e",
            "i",
            "o",
            "u",
        }

        result = []
        previous = None

        for character in word:
            if (
                    character in vowels
                    and character == previous
            ):
                continue

            result.append(character)
            previous = character

        return "".join(result)

    def _apply_phonetic_rules(
            self,
            word: str,
    ) -> str:
        result = word

        if self.phonetic_rules.get(
                "collapse_long_a",
                False,
        ):
            result = normalize_phonetic(result)

        return result

    def normalize_with_metadata(
            self,
            text: str,
    ) -> NormalizationResult:
        normalized_text = self.normalize(text)
        if normalized_text == text:
            confidence = 1.0
        else:
            confidence = 1.0

        return NormalizationResult(
            original_text=text,
            normalized_text=normalized_text,
            language_code=self.language_code,
            script=self.script,
            was_modified=(
                    normalized_text != text
            ),
           confidence=confidence,
        )

    def _normalization_confidence(
            self,
            original_word: str,
            normalized_word: str,
    ) -> float:
        if original_word == normalized_word:
            return 1.0

        if normalized_word in self.mapping:
            return 1.0

        return 0.0



