import re
from typing import Dict


WORD_PATTERN = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z]+"
)


class RomanizedNormalizerEngine:
    """
    Generic Romanized-language normalization engine.

    Language-specific knowledge is supplied through
    external mapping data.
    """

    def __init__(
        self,
        language_code: str,
        script: str,
        mapping: Dict[str, str],
    ) -> None:
        if not isinstance(language_code, str):
            raise TypeError("language_code must be a string")

        if not isinstance(script, str):
            raise TypeError("script must be a string")

        if not isinstance(mapping, dict):
            raise TypeError("mapping must be a dictionary")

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

    def normalize(self, text: str) -> str:
        """
        Normalize Romanized text using the supplied mapping.

        Unknown words and non-ASCII content are preserved.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text:
            return text

        parts = WORD_PATTERN.findall(text)

        result = []

        for part in parts:
            if part.isalpha() and part.isascii():
                result.append(
                    self.mapping.get(
                        part.lower(),
                        part,
                    )
                )
            else:
                result.append(part)

        return "".join(result)