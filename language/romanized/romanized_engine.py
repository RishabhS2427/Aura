import re
from typing import Dict


WORD_PATTERN = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z]+"
)


class RomanizedNormalizerEngine:
    """
    Generic engine for normalizing Romanized language text.

    Language-specific knowledge is supplied through
    external mapping and alias data.
    """

    def __init__(
        self,
        language_code: str,
        script: str,
        mapping: Dict[str, str],
        aliases: Dict[str, str] = None,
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

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text:
            return text

        parts = WORD_PATTERN.findall(text)

        result = []

        for part in parts:
            if part.isalpha() and part.isascii():
                normalized_word = part.lower()

                alias = self.aliases.get(
                    normalized_word,
                    normalized_word,
                )

                result.append(
                    self.mapping.get(
                        alias,
                        part,
                    )
                )
            else:
                result.append(part)

        return "".join(result)