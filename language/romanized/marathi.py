import re
from typing import Dict

from language.romanized.base import RomanizedNormalizer
from language.romanized.mapping_loader import RomanizedMappingLoader


WORD_PATTERN = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z]+"
)


class MarathiRomanizedNormalizer(RomanizedNormalizer):
    def __init__(self) -> None:
        loader = RomanizedMappingLoader()

        self.mapping: Dict[str, str] = loader.load(
            "data/romanized/mr.json"
        )

    @property
    def language_code(self) -> str:
        return "mr"

    def normalize(self, text: str) -> str:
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