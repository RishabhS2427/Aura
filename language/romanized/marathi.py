import re
from typing import Dict

from language.romanized.base import RomanizedNormalizer


MARATHI_ROMANIZED_MAP: Dict[str, str] = {
    "kay": "काय",
    "kaay": "काय",
    "ahe": "आहे",
    "aahe": "आहे",
    "ahet": "आहेत",
    "mi": "मी",
    "me": "मी",
    "tu": "तू",
    "tumhi": "तुम्ही",
    "apan": "आपण",
    "aamhi": "आम्ही",
    "mala": "मला",
    "majha": "माझा",
    "majhi": "माझी",
    "majhe": "माझे",
    "kuthe": "कुठे",
    "kadhi": "कधी",
    "ka": "का",
    "kase": "कसे",
    "kashi": "कशी",
    "kar": "कर",
    "kara": "करा",
    "karat": "करत",
    "ahe": "आहे",
    "sanga": "सांगा",
    "saanga": "सांगा",
    "bgha": "बघा",
    "bagha": "बघा",
    "mhanje": "म्हणजे",
    "mhanun": "म्हणून",
    "aaj": "आज",
    "udya": "उद्या",
    "kal": "काल",
}


WORD_PATTERN = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z]+"
)


class MarathiRomanizedNormalizer(RomanizedNormalizer):
    @property
    def language_code(self) -> str:
        return "mr"

    def normalize(self, text: str) -> str:
        parts = WORD_PATTERN.findall(text)

        result = []

        for part in parts:
            if part.isalpha() and part.isascii():
                result.append(
                    MARATHI_ROMANIZED_MAP.get(
                        part.lower(),
                        part,
                    )
                )
            else:
                result.append(part)

        return "".join(result)