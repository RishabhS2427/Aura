import re
from typing import Dict

from language.romanized.base import RomanizedNormalizer


HINDI_ROMANIZED_MAP: Dict[str, str] = {
    "kya": "क्या",
    "hai": "है",
    "hain": "हैं",
    "ka": "का",
    "ki": "की",
    "ke": "के",
    "kar": "कर",
    "karo": "करो",
    "raha": "रहा",
    "rahe": "रहे",
    "rahi": "रही",
    "ho": "हो",
    "aap": "आप",
    "tum": "तुम",
    "main": "मैं",
    "mai": "मैं",
    "hum": "हम",
    "mera": "मेरा",
    "meri": "मेरी",
    "mere": "मेरे",
    "mujhe": "मुझे",
    "kaise": "कैसे",
    "kyun": "क्यों",
    "kahan": "कहाँ",
    "kab": "कब",
    "kal": "कल",
    "aaj": "आज",
    "ja": "जा",
    "jane": "जाने",
    "jana": "जाना",
    "bolo": "बोलो",
    "batao": "बताओ",
    "samjho": "समझो",
    "samjha": "समझा",
    "samajh": "समझ",
}


WORD_PATTERN = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z]+"
)


class HindiRomanizedNormalizer(RomanizedNormalizer):
    @property
    def language_code(self) -> str:
        return "hi"

    def normalize(self, text: str) -> str:
        parts = WORD_PATTERN.findall(text)

        result = []

        for part in parts:
            if part.isalpha() and part.isascii():
                result.append(
                    HINDI_ROMANIZED_MAP.get(
                        part.lower(),
                        part,
                    )
                )
            else:
                result.append(part)

        return "".join(result)