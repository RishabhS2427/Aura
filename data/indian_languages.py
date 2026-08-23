from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class IndianLanguage:
    """
    Describes an Indian language used by AURA's tokenizer pipeline.
    """

    name: str
    code: str
    script: str


INDIAN_LANGUAGES: List[IndianLanguage] = [
    IndianLanguage("Assamese", "as", "Assamese"),
    IndianLanguage("Bengali", "bn", "Bengali"),
    IndianLanguage("Bodo", "brx", "Devanagari"),
    IndianLanguage("Dogri", "doi", "Devanagari"),
    IndianLanguage("Gujarati", "gu", "Gujarati"),
    IndianLanguage("Hindi", "hi", "Devanagari"),
    IndianLanguage("Kannada", "kn", "Kannada"),
    IndianLanguage("Kashmiri", "ks", "Perso-Arabic/Devanagari"),
    IndianLanguage("Konkani", "kok", "Devanagari"),
    IndianLanguage("Malayalam", "ml", "Malayalam"),
    IndianLanguage("Manipuri", "mni", "Meitei"),
    IndianLanguage("Marathi", "mr", "Devanagari"),
    IndianLanguage("Maithili", "mai", "Devanagari"),
    IndianLanguage("Nepali", "ne", "Devanagari"),
    IndianLanguage("Odia", "or", "Odia"),
    IndianLanguage("Punjabi", "pa", "Gurmukhi"),
    IndianLanguage("Sanskrit", "sa", "Devanagari"),
    IndianLanguage("Santali", "sat", "Ol Chiki"),
    IndianLanguage("Sindhi", "sd", "Perso-Arabic/Devanagari"),
    IndianLanguage("Tamil", "ta", "Tamil"),
    IndianLanguage("Telugu", "te", "Telugu"),
    IndianLanguage("Urdu", "ur", "Perso-Arabic"),
    IndianLanguage("English-IN", "EN-IN", "English-india"),
]


LANGUAGE_BY_CODE: Dict[str, IndianLanguage] = {
    language.code: language
    for language in INDIAN_LANGUAGES
}