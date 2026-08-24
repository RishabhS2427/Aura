import pytest

from language.romanized.mapping_loader import RomanizedMappingLoader
from language.romanized.romanized_engine import (
    RomanizedNormalizerEngine,
)


def create_hindi_engine() -> RomanizedNormalizerEngine:
    return RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
            "hai": "है",
            "aap": "आप",
        },
    )


def test_normalize_known_words() -> None:
    engine = create_hindi_engine()

    assert engine.normalize("kya hai") == "क्या है"


def test_normalize_is_case_insensitive() -> None:
    engine = create_hindi_engine()

    assert engine.normalize("KYA HAI") == "क्या है"


def test_unknown_word_is_preserved() -> None:
    engine = create_hindi_engine()

    assert engine.normalize("kya unknown hai") == "क्या unknown है"


def test_english_words_are_preserved() -> None:
    engine = create_hindi_engine()

    assert (
        engine.normalize("kya Android build hai")
        == "क्या Android build है"
    )


def test_punctuation_is_preserved() -> None:
    engine = create_hindi_engine()

    assert engine.normalize("kya hai?") == "क्या है?"


def test_numbers_are_preserved() -> None:
    engine = create_hindi_engine()

    assert engine.normalize("kya 123 hai") == "क्या 123 है"


def test_native_script_is_preserved() -> None:
    engine = create_hindi_engine()

    assert engine.normalize("क्या hai") == "क्या है"


def test_empty_text() -> None:
    engine = create_hindi_engine()

    assert engine.normalize("") == ""


def test_language_code_is_normalized() -> None:
    engine = RomanizedNormalizerEngine(
        language_code=" HI ",
        script=" Devanagari ",
        mapping={},
    )

    assert engine.language_code == "hi"
    assert engine.script == "Devanagari"


def test_invalid_language_code_type() -> None:
    with pytest.raises(TypeError):
        RomanizedNormalizerEngine(
            language_code=123,
            script="Devanagari",
            mapping={},
        )


def test_empty_language_code() -> None:
    with pytest.raises(ValueError):
        RomanizedNormalizerEngine(
            language_code="",
            script="Devanagari",
            mapping={},
        )


def test_empty_script() -> None:
    with pytest.raises(ValueError):
        RomanizedNormalizerEngine(
            language_code="hi",
            script="",
            mapping={},
        )


def test_invalid_mapping_type() -> None:
    with pytest.raises(TypeError):
        RomanizedNormalizerEngine(
            language_code="hi",
            script="Devanagari",
            mapping=[],
        )

def test_alias_is_normalized() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        aliases={
            "kia": "kya",
            "kiya": "kya",
            "kyaa": "kya",
        },
    )

    assert engine.normalize("kya") == "क्या"
    assert engine.normalize("kia") == "क्या"
    assert engine.normalize("kiya") == "क्या"
    assert engine.normalize("kyaa") == "क्या"

def test_alias_with_hinglish() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        aliases={
            "kia": "kya",
        },
    )

    result = engine.normalize(
        "kia Android build?"
    )

    assert result == "क्या Android build?"

def test_unknown_alias_is_preserved() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        aliases={
            "kia": "kya",
        },
    )

    assert engine.normalize("foobar") == "foobar"

def test_diacritic_variant_is_normalized() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        aliases={
            "kia": "kya",
            "kiya": "kya",
            "kyaa": "kya",
        },
    )

    assert engine.normalize("kyā") == "क्या"


def test_diacritic_variant_with_alias_is_normalized() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        aliases={
            "kia": "kya",
        },
    )

    assert engine.normalize("kiā") == "क्या"


def test_case_and_diacritic_normalization() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
    )

    assert engine.normalize("KYĀ") == "क्या"

def test_native_text_is_not_diacritic_normalized() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
    )

    text = "क्या"

    assert engine.normalize(text) == text

def test_alias_chain_is_resolved() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        aliases={
            "kyaa": "kiya",
            "kiya": "kya",
        },
    )

    assert engine.normalize("kyaa") == "क्या"


def test_alias_cycle_is_rejected() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        aliases={
            "kya": "kia",
            "kia": "kya",
        },
    )

    with pytest.raises(ValueError):
        engine.normalize("kya")

def test_canonical_word_does_not_require_alias() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        aliases={},
    )

    assert engine.normalize("kya") == "क्या"

def test_repeated_vowels_are_collapsed() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        normalization_rules={
            "collapse_repeated_vowels": True,
        },
    )

    assert engine.normalize("kyaa") == "क्या"

def test_multiple_repeated_vowels_are_collapsed() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "ka": "का",
        },
        normalization_rules={
            "collapse_repeated_vowels": True,
        },
    )

    assert engine.normalize("kaaa") == "का"

def test_repeated_vowel_rule_can_be_disabled() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kyaa": "क्याआ",
        },
        normalization_rules={
            "collapse_repeated_vowels": False,
        },
    )

    assert engine.normalize("kyaa") == "क्याआ"

def test_consonants_are_not_collapsed() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        normalization_rules={
            "collapse_repeated_vowels": True,
        },
    )

    assert engine.normalize("kya") == "क्या"

def test_consonants_are_not_collapsed() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        normalization_rules={
            "collapse_repeated_vowels": True,
        },
    )

    assert engine.normalize("kya") == "क्या"

def test_load_hindi_normalization_rules() -> None:
    loader = RomanizedMappingLoader()

    mappings, aliases, rules, phonetic_rules = loader.load(
        "data/romanized/hi.json"
    )
    print("MAPPINGS:", mappings)
    print("ALIASES:", aliases)
    print("NORMALIZATION RULES:", rules)
    assert mappings["kya"] == "क्या"
    assert aliases["kia"] == "kya"
    assert rules["collapse_repeated_vowels"] is True

def test_phonetic_rules_are_applied() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        phonetic_rules={
            "collapse_long_a": True,
        },
    )

    assert engine.normalize("kyaa") == "क्या"

def test_phonetic_rules_can_be_disabled() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kyaa": "क्याआ",
        },
        phonetic_rules={
            "collapse_long_a": False,
        },
    )

    assert engine.normalize("kyaa") == "क्याआ"

def test_phonetic_rules_are_applied() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        phonetic_rules={
            "collapse_long_a": True,
        },
    )

    assert engine.normalize("kyaa") == "क्या"

def test_phonetic_rules_are_applied() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
        },
        phonetic_rules={
            "collapse_long_a": True,
        },
    )

    assert engine.normalize("kyaa") == "क्या"

def test_phonetic_rules_can_be_disabled() -> None:
    engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kyaa": "क्याआ",
        },
        phonetic_rules={
            "collapse_long_a": False,
        },
    )

    assert engine.normalize("kyaa") == "क्याआ"