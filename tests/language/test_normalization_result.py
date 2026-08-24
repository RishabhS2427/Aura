from language.romanized.romanized_engine import (
    RomanizedNormalizerEngine,
)


def create_engine() -> RomanizedNormalizerEngine:
    return RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping={
            "kya": "क्या",
            "hai": "है",
        },
        aliases={
            "kia": "kya",
        },
        normalization_rules={
            "collapse_repeated_vowels": True,
        },
        phonetic_rules={
            "collapse_long_a": True,
        },
    )


def test_original_text_is_preserved() -> None:
    engine = create_engine()

    result = engine.normalize_with_metadata(
        "kia hai"
    )

    assert result.original_text == "kia hai"


def test_normalized_text_is_available() -> None:
    engine = create_engine()

    result = engine.normalize_with_metadata(
        "kia hai"
    )

    assert result.normalized_text == "क्या है"


def test_language_metadata_is_available() -> None:
    engine = create_engine()

    result = engine.normalize_with_metadata(
        "kia hai"
    )

    assert result.language_code == "hi"
    assert result.script == "Devanagari"


def test_was_modified_is_correct() -> None:
    engine = create_engine()

    changed = engine.normalize_with_metadata(
        "kia hai"
    )

    unchanged = engine.normalize_with_metadata(
        "क्या है"
    )

    assert changed.was_modified is True
    assert unchanged.was_modified is False