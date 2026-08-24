import pytest

from language.normalizer import normalize_romanized
from language.romanized.registry import (
    RomanizedNormalizerRegistry,
)


def test_hindi_normalizer_is_registered() -> None:
    registry = RomanizedNormalizerRegistry()

    normalizer = registry.get("hi")

    assert normalizer is not None
    assert normalizer.language_code == "hi"


def test_unknown_language_returns_none() -> None:
    registry = RomanizedNormalizerRegistry()

    normalizer = registry.get("xx")

    assert normalizer is None


def test_hindi_normalizer_works() -> None:
    loader = RomanizedMappingLoader()

    mapping, aliases, normalization_rules,phonetic_rules = loader.load(
        "data/romanized/hi.json"
    )

    normalizer = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping=mapping,
        aliases=aliases,
        normalization_rules=normalization_rules,
        phonetic_rules=phonetic_rules
    )

    assert normalizer.normalize("kya hai") == "क्या है"

def test_marathi_normalizer_is_registered() -> None:
    registry = RomanizedNormalizerRegistry()

    normalizer = registry.get("mr")

    assert normalizer is not None
    assert normalizer.language_code == "mr"

def test_public_marathi_normalizer() -> None:
    result = normalize_romanized(
        text="kay ahe",
        language="mr",
    )

    assert result == "काय आहे"

def test_supported_languages() -> None:
    registry = RomanizedNormalizerRegistry()

    languages = registry.supported_languages()
    assert len(languages) == 23
    assert "hi" in languages
    assert "mr" in languages
    assert "ta" in languages
    assert "en-in" in languages



from language.romanized.mapping_loader import (
    RomanizedMappingLoader,
)
from language.romanized.romanized_engine import (
    RomanizedNormalizerEngine,
)


def test_duplicate_language_registration_is_rejected() -> None:
    registry = RomanizedNormalizerRegistry()

    loader = RomanizedMappingLoader()

    mapping, aliases, normalization_rules, ph_rules= loader.load(
        "data/romanized/hi.json"
    )

    hindi_engine = RomanizedNormalizerEngine(
        language_code="hi",
        script="Devanagari",
        mapping=mapping,
        aliases=aliases,
        normalization_rules= normalization_rules,
    phonetic_rules= ph_rules
    )

    with pytest.raises(ValueError):
        registry.register(hindi_engine)