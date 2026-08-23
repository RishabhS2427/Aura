import pytest

from language.normalizer import normalize_romanized
from language.romanized.hindi import HindiRomanizedNormalizer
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
    normalizer = HindiRomanizedNormalizer()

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

    assert languages == ["hi", "mr"]

def test_duplicate_language_registration_is_rejected() -> None:
    registry = RomanizedNormalizerRegistry()

    with pytest.raises(ValueError):
        registry.register(
            HindiRomanizedNormalizer()
        )