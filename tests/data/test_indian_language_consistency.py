from data.indian_languages import (
    INDIAN_LANGUAGES,
)
from data.language import LanguageDefinition


def test_all_entries_are_language_definitions() -> None:
    assert all(
        isinstance(language, LanguageDefinition)
        for language in INDIAN_LANGUAGES
    )


def test_language_codes_are_unique() -> None:
    codes = [
        language.code
        for language in INDIAN_LANGUAGES
    ]

    assert len(codes) == len(set(codes))


def test_all_languages_have_a_script() -> None:
    for language in INDIAN_LANGUAGES:
        assert language.scripts