from data.indian_languages import (
    INDIAN_LANGUAGES,
    LANGUAGE_BY_CODE,
)


def test_indian_language_count() -> None:
    assert len(INDIAN_LANGUAGES) == 23


def test_language_codes_are_unique() -> None:
    codes = [
        language.code
        for language in INDIAN_LANGUAGES
    ]

    assert len(codes) == len(set(codes))


def test_language_names_are_unique() -> None:
    names = [
        language.name
        for language in INDIAN_LANGUAGES
    ]

    assert len(names) == len(set(names))


def test_hindi_exists() -> None:
    hindi = LANGUAGE_BY_CODE["hi"]

    assert hindi.name == "Hindi"
    assert hindi.code == "hi"
    assert "Devanagari" in hindi.scripts


def test_marathi_exists() -> None:
    marathi = LANGUAGE_BY_CODE["mr"]

    assert marathi.name == "Marathi"
    assert marathi.code == "mr"
    assert "Devanagari" in marathi.scripts


def test_tamil_exists() -> None:
    tamil = LANGUAGE_BY_CODE["ta"]

    assert tamil.name == "Tamil"
    assert tamil.code == "ta"
    assert "Tamil" in tamil.scripts