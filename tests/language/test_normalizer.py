from language.normalizer import normalize_romanized


def test_hindi_kya() -> None:
    result = normalize_romanized(
        text="kya",
        language="hi",
    )

    assert result == "क्या"


def test_hindi_phrase() -> None:
    result = normalize_romanized(
        text="kya hai",
        language="hi",
    )

    assert result == "क्या है"


def test_hinglish_preserves_english() -> None:
    result = normalize_romanized(
        text="kya Android build hai",
        language="hi",
    )

    assert result == "क्या Android build है"


def test_unknown_word_is_preserved() -> None:
    result = normalize_romanized(
        text="foobar",
        language="hi",
    )

    assert result == "foobar"


def test_non_hindi_is_unchanged() -> None:
    text = "kya hai"

    result = normalize_romanized(
        text=text,
        language="mr",
    )

    assert result == text


def test_native_hindi_is_preserved() -> None:
    text = "क्या कर रहे हो?"

    result = normalize_romanized(
        text=text,
        language="hi",
    )

    assert result == text