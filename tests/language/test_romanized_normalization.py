from language.normalizer import normalize_romanized


def test_hindi_kya() -> None:
    result = normalize_romanized(
        text="kya",
        language="hi",
    )

    assert result == "क्या"