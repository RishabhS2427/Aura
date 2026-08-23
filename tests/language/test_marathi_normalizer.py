from language.romanized.marathi import MarathiRomanizedNormalizer


def test_marathi_kay() -> None:
    normalizer = MarathiRomanizedNormalizer()

    assert normalizer.normalize("kay") == "काय"


def test_marathi_phrase() -> None:
    normalizer = MarathiRomanizedNormalizer()

    assert normalizer.normalize(
        "kay ahe"
    ) == "काय आहे"


def test_marathi_hinglish_style_input() -> None:
    normalizer = MarathiRomanizedNormalizer()

    result = normalizer.normalize(
        "majha Android build fail zala"
    )

    assert result == "माझा Android build fail zala"