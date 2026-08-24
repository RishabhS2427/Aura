from language.romanized.phonetic import normalize_phonetic


def test_repeated_a_is_collapsed() -> None:
    assert normalize_phonetic("kyaa") == "kya"


def test_repeated_e_is_collapsed() -> None:
    assert normalize_phonetic("heee") == "hi"


def test_repeated_i_is_collapsed() -> None:
    assert normalize_phonetic("kiii") == "ki"


def test_repeated_o_is_collapsed() -> None:
    assert normalize_phonetic("hooo") == "hu"


def test_repeated_u_is_collapsed() -> None:
    assert normalize_phonetic("guuu") == "gu"