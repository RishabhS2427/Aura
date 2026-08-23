from data.language import LanguageDefinition


def test_language_definition() -> None:
    language = LanguageDefinition(
        name="Hindi",
        code="hi",
        scripts=["Devanagari"],
    )

    assert language.name == "Hindi"
    assert language.code == "hi"
    assert language.scripts == ["Devanagari"]


def test_language_definition_is_immutable() -> None:
    language = LanguageDefinition(
        name="Hindi",
        code="hi",
        scripts=["Devanagari"],
    )

    try:
        language.code = "mr"
        assert False
    except AttributeError:
        assert True