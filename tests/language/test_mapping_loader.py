from pathlib import Path

from language.romanized.mapping_loader import RomanizedMappingLoader


def test_load_hindi_mapping() -> None:
    loader = RomanizedMappingLoader()

    path = Path("data/romanized/hi.json")

    mappings = loader.load(str(path))

    assert mappings["kya"] == "क्या"
    assert mappings["hai"] == "है"


def test_load_marathi_mapping() -> None:
    loader = RomanizedMappingLoader()

    path = Path("data/romanized/mr.json")

    mappings = loader.load(str(path))

    assert mappings["kay"] == "काय"
    assert mappings["ahe"] == "आहे"
