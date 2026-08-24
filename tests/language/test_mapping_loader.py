
def test_load_hindi_mapping() -> None:
    loader = RomanizedMappingLoader()

    path = Path("data/romanized/hi.json")

    mappings,aliases, normalization_rules, phonetic_rules  = loader.load(str(path))

    assert mappings["kya"] == "क्या"
    assert mappings["hai"] == "है"


def test_load_marathi_mapping() -> None:
    loader = RomanizedMappingLoader()

    path = Path("data/romanized/mr.json")

    mappings, aliases, normalization_rules, phonetic_rules= loader.load(str(path))
    assert phonetic_rules["collapse_long_a"] is True
    assert mappings["kay"] == "काय"
    assert mappings["ahe"] == "आहे"


import json
from pathlib import Path

import pytest

from language.romanized.mapping_loader import (
    RomanizedMappingLoader,
)


def test_load_hindi_mapping() -> None:
    loader = RomanizedMappingLoader()

    mappings, aliases, normalization_rules, phonetic_rules = loader.load(
        "data/romanized/hi.json"
    )
    assert phonetic_rules["collapse_long_a"] is True
    assert mappings["kya"] == "क्या"
    assert mappings["hai"] == "है"



def test_load_marathi_mapping() -> None:
    loader = RomanizedMappingLoader()

    mappings, aliases, normalization_rules,phonetic_rules = loader.load(
        "data/romanized/mr.json"
    )

    assert mappings["kay"] == "काय"
    assert mappings["ahe"] == "आहे"



def test_missing_language_field_is_rejected(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "invalid.json"

    file_path.write_text(
        json.dumps(
            {
                "script": "Devanagari",
                "mappings": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    loader = RomanizedMappingLoader()

    with pytest.raises(ValueError):
        loader.load(str(file_path))


def test_missing_script_field_is_rejected(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "invalid.json"

    file_path.write_text(
        json.dumps(
            {
                "language": "hi",
                "mappings": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    loader = RomanizedMappingLoader()

    with pytest.raises(ValueError):
        loader.load(str(file_path))