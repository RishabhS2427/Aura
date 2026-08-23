import json
from pathlib import Path

import pytest

from data.indian_languages import INDIAN_LANGUAGES
from data.language_data_validator import (
    LanguageDataValidator,
)


def test_all_language_mapping_files_are_valid() -> None:
    validator = LanguageDataValidator(
        languages=INDIAN_LANGUAGES,
        mapping_directory="data/romanized",
    )

    validator.validate()


def test_missing_mapping_file_is_detected(
    tmp_path: Path,
) -> None:
    language = INDIAN_LANGUAGES[0]

    validator = LanguageDataValidator(
        languages=[language],
        mapping_directory=str(tmp_path),
    )

    with pytest.raises(ValueError):
        validator.validate()


def test_language_code_mismatch_is_detected(
    tmp_path: Path,
) -> None:
    language = INDIAN_LANGUAGES[0]

    file_path = tmp_path / "{}.json".format(
        language.code
    )

    file_path.write_text(
        json.dumps(
            {
                "language": "wrong-code",
                "script": language.scripts[0],
                "mappings": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    validator = LanguageDataValidator(
        languages=[language],
        mapping_directory=str(tmp_path),
    )

    with pytest.raises(ValueError):
        validator.validate()


def test_unknown_mapping_file_is_detected(
    tmp_path: Path,
) -> None:
    language = INDIAN_LANGUAGES[0]

    valid_file = tmp_path / "{}.json".format(
        language.code
    )

    valid_file.write_text(
        json.dumps(
            {
                "language": language.code,
                "script": language.scripts[0],
                "mappings": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    unknown_file = tmp_path / "xx.json"

    unknown_file.write_text(
        json.dumps(
            {
                "language": "xx",
                "script": "Unknown",
                "mappings": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    validator = LanguageDataValidator(
        languages=[language],
        mapping_directory=str(tmp_path),
    )

    with pytest.raises(ValueError):
        validator.validate()