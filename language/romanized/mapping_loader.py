import json
from pathlib import Path
from typing import Dict, Tuple


class RomanizedMappingLoader:
    """
    Loads Romanized language data from JSON files.
    """

    def load(
            self,
            file_path: str,
    ) -> Tuple[
        Dict[str, str],
        Dict[str, str],
        Dict[str, bool],
        Dict[str, bool],
    ]:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                "Mapping file not found: {}".format(path)
            )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        self._validate_metadata(data)

        mappings = data["mappings"]
        aliases = data.get("aliases", {})
        normalization_rules = data.get("normalization_rules", {})
        phonetic_rules = data.get("phonetic_rules", {})

        if not isinstance(phonetic_rules, dict):
            raise ValueError(
                "'phonetic_rules' must be an object."
            )
        if not isinstance(mappings, dict):
            raise ValueError(
                "'mappings' must be an object."
            )

        if not isinstance(aliases, dict):
            raise ValueError(
                "'aliases' must be an object."
            )
        if not isinstance(normalization_rules, dict):
            raise ValueError(
                "'aliases' must be an object."
            )

        return (
            {
                str(key).strip().lower(): str(value)
                for key, value in mappings.items()
            },
            {
                str(key).strip().lower(): str(value)
                for key, value in aliases.items()
            },
            {
                str(key).strip(): bool(value)
                for key, value in normalization_rules.items()
            },
            {
                str(key).strip(): bool(value)
                for key, value in phonetic_rules.items()
            },
        )

    @staticmethod
    def _validate_metadata(data: dict) -> None:
        required_fields = [
            "language",
            "script",
            "mappings",
        ]

        for field in required_fields:
            if field not in data:
                raise ValueError(
                    "Mapping file is missing '{}'.".format(field)
                )

        if not isinstance(data["language"], str):
            raise ValueError(
                "'language' must be a string."
            )

        if not isinstance(data["script"], str):
            raise ValueError(
                "'script' must be a string."
            )