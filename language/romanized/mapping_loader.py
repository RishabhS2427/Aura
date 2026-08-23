import json
from pathlib import Path
from typing import Dict


class RomanizedMappingLoader:
    """
    Loads Romanized-language mappings from JSON files.
    """

    def load(
        self,
        file_path: str,
    ) -> Dict[str, str]:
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

        if "mappings" not in data:
            raise ValueError(
                "Mapping file must contain 'mappings'."
            )

        mappings = data["mappings"]

        if not isinstance(mappings, dict):
            raise ValueError(
                "'mappings' must be an object."
            )

        return {
            str(key).lower(): str(value)
            for key, value in mappings.items()
        }