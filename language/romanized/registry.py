import json
from pathlib import Path
from typing import Dict, List, Optional

from language.romanized.mapping_loader import (
    RomanizedMappingLoader,
)

from language.romanized.romanized_engine import RomanizedNormalizerEngine


class RomanizedNormalizerRegistry:
    """
    Loads Romanized-language normalizers from language
    mapping files.
    """

    def __init__(
        self,
        mapping_directory: str = "data/romanized",
    ) -> None:
        self._normalizers: Dict[
            str,
            RomanizedNormalizerEngine,
        ] = {}

        self._mapping_directory = Path(
            mapping_directory
        )

        self._load_languages()

    def _load_languages(self) -> None:
        if not self._mapping_directory.is_dir():
            raise FileNotFoundError(
                "Romanized mapping directory not found: {}".format(
                    self._mapping_directory
                )
            )

        for file_path in sorted(
            self._mapping_directory.glob("*.json")
        ):
            self._register_from_file(file_path)

    def _register_from_file(
        self,
        file_path: Path,
    ) -> None:
        with file_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        language_code = data["language"]
        script = data["script"]

        mapping, aliases, normalization_rules,phonetic_rules = RomanizedMappingLoader().load(
            str(file_path)
        )

        self.register(
            RomanizedNormalizerEngine(
                language_code=language_code,
                script=script,
                mapping=mapping,
                aliases=aliases,
                normalization_rules=normalization_rules,
                phonetic_rules=phonetic_rules,
            )
        )

    def register(
        self,
        normalizer: RomanizedNormalizerEngine,
    ) -> None:
        language_code = normalizer.language_code

        if language_code in self._normalizers:
            raise ValueError(
                "Normalizer already registered for language: "
                + language_code
            )

        self._normalizers[language_code] = normalizer

    def get(
        self,
        language_code: str,
    ) -> Optional[RomanizedNormalizerEngine]:
        return self._normalizers.get(
            language_code.strip().lower()
        )

    def supported_languages(self) -> List[str]:
        return sorted(
            self._normalizers.keys()
        )