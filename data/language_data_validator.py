from pathlib import Path
from typing import Dict, List

from data.language import LanguageDefinition


class LanguageDataValidator:
    """
    Validates the relationship between AURA language definitions
    and their Romanized-language JSON files.
    """

    def __init__(
        self,
        languages: List[LanguageDefinition],
        mapping_directory: str = "data/romanized",
    ) -> None:
        self.languages = languages
        self.mapping_directory = Path(mapping_directory)

    def validate(self) -> None:
        """
        Validate all language definitions against their JSON files.
        """
        if not self.mapping_directory.is_dir():
            raise FileNotFoundError(
                "Romanized mapping directory not found: {}".format(
                    self.mapping_directory
                )
            )

        language_by_code: Dict[str, LanguageDefinition] = {
            language.code: language
            for language in self.languages
        }

        json_files = {
            file_path.stem: file_path
            for file_path in self.mapping_directory.glob("*.json")
        }

        self._validate_language_files(
            language_by_code,
            json_files,
        )

        self._validate_no_unknown_files(
            language_by_code,
            json_files,
        )

    @staticmethod
    def _validate_language_files(
        languages: Dict[str, LanguageDefinition],
        json_files: Dict[str, Path],
    ) -> None:
        for code, language in languages.items():
            file_path = json_files.get(code)

            if file_path is None:
                raise ValueError(
                    "Missing mapping file for language: {}".format(
                        code
                    )
                )

            LanguageDataValidator._validate_file_metadata(
                language,
                file_path,
            )

    @staticmethod
    def _validate_file_metadata(
        language: LanguageDefinition,
        file_path: Path,
    ) -> None:
        import json

        with file_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        json_language = data.get("language")
        json_script = data.get("script")
        aliases = data.get("aliases", {})
        normalization_rules = data.get(
            "normalization_rules",
            {}
        )
        phonetic_rules = data.get(
            "phonetic_rules",
            {}
        )
        if not isinstance(phonetic_rules, dict):
            raise ValueError(
                "'phonetic_rules' must be an object in {}".format(
                    file_path
                )
            )

        for rule_name, enabled in phonetic_rules.items():
            if not isinstance(rule_name, str):
                raise ValueError(
                    "Phonetic rule names must be strings in {}".format(
                        file_path
                    )
                )

            if not isinstance(enabled, bool):
                raise ValueError(
                    "Phonetic rule '{}' must be boolean in {}".format(
                        rule_name,
                        file_path,
                    )
                )

        if not isinstance(normalization_rules, dict):
            raise ValueError(
                "'normalization_rules' must be an object in {}".format(
                    file_path
                )
            )

        for rule_name, enabled in normalization_rules.items():
            if not isinstance(rule_name, str):
                raise ValueError(
                    "Normalization rule names must be strings in {}".format(
                        file_path
                    )
                )

            if not isinstance(enabled, bool):
                raise ValueError(
                    "Normalization rule '{}' must be boolean in {}".format(
                        rule_name,
                        file_path,
                    )
                )
        if not isinstance(aliases, dict):
            raise ValueError(
                "'aliases' must be an object in {}".format(
                    file_path
                )
            )

        if json_language != language.code:
            raise ValueError(
                "Language code mismatch in {}: "
                "expected '{}', found '{}'.".format(
                    file_path,
                    language.code,
                    json_language,
                )
            )

        if json_script not in language.scripts:
            raise ValueError(
                "Script mismatch in {}: "
                "expected one of {}, found '{}'.".format(
                    file_path,
                    language.scripts,
                    json_script,
                )
            )

        mappings = data.get("mappings")

        if not isinstance(mappings, dict):
            raise ValueError(
                "'mappings' must be an object in {}".format(
                    file_path
                )
            )

    @staticmethod
    def _validate_no_unknown_files(
        languages: Dict[str, LanguageDefinition],
        json_files: Dict[str, Path],
    ) -> None:
        unknown_codes = set(json_files) - set(languages)

        if unknown_codes:
            raise ValueError(
                "Mapping files exist for unknown languages: {}".format(
                    sorted(unknown_codes)
                )
            )