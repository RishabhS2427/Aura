from pathlib import Path
from typing import Dict, Iterator

from language.parallel.loader import (
    ParallelTextLoader,
)
from language.parallel.model import (
    ParallelTextPair,
)


class ParallelDatasetRegistry:
    """
    Registry for Romanized/native parallel datasets.
    """

    def __init__(
        self,
        data_directory: str = "data/parallel",
    ) -> None:
        self._data_directory = Path(
            data_directory
        )

        self._loader = ParallelTextLoader()

    def load_language(
        self,
        language_code: str,
    ) -> Iterator[ParallelTextPair]:
        language_code = (
            language_code.strip().lower()
        )

        file_path = (
            self._data_directory
            / "{}.jsonl".format(language_code)
        )

        return self._loader.load(
            str(file_path)
        )

    def supported_languages(self) -> list:
        return sorted(
            path.stem
            for path in self._data_directory.glob(
                "*.jsonl"
            )
        )