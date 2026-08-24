import json
from pathlib import Path
from typing import Iterator

from language.parallel.model import (
    ParallelTextPair,
)


class ParallelTextLoader:
    """
    Loads Romanized/native text pairs from JSONL files.
    """

    def load(
        self,
        file_path: str,
    ) -> Iterator[ParallelTextPair]:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                "Parallel data file not found: {}".format(
                    path
                )
            )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            for line_number, line in enumerate(
                file,
                start=1,
            ):
                line = line.strip()

                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Invalid JSON at {} line {}: {}".format(
                            path,
                            line_number,
                            exc,
                        )
                    ) from exc

                yield self._parse_record(
                    data,
                    path,
                    line_number,
                )

    @staticmethod
    def _parse_record(
        data: object,
        path: Path,
        line_number: int,
    ) -> ParallelTextPair:
        if not isinstance(data, dict):
            raise ValueError(
                "Parallel data at {} line {} "
                "must be an object.".format(
                    path,
                    line_number,
                )
            )

        required_fields = (
            "language",
            "romanized",
            "native",
        )

        for field in required_fields:
            if field not in data:
                raise ValueError(
                    "Missing '{}' at {} line {}.".format(
                        field,
                        path,
                        line_number,
                    )
                )

        language_code = data["language"]
        romanized = data["romanized"]
        native = data["native"]

        if not isinstance(language_code, str):
            raise ValueError(
                "'language' must be a string at {} line {}.".format(
                    path,
                    line_number,
                )
            )

        if not isinstance(romanized, str):
            raise ValueError(
                "'romanized' must be a string at {} line {}.".format(
                    path,
                    line_number,
                )
            )

        if not isinstance(native, str):
            raise ValueError(
                "'native' must be a string at {} line {}.".format(
                    path,
                    line_number,
                )
            )

        return ParallelTextPair(
            language_code=language_code.strip().lower(),
            romanized=romanized.strip(),
            native=native.strip(),
        )