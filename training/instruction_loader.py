import json
from pathlib import Path
from typing import Iterator

from training.instruction_data import (
    InstructionExample,
)


class InstructionDatasetLoader:
    """
    Loads instruction-tuning examples from JSONL.
    """

    def load(
        self,
        file_path: str,
    ) -> Iterator[InstructionExample]:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                "Instruction dataset not found: {}".format(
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

                if not isinstance(data, dict):
                    raise ValueError(
                        "Instruction record at {} line {} "
                        "must be an object.".format(
                            path,
                            line_number,
                        )
                    )

                for field in (
                    "instruction",
                    "response",
                    "language",
                ):
                    if field not in data:
                        raise ValueError(
                            "Missing '{}' at {} line {}.".format(
                                field,
                                path,
                                line_number,
                            )
                        )

                yield InstructionExample(
                    instruction=data["instruction"],
                    response=data["response"],
                    language_code=(
                        data["language"]
                        .strip()
                        .lower()
                    ),
                    context=data.get(
                        "context",
                        "",
                    ),
                )