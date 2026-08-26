import json
from pathlib import Path
from typing import Iterator

from training.conversation_data import (
    ConversationExample,
    ConversationTurn,
)


class ConversationDatasetLoader:
    """
    Loads conversation examples from JSONL.
    """

    def load(
        self,
        file_path: str,
    ) -> Iterator[ConversationExample]:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                "Conversation dataset not found: {}".format(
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
                        "Conversation record at {} line {} "
                        "must be an object.".format(
                            path,
                            line_number,
                        )
                    )

                if "language" not in data:
                    raise ValueError(
                        "Missing 'language' at {} line {}.".format(
                            path,
                            line_number,
                        )
                    )

                if "turns" not in data:
                    raise ValueError(
                        "Missing 'turns' at {} line {}.".format(
                            path,
                            line_number,
                        )
                    )

                turns_data = data["turns"]

                if not isinstance(
                    turns_data,
                    list,
                ):
                    raise ValueError(
                        "'turns' must be a list at {} line {}.".format(
                            path,
                            line_number,
                        )
                    )

                turns = []

                for turn in turns_data:
                    if not isinstance(
                        turn,
                        dict,
                    ):
                        raise ValueError(
                            "Each turn must be an object at "
                            "{} line {}.".format(
                                path,
                                line_number,
                            )
                        )

                    if "role" not in turn:
                        raise ValueError(
                            "Missing 'role' at {} line {}.".format(
                                path,
                                line_number,
                            )
                        )

                    if "content" not in turn:
                        raise ValueError(
                            "Missing 'content' at {} line {}.".format(
                                path,
                                line_number,
                            )
                        )

                    turns.append(
                        ConversationTurn(
                            role=turn["role"],
                            content=turn["content"],
                        )
                    )

                yield ConversationExample(
                    turns=turns,
                    language_code=(
                        data["language"]
                        .strip()
                        .lower()
                    ),
                )