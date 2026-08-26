import json
from pathlib import Path
from typing import Dict

from memory.memory import Memory


class PersistentMemoryStore:
    """
    File-backed persistent memory store.
    """

    def __init__(
        self,
        file_path: str,
    ) -> None:
        self.file_path = Path(
            file_path
        )

        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    def save(
        self,
        memories: Dict[str, Memory],
    ) -> None:
        data = {}

        for key, memory in memories.items():
            data[key] = {
                "key": memory.key,
                "value": memory.value,
                "created_at": memory.created_at,
                "updated_at": memory.updated_at,
            }

        temporary_path = self.file_path.with_suffix(
            self.file_path.suffix + ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

        temporary_path.replace(
            self.file_path
        )

    def load(
        self,
    ) -> Dict[str, Memory]:
        if not self.file_path.exists():
            return {}

        with self.file_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError(
                "Invalid persistent memory format."
            )

        result = {}

        for key, value in data.items():
            if not isinstance(value, dict):
                raise ValueError(
                    "Invalid memory record: {}".format(
                        key
                    )
                )

            result[key] = Memory(
                key=value["key"],
                value=value["value"],
                created_at=value["created_at"],
                updated_at=value["updated_at"],
            )

        return result

    def clear(self) -> None:
        if self.file_path.exists():
            self.file_path.unlink()