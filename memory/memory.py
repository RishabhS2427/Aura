from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional


@dataclass(frozen=True)
class Memory:
    """
    A single piece of stored information.
    """

    key: str
    value: str
    created_at: str
    updated_at: str

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError(
                "Memory key cannot be empty."
            )

        if not self.value.strip():
            raise ValueError(
                "Memory value cannot be empty."
            )


class MemoryStore:
    """
    In-memory key/value store for AURA.

    Persistent storage will be added later.
    """

    def __init__(
            self,
            persistent_store=None,
    ) -> None:
        self._memories: Dict[str, Memory] = {}

        self._persistent_store = (
            persistent_store
        )

        if self._persistent_store is not None:
            self._memories = (
                self._persistent_store.load()
            )

    def set(
        self,
        key: str,
        value: str,
    ) -> Memory:
        if not key.strip():
            raise ValueError(
                "Memory key cannot be empty."
            )

        if not value.strip():
            raise ValueError(
                "Memory value cannot be empty."
            )

        now = datetime.utcnow().isoformat()

        existing = self._memories.get(key)

        created_at = (
            existing.created_at
            if existing is not None
            else now
        )

        memory = Memory(
            key=key,
            value=value,
            created_at=created_at,
            updated_at=now,
        )

        self._memories[key] = memory

        if self._persistent_store is not None:
            self._persistent_store.save(
                self._memories
            )

        return memory

    def get(
        self,
        key: str,
    ) -> Optional[Memory]:
        return self._memories.get(key)

    def delete(
        self,
        key: str,
    ) -> bool:
        if key not in self._memories:
            return False

        del self._memories[key]
        if self._persistent_store is not None:
            self._persistent_store.save(
                self._memories
            )
        return True

    def contains(
        self,
        key: str,
    ) -> bool:
        return key in self._memories

    def all(
        self,
    ) -> Dict[str, Memory]:
        return dict(self._memories)

    def clear(self) -> None:
        self._memories.clear()

        if self._persistent_store is not None:
            self._persistent_store.save(
                self._memories
            )