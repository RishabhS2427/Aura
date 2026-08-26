import pytest

from memory.memory import (
    MemoryStore,
)


def test_set_and_get_memory() -> None:
    store = MemoryStore()

    memory = store.set(
        "preferred_language",
        "Hindi",
    )

    assert memory.key == "preferred_language"
    assert memory.value == "Hindi"

    result = store.get(
        "preferred_language"
    )

    assert result is not None
    assert result.value == "Hindi"


def test_missing_memory_returns_none() -> None:
    store = MemoryStore()

    assert (
        store.get("missing")
        is None
    )


def test_memory_update_preserves_creation_time() -> None:
    store = MemoryStore()

    first = store.set(
        "name",
        "AURA",
    )

    second = store.set(
        "name",
        "AURA AI",
    )

    assert (
        second.created_at
        == first.created_at
    )

    assert (
        second.updated_at
        >= first.updated_at
    )

    assert second.value == "AURA AI"


def test_delete_memory() -> None:
    store = MemoryStore()

    store.set(
        "name",
        "AURA",
    )

    assert store.delete("name") is True
    assert store.get("name") is None


def test_delete_missing_memory() -> None:
    store = MemoryStore()

    assert (
        store.delete("missing")
        is False
    )


def test_contains() -> None:
    store = MemoryStore()

    assert (
        store.contains("name")
        is False
    )

    store.set(
        "name",
        "AURA",
    )

    assert (
        store.contains("name")
        is True
    )


def test_all_memories() -> None:
    store = MemoryStore()

    store.set(
        "name",
        "AURA",
    )

    store.set(
        "language",
        "Hindi",
    )

    memories = store.all()

    assert len(memories) == 2
    assert memories["name"].value == "AURA"
    assert (
        memories["language"].value
        == "Hindi"
    )


def test_clear() -> None:
    store = MemoryStore()

    store.set(
        "name",
        "AURA",
    )

    store.clear()

    assert store.all() == {}


@pytest.mark.parametrize(
    "key,value",
    [
        ("", "value"),
        ("key", ""),
    ],
)
def test_empty_memory_data_is_rejected(
    key: str,
    value: str,
) -> None:
    store = MemoryStore()

    with pytest.raises(ValueError):
        store.set(
            key,
            value,
        )