from memory.memory import MemoryStore
from memory.persistent_store import (
    PersistentMemoryStore,
)


def test_memory_survives_restart(
    tmp_path,
) -> None:
    file_path = (
        tmp_path
        / "memory.json"
    )

    persistent_store = PersistentMemoryStore(
        str(file_path)
    )

    first_store = MemoryStore(
        persistent_store=persistent_store
    )

    first_store.set(
        "name",
        "Sam",
    )

    second_store = MemoryStore(
        persistent_store=persistent_store
    )

    memory = second_store.get(
        "name"
    )

    assert memory is not None
    assert memory.value == "Sam"


def test_memory_delete_is_persistent(
    tmp_path,
) -> None:
    file_path = (
        tmp_path
        / "memory.json"
    )

    persistent_store = PersistentMemoryStore(
        str(file_path)
    )

    store = MemoryStore(
        persistent_store=persistent_store
    )

    store.set(
        "name",
        "Sam",
    )

    store.delete("name")

    restarted = MemoryStore(
        persistent_store=persistent_store
    )

    assert restarted.get(
        "name"
    ) is None


def test_memory_clear_is_persistent(
    tmp_path,
) -> None:
    file_path = (
        tmp_path
        / "memory.json"
    )

    persistent_store = PersistentMemoryStore(
        str(file_path)
    )

    store = MemoryStore(
        persistent_store=persistent_store
    )

    store.set(
        "name",
        "Sam",
    )

    store.set(
        "language",
        "Hindi",
    )

    store.clear()

    restarted = MemoryStore(
        persistent_store=persistent_store
    )

    assert restarted.all() == {}


def test_missing_memory_file_starts_empty(
    tmp_path,
) -> None:
    file_path = (
        tmp_path
        / "missing.json"
    )

    persistent_store = PersistentMemoryStore(
        str(file_path)
    )

    memories = persistent_store.load()

    assert memories == {}

def test_unicode_memory_is_persistent(
    tmp_path,
) -> None:
    file_path = (
        tmp_path
        / "memory.json"
    )

    persistent_store = PersistentMemoryStore(
        str(file_path)
    )

    store = MemoryStore(
        persistent_store=persistent_store
    )

    store.set(
        "preferred_language",
        "हिन्दी",
    )

    restarted = MemoryStore(
        persistent_store=persistent_store
    )

    memory = restarted.get(
        "preferred_language"
    )

    assert memory is not None
    assert memory.value == "हिन्दी"