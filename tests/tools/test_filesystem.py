import pytest

from tools.filesystem import (
    FilesystemError,
    RestrictedFilesystem,
)


def test_write_and_read(
    tmp_path,
) -> None:
    filesystem = RestrictedFilesystem(
        str(tmp_path)
    )

    filesystem.write_text(
        "notes/test.txt",
        "hello AURA",
    )

    assert filesystem.read_text(
        "notes/test.txt"
    ) == "hello AURA"


def test_exists(
    tmp_path,
) -> None:
    filesystem = RestrictedFilesystem(
        str(tmp_path)
    )

    assert (
        filesystem.exists(
            "test.txt"
        )
        is False
    )

    filesystem.write_text(
        "test.txt",
        "hello",
    )

    assert (
        filesystem.exists(
            "test.txt"
        )
        is True
    )


def test_path_escape_is_rejected(
    tmp_path,
) -> None:
    filesystem = RestrictedFilesystem(
        str(tmp_path)
    )

    with pytest.raises(
        FilesystemError
    ):
        filesystem.read_text(
            "../outside.txt"
        )


def test_absolute_escape_is_rejected(
    tmp_path,
) -> None:
    filesystem = RestrictedFilesystem(
        str(tmp_path)
    )

    with pytest.raises(
        FilesystemError
    ):
        filesystem.read_text(
            "/etc/passwd"
        )