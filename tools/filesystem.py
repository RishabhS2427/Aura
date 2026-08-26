from pathlib import Path


class FilesystemError(ValueError):
    pass


class RestrictedFilesystem:
    """
    Filesystem access restricted to a configured root directory.
    """

    def __init__(
        self,
        root_directory: str,
    ) -> None:
        root = Path(
            root_directory
        ).expanduser().resolve()

        if not root.exists():
            root.mkdir(
                parents=True,
                exist_ok=True,
            )

        if not root.is_dir():
            raise ValueError(
                "root_directory must be a directory."
            )

        self.root = root

    def _resolve(
        self,
        relative_path: str,
    ) -> Path:
        if not isinstance(
            relative_path,
            str,
        ):
            raise TypeError(
                "path must be a string."
            )

        path = (
            self.root
            / relative_path
        ).resolve()

        try:
            path.relative_to(
                self.root
            )
        except ValueError as exc:
            raise FilesystemError(
                "Path escapes the allowed filesystem root."
            ) from exc

        return path

    def read_text(
        self,
        relative_path: str,
    ) -> str:
        path = self._resolve(
            relative_path
        )

        if not path.is_file():
            raise FileNotFoundError(
                "File not found: {}".format(
                    relative_path
                )
            )

        return path.read_text(
            encoding="utf-8"
        )

    def write_text(
        self,
        relative_path: str,
        content: str,
    ) -> None:
        if not isinstance(
            content,
            str,
        ):
            raise TypeError(
                "content must be a string."
            )

        path = self._resolve(
            relative_path
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            content,
            encoding="utf-8",
        )

    def exists(
        self,
        relative_path: str,
    ) -> bool:
        return self._resolve(
            relative_path
        ).exists()