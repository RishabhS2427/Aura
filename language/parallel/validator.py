from typing import Iterable, Set

from language.parallel.model import (
    ParallelTextPair,
)


class ParallelDatasetValidator:
    """
    Validates Romanized/native training pairs.
    """

    def validate(
        self,
        pairs: Iterable[ParallelTextPair],
    ) -> None:
        seen: Set[str] = set()

        for pair in pairs:
            if not pair.language_code:
                raise ValueError(
                    "Language code cannot be empty."
                )

            if not pair.romanized.strip():
                raise ValueError(
                    "Romanized text cannot be empty."
                )

            if not pair.native.strip():
                raise ValueError(
                    "Native text cannot be empty."
                )

            key = "{}\t{}".format(
                pair.romanized,
                pair.native,
            )

            if key in seen:
                raise ValueError(
                    "Duplicate parallel pair: {}".format(
                        key
                    )
                )

            seen.add(key)