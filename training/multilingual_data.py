from typing import Dict, Iterable, List

from language.parallel.model import ParallelTextPair


class MultilingualDataBuilder:
    """
    Builds a balanced multilingual text collection from
    Romanized/native parallel text pairs.

    Each language contributes its configured number of
    samples.
    """

    def __init__(
        self,
        samples_per_language: int,
    ) -> None:
        if samples_per_language <= 0:
            raise ValueError(
                "samples_per_language must be greater than 0."
            )

        self.samples_per_language = (
            samples_per_language
        )

    def build(
        self,
        datasets: Dict[
            str,
            Iterable[ParallelTextPair],
        ],
    ) -> List[str]:
        """
        Convert multilingual paired datasets into
        balanced training text.

        For every language, native and Romanized text
        are both included.
        """
        result: List[str] = []

        for language_code in sorted(datasets.keys()):
            pairs = list(datasets[language_code])

            selected = pairs[
                : self.samples_per_language
            ]

            for pair in selected:
                if pair.language_code != language_code:
                    raise ValueError(
                        "Dataset language mismatch: "
                        "expected '{}', found '{}'.".format(
                            language_code,
                            pair.language_code,
                        )
                    )

                result.append(pair.native)
                result.append(pair.romanized)

        return result