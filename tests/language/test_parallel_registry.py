from language.parallel.registry import (
    ParallelDatasetRegistry,
)
from language.parallel.validator import (
    ParallelDatasetValidator,
)


def test_all_parallel_datasets_are_valid() -> None:
    registry = ParallelDatasetRegistry()
    validator = ParallelDatasetValidator()
    for language_code in registry.supported_languages():
        pairs = list(
            registry.load_language(
                language_code
            )
        )
        validator.validate(pairs)
        for pair in pairs:
            assert (
                pair.language_code
                == language_code
            )
def test_ready_parallel_datasets_are_not_empty() -> None:
    registry = ParallelDatasetRegistry()

    ready_languages = {
        "hi",
        "mr",
    }

    for language_code in ready_languages:
        pairs = list(
            registry.load_language(
                language_code
            )
        )

        assert len(pairs) > 0