from language.parallel.loader import (
    ParallelTextLoader,
)

from language.parallel.registry import (
    ParallelDatasetRegistry,
)
from language.parallel.model import (
    ParallelTextPair,
)
from language.parallel.validator import (
    ParallelDatasetValidator,
)

#Model test
def test_parallel_text_pair() -> None:
    pair = ParallelTextPair(
        language_code="hi",
        romanized="kya hai",
        native="क्या है",
    )

    assert pair.language_code == "hi"
    assert pair.romanized == "kya hai"
    assert pair.native == "क्या है"
#Loader test
def test_load_hindi_parallel_data() -> None:
    loader = ParallelTextLoader()

    pairs = list(
        loader.load(
            "data/parallel/hi.jsonl"
        )
    )

    assert len(pairs) > 0
    assert pairs[0].language_code == "hi"
    assert pairs[0].romanized == "kya hai"
    assert pairs[0].native == "क्या है"
#Marathi test
def test_load_marathi_parallel_data() -> None:
    loader = ParallelTextLoader()

    pairs = list(
        loader.load(
            "data/parallel/mr.jsonl"
        )
    )

    assert len(pairs) > 0
    assert pairs[0].language_code == "mr"
#Registry test
def test_parallel_dataset_registry() -> None:
    registry = ParallelDatasetRegistry()

    languages = registry.supported_languages()

    assert "hi" in languages
    assert "mr" in languages

#Validation test
import pytest




def test_duplicate_parallel_pair_is_rejected() -> None:
    pairs = [
        ParallelTextPair(
            language_code="hi",
            romanized="kya hai",
            native="क्या है",
        ),
        ParallelTextPair(
            language_code="hi",
            romanized="kya hai",
            native="क्या है",
        ),
    ]

    validator = ParallelDatasetValidator()

    with pytest.raises(ValueError):
        validator.validate(pairs)

def test_hindi_parallel_pair_matches_normalizer() -> None:
    loader = ParallelTextLoader()

    pairs = list(
        loader.load(
            "data/parallel/hi.jsonl"
        )
    )

    first = pairs[0]

    from language.normalizer import normalize_romanized
    assert normalize_romanized(
        text=first.romanized,
        language="hi",
    ) == first.native
