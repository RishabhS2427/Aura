from language.parallel.model import (
    ParallelTextPair,
)
from training.multilingual_data import (
    MultilingualDataBuilder,
)

import torch

from language.parallel.registry import (
    ParallelDatasetRegistry,
)
from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)
from model.tokenizer.bpe_tokenizer import (
    BPETokenizer,
)
from training.data_pipeline import (
    TrainingDataPipeline,
)
from training.multilingual_data import (
    MultilingualDataBuilder,
)
from training.traning import LanguageModelTrainer


def test_balanced_multilingual_data() -> None:
    builder = MultilingualDataBuilder(
        samples_per_language=2,
    )

    datasets = {
        "hi": [
            ParallelTextPair(
                language_code="hi",
                romanized="kya hai",
                native="क्या है",
            ),
            ParallelTextPair(
                language_code="hi",
                romanized="kaise ho",
                native="कैसे हो",
            ),
            ParallelTextPair(
                language_code="hi",
                romanized="aap kaise hain",
                native="आप कैसे हैं",
            ),
        ],
        "mr": [
            ParallelTextPair(
                language_code="mr",
                romanized="kay ahe",
                native="काय आहे",
            ),
            ParallelTextPair(
                language_code="mr",
                romanized="kase aahat",
                native="कसे आहात",
            ),
        ],
    }

    result = builder.build(datasets)

    assert len(result) == 8

    assert "क्या है" in result
    assert "kya hai" in result
    assert "काय आहे" in result
    assert "kay ahe" in result


def test_language_data_is_balanced() -> None:
    builder = MultilingualDataBuilder(
        samples_per_language=2,
    )

    datasets = {
        "hi": [
            ParallelTextPair(
                language_code="hi",
                romanized="kya hai",
                native="क्या है",
            ),
            ParallelTextPair(
                language_code="hi",
                romanized="kaise ho",
                native="कैसे हो",
            ),
            ParallelTextPair(
                language_code="hi",
                romanized="extra",
                native="अतिरिक्त",
            ),
        ],
        "mr": [
            ParallelTextPair(
                language_code="mr",
                romanized="kay ahe",
                native="काय आहे",
            ),
            ParallelTextPair(
                language_code="mr",
                romanized="kase aahat",
                native="कसे आहात",
            ),
            ParallelTextPair(
                language_code="mr",
                romanized="extra",
                native="अतिरिक्त",
            ),
        ],
    }

    result = builder.build(datasets)

    # 2 languages × 2 pairs ×
    # 2 representations.
    assert len(result) == 8


def test_empty_dataset_is_allowed() -> None:
    builder = MultilingualDataBuilder(
        samples_per_language=2,
    )

    result = builder.build(
        {
            "hi": [],
        }
    )

    assert result == []


def test_language_mismatch_is_rejected() -> None:
    builder = MultilingualDataBuilder(
        samples_per_language=1,
    )

    datasets = {
        "hi": [
            ParallelTextPair(
                language_code="mr",
                romanized="kay ahe",
                native="काय आहे",
            ),
        ],
    }

    try:
        builder.build(datasets)
        assert False
    except ValueError:
        assert True


def test_samples_per_language_must_be_positive() -> None:
    try:
        MultilingualDataBuilder(
            samples_per_language=0,
        )
        assert False
    except ValueError:
        assert True

def test_multilingual_data_reaches_training_loop() -> None:
    registry = ParallelDatasetRegistry()

    datasets = {}

    for language_code in (
        "hi",
        "mr",
    ):
        datasets[language_code] = list(
            registry.load_language(
                language_code
            )
        )

    builder = MultilingualDataBuilder(
        samples_per_language=2,
    )

    texts = builder.build(
        datasets
    )

    assert texts

    tokenizer = BPETokenizer.train(
        texts=texts,
        num_merges=20,
    )

    pipeline = TrainingDataPipeline(
        tokenizer=tokenizer,
        sequence_length=4,
        batch_size=2,
        device=torch.device("cpu"),
    )

    batches = list(
        pipeline.batches_from_texts(
            texts
        )
    )

    assert batches

    config = TransformerConfig.tiny(
        vocab_size=tokenizer.vocabulary.size,
    )

    model = AURATransformer(config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    trainer = LanguageModelTrainer(
        model=model,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    metrics = trainer.train_batch(
        batches[0]
    )

    assert metrics.loss >= 0.0

from data.indian_languages import (
    INDIAN_LANGUAGES,
)
from language.parallel.registry import (
    ParallelDatasetRegistry,
)


def test_parallel_training_does_not_exceed_supported_languages() -> None:
    registry = ParallelDatasetRegistry()

    supported_codes = {
        language.code
        for language in INDIAN_LANGUAGES
    }

    dataset_codes = set(
        registry.supported_languages()
    )

    assert dataset_codes.issubset(
        supported_codes
    )

def test_training_data_contains_both_representations() -> None:
    builder = MultilingualDataBuilder(
        samples_per_language=1,
    )

    datasets = {
        "hi": [
            ParallelTextPair(
                language_code="hi",
                romanized="kya hai",
                native="क्या है",
            ),
        ],
    }

    result = builder.build(
        datasets
    )

    assert "kya hai" in result
    assert "क्या है" in result

