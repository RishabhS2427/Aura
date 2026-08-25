import pytest
import torch

from model.tokenizer.bpe_tokenizer import BPETokenizer
from training.data_pipeline import (
    TrainingDataPipeline,
)
from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)
from training.instruction_data import InstructionExample
from training.trainer import LanguageModelTrainer


class FakeTokenizer:
    def encode(self, text: str):
        return [
            index
            for index, _ in enumerate(
                text,
                start=1,
            )
        ]


def create_pipeline(
    sequence_length: int = 4,
    batch_size: int = 2,
) -> TrainingDataPipeline:
    return TrainingDataPipeline(
        tokenizer=FakeTokenizer(),
        sequence_length=sequence_length,
        batch_size=batch_size,
        device=torch.device("cpu"),
    )


def test_encode_texts() -> None:
    pipeline = create_pipeline()

    result = pipeline.encode_texts(
        ["abc"]
    )

    assert result == [[1, 2, 3]]


def test_empty_text_is_skipped() -> None:
    pipeline = create_pipeline()

    result = pipeline.encode_texts(
        ["", "abc"]
    )

    assert result == [[1, 2, 3]]


def test_invalid_training_sample_is_rejected() -> None:
    pipeline = create_pipeline()

    with pytest.raises(TypeError):
        pipeline.encode_texts(
            ["abc", 123]
        )


def test_create_sequences() -> None:
    pipeline = create_pipeline(
        sequence_length=4,
    )

    result = pipeline.create_sequences(
        [
            [1, 2, 3, 4, 5, 6],
        ]
    )

    assert result == [
        [1, 2, 3, 4],
    ]


def test_short_sequence_is_ignored() -> None:
    pipeline = create_pipeline(
        sequence_length=4,
    )

    result = pipeline.create_sequences(
        [
            [1, 2, 3],
        ]
    )

    assert result == []


def test_create_multiple_sequences() -> None:
    pipeline = create_pipeline(
        sequence_length=4,
    )

    result = pipeline.create_sequences(
        [
            [
                1, 2, 3, 4,
                5, 6, 7, 8,
            ],
        ]
    )

    assert result == [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]


def test_create_batches() -> None:
    pipeline = create_pipeline(
        sequence_length=4,
        batch_size=2,
    )

    sequences = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
    ]

    batches = list(
        pipeline.create_batches(
            sequences
        )
    )

    assert len(batches) == 1

    assert batches[0].shape == (
        2,
        4,
    )

    assert batches[0].tolist() == [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]


def test_incomplete_final_batch_is_dropped() -> None:
    pipeline = create_pipeline(
        sequence_length=4,
        batch_size=2,
    )

    sequences = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
    ]

    batches = list(
        pipeline.create_batches(
            sequences
        )
    )

    assert len(batches) == 1


def test_batch_device() -> None:
    pipeline = create_pipeline()

    batches = list(
        pipeline.create_batches(
            [
                [1, 2, 3, 4],
                [5, 6, 7, 8],
            ]
        )
    )

    assert batches[0].device.type == "cpu"


def test_batches_from_texts() -> None:
    pipeline = create_pipeline(
        sequence_length=4,
        batch_size=2,
    )

    batches = list(
        pipeline.batches_from_texts(
            [
                "abcdef",
                "ghijkl",
            ]
        )
    )

    assert len(batches) == 1

    assert batches[0].shape == (
        2,
        4,
    )

def test_pipeline_with_real_tokenizer() -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "hello world",
            "नमस्ते दुनिया",
            "kya hai",
            "काय आहे",
        ],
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
            [
                "hello world",
                "नमस्ते दुनिया",
                "kya hai",
                "काय आहे",
            ]
        )
    )

    assert batches

    for batch in batches:
        assert batch.dtype == torch.long
        assert batch.shape[1] == 4

def test_pipeline_feeds_training_loop() -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "hello world hello world",
            "नमस्ते दुनिया नमस्ते दुनिया",
            "kya hai kya hai",
        ],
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
            [
                "hello world hello world",
                "नमस्ते दुनिया नमस्ते दुनिया",
                "kya hai kya hai",
            ]
        )
    )

    assert batches

    config = TransformerConfig.tiny(
        vocab_size=tokenizer.vocabulary.size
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

    assert metrics.step == 1
    assert metrics.loss >= 0.0

def test_instruction_texts() -> None:
    pipeline = create_pipeline(
        sequence_length=4,
        batch_size=2,
    )

    examples = [
        InstructionExample(
            instruction="Say hello.",
            response="Hello!",
            language_code="en-in",
        ),
    ]

    texts = pipeline.instruction_texts(
        examples
    )

    assert len(texts) == 1
    assert "<|instruction|>" in texts[0]
    assert "<|response|>" in texts[0]

def test_instruction_batches() -> None:
    pipeline = create_pipeline(
        sequence_length=4,
        batch_size=1,
    )

    examples = [
        InstructionExample(
            instruction="Say hello.",
            response="Hello!",
            language_code="en-in",
        ),
    ]

    batches = list(
        pipeline.instruction_batches(
            examples
        )
    )

    assert batches
    assert batches[0].dtype == torch.long