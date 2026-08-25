import pytest
import torch

from evaluation.model_evaluator import (
    ModelEvaluator,
)
from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)


def create_model() -> AURATransformer:
    config = TransformerConfig(
        vocab_size=300,
        max_seq_len=16,
        d_model=64,
        n_heads=4,
        n_layers=2,
        ff_dim=256,
        dropout=0.0,
    )

    return AURATransformer(config)


def test_model_evaluation() -> None:
    model = create_model()

    evaluator = ModelEvaluator(
        model=model,
        device=torch.device("cpu"),
    )

    batches = [
        torch.randint(
            low=0,
            high=300,
            size=(2, 8),
        ),
        torch.randint(
            low=0,
            high=300,
            size=(2, 8),
        ),
    ]

    metrics = evaluator.evaluate(
        batches
    )

    assert metrics.sample_count == 4
    assert metrics.average_loss > 0.0
    assert metrics.perplexity > 0.0


def test_evaluation_does_not_create_gradients() -> None:
    model = create_model()

    evaluator = ModelEvaluator(
        model=model,
        device=torch.device("cpu"),
    )

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    evaluator.evaluate([batch])

    for parameter in model.parameters():
        assert parameter.grad is None


def test_empty_evaluation_is_rejected() -> None:
    model = create_model()

    evaluator = ModelEvaluator(
        model=model,
        device=torch.device("cpu"),
    )

    with pytest.raises(ValueError):
        evaluator.evaluate([])


def test_invalid_batch_shape_is_rejected() -> None:
    model = create_model()

    evaluator = ModelEvaluator(
        model=model,
        device=torch.device("cpu"),
    )

    invalid_batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8, 1),
    )

    with pytest.raises(ValueError):
        evaluator.evaluate(
            [invalid_batch]
        )


def test_perplexity_matches_loss() -> None:
    model = create_model()

    evaluator = ModelEvaluator(
        model=model,
        device=torch.device("cpu"),
    )

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    metrics = evaluator.evaluate(
        [batch]
    )

    expected = torch.exp(
        torch.tensor(metrics.average_loss)
    ).item()

    assert metrics.perplexity == pytest.approx(
        expected
    )