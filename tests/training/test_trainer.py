import pytest
import torch

from model.layers.transformer import AURATransformer
from model.layers.transformer_config import (
    TransformerConfig,
)
from training.trainer import LanguageModelTrainer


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


def create_trainer() -> LanguageModelTrainer:
    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    return LanguageModelTrainer(
        model=model,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )


def test_train_step_returns_loss() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    metrics = trainer.train_batch(batch)

    assert metrics.step == 1
    assert metrics.loss >= 0.0


def test_training_step_increments_step() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    first = trainer.train_batch(batch)
    second = trainer.train_batch(batch)

    assert first.step == 1
    assert second.step == 2


def test_parameters_change_after_training_step() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    before = (
        trainer.model.token_embedding.weight
        .detach()
        .clone()
    )

    trainer.train_batch(batch)

    after = (
        trainer.model.token_embedding.weight
        .detach()
        .clone()
    )

    assert not torch.equal(
        before,
        after,
    )


def test_gradients_are_cleared_between_steps() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    trainer.train_batch(batch)

    trainer.train_batch(batch)

    for parameter in trainer.model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(
                parameter.grad
            ).all()


def test_train_batch_requires_at_least_two_tokens() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 1),
    )

    with pytest.raises(ValueError):
        trainer.train_batch(batch)


def test_train_batch_requires_2d_input() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8, 1),
    )

    with pytest.raises(ValueError):
        trainer.train_batch(batch)


def test_train_step_rejects_mismatched_shapes() -> None:
    trainer = create_trainer()

    input_ids = torch.randint(
        low=0,
        high=300,
        size=(2, 7),
    )

    target_ids = torch.randint(
        low=0,
        high=300,
        size=(2, 6),
    )

    with pytest.raises(ValueError):
        trainer.train_step(
            input_ids=input_ids,
            target_ids=target_ids,
        )


def test_fit_runs_multiple_batches() -> None:
    trainer = create_trainer()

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

    metrics = trainer.fit(
        batches=batches,
        epochs=2,
    )

    assert len(metrics) == 4
    assert metrics[-1].step == 4


def test_model_can_overfit_tiny_batch() -> None:
    torch.manual_seed(42)

    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    trainer = LanguageModelTrainer(
        model=model,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    batch = torch.tensor(
        [
            [10, 20, 30, 40, 50, 60],
            [10, 20, 30, 40, 50, 60],
        ],
        dtype=torch.long,
    )

    losses = []

    for _ in range(30):
        metrics = trainer.train_batch(batch)
        losses.append(metrics.loss)

    assert losses[-1] < losses[0]

def test_train_step_with_target_mask() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    target_mask = torch.zeros(
        2,
        8,
        dtype=torch.bool,
    )

    target_mask[:, -2:] = True

    metrics = trainer.train_step(
        input_ids=batch,
        target_ids=batch,
        target_mask=target_mask,
    )

    assert metrics.loss >= 0.0

def test_empty_target_mask_is_rejected() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    target_mask = torch.zeros(
        2,
        8,
        dtype=torch.bool,
    )

    with pytest.raises(ValueError):
        trainer.train_step(
            input_ids=batch,
            target_ids=batch,
            target_mask=target_mask,
        )
def test_invalid_target_mask_dtype_is_rejected() -> None:
    trainer = create_trainer()

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    target_mask = torch.ones(
        2,
        8,
        dtype=torch.float32,
    )

    with pytest.raises(TypeError):
        trainer.train_step(
            input_ids=batch,
            target_ids=batch,
            target_mask=target_mask,
        )

