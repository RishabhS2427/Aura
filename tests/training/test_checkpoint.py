import torch

from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)
from training.checkpoint import (
    CheckpointManager,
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


def create_optimizer(
    model: AURATransformer,
):
    return torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )


def test_checkpoint_save_and_load(
    tmp_path,
) -> None:
    torch.manual_seed(42)

    model = create_model()

    optimizer = create_optimizer(
        model
    )

    input_ids = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    logits = model(input_ids)

    loss = logits.mean()

    loss.backward()

    optimizer.step()

    file_path = (
        tmp_path
        / "aura_checkpoint.pt"
    )

    CheckpointManager.save(
        file_path=str(file_path),
        model=model,
        optimizer=optimizer,
        step=10,
        metrics={
            "loss": 1.234,
        },
        config={
            "experiment": "tiny",
        },
    )

    assert file_path.exists()

    restored_model = create_model()
    restored_optimizer = create_optimizer(
        restored_model
    )

    checkpoint = CheckpointManager.load(
        file_path=str(file_path),
        model=restored_model,
        optimizer=restored_optimizer,
        map_location="cpu",
    )

    assert checkpoint["step"] == 10
    assert checkpoint["metrics"]["loss"] == 1.234
    assert (
        checkpoint["config"]["experiment"]
        == "tiny"
    )

def test_checkpoint_restores_model_weights(
    tmp_path,
) -> None:
    torch.manual_seed(42)

    model = create_model()
    optimizer = create_optimizer(model)

    original_weights = (
        model.token_embedding.weight
        .detach()
        .clone()
    )

    file_path = (
        tmp_path
        / "weights.pt"
    )

    CheckpointManager.save(
        file_path=str(file_path),
        model=model,
        optimizer=optimizer,
        step=5,
    )

    with torch.no_grad():
        model.token_embedding.weight.add_(10.0)

    restored_model = create_model()
    restored_optimizer = create_optimizer(
        restored_model
    )

    CheckpointManager.load(
        file_path=str(file_path),
        model=restored_model,
        optimizer=restored_optimizer,
        map_location="cpu",
    )

    restored_weights = (
        restored_model.token_embedding.weight
        .detach()
    )

    assert torch.equal(
        restored_weights,
        original_weights,
    )

def test_checkpoint_restores_optimizer_state(
    tmp_path,
) -> None:
    torch.manual_seed(42)

    model = create_model()

    optimizer = create_optimizer(
        model
    )

    input_ids = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    loss = model(input_ids).mean()

    loss.backward()

    optimizer.step()

    file_path = (
        tmp_path
        / "optimizer.pt"
    )

    CheckpointManager.save(
        file_path=str(file_path),
        model=model,
        optimizer=optimizer,
        step=1,
    )

    restored_model = create_model()

    restored_optimizer = create_optimizer(
        restored_model
    )

    CheckpointManager.load(
        file_path=str(file_path),
        model=restored_model,
        optimizer=restored_optimizer,
        map_location="cpu",
    )

    assert (
        len(restored_optimizer.state)
        == len(optimizer.state)
    )

import pytest


def test_missing_checkpoint_is_rejected(
    tmp_path,
) -> None:
    model = create_model()
    optimizer = create_optimizer(model)

    file_path = (
        tmp_path
        / "missing.pt"
    )

    with pytest.raises(FileNotFoundError):
        CheckpointManager.load(
            file_path=str(file_path),
            model=model,
            optimizer=optimizer,
            map_location="cpu",
        )

def test_invalid_checkpoint_version_is_rejected(
    tmp_path,
) -> None:
    file_path = (
        tmp_path
        / "invalid.pt"
    )

    torch.save(
        {
            "version": 999,
            "model_state": {},
        },
        str(file_path),
    )

    model = create_model()

    with pytest.raises(ValueError):
        CheckpointManager.load(
            file_path=str(file_path),
            model=model,
            map_location="cpu",
        )


def test_negative_step_is_rejected(
    tmp_path,
) -> None:
    model = create_model()
    optimizer = create_optimizer(model)

    file_path = (
        tmp_path
        / "invalid_step.pt"
    )

    with pytest.raises(ValueError):
        CheckpointManager.save(
            file_path=str(file_path),
            model=model,
            optimizer=optimizer,
            step=-1,
        )