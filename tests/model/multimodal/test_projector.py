import pytest
import torch

from model.multimodal.projector import (
    ModalityProjector,
)


def test_projector_output_shape() -> None:
    projector = ModalityProjector(
        input_dim=512,
        output_dim=128,
    )

    embeddings = torch.randn(
        2,
        16,
        512,
    )

    output = projector(
        embeddings
    )

    assert output.shape == (
        2,
        16,
        128,
    )


def test_projector_rejects_wrong_embedding_size() -> None:
    projector = ModalityProjector(
        input_dim=512,
        output_dim=128,
    )

    embeddings = torch.randn(
        2,
        16,
        256,
    )

    with pytest.raises(ValueError):
        projector(
            embeddings
        )


def test_projector_rejects_one_dimensional_input() -> None:
    projector = ModalityProjector(
        input_dim=512,
        output_dim=128,
    )

    embeddings = torch.randn(
        512,
    )

    with pytest.raises(ValueError):
        projector(
            embeddings
        )


def test_projector_backpropagates() -> None:
    projector = ModalityProjector(
        input_dim=512,
        output_dim=128,
    )

    embeddings = torch.randn(
        2,
        16,
        512,
        requires_grad=True,
    )

    output = projector(
        embeddings
    )

    loss = output.mean()

    loss.backward()

    assert embeddings.grad is not None

    assert (
        projector.projection.weight.grad
        is not None
    )

def test_projector_matches_tiny_transformer_dimension() -> None:
    from model.layers.transformer_config import (
        TransformerConfig,
    )

    config = TransformerConfig.tiny(
        vocab_size=300,
    )

    projector = ModalityProjector(
        input_dim=768,
        output_dim=config.d_model,
    )

    embeddings = torch.randn(
        2,
        10,
        768,
    )

    output = projector(
        embeddings
    )

    assert output.shape == (
        2,
        10,
        config.d_model,
    )