import pytest
import torch

from model.multimodal.vision_backend import (
    SimpleVisionEncoder,
)


def test_vision_encoder_output() -> None:
    encoder = SimpleVisionEncoder(
        input_channels=3,
        embedding_dim=128,
    )

    image = torch.randn(
        2,
        3,
        64,
        64,
    )

    output = encoder(image)

    assert output.dim() == 3
    assert output.shape[0] == 2
    assert output.shape[-1] == 128
    assert output.shape[1] > 0


def test_vision_encoder_rejects_invalid_rank() -> None:
    encoder = SimpleVisionEncoder()

    image = torch.randn(
        3,
        64,
        64,
    )

    with pytest.raises(ValueError):
        encoder(image)


def test_vision_encoder_backpropagates() -> None:
    encoder = SimpleVisionEncoder()

    image = torch.randn(
        2,
        3,
        64,
        64,
        requires_grad=True,
    )

    output = encoder(image)

    loss = output.mean()

    loss.backward()

    assert image.grad is not None