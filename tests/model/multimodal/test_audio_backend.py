import pytest
import torch

from model.multimodal.audio_backend import (
    SimpleAudioEncoder,
)


def test_audio_encoder_output() -> None:
    encoder = SimpleAudioEncoder(
        input_channels=1,
        embedding_dim=128,
    )

    waveform = torch.randn(
        2,
        1,
        16000,
    )

    output = encoder(waveform)

    assert output.dim() == 3
    assert output.shape[0] == 2
    assert output.shape[-1] == 128
    assert output.shape[1] > 0


def test_audio_encoder_rejects_invalid_rank() -> None:
    encoder = SimpleAudioEncoder()

    waveform = torch.randn(
        1,
        16000,
    )

    with pytest.raises(ValueError):
        encoder(waveform)


def test_audio_encoder_backpropagates() -> None:
    encoder = SimpleAudioEncoder()

    waveform = torch.randn(
        2,
        1,
        16000,
        requires_grad=True,
    )

    output = encoder(waveform)

    loss = output.mean()

    loss.backward()

    assert waveform.grad is not None