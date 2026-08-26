import pytest
import torch

from model.multimodal.media import (
    AudioInput,
    VisionInput,
)


def test_vision_input() -> None:
    image = torch.randn(
        3,
        224,
        224,
    )

    value = VisionInput(
        data=image,
    )

    assert value.data.shape == (
        3,
        224,
        224,
    )


def test_vision_rejects_wrong_shape() -> None:
    image = torch.randn(
        224,
        224,
    )

    with pytest.raises(ValueError):
        VisionInput(
            data=image,
        )


def test_vision_rejects_integer_tensor() -> None:
    image = torch.randint(
        0,
        255,
        (3, 224, 224),
    )

    with pytest.raises(TypeError):
        VisionInput(
            data=image,
        )


def test_audio_input() -> None:
    waveform = torch.randn(
        1,
        16000,
    )

    value = AudioInput(
        data=waveform,
        sample_rate=16000,
    )

    assert value.data.shape == (
        1,
        16000,
    )

    assert value.sample_rate == 16000


def test_audio_rejects_wrong_shape() -> None:
    waveform = torch.randn(
        16000,
    )

    with pytest.raises(ValueError):
        AudioInput(
            data=waveform,
            sample_rate=16000,
        )


def test_audio_rejects_invalid_sample_rate() -> None:
    waveform = torch.randn(
        1,
        16000,
    )

    with pytest.raises(ValueError):
        AudioInput(
            data=waveform,
            sample_rate=0,
        )


def test_audio_rejects_integer_tensor() -> None:
    waveform = torch.randint(
        -100,
        100,
        (1, 16000),
    )

    with pytest.raises(TypeError):
        AudioInput(
            data=waveform,
            sample_rate=16000,
        )