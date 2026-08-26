from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class VisionInput:
    """
    Image representation supplied to AURA.

    Tensor shape:
        [channels, height, width]
    """

    data: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.data, Tensor):
            raise TypeError(
                "VisionInput data must be a torch.Tensor."
            )

        if self.data.dim() != 3:
            raise ValueError(
                "VisionInput data must have shape "
                "[channels, height, width]."
            )

        if self.data.numel() == 0:
            raise ValueError(
                "VisionInput cannot be empty."
            )

        if not torch.is_floating_point(self.data):
            raise TypeError(
                "VisionInput data must use a floating-point dtype."
            )


@dataclass(frozen=True)
class AudioInput:
    """
    Audio waveform supplied to AURA.

    Tensor shape:
        [channels, samples]
    """

    data: Tensor
    sample_rate: int

    def __post_init__(self) -> None:
        if not isinstance(self.data, Tensor):
            raise TypeError(
                "AudioInput data must be a torch.Tensor."
            )

        if self.data.dim() != 2:
            raise ValueError(
                "AudioInput data must have shape "
                "[channels, samples]."
            )

        if self.data.numel() == 0:
            raise ValueError(
                "AudioInput cannot be empty."
            )

        if not torch.is_floating_point(self.data):
            raise TypeError(
                "AudioInput data must use a floating-point dtype."
            )

        if self.sample_rate <= 0:
            raise ValueError(
                "sample_rate must be greater than 0."
            )