import torch
from torch import Tensor, nn


class SimpleAudioEncoder(nn.Module):
    """
    Small local audio encoder for development.

    Converts waveform data into a sequence of audio
    embeddings.
    """

    def __init__(
        self,
        input_channels: int = 1,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()

        if input_channels <= 0:
            raise ValueError(
                "input_channels must be greater than 0."
            )

        if embedding_dim <= 0:
            raise ValueError(
                "embedding_dim must be greater than 0."
            )

        self.embedding_dim = embedding_dim

        self.encoder = nn.Sequential(
            nn.Conv1d(
                input_channels,
                32,
                kernel_size=8,
                stride=4,
            ),
            nn.GELU(),
            nn.Conv1d(
                32,
                64,
                kernel_size=8,
                stride=4,
            ),
            nn.GELU(),
            nn.Conv1d(
                64,
                embedding_dim,
                kernel_size=8,
                stride=4,
            ),
            nn.GELU(),
        )

    def forward(
        self,
        waveform: Tensor,
    ) -> Tensor:
        if waveform.dim() != 3:
            raise ValueError(
                "waveform must have shape "
                "[batch, channels, samples]."
            )

        features = self.encoder(
            waveform
        )

        return features.transpose(
            1,
            2,
        )