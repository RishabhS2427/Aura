from typing import Tuple

import torch
from torch import Tensor, nn


class SimpleVisionEncoder(nn.Module):
    """
    Small local vision encoder for development.

    Converts an image tensor into a sequence of visual
    embeddings that can later be projected into AURA's
    Transformer dimension.
    """

    def __init__(
        self,
        input_channels: int = 3,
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
            nn.Conv2d(
                input_channels,
                32,
                kernel_size=4,
                stride=4,
            ),
            nn.GELU(),
            nn.Conv2d(
                32,
                64,
                kernel_size=4,
                stride=4,
            ),
            nn.GELU(),
            nn.Conv2d(
                64,
                embedding_dim,
                kernel_size=4,
                stride=4,
            ),
            nn.GELU(),
        )

    def forward(
        self,
        image: Tensor,
    ) -> Tensor:
        if image.dim() != 4:
            raise ValueError(
                "image must have shape "
                "[batch, channels, height, width]."
            )

        features = self.encoder(image)

        batch_size, channels, height, width = (
            features.shape
        )

        return features.flatten(
            2
        ).transpose(1, 2)