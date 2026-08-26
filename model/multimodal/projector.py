from torch import Tensor, nn


class ModalityProjector(nn.Module):
    """
    Projects a modality embedding into AURA's
    Transformer embedding dimension.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()

        if input_dim <= 0:
            raise ValueError(
                "input_dim must be greater than 0."
            )

        if output_dim <= 0:
            raise ValueError(
                "output_dim must be greater than 0."
            )

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.projection = nn.Linear(
            input_dim,
            output_dim,
        )

    def forward(
        self,
        embeddings: Tensor,
    ) -> Tensor:
        if embeddings.dim() < 2:
            raise ValueError(
                "embeddings must have at least 2 dimensions."
            )

        if embeddings.size(-1) != self.input_dim:
            raise ValueError(
                "Embedding dimension {} does not match "
                "input_dim {}.".format(
                    embeddings.size(-1),
                    self.input_dim,
                )
            )

        return self.projection(
            embeddings
        )