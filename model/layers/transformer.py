import math
from typing import Optional

import torch
from torch import Tensor, nn

from model.layers.transformer_config import (
    TransformerConfig,
)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Tokens can attend only to themselves and previous tokens.
    """

    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model

        self.qkv = nn.Linear(
            config.d_model,
            3 * config.d_model,
        )

        self.output_projection = nn.Linear(
            config.d_model,
            config.d_model,
        )

        self.dropout = nn.Dropout(
            config.dropout
        )

        causal_mask = torch.triu(
            torch.ones(
                config.max_seq_len,
                config.max_seq_len,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        self.register_buffer(
            "causal_mask",
            causal_mask,
            persistent=False,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        if x.dim() != 3:
            raise ValueError(
                "Attention input must have shape "
                "[batch, sequence, embedding]."
            )

        batch_size, seq_len, embedding_dim = x.shape

        if embedding_dim != self.d_model:
            raise ValueError(
                "Attention input embedding dimension {} "
                "does not match d_model {}.".format(
                    embedding_dim,
                    self.d_model,
                )
            )

        if seq_len > self.causal_mask.size(0):
            raise ValueError(
                "Sequence length {} exceeds max_seq_len {}.".format(
                    seq_len,
                    self.causal_mask.size(0),
                )
            )

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch_size,
            seq_len,
            3,
            self.n_heads,
            self.head_dim,
        )

        qkv = qkv.permute(
            2,
            0,
            3,
            1,
            4,
        )

        query = qkv[0]
        key = qkv[1]
        value = qkv[2]

        attention_scores = torch.matmul(
            query,
            key.transpose(-2, -1),
        )

        attention_scores = (
            attention_scores
            / math.sqrt(self.head_dim)
        )

        mask = self.causal_mask[
            :seq_len,
            :seq_len,
        ]

        attention_scores = attention_scores.masked_fill(
            mask,
            torch.finfo(
                attention_scores.dtype
            ).min,
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=-1,
        )

        attention_weights = self.dropout(
            attention_weights
        )

        output = torch.matmul(
            attention_weights,
            value,
        )

        output = output.transpose(
            1,
            2,
        )

        output = output.contiguous().reshape(
            batch_size,
            seq_len,
            self.d_model,
        )

        return self.output_projection(output)


class FeedForward(nn.Module):
    """
    Transformer feed-forward network.
    """

    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                config.d_model,
                config.ff_dim,
            ),
            nn.GELU(),
            nn.Linear(
                config.ff_dim,
                config.d_model,
            ),
            nn.Dropout(
                config.dropout
            ),
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        if x.dim() != 3:
            raise ValueError(
                "FeedForward input must have shape "
                "[batch, sequence, embedding]."
            )

        if x.size(-1) != self.network[0].in_features:
            raise ValueError(
                "FeedForward input embedding dimension {} "
                "does not match expected dimension {}.".format(
                    x.size(-1),
                    self.network[0].in_features,
                )
            )
        return self.network(x)


class TransformerBlock(nn.Module):
    """
    One pre-normalized Transformer block.

    Structure:

        x
        │
        ├── LayerNorm → Attention → Residual
        │
        └── LayerNorm → FFN       → Residual
    """

    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.attention_norm = nn.LayerNorm(
            config.d_model
        )

        self.attention = CausalSelfAttention(
            config
        )

        self.feed_forward_norm = nn.LayerNorm(
            config.d_model
        )

        self.feed_forward = FeedForward(
            config
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        x = x + self.attention(
            self.attention_norm(x)
        )

        x = x + self.feed_forward(
            self.feed_forward_norm(x)
        )

        return x


class AURATransformer(nn.Module):
    """
    AURA's first Transformer language-model architecture.

    Input:
        token IDs of shape [batch, sequence]

    Output:
        logits of shape [batch, sequence, vocab_size]
    """

    def __init__(
        self,
        config: TransformerConfig,
    ) -> None:
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
        )

        self.position_embedding = nn.Embedding(
            config.max_seq_len,
            config.d_model,
        )

        self.embedding_dropout = nn.Dropout(
            config.dropout
        )

        self.layers = nn.ModuleList(
            [
                TransformerBlock(config)
                for _ in range(config.n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(
            config.d_model
        )

        self.output_projection = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False,
        )

        # Weight tying:
        # input embedding and output projection
        # share the same weight matrix.
        self.output_projection.weight = (
            self.token_embedding.weight
        )

    def forward(
        self,
        input_ids: Tensor,
    ) -> Tensor:
        if input_ids.dim() != 2:
            raise ValueError(
                "input_ids must have shape [batch, sequence]."
            )

        batch_size, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:
            raise ValueError(
                "Sequence length {} exceeds max_seq_len {}.".format(
                    seq_len,
                    self.config.max_seq_len,
                )
            )

        positions = self._position_ids(
            seq_len=seq_len,
            device=input_ids.device,
        )

        token_embeddings = self.token_embedding(
            input_ids
        )

        position_embeddings = self.position_embedding(
            positions
        )

        x = (
            token_embeddings
            + position_embeddings.unsqueeze(0)
        )

        x = self.embedding_dropout(x)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        return self.output_projection(x)

    def _position_ids(
            self,
            seq_len: int,
            device: torch.device,
    ) -> Tensor:
        if seq_len <= 0:
            raise ValueError(
                "seq_len must be greater than 0."
            )

        if seq_len > self.config.max_seq_len:
            raise ValueError(
                "Sequence length {} exceeds max_seq_len {}.".format(
                    seq_len,
                    self.config.max_seq_len,
                )
            )

        return torch.arange(
            seq_len,
            device=device,
            dtype=torch.long,
        )