import pytest
import torch

from model.layers.transformer import (
    AURATransformer,
    CausalSelfAttention,
    FeedForward,
    TransformerBlock,
)
from model.layers.transformer_config import (
    TransformerConfig,
)


def create_config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=300,
        max_seq_len=32,
        d_model=64,
        n_heads=4,
        n_layers=2,
        ff_dim=256,
        dropout=0.0,
    )


def test_config_head_dimension() -> None:
    config = create_config()

    assert config.head_dim == 16


def test_invalid_attention_dimension() -> None:
    with pytest.raises(ValueError):
        TransformerConfig(
            vocab_size=300,
            max_seq_len=32,
            d_model=65,
            n_heads=4,
        )


def test_causal_self_attention_shape() -> None:
    config = create_config()

    attention = CausalSelfAttention(
        config
    )

    x = torch.randn(
        2,
        8,
        config.d_model,
    )

    output = attention(x)

    assert output.shape == x.shape


def test_feed_forward_shape() -> None:
    config = create_config()

    feed_forward = FeedForward(
        config
    )

    x = torch.randn(
        2,
        8,
        config.d_model,
    )

    output = feed_forward(x)

    assert output.shape == x.shape


def test_transformer_block_shape() -> None:
    config = create_config()

    block = TransformerBlock(
        config
    )

    x = torch.randn(
        2,
        8,
        config.d_model,
    )

    output = block(x)

    assert output.shape == x.shape


def test_transformer_output_shape() -> None:
    config = create_config()

    model = AURATransformer(
        config
    )

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 8),
    )

    logits = model(input_ids)

    assert logits.shape == (
        2,
        8,
        config.vocab_size,
    )


def test_transformer_supports_different_sequence_lengths() -> None:
    config = create_config()

    model = AURATransformer(
        config
    )

    for seq_len in [1, 4, 8, 16, 32]:
        input_ids = torch.randint(
            low=0,
            high=config.vocab_size,
            size=(2, seq_len),
        )

        logits = model(input_ids)

        assert logits.shape == (
            2,
            seq_len,
            config.vocab_size,
        )


def test_sequence_too_long_is_rejected() -> None:
    config = create_config()

    model = AURATransformer(
        config
    )

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(1, config.max_seq_len + 1),
    )

    with pytest.raises(ValueError):
        model(input_ids)


def test_model_can_backpropagate() -> None:
    config = create_config()

    model = AURATransformer(
        config
    )

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 8),
    )

    logits = model(input_ids)

    loss = logits.mean()

    loss.backward()

    assert (
        model.token_embedding.weight.grad
        is not None
    )


def test_embedding_and_output_weights_are_tied() -> None:
    config = create_config()

    model = AURATransformer(
        config
    )

    assert (
        model.token_embedding.weight.data_ptr()
        == model.output_projection.weight.data_ptr()
    )


def test_causal_mask_prevents_future_attention() -> None:
    config = create_config()

    attention = CausalSelfAttention(
        config
    )

    mask = attention.causal_mask

    for row in range(config.max_seq_len):
        for column in range(
            config.max_seq_len
        ):
            if column > row:
                assert bool(mask[row, column])

            else:
                assert not bool(mask[row, column])