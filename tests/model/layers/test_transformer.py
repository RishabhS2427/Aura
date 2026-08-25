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
from model.tokenizer.bpe_tokenizer import BPETokenizer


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

def test_attention_rejects_invalid_rank() -> None:
    config = create_config()

    attention = CausalSelfAttention(config)

    invalid_input = torch.randn(
        2,
        config.d_model,
    )

    with pytest.raises(ValueError):
        attention(invalid_input)


def test_attention_rejects_invalid_embedding_dimension() -> None:
    config = create_config()

    attention = CausalSelfAttention(config)

    invalid_input = torch.randn(
        2,
        8,
        config.d_model + 1,
    )

    with pytest.raises(ValueError):
        attention(invalid_input)

def test_attention_is_causal() -> None:
    config = create_config()

    attention = CausalSelfAttention(config)

    x = torch.randn(
        1,
        4,
        config.d_model,
    )

    output = attention(x)

    assert output.shape == x.shape

    mask = attention.causal_mask[:4, :4]

    for row in range(4):
        for column in range(4):
            if column > row:
                assert bool(mask[row, column])
            else:
                assert not bool(mask[row, column])

def test_attention_backpropagates() -> None:
    config = create_config()

    attention = CausalSelfAttention(config)

    x = torch.randn(
        2,
        8,
        config.d_model,
        requires_grad=True,
    )

    output = attention(x)

    loss = output.mean()

    loss.backward()

    assert x.grad is not None
    assert attention.qkv.weight.grad is not None
    assert (
        attention.output_projection.weight.grad
        is not None
    )

def test_attention_head_dimensions() -> None:
    config = create_config()

    attention = CausalSelfAttention(config)

    assert attention.n_heads == config.n_heads
    assert attention.head_dim == config.head_dim
    assert (
        attention.n_heads * attention.head_dim
        == config.d_model
    )

def test_feed_forward_rejects_invalid_rank() -> None:
    config = create_config()

    feed_forward = FeedForward(config)

    invalid_input = torch.randn(
        2,
        config.d_model,
    )

    with pytest.raises(ValueError):
        feed_forward(invalid_input)

def test_feed_forward_rejects_invalid_embedding_dimension() -> None:
    config = create_config()

    feed_forward = FeedForward(config)

    invalid_input = torch.randn(
        2,
        8,
        config.d_model + 1,
    )

    with pytest.raises(ValueError):
        feed_forward(invalid_input)

def test_feed_forward_dimensions() -> None:
    config = create_config()

    feed_forward = FeedForward(config)

    first_layer = feed_forward.network[0]
    second_layer = feed_forward.network[2]

    assert first_layer.in_features == config.d_model
    assert first_layer.out_features == config.ff_dim

    assert second_layer.in_features == config.ff_dim
    assert second_layer.out_features == config.d_model

def test_feed_forward_backpropagates() -> None:
    config = create_config()

    feed_forward = FeedForward(config)

    x = torch.randn(
        2,
        8,
        config.d_model,
        requires_grad=True,
    )

    output = feed_forward(x)

    loss = output.mean()

    loss.backward()

    assert x.grad is not None
    assert feed_forward.network[0].weight.grad is not None
    assert feed_forward.network[2].weight.grad is not None

def test_feed_forward_uses_gelu() -> None:
    config = create_config()

    feed_forward = FeedForward(config)

    assert isinstance(
        feed_forward.network[1],
        torch.nn.GELU,
    )

def test_transformer_block_contains_feed_forward() -> None:
    config = create_config()

    block = TransformerBlock(config)

    assert isinstance(
        block.feed_forward,
        FeedForward,
    )

    assert (
        block.feed_forward_norm.normalized_shape
        == (config.d_model,)
    )

def test_position_ids_start_at_zero() -> None:
    config = create_config()

    model = AURATransformer(config)

    positions = model._position_ids(
        seq_len=5,
        device=torch.device("cpu"),
    )

    assert positions.tolist() == [0, 1, 2, 3, 4]

def test_position_ids_support_max_sequence_length() -> None:
    config = create_config()

    model = AURATransformer(config)

    positions = model._position_ids(
        seq_len=config.max_seq_len,
        device=torch.device("cpu"),
    )

    assert positions.shape == (
        config.max_seq_len,
    )

    assert positions[-1].item() == (
        config.max_seq_len - 1
    )

def test_position_ids_reject_sequence_too_long() -> None:
    config = create_config()

    model = AURATransformer(config)

    with pytest.raises(ValueError):
        model._position_ids(
            seq_len=config.max_seq_len + 1,
            device=torch.device("cpu"),
        )

def test_position_ids_reject_zero_length() -> None:
    config = create_config()

    model = AURATransformer(config)

    with pytest.raises(ValueError):
        model._position_ids(
            seq_len=0,
            device=torch.device("cpu"),
        )

def test_position_ids_use_requested_device() -> None:
    config = create_config()

    model = AURATransformer(config)

    positions = model._position_ids(
        seq_len=4,
        device=torch.device("cpu"),
    )

    assert positions.device.type == "cpu"

def test_position_embedding_shape() -> None:
    config = create_config()

    model = AURATransformer(config)

    positions = model._position_ids(
        seq_len=8,
        device=torch.device("cpu"),
    )

    position_embeddings = model.position_embedding(
        positions
    )

    assert position_embeddings.shape == (
        8,
        config.d_model,
    )

def test_position_embeddings_broadcast_across_batch() -> None:
    config = create_config()

    model = AURATransformer(config)

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(3, 8),
    )

    positions = model._position_ids(
        seq_len=8,
        device=input_ids.device,
    )

    token_embeddings = model.token_embedding(
        input_ids
    )

    position_embeddings = model.position_embedding(
        positions
    )

    combined = (
        token_embeddings
        + position_embeddings.unsqueeze(0)
    )

    assert combined.shape == (
        3,
        8,
        config.d_model,
    )

def test_different_positions_have_different_embeddings() -> None:
    config = create_config()

    model = AURATransformer(config)

    positions = model._position_ids(
        seq_len=4,
        device=torch.device("cpu"),
    )

    position_embeddings = model.position_embedding(
        positions
    )

    assert not torch.equal(
        position_embeddings[0],
        position_embeddings[1],
    )

def test_position_embeddings_receive_gradients() -> None:
    config = create_config()

    model = AURATransformer(config)

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 8),
    )

    logits = model(input_ids)

    loss = logits.mean()

    loss.backward()

    assert (
        model.position_embedding.weight.grad
        is not None
    )

def test_same_position_indices_are_reproducible() -> None:
    config = create_config()

    model = AURATransformer(config)

    first = model._position_ids(
        seq_len=8,
        device=torch.device("cpu"),
    )

    second = model._position_ids(
        seq_len=8,
        device=torch.device("cpu"),
    )

    assert torch.equal(first, second)

def test_tiny_configuration() -> None:
    config = TransformerConfig.tiny(
        vocab_size=300,
    )

    assert config.vocab_size == 300
    assert config.max_seq_len == 128
    assert config.d_model == 128
    assert config.n_heads == 4
    assert config.n_layers == 4
    assert config.ff_dim == 512
    assert config.dropout == 0.0
    assert config.head_dim == 32

def test_tiny_model_creation() -> None:
    config = TransformerConfig.tiny(
        vocab_size=300,
    )

    model = AURATransformer(config)

    assert model.config == config

def test_tiny_model_forward_pass() -> None:
    config = TransformerConfig.tiny(
        vocab_size=300,
    )

    model = AURATransformer(config)

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 32),
    )

    logits = model(input_ids)

    assert logits.shape == (
        2,
        32,
        config.vocab_size,
    )

def test_tiny_model_with_real_tokenizer() -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "hello world",
            "नमस्ते दुनिया",
            "काय आहे",
        ],
        num_merges=20,
    )

    config = TransformerConfig.tiny(
        vocab_size=tokenizer.vocabulary.size,
    )

    model = AURATransformer(config)

    text = "नमस्ते दुनिया"

    token_ids = tokenizer.encode(text)

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
    )

    logits = model(input_ids)

    assert logits.shape == (
        1,
        len(token_ids),
        tokenizer.vocabulary.size,
    )

def test_tiny_model_is_small() -> None:
    config = TransformerConfig.tiny(
        vocab_size=300,
    )

    model = AURATransformer(config)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert parameter_count < 5_000_000

def test_tiny_model_backward_pass() -> None:
    config = TransformerConfig.tiny(
        vocab_size=300,
    )

    model = AURATransformer(config)

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 16),
    )

    logits = model(input_ids)

    loss = logits.mean()

    loss.backward()

    assert (
        model.token_embedding.weight.grad
        is not None
    )

    assert (
        model.position_embedding.weight.grad
        is not None
    )

def test_tiny_model_backward_pass() -> None:
    config = TransformerConfig.tiny(
        vocab_size=300,
    )

    model = AURATransformer(config)

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 16),
    )

    logits = model(input_ids)

    loss = logits.mean()

    loss.backward()

    assert (
        model.token_embedding.weight.grad
        is not None
    )

    assert (
        model.position_embedding.weight.grad
        is not None
    )