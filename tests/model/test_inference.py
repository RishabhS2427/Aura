import pytest
import torch

from model.inference import AURAInference
from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)
from model.tokenizer.bpe_tokenizer import (
    BPETokenizer,
)


def create_tokenizer() -> BPETokenizer:
    return BPETokenizer.train(
        texts=[
            "hello world hello world",
            "hello aura",
            "नमस्ते दुनिया",
        ],
        num_merges=20,
    )


def create_inference() -> AURAInference:
    tokenizer = create_tokenizer()

    config = TransformerConfig.tiny(
        vocab_size=tokenizer.vocabulary.size,
    )

    model = AURATransformer(config)

    return AURAInference(
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
    )


def test_encode_prompt() -> None:
    inference = create_inference()

    token_ids = inference.encode_prompt(
        "hello"
    )

    assert token_ids
    assert all(
        isinstance(token_id, int)
        for token_id in token_ids
    )


def test_next_token_logits_shape() -> None:
    inference = create_inference()

    token_ids = inference.encode_prompt(
        "hello"
    )

    logits = inference.next_token_logits(
        token_ids
    )

    assert logits.shape == (
        inference.model.config.vocab_size,
    )


def test_generate_keeps_prompt() -> None:
    inference = create_inference()

    prompt = "hello"

    result = inference.generate(
        prompt=prompt,
        max_new_tokens=5,
    )

    assert result.startswith(prompt)


def test_generate_token_ids_keeps_prompt_tokens() -> None:
    inference = create_inference()

    prompt_token_ids = inference.encode_prompt("hello")

    result = inference.generate_token_ids(
        prompt_token_ids=prompt_token_ids,
        max_new_tokens=5,
    )

    assert result[:len(prompt_token_ids)] == prompt_token_ids


def test_generation_window_can_advance_past_context_limit() -> None:
    inference = create_inference()

    prompt_token_ids = inference.encode_prompt("hello")
    repeated_prompt = (
        prompt_token_ids
        * inference.model.config.max_seq_len
    )

    result = inference.generate_token_ids(
        prompt_token_ids=repeated_prompt,
        max_new_tokens=1,
        context_window_stride=(
            inference.model.config.max_seq_len - 1
        ),
    )

    assert len(result) == len(repeated_prompt) + 1


def test_generate_zero_tokens_returns_prompt() -> None:
    inference = create_inference()

    prompt = "hello"

    result = inference.generate(
        prompt=prompt,
        max_new_tokens=0,
    )

    assert result == prompt


def test_negative_max_new_tokens_rejected() -> None:
    inference = create_inference()

    with pytest.raises(ValueError):
        inference.generate(
            prompt="hello",
            max_new_tokens=-1,
        )


def test_invalid_temperature_rejected() -> None:
    inference = create_inference()

    with pytest.raises(ValueError):
        inference.generate(
            prompt="hello",
            temperature=0.0,
        )


def test_generation_respects_max_sequence_length() -> None:
    tokenizer = create_tokenizer()

    config = TransformerConfig(
        vocab_size=tokenizer.vocabulary.size,
        max_seq_len=8,
        d_model=64,
        n_heads=4,
        n_layers=2,
        ff_dim=256,
    )

    model = AURATransformer(config)

    inference = AURAInference(
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
    )

    result = inference.generate(
        prompt="hello",
        max_new_tokens=100,
    )

    generated_ids = tokenizer.encode(
        result
    )

    assert len(generated_ids) <= (
        config.max_seq_len
    )

def test_generation_is_deterministic() -> None:
    torch.manual_seed(42)

    inference = create_inference()

    first = inference.generate(
        prompt="hello",
        max_new_tokens=5,
    )

    second = inference.generate(
        prompt="hello",
        max_new_tokens=5,
    )

    assert first == second

def test_generate_without_eos_token_still_works() -> None:
    inference = create_inference()

    result = inference.generate(
        prompt="hello",
        max_new_tokens=2,
    )

    assert isinstance(
        result,
        str,
    )

def test_existing_special_token_returns_id() -> None:
    inference = create_inference()

    token_id = (
        inference._get_special_token_id(
            b"<|eos|>"
        )
    )

    assert token_id is not None
    assert isinstance(
        token_id,
        int,
    )


def test_missing_special_token_returns_none() -> None:
    inference = create_inference()

    token_id = (
        inference._get_special_token_id(
            b"<|does-not-exist|>"
        )
    )

    assert token_id is None
