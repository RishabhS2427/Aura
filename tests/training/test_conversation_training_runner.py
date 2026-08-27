import json

import torch

from model.layers.transformer import AURATransformer
from model.layers.transformer_config import TransformerConfig
from model.tokenizer.bpe_tokenizer import BPETokenizer
from model.tokenizer.tokenizer_storage import TokenizerStorage
from training.checkpoint import CheckpointManager
from training.conversation_training import train_conversation_model


def test_conversation_training_creates_checkpoint(tmp_path) -> None:
    conversation_path = tmp_path / "conversations.jsonl"
    conversation_path.write_text(
        json.dumps(
            {
                "language": "en-in",
                "turns": [
                    {"role": "user", "content": "Hello."},
                    {
                        "role": "assistant",
                        "content": "Hello!",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    tokenizer = BPETokenizer.train(
        texts=[
            "<|user|>\nHello.\n<|assistant|>\nHello!\n<|end|>",
        ],
        num_merges=0,
    )

    tokenizer_path = tmp_path / "tokenizer.json"
    TokenizerStorage.save(tokenizer, str(tokenizer_path))

    config = TransformerConfig(
        vocab_size=tokenizer.vocabulary.size,
        max_seq_len=64,
        d_model=32,
        n_heads=4,
        n_layers=1,
        ff_dim=64,
    )
    model = AURATransformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    base_checkpoint_path = tmp_path / "base.pt"
    CheckpointManager.save(
        file_path=str(base_checkpoint_path),
        model=model,
        optimizer=optimizer,
        step=0,
        config={
            "vocab_size": config.vocab_size,
            "max_seq_len": config.max_seq_len,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "n_layers": config.n_layers,
            "ff_dim": config.ff_dim,
        },
    )

    output_checkpoint_path = tmp_path / "conversation.pt"

    result = train_conversation_model(
        conversation_paths=[str(conversation_path)],
        checkpoint_path=str(base_checkpoint_path),
        tokenizer_path=str(tokenizer_path),
        output_checkpoint_path=str(output_checkpoint_path),
        epochs=1,
        learning_rate=1e-3,
    )

    assert output_checkpoint_path.exists()
    assert result.conversation_count == 1
    assert result.window_count == 1
    assert result.step == 1
