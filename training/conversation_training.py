from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import torch

from model.layers.transformer import AURATransformer
from model.layers.transformer_config import TransformerConfig
from model.tokenizer.tokenizer_storage import TokenizerStorage
from training.checkpoint import CheckpointManager
from training.conversation_data import ConversationExample
from training.conversation_loader import ConversationDatasetLoader
from training.data_pipeline import TrainingDataPipeline
from training.trainer import LanguageModelTrainer


DEFAULT_CONVERSATION_PATHS = (
    "data/conversations/en-in.jsonl",
    "data/conversations/hi.jsonl",
    "data/conversations/mr.jsonl",
)


@dataclass(frozen=True)
class ConversationTrainingResult:
    checkpoint_path: str
    conversation_count: int
    window_count: int
    step: int
    loss: float


def load_conversations(
    conversation_paths: Iterable[str],
) -> List[ConversationExample]:
    loader = ConversationDatasetLoader()
    conversations: List[ConversationExample] = []

    for conversation_path in conversation_paths:
        conversations.extend(
            loader.load(conversation_path)
        )

    if not conversations:
        raise ValueError(
            "No conversation examples were loaded."
        )

    return conversations


def _load_model_and_tokenizer(
    checkpoint_path: str,
    tokenizer_path: str,
    device: torch.device,
):
    tokenizer = TokenizerStorage.load(tokenizer_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    config_data = checkpoint.get("config")

    if not isinstance(config_data, dict):
        raise ValueError(
            "Checkpoint is missing model configuration."
        )

    try:
        config = TransformerConfig(
            vocab_size=config_data["vocab_size"],
            max_seq_len=config_data["max_seq_len"],
            d_model=config_data["d_model"],
            n_heads=config_data["n_heads"],
            n_layers=config_data["n_layers"],
            ff_dim=config_data["ff_dim"],
        )
    except KeyError as exc:
        raise ValueError(
            "Checkpoint configuration is incomplete."
        ) from exc

    if config.vocab_size != tokenizer.vocabulary.size:
        raise ValueError(
            "Checkpoint vocabulary size does not match "
            "the tokenizer."
        )

    model = AURATransformer(config)

    CheckpointManager.load(
        file_path=checkpoint_path,
        model=model,
        map_location=str(device),
    )

    return model, tokenizer, config


def train_conversation_model(
    conversation_paths: Iterable[str],
    checkpoint_path: str,
    tokenizer_path: str,
    output_checkpoint_path: str,
    epochs: int = 100,
    learning_rate: float = 3e-4,
    device: Optional[torch.device] = None,
) -> ConversationTrainingResult:
    """
    Fine-tune a compatible base checkpoint on assistant responses.

    The tokenizer remains unchanged so the model's embedding and output
    weights stay compatible with the checkpoint loaded by the runtime.
    """

    if epochs <= 0:
        raise ValueError("epochs must be greater than 0.")

    if learning_rate <= 0.0:
        raise ValueError(
            "learning_rate must be greater than 0."
        )

    training_device = (
        device
        if device is not None
        else torch.device("cpu")
    )

    conversations = load_conversations(conversation_paths)

    model, tokenizer, config = _load_model_and_tokenizer(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        device=training_device,
    )

    pipeline = TrainingDataPipeline(
        tokenizer=tokenizer,
        sequence_length=config.max_seq_len,
        batch_size=1,
        device=training_device,
    )

    training_windows = [
        window
        for conversation in conversations
        for window in pipeline.conversation_training_batches(
            conversation=conversation,
            max_sequence_length=config.max_seq_len,
        )
    ]

    if not training_windows:
        raise ValueError(
            "Conversation data produced no response training windows."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    trainer = LanguageModelTrainer(
        model=model,
        optimizer=optimizer,
        device=training_device,
    )

    last_loss = 0.0

    for _ in range(epochs):
        for input_ids, target_ids, target_mask in training_windows:
            metrics = trainer.train_step(
                input_ids=input_ids,
                target_ids=target_ids,
                target_mask=target_mask,
            )
            last_loss = metrics.loss

    CheckpointManager.save(
        file_path=output_checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=trainer.step,
        metrics={
            "loss": last_loss,
            "epochs": epochs,
            "conversation_count": len(conversations),
            "window_count": len(training_windows),
            "source_checkpoint": checkpoint_path,
        },
        config={
            "vocab_size": config.vocab_size,
            "max_seq_len": config.max_seq_len,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "n_layers": config.n_layers,
            "ff_dim": config.ff_dim,
        },
    )

    return ConversationTrainingResult(
        checkpoint_path=output_checkpoint_path,
        conversation_count=len(conversations),
        window_count=len(training_windows),
        step=trainer.step,
        loss=last_loss,
    )


if __name__ == "__main__":
    result = train_conversation_model(
        conversation_paths=DEFAULT_CONVERSATION_PATHS,
        checkpoint_path="models/aura_tiny.pt",
        tokenizer_path="models/aura_tokenizer.json",
        output_checkpoint_path="models/aura_conversation.pt",
    )

    print(
        "Saved conversational checkpoint: {} "
        "(examples={}, windows={}, step={}, loss={:.6f})".format(
            result.checkpoint_path,
            result.conversation_count,
            result.window_count,
            result.step,
            result.loss,
        )
    )
