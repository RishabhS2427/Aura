from pathlib import Path
from typing import List

import torch

from language.parallel.registry import (
    ParallelDatasetRegistry,
)
from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)
from model.tokenizer.bpe_tokenizer import (
    BPETokenizer,
)
from training.checkpoint import (
    CheckpointManager,
)
from training.data_pipeline import (
    TrainingDataPipeline,
)
from training.multilingual_data import (
    MultilingualDataBuilder,
)
from training.trainer import (
    LanguageModelTrainer,
)

def collect_training_texts(
    samples_per_language: int = 100,
) -> List[str]:
    registry = ParallelDatasetRegistry()

    datasets = {}

    for language_code in (
        registry.supported_languages()
    ):
        pairs = list(
            registry.load_language(
                language_code
            )
        )

        if not pairs:
            continue

        datasets[language_code] = pairs

    builder = MultilingualDataBuilder(
        samples_per_language=samples_per_language,
    )

    texts = builder.build(
        datasets
    )

    if not texts:
        raise ValueError(
            "No training text available."
        )

    return texts

def train_model(
    texts: List[str],
    num_merges: int = 20,
    sequence_length: int = 16,
    batch_size: int = 4,
    epochs: int = 3,
    learning_rate: float = 3e-4,
) -> None:
    device = torch.device("cpu")

    tokenizer = BPETokenizer.train(
        texts=texts,
        num_merges=num_merges,
    )

    tokenizer_path = Path(
        "models/aura_tokenizer.json"
    )

    tokenizer_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    from model.tokenizer.tokenizer_storage import (
        TokenizerStorage,
    )

    TokenizerStorage.save(
        tokenizer,
        str(tokenizer_path),
    )

    pipeline = TrainingDataPipeline(
        tokenizer=tokenizer,
        sequence_length=sequence_length,
        batch_size=batch_size,
        device=device,
    )

    batches = list(
        pipeline.batches_from_texts(
            texts
        )
    )
    
    if not batches:
        raise ValueError(
            "No training batches were created."
        )

    config = TransformerConfig.tiny(
        vocab_size=tokenizer.vocabulary.size
    )

    model = AURATransformer(config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    trainer = LanguageModelTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
    )

    for epoch in range(epochs):
        metrics = trainer.fit(
            batches=batches,
            epochs=1,
        )

        if not metrics:
            raise RuntimeError(
                "Training produced no metrics."
            )

        last = metrics[-1]

        print(
            "epoch={} step={} loss={:.6f}".format(
                epoch + 1,
                last.step,
                last.loss,
            )
        )

    checkpoint_path = Path(
        "models/aura_tiny.pt"
    )

    CheckpointManager.save(
        file_path=str(checkpoint_path),
        model=model,
        optimizer=optimizer,
        step=trainer.step,
        metrics={
            "loss": last.loss,
            "epochs": epochs,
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

    print(
        "Saved tokenizer: {}".format(
            tokenizer_path
        )
    )

    print(
        "Saved checkpoint: {}".format(
            checkpoint_path
        )
    )


if __name__ == "__main__":
    training_texts = collect_training_texts()

    train_model(
        texts=training_texts
    )