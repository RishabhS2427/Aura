import torch

from evaluation.model_evaluator import (
    ModelEvaluator,
)
from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)
from training.trainer import (
    LanguageModelTrainer,
)


def create_model() -> AURATransformer:
    return AURATransformer(
        TransformerConfig(
            vocab_size=300,
            max_seq_len=16,
            d_model=64,
            n_heads=4,
            n_layers=2,
            ff_dim=256,
            dropout=0.0,
        )
    )


def test_training_then_evaluation() -> None:
    torch.manual_seed(42)

    model = create_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
    )

    trainer = LanguageModelTrainer(
        model=model,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    batch = torch.randint(
        low=0,
        high=300,
        size=(2, 8),
    )

    before = ModelEvaluator(
        model=model,
        device=torch.device("cpu"),
    ).evaluate([batch])

    for _ in range(10):
        trainer.train_batch(batch)

    after = ModelEvaluator(
        model=model,
        device=torch.device("cpu"),
    ).evaluate([batch])

    assert after.average_loss < before.average_loss