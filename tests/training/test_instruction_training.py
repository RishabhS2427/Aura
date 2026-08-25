import torch

from model.layers.transformer import (
    AURATransformer,
)
from model.layers.transformer_config import (
    TransformerConfig,
)
from model.tokenizer.bpe_tokenizer import (
    BPETokenizer,
)
from training.data_pipeline import (
    TrainingDataPipeline,
)
from training.instruction_data import (
    InstructionExample,
)
from training.traning import LanguageModelTrainer


def test_instruction_data_reaches_training_loop() -> None:
    examples = [
        InstructionExample(
            instruction="Say hello.",
            response="Hello!",
            language_code="en-in",
        ),
        InstructionExample(
            instruction="What is 2 + 2?",
            response="4",
            language_code="en-in",
        ),
    ]

    texts = [
        example.format_prompt()
        for example in examples
    ]

    tokenizer = BPETokenizer.train(
        texts=texts,
        num_merges=20,
    )

    pipeline = TrainingDataPipeline(
        tokenizer=tokenizer,
        sequence_length=4,
        batch_size=1,
        device=torch.device("cpu"),
    )

    batches = list(
        pipeline.batches_from_texts(
            texts
        )
    )

    assert batches

    config = TransformerConfig.tiny(
        vocab_size=tokenizer.vocabulary.size,
    )

    model = AURATransformer(config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    trainer = LanguageModelTrainer(
        model=model,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    metrics = trainer.train_batch(
        batches[0]
    )

    assert metrics.loss >= 0.0