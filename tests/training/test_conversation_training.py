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
from training.conversation_data import (
    ConversationExample,
    ConversationTurn,
)
from training.data_pipeline import (
    TrainingDataPipeline,
)
from training.trainer import (
    LanguageModelTrainer,
)


def test_conversation_reaches_training_loop() -> None:
    conversations = [
        ConversationExample(
            language_code="en-in",
            turns=[
                ConversationTurn(
                    role="system",
                    content="You are AURA.",
                ),
                ConversationTurn(
                    role="user",
                    content="Hello.",
                ),
                ConversationTurn(
                    role="assistant",
                    content="Hello! How can I help?",
                ),
            ],
        ),
        ConversationExample(
            language_code="hi",
            turns=[
                ConversationTurn(
                    role="system",
                    content="तुम AURA हो।",
                ),
                ConversationTurn(
                    role="user",
                    content="नमस्ते।",
                ),
                ConversationTurn(
                    role="assistant",
                    content="नमस्ते! मैं कैसे मदद करूँ?",
                ),
            ],
        ),
    ]

    texts = [
        conversation.format_text()
        for conversation in conversations
    ]

    tokenizer = BPETokenizer.train(
        texts=texts,
        num_merges=20,
    )

    pipeline = TrainingDataPipeline(
        tokenizer=tokenizer,
        sequence_length=4,
        batch_size=2,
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

def test_conversation_response_only_training() -> None:
    conversation = ConversationExample(
        language_code="en-in",
        turns=[
            ConversationTurn(
                role="system",
                content="You are AURA.",
            ),
            ConversationTurn(
                role="user",
                content="Hello.",
            ),
            ConversationTurn(
                role="assistant",
                content="Hello! How can I help?",
            ),
        ],
    )

    tokenizer = BPETokenizer.train(
        texts=[
            conversation.format_text(),
        ],
        num_merges=20,
    )

    pipeline = TrainingDataPipeline(
        tokenizer=tokenizer,
        sequence_length=4,
        batch_size=1,
        device=torch.device("cpu"),
    )

    input_ids, target_ids, target_mask = (
        pipeline.conversation_training_batch(
            conversation
        )
    )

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

    metrics = trainer.train_step(
        input_ids=input_ids,
        target_ids=target_ids,
        target_mask=target_mask,
    )

    assert metrics.loss >= 0.0