import pytest

from model.tokenizer.bpe_tokenizer import BPETokenizer
from training.conversation_data import (
    ConversationExample,
    ConversationTurn,
)


def test_conversation_turn() -> None:
    turn = ConversationTurn(
        role="user",
        content="Hello.",
    )

    assert turn.role == "user"
    assert turn.content == "Hello."


def test_conversation_format() -> None:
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
                content="Hi.",
            ),
        ],
    )

    assert conversation.format_text() == (
        "<|system|>\n"
        "You are AURA.\n"
        "<|user|>\n"
        "Hello.\n"
        "<|assistant|>\n"
        "Hi."
    )


def test_empty_role_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConversationTurn(
            role="",
            content="Hello.",
        )


def test_empty_content_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConversationTurn(
            role="user",
            content="",
        )


def test_empty_conversation_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConversationExample(
            turns=[],
            language_code="en-in",
        )

def test_response_mask() -> None:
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
                content="Hi there.",
            ),
        ],
    )

    tokenizer = BPETokenizer.train(
        texts=[
            conversation.format_text(),
        ],
        num_merges=10,
    )

    mask = conversation.response_mask(
        tokenizer
    )

    assert len(mask) == len(
        tokenizer.encode(
            conversation.format_text()
        )
    )

    assert any(mask)
    assert not all(mask)