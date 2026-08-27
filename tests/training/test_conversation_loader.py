from training.conversation_loader import (
    ConversationDatasetLoader,
)


def test_load_english_conversations() -> None:
    loader = ConversationDatasetLoader()

    conversations = list(
        loader.load(
            "data/conversations/en-in.jsonl"
        )
    )

    assert len(conversations) == 4
    assert (
        conversations[0].language_code
        == "en-in"
    )

    assert (
        conversations[0].turns[0].role
        == "system"
    )


def test_load_hindi_conversations() -> None:
    loader = ConversationDatasetLoader()

    conversations = list(
        loader.load(
            "data/conversations/hi.jsonl"
        )
    )

    assert len(conversations) == 3
    assert (
        conversations[0].language_code
        == "hi"
    )


def test_load_marathi_conversations() -> None:
    loader = ConversationDatasetLoader()

    conversations = list(
        loader.load(
            "data/conversations/mr.jsonl"
        )
    )

    assert len(conversations) == 3
    assert (
        conversations[0].language_code
        == "mr"
    )
