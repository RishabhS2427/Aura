import pytest

from runtime.conversation_manager import (
    ConversationManager,
    ConversationMessage,
)


def test_create_conversation() -> None:
    manager = ConversationManager()

    conversation = manager.create(
        "chat-1",
        system_prompt="You are AURA.",
    )

    assert conversation.conversation_id == "chat-1"
    assert conversation.system_prompt == "You are AURA."


def test_duplicate_conversation_is_rejected() -> None:
    manager = ConversationManager()

    manager.create("chat-1")

    with pytest.raises(ValueError):
        manager.create("chat-1")


def test_add_message() -> None:
    manager = ConversationManager()

    manager.create("chat-1")

    manager.add_message(
        "chat-1",
        "user",
        "Hello",
    )

    conversation = manager.get("chat-1")

    assert len(conversation.messages) == 1
    assert conversation.messages[0].role == "user"
    assert conversation.messages[0].content == "Hello"


def test_build_prompt() -> None:
    manager = ConversationManager()

    manager.create(
        "chat-1",
        system_prompt="You are AURA.",
    )

    manager.add_message(
        "chat-1",
        "user",
        "Hello",
    )

    manager.add_message(
        "chat-1",
        "assistant",
        "Hi!",
    )

    prompt = manager.build_prompt(
        "chat-1"
    )

    assert "<|system|>" in prompt
    assert "You are AURA." in prompt
    assert "<|user|>" in prompt
    assert "Hello" in prompt
    assert "<|assistant|>" in prompt
    assert "Hi!" in prompt


def test_prompt_ends_with_assistant_marker() -> None:
    manager = ConversationManager()

    manager.create("chat-1")

    manager.add_message(
        "chat-1",
        "user",
        "Hello",
    )

    prompt = manager.build_prompt(
        "chat-1"
    )

    assert prompt.endswith(
        "<|assistant|>\n"
    )


def test_prompt_marks_completed_assistant_responses() -> None:
    manager = ConversationManager()

    manager.create("chat-1")
    manager.add_message("chat-1", "user", "Hello")
    manager.add_message("chat-1", "assistant", "Hi!")

    prompt = manager.build_prompt("chat-1")

    assert "Hi!\n<|end|>\n<|assistant|>\n" in prompt


def test_max_messages_is_enforced() -> None:
    manager = ConversationManager(
        max_messages=2
    )

    manager.create("chat-1")

    manager.add_message(
        "chat-1",
        "user",
        "one",
    )

    manager.add_message(
        "chat-1",
        "assistant",
        "two",
    )

    manager.add_message(
        "chat-1",
        "user",
        "three",
    )

    conversation = manager.get("chat-1")

    assert len(conversation.messages) == 2
    assert conversation.messages[0].content == "two"
    assert conversation.messages[1].content == "three"


def test_missing_conversation_is_rejected() -> None:
    manager = ConversationManager()

    with pytest.raises(KeyError):
        manager.get("missing")


def test_remove_conversation() -> None:
    manager = ConversationManager()

    manager.create("chat-1")

    manager.remove("chat-1")

    with pytest.raises(KeyError):
        manager.get("chat-1")


def test_clear_conversations() -> None:
    manager = ConversationManager()

    manager.create("chat-1")
    manager.create("chat-2")

    manager.clear()

    with pytest.raises(KeyError):
        manager.get("chat-1")

    with pytest.raises(KeyError):
        manager.get("chat-2")


def test_message_validation() -> None:
    with pytest.raises(ValueError):
        ConversationMessage(
            role="",
            content="hello",
        )

    with pytest.raises(ValueError):
        ConversationMessage(
            role="user",
            content="",
        )
