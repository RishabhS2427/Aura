import pytest

from training.instruction_data import (
    InstructionExample,
)


def test_instruction_example() -> None:
    example = InstructionExample(
        instruction="What is 2 + 2?",
        response="4",
        language_code="en-in",
    )

    assert example.instruction == "What is 2 + 2?"
    assert example.response == "4"
    assert example.language_code == "en-in"


def test_instruction_prompt_format() -> None:
    example = InstructionExample(
        instruction="Translate hello.",
        response="नमस्ते",
        language_code="hi",
    )

    result = example.format_prompt()

    assert result == (
        "<|instruction|>\n"
        "Translate hello.\n"
        "<|response|>\n"
        "नमस्ते"
    )


def test_instruction_prompt_with_context() -> None:
    example = InstructionExample(
        instruction="Explain this.",
        context='print("hello")',
        response="This prints hello.",
        language_code="en-in",
    )

    result = example.format_prompt()

    assert result == (
        "<|instruction|>\n"
        "Explain this.\n"
        "<|context|>\n"
        'print("hello")\n'
        "<|response|>\n"
        "This prints hello."
    )


def test_empty_instruction_is_rejected() -> None:
    with pytest.raises(ValueError):
        InstructionExample(
            instruction="",
            response="4",
            language_code="en-in",
        )


def test_empty_response_is_rejected() -> None:
    with pytest.raises(ValueError):
        InstructionExample(
            instruction="2 + 2?",
            response="",
            language_code="en-in",
        )


def test_empty_language_is_rejected() -> None:
    with pytest.raises(ValueError):
        InstructionExample(
            instruction="2 + 2?",
            response="4",
            language_code="",
        )