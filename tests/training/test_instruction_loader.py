from training.instruction_loader import InstructionDatasetLoader


def test_load_hindi_instructions() -> None:
    loader = InstructionDatasetLoader()

    examples = list(
        loader.load(
            "data/instructions/hi.jsonl"
        )
    )

    assert len(examples) == 3
    assert examples[0].language_code == "hi"
    assert examples[0].response == "2 + 2 is 4."


def test_load_marathi_instructions() -> None:
    loader = InstructionDatasetLoader()

    examples = list(
        loader.load(
            "data/instructions/mr.jsonl"
        )
    )

    assert len(examples) == 3
    assert examples[1].language_code == "mr"


def test_load_indian_english_instructions() -> None:
    loader = InstructionDatasetLoader()

    examples = list(
        loader.load(
            "data/instructions/en-in.jsonl"
        )
    )

    assert len(examples) == 3
    assert examples[1].language_code == "en-in"