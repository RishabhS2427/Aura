from pathlib import Path

from training.train_model import (
    train_model,
)


def test_train_model_creates_artifacts(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    texts = [
        "hello world hello world",
        "namaste duniya namaste duniya",
        "kya hai kya hai",
        "काय आहे काय आहे",
    ]

    train_model(
        texts=texts,
        num_merges=10,
        sequence_length=4,
        batch_size=2,
        epochs=1,
        learning_rate=1e-3,
    )

    assert Path(
        "models/aura_tokenizer.json"
    ).exists()

    assert Path(
        "models/aura_tiny.pt"
    ).exists()