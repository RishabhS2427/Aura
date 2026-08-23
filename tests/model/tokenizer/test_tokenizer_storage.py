from pathlib import Path

from model.tokenizer.bpe_tokenizer import BPETokenizer
from model.tokenizer.tokenizer_storage import TokenizerStorage


def test_save_and_load(tmp_path: Path) -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "abab",
            "abab",
        ],
        num_merges=2,
    )

    original_ids = tokenizer.encode("abab")
    original_text = tokenizer.decode(original_ids)

    file_path = tmp_path / "tokenizer.json"

    TokenizerStorage.save(
        tokenizer,
        str(file_path),
    )

    loaded_tokenizer = TokenizerStorage.load(
        str(file_path),
    )

    loaded_ids = loaded_tokenizer.encode("abab")
    loaded_text = loaded_tokenizer.decode(loaded_ids)

    assert loaded_ids == original_ids
    assert loaded_text == original_text