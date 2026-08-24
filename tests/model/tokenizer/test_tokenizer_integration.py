from model.tokenizer.bpe_tokenizer import BPETokenizer
from model.tokenizer.tokenizer_storage import TokenizerStorage
from model.tokenizer.vocabulary import Vocabulary


def test_tokenizer_train_encode_decode() -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "hello hello",
            "hello world",
            "namaste",
            "नमस्ते",
            "काय आहे",
        ],
        num_merges=20,
    )

    text_samples = [
        "hello hello",
        "hello world",
        "namaste",
        "नमस्ते",
        "काय आहे",
    ]

    for text in text_samples:
        token_ids = tokenizer.encode(text)

        assert token_ids
        assert tokenizer.decode(token_ids) == text


def test_tokenizer_special_tokens() -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "hello",
            "नमस्ते",
        ],
        num_merges=10,
    )

    token_ids = tokenizer.encode(
        "hello",
        add_bos=True,
        add_eos=True,
    )

    assert token_ids[0] == tokenizer.vocabulary.get_id(
        Vocabulary.BOS_TOKEN
    )

    assert token_ids[-1] == tokenizer.vocabulary.get_id(
        Vocabulary.EOS_TOKEN
    )

    assert tokenizer.decode(token_ids) == "hello"


def test_tokenizer_save_and_load_round_trip(
    tmp_path,
) -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "hello hello",
            "hello world",
            "नमस्ते",
            "काय आहे",
        ],
        num_merges=20,
    )

    file_path = tmp_path / "aura_tokenizer.json"

    TokenizerStorage.save(
        tokenizer,
        str(file_path),
    )

    assert file_path.exists()

    loaded_tokenizer = TokenizerStorage.load(
        str(file_path),
    )

    samples = [
        "hello hello",
        "hello world",
        "नमस्ते",
        "काय आहे",
    ]

    for text in samples:
        original_tokens = tokenizer.encode(text)
        loaded_tokens = loaded_tokenizer.encode(text)

        assert loaded_tokens == original_tokens
        assert loaded_tokenizer.decode(
            loaded_tokens
        ) == text


def test_tokenizer_save_load_preserves_merges(
    tmp_path,
) -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "hello hello hello",
            "hello world",
        ],
        num_merges=20,
    )

    file_path = tmp_path / "aura_tokenizer.json"

    TokenizerStorage.save(
        tokenizer,
        str(file_path),
    )

    loaded_tokenizer = TokenizerStorage.load(
        str(file_path),
    )

    assert loaded_tokenizer.merges == tokenizer.merges
    assert (
        loaded_tokenizer.vocabulary.size
        == tokenizer.vocabulary.size
    )