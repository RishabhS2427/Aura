from model.tokenizer.bpe_tokenizer import BPETokenizer
from model.tokenizer.vocabulary import Vocabulary


def test_encode_and_decode() -> None:
    tokenizer = BPETokenizer()

    text = "Hello"

    token_ids = tokenizer.encode(text)
    decoded = tokenizer.decode(token_ids)

    assert decoded == text


def test_hindi_encode_and_decode() -> None:
    tokenizer = BPETokenizer()

    text = "नमस्ते"

    token_ids = tokenizer.encode(text)
    decoded = tokenizer.decode(token_ids)

    assert decoded == text


def test_hinglish_encode_and_decode() -> None:
    tokenizer = BPETokenizer()

    text = "Kal Pustakam ka build run karo."

    token_ids = tokenizer.encode(text)
    decoded = tokenizer.decode(token_ids)

    assert decoded == text

def test_bpe_merge_is_applied() -> None:
    merges = [
        ((72, 101), 259),
    ]

    tokenizer = BPETokenizer(
        merges = merges,
    )

    token_ids = tokenizer.encode("He")

    assert token_ids == [259]

def test_decode_merged_token() -> None:
    merges = [
        ((72, 101), 259),
    ]

    tokenizer = BPETokenizer(
        merges = merges,
    )

    token_ids = tokenizer.encode("He")

    assert token_ids == [259]

    decoded = tokenizer.decode(token_ids)

    assert decoded == "He"


def test_train_encode_decode() -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "abab",
            "abab",
        ],
        num_merges=2,
    )

    token_ids = tokenizer.encode("abab")

    decoded = tokenizer.decode(token_ids)

    assert decoded == "abab"


def test_train_multilingual_encode_decode() -> None:
    tokenizer = BPETokenizer.train(
        texts=[
            "Hello world",
            "नमस्ते दुनिया",
            "मराठी भाषा",
            "Hello नमस्ते",
        ],
        num_merges=20,
    )

    texts = [
        "Hello world",
        "नमस्ते दुनिया",
        "मराठी भाषा",
        "Hello नमस्ते",
    ]

    for text in texts:
        token_ids = tokenizer.encode(text)
        decoded = tokenizer.decode(token_ids)

        assert decoded == text

def test_add_bos_token() -> None:
    tokenizer = BPETokenizer.train(
        texts=["hello"],
        num_merges=5,
    )

    token_ids = tokenizer.encode(
        "hello",
        add_bos=True,
    )

    assert token_ids[0] == tokenizer.vocabulary.get_id(
        Vocabulary.BOS_TOKEN
    )
def test_add_eos_token() -> None:
    tokenizer = BPETokenizer.train(
        texts=["hello"],
        num_merges=5,
    )

    token_ids = tokenizer.encode(
        "hello",
        add_eos=True,
    )

    assert token_ids[-1] == tokenizer.vocabulary.get_id(
        Vocabulary.EOS_TOKEN
    )

def test_add_bos_and_eos_tokens() -> None:
    tokenizer = BPETokenizer.train(
        texts=["hello"],
        num_merges=5,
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
