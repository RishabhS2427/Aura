from model.tokenizer.vocabulary import Vocabulary


def test_add_token() -> None:
    vocabulary = Vocabulary()
    token_id = vocabulary.add_token(b"a")

    assert token_id == ord("a")
    assert vocabulary.size == 259


def test_same_token_gets_same_id() -> None:
    vocabulary = Vocabulary()

    first_id = vocabulary.add_token(b"a")
    second_id = vocabulary.add_token(b"a")

    assert first_id == second_id
    assert vocabulary.size == 259


def test_token_and_id_mapping() -> None:
    vocabulary = Vocabulary()

    token_id = vocabulary.add_token(b"hello")

    assert vocabulary.get_id(b"hello") == token_id
    assert vocabulary.get_token(token_id) == b"hello"


def test_initial_byte_vocabulary() -> None:
    vocabulary = Vocabulary()

    assert vocabulary.size == 259

    for value in range(256):
        token = bytes([value])

        assert vocabulary.get_id(token) == value
        assert vocabulary.get_token(value) == token

def test_special_tokens() -> None:
    vocabulary = Vocabulary()

    assert vocabulary.get_id(Vocabulary.BOS_TOKEN) == 256
    assert vocabulary.get_id(Vocabulary.EOS_TOKEN) == 257
    assert vocabulary.get_id(Vocabulary.PAD_TOKEN) == 258

def test_add_merged_token() -> None:
    vocabulary = Vocabulary()

    vocabulary.add_merged_token(
        first_token_id=72,
        second_token_id=101,
        new_token_id=259,
    )

    assert vocabulary.get_token(259) == b"He"