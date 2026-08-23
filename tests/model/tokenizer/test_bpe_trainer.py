from model.tokenizer.bpe_trainer import BPETrainer


def test_train_single_merge() -> None:
    trainer = BPETrainer()

    merges = trainer.train(
        texts=[
            "abab",
            "abab",
        ],
        num_merges=1,
    )

    assert merges == [
        ((97, 98), 259),
    ]

    assert trainer.vocabulary.get_token(259) == b"ab"


def test_train_multiple_merges() -> None:
    trainer = BPETrainer()

    merges = trainer.train(
        texts=[
            "abab",
            "abab",
        ],
        num_merges=2,
    )

    assert merges == [
        ((97, 98), 259),
        ((259, 259), 260),
    ]

    assert trainer.vocabulary.get_token(259) == b"ab"
    assert trainer.vocabulary.get_token(260) == b"abab"


def test_empty_corpus_is_rejected() -> None:
    trainer = BPETrainer()

    try:
        trainer.train(
            texts=[],
            num_merges=1,
        )
        assert False
    except ValueError:
        assert True


def test_negative_merges_are_rejected() -> None:
    trainer = BPETrainer()

    try:
        trainer.train(
            texts=["hello"],
            num_merges=-1,
        )
        assert False
    except ValueError:
        assert True