from model.tokenizer.bpe import (
    apply_merges,
    count_pairs,
    merge_pair,
    most_frequent_pair,
    train_bpe,
)


def test_count_pairs() -> None:
    token_ids = [1, 2, 1, 2, 1]

    counts = count_pairs(token_ids)

    assert counts[(1, 2)] == 2
    assert counts[(2, 1)] == 2


def test_most_frequent_pair() -> None:
    token_ids = [1, 2, 1, 2, 3, 1, 2]

    pair, count = most_frequent_pair(token_ids)

    assert pair == (1, 2)
    assert count == 3


def test_merge_pair() -> None:
    token_ids = [1, 2, 3, 1, 2]

    result = merge_pair(
        token_ids,
        pair=(1, 2),
        new_token_id=100,
    )

    assert result == [100, 3, 100]


def test_merge_pair_does_not_merge_partial_pair() -> None:
    token_ids = [1, 3, 2, 1]

    result = merge_pair(
        token_ids,
        pair=(1, 2),
        new_token_id=100,
    )

    assert result == [1, 3, 2, 1]


def test_train_bpe() -> None:
    token_ids = [1, 2, 1, 2, 3, 1, 2]

    result, merges = train_bpe(
        token_ids=token_ids,
        num_merges=1,
        starting_token_id=100,
    )

    assert result == [100, 100, 3, 100]

    assert merges == [
        ((1, 2), 100),
    ]


def test_train_bpe_multiple_merges() -> None:
    token_ids = [1, 2, 1, 2, 3, 1, 2]

    result, merges = train_bpe(
        token_ids=token_ids,
        num_merges=2,
        starting_token_id=100,
    )

    assert result == [101, 3, 100]

    assert merges == [
        ((1, 2), 100),
        ((100, 100), 101),
    ]

def test_apply_merges() -> None:
    token_ids = [1, 2, 3, 1, 2]

    merges = [
        ((1, 2), 100),
    ]

    result = apply_merges(
        token_ids,
        merges,
    )

    assert result == [100, 3, 100]

def test_apply_multiple_merges() -> None:
    token_ids = [1, 2, 3, 1, 2]

    merges = [
        ((1, 2), 100),
        ((100, 3), 101),
    ]

    result = apply_merges(
        token_ids,
        merges,
    )

    assert result == [101, 100]

