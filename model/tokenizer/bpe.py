from collections import Counter


TokenSequence = list[int]
Pair = tuple[int, int]


def count_pairs(token_ids: TokenSequence) -> Counter:
    """
    Count every adjacent pair in a sequence of token IDs.

    Example:

        [1, 2, 1, 2]

    produces:

        (1, 2) -> 2
        (2, 1) -> 1
    """
    counts = Counter()

    for first, second in zip(token_ids, token_ids[1:]):
        counts[(first, second)] += 1

    return counts


def most_frequent_pair(token_ids: TokenSequence) -> tuple[Pair, int]:
    """
    Find the most frequently occurring adjacent pair.

    Returns:

        ((first_token, second_token), frequency)
    """
    counts = count_pairs(token_ids)

    if not counts:
        raise ValueError(
            "Cannot find a pair in an empty or one-token sequence."
        )

    return counts.most_common(1)[0]


def merge_pair(
    token_ids: TokenSequence,
    pair: Pair,
    new_token_id: int,
) -> TokenSequence:
    """
    Replace every occurrence of `pair` with `new_token_id`.

    Example:

        token_ids = [1, 2, 3, 1, 2]
        pair      = (1, 2)
        new ID    = 100

    result:

        [100, 3, 100]
    """
    result = []
    index = 0

    while index < len(token_ids):
        if (
            index < len(token_ids) - 1
            and token_ids[index] == pair[0]
            and token_ids[index + 1] == pair[1]
        ):
            result.append(new_token_id)
            index += 2
        else:
            result.append(token_ids[index])
            index += 1

    return result


def train_bpe(
    token_ids: TokenSequence,
    num_merges: int,
    starting_token_id: int,
) -> tuple[TokenSequence, list[tuple[Pair, int]]]:
    """
    Train basic BPE merges on a token sequence.

    Args:
        token_ids:
            Initial sequence of token IDs.

        num_merges:
            Maximum number of merge operations.

        starting_token_id:
            ID assigned to the first newly learned token.

    Returns:
        The final token sequence and the learned merge rules.
    """
    sequence = list(token_ids)
    merges = []

    next_token_id = starting_token_id

    for _ in range(num_merges):
        try:
            pair, _ = most_frequent_pair(sequence)
        except ValueError:
            break

        sequence = merge_pair(
            sequence,
            pair,
            next_token_id,
        )

        merges.append((pair, next_token_id))

        next_token_id += 1

    return sequence, merges

def apply_merges(
    token_ids: TokenSequence,
    merges: list[tuple[Pair, int]],
) -> TokenSequence:
    """
    Apply learned BPE merge rules to a token sequence.

    Each merge rule has the form:

        ((token_a, token_b), new_token_id)

    Example:

        token_ids = [1, 2, 3, 1, 2]

        merges = [
            ((1, 2), 100)
        ]

        result = [100, 3, 100]
    """
    sequence = list(token_ids)

    for pair, new_token_id in merges:
        sequence = merge_pair(
            sequence,
            pair,
            new_token_id,
        )

    return sequence