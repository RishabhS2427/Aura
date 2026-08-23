from __future__ import annotations

from collections import Counter

from model.tokenizer.byte_encoder import ByteEncoder
from model.tokenizer.bpe import Pair, TokenSequence, merge_pair
from model.tokenizer.vocabulary import Vocabulary


class BPETrainer:
    """
    Learns BPE merge rules from a collection of text samples.
    """

    def __init__(self) -> None:
        self.byte_encoder = ByteEncoder()
        self.vocabulary = Vocabulary()

    def _encode_text(self, text: str) -> TokenSequence:
        """
        Convert text to the initial byte-token IDs.
        """
        byte_values = self.byte_encoder.encode(text)

        return [
            self.vocabulary.get_id(bytes([byte_value]))
            for byte_value in byte_values
        ]

    def _count_corpus_pairs(
        self,
        sequences: list[TokenSequence],
    ) -> Counter:
        """
        Count adjacent token pairs across the entire corpus.

        Pairs are counted separately inside each text sample.
        Pairs are never counted across two different samples.
        """
        total_counts = Counter()

        for sequence in sequences:
            for first, second in zip(sequence, sequence[1:]):
                total_counts[(first, second)] += 1

        return total_counts

    def _most_frequent_pair(
        self,
        sequences: list[TokenSequence],
    ) -> Pair | None:
        """
        Find the most frequent pair across the corpus.
        """
        counts = self._count_corpus_pairs(sequences)

        if not counts:
            return None

        # Deterministic tie-breaking:
        # higher frequency wins;
        # if frequencies are equal, smaller pair wins.
        return min(
            counts,
            key=lambda pair: (-counts[pair], pair[0], pair[1]),
        )

    def _merge_pair_in_corpus(
        self,
        sequences: list[TokenSequence],
        pair: Pair,
        new_token_id: int,
    ) -> list[TokenSequence]:
        """
        Apply one learned merge to every text sample.
        """
        return [
            merge_pair(
                sequence,
                pair,
                new_token_id,
            )
            for sequence in sequences
        ]

    def train(
        self,
        texts: list[str],
        num_merges: int,
    ) -> list[tuple[Pair, int]]:
        """
        Learn BPE merge rules from text samples.
        """
        if not texts:
            raise ValueError("Training corpus cannot be empty.")

        if num_merges < 0:
            raise ValueError("num_merges cannot be negative.")

        sequences = [
            self._encode_text(text)
            for text in texts
        ]

        merges: list[tuple[Pair, int]] = []

        next_token_id = self.vocabulary.size

        for _ in range(num_merges):
            pair = self._most_frequent_pair(sequences)

            if pair is None:
                break

            new_token_id = next_token_id

            self.vocabulary.add_merged_token(
                first_token_id=pair[0],
                second_token_id=pair[1],
                new_token_id=new_token_id,
            )

            sequences = self._merge_pair_in_corpus(
                sequences,
                pair,
                new_token_id,
            )

            merges.append(
                (pair, new_token_id)
            )

            next_token_id += 1

        return merges

