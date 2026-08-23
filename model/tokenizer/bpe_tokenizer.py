from typing import List, Optional, Tuple

from model.tokenizer.bpe import apply_merges
from model.tokenizer.byte_encoder import ByteEncoder
from model.tokenizer.bpe_trainer import BPETrainer
from model.tokenizer.vocabulary import Vocabulary


class BPETokenizer:
    """
    A byte-level BPE tokenizer.
    """

    def __init__(
        self,
        vocabulary: Optional[Vocabulary] = None,
        merges: Optional[List[Tuple[Tuple[int, int], int]]] = None,
    ) -> None:
        self.byte_encoder = ByteEncoder()
        self.vocabulary = vocabulary or Vocabulary()
        self.merges = merges or []

        self._register_merges()

    def _register_merges(self) -> None:
        for (first_id, second_id), new_token_id in self.merges:
            if new_token_id not in self.vocabulary.id_to_token:
                self.vocabulary.add_merged_token(
                    first_token_id=first_id,
                    second_token_id=second_id,
                    new_token_id=new_token_id,
                )

    @classmethod
    def train(
        cls,
        texts: List[str],
        num_merges: int,
    ) -> "BPETokenizer":
        trainer = BPETrainer()

        merges = trainer.train(
            texts=texts,
            num_merges=num_merges,
        )

        return cls(
            vocabulary=trainer.vocabulary,
            merges=merges,
        )

    def _encode_to_byte_ids(self, text: str) -> List[int]:
        byte_values = self.byte_encoder.encode(text)

        return [
            self.vocabulary.get_id(bytes([byte_value]))
            for byte_value in byte_values
        ]

    def _special_tokens(self) -> dict:
        return {
            "<|bos|>": self.vocabulary.get_id(
                Vocabulary.BOS_TOKEN
            ),
            "<|eos|>": self.vocabulary.get_id(
                Vocabulary.EOS_TOKEN
            ),
            "<|pad|>": self.vocabulary.get_id(
                Vocabulary.PAD_TOKEN
            ),
        }

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """
        Convert text into BPE token IDs.

        BOS/EOS can optionally be added explicitly.
        """
        token_ids = self._encode_to_byte_ids(text)

        token_ids = apply_merges(
            token_ids,
            self.merges,
        )

        if add_eos:
            token_ids.append(
                self._special_tokens()["<|eos|>"]
            )

        if add_bos:
            token_ids.insert(
                0,
                self._special_tokens()["<|bos|>"]
            )

        return token_ids

    def decode(
        self,
        token_ids: List[int],
    ) -> str:
        """
        Convert token IDs back into text.
        """
        token_bytes: List[bytes] = []

        for token_id in token_ids:
            token = self.vocabulary.get_token(token_id)

            if token in {
                Vocabulary.BOS_TOKEN,
                Vocabulary.EOS_TOKEN,
                Vocabulary.PAD_TOKEN,
            }:
                continue

            token_bytes.append(token)

        combined_bytes = b"".join(token_bytes)

        return self.byte_encoder.decode(
            list(combined_bytes)
        )