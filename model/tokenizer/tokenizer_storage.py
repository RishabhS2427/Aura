import json
from typing import Any, Dict, List, Tuple

from model.tokenizer.bpe_tokenizer import BPETokenizer
from model.tokenizer.vocabulary import Vocabulary


class TokenizerStorage:
    """
    Save and load a trained AURA tokenizer.
    """

    @staticmethod
    def save(
        tokenizer: BPETokenizer,
        file_path: str,
    ) -> None:
        merges: List[Dict[str, Any]] = []

        for (first_id, second_id), new_token_id in tokenizer.merges:
            merges.append(
                {
                    "first_id": first_id,
                    "second_id": second_id,
                    "new_token_id": new_token_id,
                }
            )

        tokens: List[Dict[str, Any]] = []

        for token_id, token in tokenizer.vocabulary.id_to_token.items():
            tokens.append(
                {
                    "id": token_id,
                    "bytes": list(token),
                }
            )

        data = {
            "version": 1,
            "tokens": tokens,
            "merges": merges,
        }

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

    @staticmethod
    def load(file_path: str) -> BPETokenizer:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        vocabulary = Vocabulary()

        # Rebuild merged vocabulary entries.
        for token_data in data["tokens"]:
            token_id = token_data["id"]
            token = bytes(token_data["bytes"])

            if token_id < vocabulary.size:
                continue

            vocabulary.token_to_id[token] = token_id
            vocabulary.id_to_token[token_id] = token

        merges: List[Tuple[Tuple[int, int], int]] = []

        for merge_data in data["merges"]:
            merges.append(
                (
                    (
                        merge_data["first_id"],
                        merge_data["second_id"],
                    ),
                    merge_data["new_token_id"],
                )
            )

        return BPETokenizer(
            vocabulary=vocabulary,
            merges=merges,
        )