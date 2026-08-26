from typing import List, Optional

import torch
from torch import Tensor

from model.layers.transformer import AURATransformer


class AURAInference:
    """
    Autoregressive inference for AURA's Transformer.
    """

    def __init__(
        self,
        model: AURATransformer,
        tokenizer,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device

    def encode_prompt(
        self,
        text: str,
    ) -> List[int]:
        if not isinstance(text, str):
            raise TypeError(
                "text must be a string."
            )

        return self.tokenizer.encode(
            text
        )

    @torch.no_grad()
    def next_token_logits(
        self,
        token_ids: List[int],
    ) -> Tensor:
        if not token_ids:
            raise ValueError(
                "token_ids cannot be empty."
            )

        input_ids = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device,
        )

        self.model.eval()

        logits = self.model(
            input_ids
        )

        return logits[0, -1]

    def _get_special_token_id(
        self,
        token: bytes,
    ) -> Optional[int]:
        """
        Return the vocabulary ID for a special token.

        Returns None when the token is not present in
        the tokenizer vocabulary.
        """
        try:
            return self.tokenizer.vocabulary.get_id(
                token
            )
        except KeyError:
            return None

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
    ) -> str:
        """
        Generate text autoregressively using greedy decoding.
        """

        if max_new_tokens < 0:
            raise ValueError(
                "max_new_tokens cannot be negative."
            )

        if temperature <= 0.0:
            raise ValueError(
                "temperature must be greater than 0."
            )

        token_ids = self.encode_prompt(
            prompt
        )

        if not token_ids:
            return prompt

        self.model.eval()

        eos_token_id = (
            self._get_special_token_id(
                b"<|eos|>"
            )
        )

        for _ in range(max_new_tokens):
            if (
                len(token_ids)
                >= self.model.config.max_seq_len
            ):
                break

            logits = self.next_token_logits(
                token_ids
            )

            scaled_logits = (
                logits / temperature
            )

            next_token_id = (
                torch.argmax(
                    scaled_logits
                ).item()
            )

            if (
                eos_token_id is not None
                and next_token_id
                == eos_token_id
            ):
                break

            token_ids.append(
                next_token_id
            )

        return self.tokenizer.decode(
            token_ids
        )