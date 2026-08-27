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
    def generate_token_ids(
        self,
        prompt_token_ids: List[int],
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        context_window_stride: Optional[int] = None,
    ) -> List[int]:
        """
        Generate token IDs autoregressively using greedy decoding.

        Keeping this operation at the token level lets callers trim
        context without decoding a partial UTF-8 sequence first.
        """

        if max_new_tokens < 0:
            raise ValueError(
                "max_new_tokens cannot be negative."
            )

        if temperature <= 0.0:
            raise ValueError(
                "temperature must be greater than 0."
            )

        if (
            context_window_stride is not None
            and context_window_stride <= 0
        ):
            raise ValueError(
                "context_window_stride must be greater than 0."
            )

        token_ids = list(prompt_token_ids)

        if not token_ids:
            return token_ids

        self.model.eval()

        eos_token_id = (
            self._get_special_token_id(
                b"<|eos|>"
            )
        )

        for _ in range(max_new_tokens):
            if context_window_stride is None:
                if (
                    len(token_ids)
                    >= self.model.config.max_seq_len
                ):
                    break

                context_token_ids = token_ids
            else:
                # Training windows overlap by one token and reset model
                # positions at every stride. Use the same framing during
                # generation so long conversation prompts remain aligned
                # with the examples that trained the model.
                window_start = (
                    (len(token_ids) - 1)
                    // context_window_stride
                ) * context_window_stride

                context_token_ids = token_ids[window_start:]

            logits = self.next_token_logits(
                context_token_ids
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

        return token_ids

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

        token_ids = self.generate_token_ids(
            prompt_token_ids=self.encode_prompt(
                prompt
            ),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

        return self.tokenizer.decode(token_ids)
