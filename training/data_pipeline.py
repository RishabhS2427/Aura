from typing import Iterable, Iterator, List

import torch
from torch import Tensor

from training.instruction_data import InstructionExample

from training.conversation_data import (
    ConversationExample,
)

class TrainingDataPipeline:
    """
    Converts tokenized text samples into fixed-length
    training batches for autoregressive language modeling.
    """

    def __init__(
        self,
        tokenizer,
        sequence_length: int,
        batch_size: int,
        device: torch.device,
    ) -> None:
        if sequence_length < 2:
            raise ValueError(
                "sequence_length must be at least 2."
            )

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than 0."
            )

        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.device = device

    def encode_texts(
        self,
        texts: Iterable[str],
    ) -> List[List[int]]:
        """
        Encode text samples using the AURA tokenizer.
        """
        encoded_samples: List[List[int]] = []

        for text in texts:
            if not isinstance(text, str):
                raise TypeError(
                    "Every training sample must be a string."
                )

            if not text:
                continue

            token_ids = self.tokenizer.encode(
                text
            )

            if token_ids:
                encoded_samples.append(
                    token_ids
                )

        return encoded_samples

    def create_sequences(
        self,
        token_sequences: Iterable[List[int]],
    ) -> List[List[int]]:
        """
        Convert token sequences into fixed-length
        training sequences.

        Sequences shorter than sequence_length are ignored.
        """
        sequences: List[List[int]] = []

        for token_ids in token_sequences:
            if len(token_ids) < self.sequence_length:
                continue

            for start in range(
                0,
                len(token_ids)
                - self.sequence_length
                + 1,
                self.sequence_length,
            ):
                sequence = token_ids[
                    start : start + self.sequence_length
                ]

                if len(sequence) == self.sequence_length:
                    sequences.append(sequence)

        return sequences

    def create_batches(
        self,
        sequences: Iterable[List[int]],
    ) -> Iterator[Tensor]:
        """
        Convert token sequences into batches.

        Returned tensor shape:

            [batch_size, sequence_length]

        The final incomplete batch is dropped.
        """
        batch: List[List[int]] = []

        for sequence in sequences:
            batch.append(sequence)

            if len(batch) == self.batch_size:
                yield torch.tensor(
                    batch,
                    dtype=torch.long,
                    device=self.device,
                )

                batch = []

    def batches_from_texts(
        self,
        texts: Iterable[str],
    ) -> Iterator[Tensor]:
        """
        Complete pipeline:

            text
              ↓
            tokens
              ↓
            fixed-length sequences
              ↓
            batches
        """
        token_sequences = self.encode_texts(
            texts
        )

        sequences = self.create_sequences(
            token_sequences
        )

        return self.create_batches(
            sequences
        )

    def instruction_texts(
            self,
            examples: Iterable[InstructionExample],
    ) -> List[str]:
        """
        Format instruction examples into model text.
        """
        return [
            example.format_prompt()
            for example in examples
        ]

    def instruction_batches(
            self,
            examples: Iterable[InstructionExample],
    ) -> Iterator[Tensor]:
        """
        Convert instruction examples into training batches.
        """
        texts = self.instruction_texts(
            examples
        )

        return self.batches_from_texts(
            texts
        )

    def conversation_texts(
            self,
            conversations: Iterable[
                ConversationExample
            ],
    ) -> List[str]:
        """
        Format conversation examples into training text.
        """
        return [
            conversation.format_text()
            for conversation in conversations
        ]

    def conversation_batches(
            self,
            conversations: Iterable[
                ConversationExample
            ],
    ) -> Iterator[Tensor]:
        texts = self.conversation_texts(
            conversations
        )

        return self.batches_from_texts(
            texts
        )

    def conversation_training_batches(
            self,
            conversation: ConversationExample,
            max_sequence_length: int,
    ) -> Iterator[tuple]:
        """
        Create response-masked training windows from a
        conversation of any length.

        Windows are limited to max_sequence_length and
        overlap by one token so information is not lost
        at window boundaries.
        """

        if max_sequence_length < 2:
            raise ValueError(
                "max_sequence_length must be at least 2."
            )

        text = conversation.format_text()

        token_ids = self.tokenizer.encode(
            text
        )

        mask = conversation.response_mask(
            self.tokenizer
        )

        if len(token_ids) != len(mask):
            raise ValueError(
                "Conversation token IDs and response mask "
                "must have the same length."
            )

        if len(token_ids) < 2:
            raise ValueError(
                "Conversation must contain at least two tokens."
            )

        if len(token_ids) <= max_sequence_length:
            windows = [
                (
                    token_ids,
                    mask,
                )
            ]
        else:
            windows = []

            start = 0

            while start < len(token_ids):
                end = min(
                    start + max_sequence_length,
                    len(token_ids),
                )

                windows.append(
                    (
                        token_ids[start:end],
                        mask[start:end],
                    )
                )

                if end == len(token_ids):
                    break

                # One-token overlap preserves autoregressive
                # continuity between adjacent windows.
                start = end - 1

        for window_tokens, window_mask in windows:
            if len(window_tokens) < 2:
                continue

            input_ids = torch.tensor(
                window_tokens[:-1],
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0)

            target_ids = torch.tensor(
                window_tokens[1:],
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0)

            target_mask = torch.tensor(
                window_mask[1:],
                dtype=torch.bool,
                device=self.device,
            ).unsqueeze(0)

            # A window that contains no assistant target
            # tokens cannot contribute to response-only loss.
            if not torch.any(target_mask):
                continue

            yield (
                input_ids,
                target_ids,
                target_mask,
            )

    def conversation_training_batch(
            self,
            conversation: ConversationExample,
    ) -> tuple:
        """
        Return the first valid response-masked training batch
        for a conversation.

        Kept for compatibility with the existing training API.
        """

        batches = list(
            self.conversation_training_batches(
                conversation=conversation,
                max_sequence_length=self.sequence_length,
            )
        )

        if not batches:
            raise ValueError(
                "Conversation produced no training batches."
            )

        return batches[0]
