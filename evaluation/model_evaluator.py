from dataclasses import dataclass
from typing import Iterable, List

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelEvaluationMetrics:
    sample_count: int
    average_loss: float
    perplexity: float


class ModelEvaluator:
    """
    Evaluates an autoregressive language model without
    modifying its parameters.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
    ) -> None:
        self.model = model
        self.device = device

    @torch.no_grad()
    def evaluate(
        self,
        batches: Iterable[Tensor],
    ) -> ModelEvaluationMetrics:
        self.model.eval()

        total_loss = 0.0
        sample_count = 0

        for batch in batches:
            if batch.dim() != 2:
                raise ValueError(
                    "batch must have shape "
                    "[batch, sequence]."
                )

            batch = batch.to(self.device)

            input_ids = batch[:, :-1]
            target_ids = batch[:, 1:]

            logits = self.model(input_ids)

            batch_size, seq_len, vocab_size = (
                logits.shape
            )

            loss = nn.functional.cross_entropy(
                logits.reshape(
                    batch_size * seq_len,
                    vocab_size,
                ),
                target_ids.reshape(
                    batch_size * seq_len,
                ),
            )

            total_loss += (
                float(loss.cpu().item())
                * batch_size
            )

            sample_count += batch_size

        if sample_count == 0:
            raise ValueError(
                "Cannot evaluate an empty batch collection."
            )

        average_loss = (
            total_loss / sample_count
        )

        perplexity = float(
            torch.exp(
                torch.tensor(average_loss)
            ).item()
        )

        return ModelEvaluationMetrics(
            sample_count=sample_count,
            average_loss=average_loss,
            perplexity=perplexity,
        )