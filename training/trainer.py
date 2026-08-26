from dataclasses import dataclass
from typing import Iterable, List, Optional

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class TrainingMetrics:
    step: int
    loss: float


class LanguageModelTrainer:
    """
    Training loop for an autoregressive language model.

    The model must accept:
        [batch, sequence]

    and return:
        [batch, sequence, vocab_size]
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        gradient_clip_norm: Optional[float] = 1.0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.gradient_clip_norm = gradient_clip_norm

        self.step = 0

        self.model.to(self.device)

    def train_step(
            self,
            input_ids: Tensor,
            target_ids: Tensor,
            target_mask: Optional[Tensor] = None,
    ) -> TrainingMetrics:

        if target_mask is not None:
            if target_mask.shape != target_ids.shape:
                raise ValueError(
                    "target_mask and target_ids must "
                    "have the same shape."
                )

            if target_mask.dtype != torch.bool:
                raise TypeError(
                    "target_mask must have dtype torch.bool."
                )

        if input_ids.dim() != 2:
            raise ValueError(
                "input_ids must have shape "
                "[batch, sequence]."
            )

        if target_ids.dim() != 2:
            raise ValueError(
                "target_ids must have shape "
                "[batch, sequence]."
            )

        if input_ids.shape != target_ids.shape:
            raise ValueError(
                "input_ids and target_ids must have "
                "the same shape."
            )

        input_ids = input_ids.to(self.device)
        target_ids = target_ids.to(self.device)

        self.model.train()

        self.optimizer.zero_grad(
            set_to_none=True
        )

        logits = self.model(input_ids)

        batch_size, seq_len, vocab_size = logits.shape

        token_losses = nn.functional.cross_entropy(
            logits.reshape(
                batch_size * seq_len,
                vocab_size,
            ),
            target_ids.reshape(
                batch_size * seq_len,
            ),
            reduction="none",
        )

        if target_mask is not None:
            mask = target_mask.reshape(
                batch_size * seq_len,
            )

            if not torch.any(mask):
                raise ValueError(
                    "target_mask must contain at least "
                    "one trainable token."
                )

            loss = token_losses[mask].mean()
        else:
            loss = token_losses.mean()

        loss.backward()

        if self.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip_norm,
            )

        self.optimizer.step()

        self.step += 1

        return TrainingMetrics(
            step=self.step,
            loss=float(loss.detach().cpu().item()),
        )

    def train_batch(
        self,
        batch: Tensor,
    ) -> TrainingMetrics:
        """
        Train on an autoregressive batch.

        Example:
            [10, 20, 30, 40]

        becomes:

            input  = [10, 20, 30]
            target = [20, 30, 40]
        """
        if batch.dim() != 2:
            raise ValueError(
                "batch must have shape "
                "[batch, sequence]."
            )

        if batch.size(1) < 2:
            raise ValueError(
                "batch sequence length must be "
                "at least 2."
            )

        input_ids = batch[:, :-1]
        target_ids = batch[:, 1:]

        return self.train_step(
            input_ids=input_ids,
            target_ids=target_ids,
        )

    def fit(
        self,
        batches: Iterable[Tensor],
        epochs: int = 1,
    ) -> List[TrainingMetrics]:
        if epochs <= 0:
            raise ValueError(
                "epochs must be greater than 0."
            )

        metrics: List[TrainingMetrics] = []

        for _ in range(epochs):
            for batch in batches:
                metrics.append(
                    self.train_batch(batch)
                )

        return metrics