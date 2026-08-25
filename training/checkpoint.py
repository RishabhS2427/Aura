import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn


CHECKPOINT_VERSION = 1


class CheckpointManager:
    """
    Saves and loads AURA training checkpoints.

    A checkpoint contains:
        - model state
        - optimizer state
        - training step
        - training metrics
        - optional model configuration
    """

    @staticmethod
    def save(
        file_path: str,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        step: int,
        metrics: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        if step < 0:
            raise ValueError(
                "step cannot be negative."
            )

        path = Path(file_path)

        if path.parent:
            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        checkpoint = {
            "version": CHECKPOINT_VERSION,
            "step": step,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics": metrics or {},
            "config": config or {},
        }

        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        torch.save(
            checkpoint,
            str(temporary_path),
        )

        os.replace(
            str(temporary_path),
            str(path),
        )

    @staticmethod
    def load(
        file_path: str,
        model: nn.Module,
        optimizer: Optional[
            torch.optim.Optimizer
        ] = None,
        map_location: Optional[str] = None,
    ) -> Dict[str, Any]:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                "Checkpoint not found: {}".format(
                    path
                )
            )

        checkpoint = torch.load(
            str(path),
            map_location=map_location,
        )

        if not isinstance(checkpoint, dict):
            raise ValueError(
                "Invalid checkpoint format."
            )

        version = checkpoint.get("version")

        if version != CHECKPOINT_VERSION:
            raise ValueError(
                "Unsupported checkpoint version: {}".format(
                    version
                )
            )

        if "model_state" not in checkpoint:
            raise ValueError(
                "Checkpoint is missing model_state."
            )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        if optimizer is not None:
            if "optimizer_state" not in checkpoint:
                raise ValueError(
                    "Checkpoint is missing optimizer_state."
                )

            optimizer.load_state_dict(
                checkpoint["optimizer_state"]
            )

        return checkpoint