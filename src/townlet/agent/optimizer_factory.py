"""Optimizer factory for building optimizers from configuration.

Builds PyTorch optimizers and learning rate schedulers from learner declarations.
"""

from collections.abc import Iterator

import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ExponentialLR,
    LRScheduler,
    StepLR,
)

from townlet.config.learner_config import OptimizerConfig, ScheduleConfig


class _HoldingCosineLR(CosineAnnealingLR):
    """One cosine descent to `eta_min` over `T_max` optimizer updates, then held there.

    The parent keeps following the cosine past `T_max`, so the rate climbs back to its start.
    """

    def get_lr(self) -> list[float | Tensor]:
        if self.last_epoch >= self.T_max:
            return [self.eta_min for _ in self.base_lrs]
        return super().get_lr()


class OptimizerFactory:
    """Factory for building optimizers from declarative configuration."""

    @staticmethod
    def build(
        config: OptimizerConfig,
        parameters: Iterator[nn.Parameter],
    ) -> tuple[optim.Optimizer, LRScheduler | None]:
        """Build the declared optimizer and its optional learning-rate scheduler."""
        # Build optimizer (store in variable instead of returning immediately)
        optimizer: optim.Optimizer
        if config.type == "adam":
            optimizer = optim.Adam(
                parameters,
                lr=config.learning_rate,
                betas=(config.adam_beta1, config.adam_beta2),
                eps=config.adam_eps,
                weight_decay=config.weight_decay,
            )

        elif config.type == "adamw":
            optimizer = optim.AdamW(
                parameters,
                lr=config.learning_rate,
                betas=(config.adam_beta1, config.adam_beta2),
                eps=config.adam_eps,
                weight_decay=config.weight_decay,
            )

        elif config.type == "sgd":
            optimizer = optim.SGD(
                parameters,
                lr=config.learning_rate,
                momentum=config.sgd_momentum,
                nesterov=config.sgd_nesterov,
                weight_decay=config.weight_decay,
            )

        elif config.type == "rmsprop":
            optimizer = optim.RMSprop(
                parameters,
                lr=config.learning_rate,
                alpha=config.rmsprop_alpha,
                eps=config.rmsprop_eps,
                weight_decay=config.weight_decay,
            )

        else:
            raise ValueError(f"Unsupported optimizer type: {config.type}")

        # Build scheduler from schedule config
        scheduler = OptimizerFactory._build_scheduler(config.schedule, optimizer)

        return optimizer, scheduler

    @staticmethod
    def _build_scheduler(
        schedule_config: ScheduleConfig,
        optimizer: optim.Optimizer,
    ) -> LRScheduler | None:
        """Build learning rate scheduler from configuration.

        Args:
            schedule_config: Schedule configuration
            optimizer: PyTorch optimizer

        Returns:
            Scheduler or None (for constant)

        Example:
            >>> optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
            >>> schedule = StepDecayScheduleConfig(type="step_decay", step_size=100, gamma=0.1)
            >>> scheduler = OptimizerFactory._build_scheduler(schedule, optimizer)
            >>> isinstance(scheduler, StepLR)
            True
        """
        if schedule_config.type == "constant":
            return None
        elif schedule_config.type == "step_decay":
            return StepLR(
                optimizer,
                step_size=schedule_config.step_size,
                gamma=schedule_config.gamma,
            )
        elif schedule_config.type == "cosine":
            return _HoldingCosineLR(
                optimizer,
                T_max=schedule_config.t_max,
                eta_min=schedule_config.eta_min,
            )
        elif schedule_config.type == "exponential":
            return ExponentialLR(
                optimizer,
                gamma=schedule_config.gamma,
            )
        else:
            raise ValueError(f"Unsupported schedule type: {schedule_config.type}")
