"""Tests for optimizer factory."""

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, ExponentialLR, StepLR

from townlet.agent.optimizer_factory import OptimizerFactory
from townlet.config.learner_config import (
    AdamConfig,
    AdamWConfig,
    ConstantScheduleConfig,
    CosineScheduleConfig,
    ExponentialScheduleConfig,
    RMSpropConfig,
    SGDConfig,
    StepDecayScheduleConfig,
)


def test_build_adam():
    """OptimizerFactory builds Adam optimizer."""
    config = AdamConfig(
        type="adam",
        learning_rate=0.001,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.0,
        schedule=ConstantScheduleConfig(type="constant"),
    )

    network = nn.Sequential(nn.Linear(10, 5))
    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())

    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.param_groups[0]["lr"] == 0.001
    assert optimizer.param_groups[0]["betas"] == (0.9, 0.999)
    assert scheduler is None  # constant schedule returns None


def test_build_sgd():
    """OptimizerFactory builds SGD optimizer."""
    config = SGDConfig(
        type="sgd",
        learning_rate=0.001,
        sgd_momentum=0.9,
        sgd_nesterov=True,
        weight_decay=1e-4,
        schedule=ConstantScheduleConfig(type="constant"),
    )

    network = nn.Sequential(nn.Linear(10, 5))
    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.001
    assert optimizer.param_groups[0]["momentum"] == 0.9
    assert optimizer.param_groups[0]["nesterov"] is True
    assert scheduler is None


def test_build_adamw():
    """OptimizerFactory builds AdamW optimizer."""
    config = AdamWConfig(
        type="adamw",
        learning_rate=0.001,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.01,
        schedule=ConstantScheduleConfig(type="constant"),
    )

    network = nn.Sequential(nn.Linear(10, 5))
    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["weight_decay"] == 0.01
    assert scheduler is None


def test_build_rmsprop():
    """OptimizerFactory builds RMSprop optimizer."""
    config = RMSpropConfig(
        type="rmsprop",
        learning_rate=0.001,
        rmsprop_alpha=0.99,
        rmsprop_eps=1e-8,
        weight_decay=0.0,
        schedule=ConstantScheduleConfig(type="constant"),
    )

    network = nn.Sequential(nn.Linear(10, 5))
    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())

    assert isinstance(optimizer, torch.optim.RMSprop)
    assert optimizer.param_groups[0]["lr"] == 0.001
    assert optimizer.param_groups[0]["alpha"] == 0.99
    assert scheduler is None


def test_build_with_constant_schedule():
    """OptimizerFactory.build returns (optimizer, None) for constant schedule."""
    network = nn.Linear(10, 5)
    config = AdamConfig(
        type="adam",
        learning_rate=0.001,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.0,
        schedule=ConstantScheduleConfig(type="constant"),
    )

    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())

    assert isinstance(optimizer, torch.optim.Adam)
    assert scheduler is None


def test_build_with_step_decay_schedule():
    """OptimizerFactory.build returns (optimizer, StepLR) for step_decay."""
    network = nn.Linear(10, 5)
    config = AdamConfig(
        type="adam",
        learning_rate=0.001,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.0,
        schedule=StepDecayScheduleConfig(type="step_decay", step_size=100, gamma=0.1),
    )

    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())

    assert isinstance(optimizer, torch.optim.Adam)
    assert isinstance(scheduler, StepLR)
    assert scheduler.step_size == 100
    assert scheduler.gamma == 0.1


def test_build_with_cosine_schedule():
    """OptimizerFactory.build returns (optimizer, CosineAnnealingLR) for cosine."""
    network = nn.Linear(10, 5)
    config = AdamConfig(
        type="adam",
        learning_rate=0.001,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.0,
        schedule=CosineScheduleConfig(type="cosine", t_max=1000, eta_min=0.00001),
    )

    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())

    assert isinstance(optimizer, torch.optim.Adam)
    assert isinstance(scheduler, CosineAnnealingLR)
    assert scheduler.T_max == 1000
    assert scheduler.eta_min == 0.00001


def test_build_with_exponential_schedule():
    """OptimizerFactory.build returns (optimizer, ExponentialLR) for exponential."""
    network = nn.Linear(10, 5)
    config = AdamConfig(
        type="adam",
        learning_rate=0.001,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.0,
        schedule=ExponentialScheduleConfig(type="exponential", gamma=0.9999),
    )

    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())

    assert isinstance(optimizer, torch.optim.Adam)
    assert isinstance(scheduler, ExponentialLR)
    assert scheduler.gamma == 0.9999


def test_cosine_schedule_holds_eta_min_after_t_max():
    """A cosine schedule is one descent: past t_max it stays at eta_min instead of climbing back."""
    network = nn.Linear(10, 5)
    config = SGDConfig(
        type="sgd",
        learning_rate=1.0,
        sgd_momentum=0.0,
        sgd_nesterov=False,
        weight_decay=0.0,
        schedule=CosineScheduleConfig(type="cosine", t_max=4, eta_min=0.01),
    )
    optimizer, scheduler = OptimizerFactory.build(config, network.parameters())
    rates = []
    for _ in range(12):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert rates[:3] == sorted(rates[:3], reverse=True) and rates[2] > 0.01
    assert rates[3:] == [0.01] * 9
