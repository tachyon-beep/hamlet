"""
State representations for Townlet training.

Contains DTOs for cold path (config, checkpoints, telemetry) using Pydantic
for validation, and hot path (training loop) using PyTorch tensors.
"""

from __future__ import annotations

from typing import Any, TypedDict

import torch


# LOW-10: TypedDict for environment info dict structure
class EnvInfoDict(TypedDict, total=False):
    """
    Structure for environment info dict returned by step().

    TypedDict with total=False means all fields are optional.
    This documents expected fields without enforcing strict validation
    (since different environments may return different fields).

    Common fields:
        - terminal_reason: str - Why episode ended ("death", "timeout", "success")
        - affordance_visited: str - Last affordance interacted with
        - meter_levels: dict[str, float] - Final meter values at episode end
        - custom_metrics: dict[str, Any] - Environment-specific data
    """

    terminal_reason: str
    affordance_visited: str
    meter_levels: dict[str, float]
    custom_metrics: dict[str, Any]


class BatchedAgentState:
    """
    Hot path: Vectorized agent state for GPU training loops.

    All data is batched tensors (batch_size = num_agents).
    Optimized for GPU operations, minimal validation overhead.
    Use slots for memory efficiency.
    """

    __slots__ = [
        "observations",
        "actions",
        "rewards",
        "dones",
        "epsilons",
        "intrinsic_rewards",
        "survival_times",
        "device",
        "info",
    ]

    def __init__(
        self,
        observations: torch.Tensor,  # [batch, obs_dim]
        actions: torch.Tensor,  # [batch]
        rewards: torch.Tensor,  # [batch]
        dones: torch.Tensor,  # [batch] bool
        epsilons: torch.Tensor,  # [batch]
        intrinsic_rewards: torch.Tensor,  # [batch]
        survival_times: torch.Tensor,  # [batch]
        device: torch.device,
        info: dict | None = None,  # Environment info dict (see EnvInfoDict for structure)
    ):
        """
        Construct batched agent state.

        All tensors must be on the same device.
        No validation in __init__ for performance (hot path).

        LOW-10: info dict structure documented in EnvInfoDict TypedDict.
        HIGH-09: Removed curriculum_difficulties field (dead code - never populated).
        """
        self.observations = observations
        self.actions = actions
        self.rewards = rewards
        self.dones = dones
        self.epsilons = epsilons
        self.intrinsic_rewards = intrinsic_rewards
        self.survival_times = survival_times
        self.device = device
        self.info = info if info is not None else {}

    @property
    def batch_size(self) -> int:
        """Get batch size from observations shape."""
        return self.observations.shape[0]

    def to(self, device: torch.device) -> BatchedAgentState:
        """
        Move all tensors to specified device.

        Returns new BatchedAgentState (tensors are immutable after .to()).
        """
        return BatchedAgentState(
            observations=self.observations.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            dones=self.dones.to(device),
            epsilons=self.epsilons.to(device),
            intrinsic_rewards=self.intrinsic_rewards.to(device),
            survival_times=self.survival_times.to(device),
            device=device,
            info=self.info,  # CRIT-05: Preserve info dict on device transfer
        )

    # LOW-09: Deleted detach_cpu_summary() - dead code, never called in production
