"""DQN targets, losses and a single online optimizer update."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from townlet.agent.networks import QNetwork
from townlet.config.learner_config import DQNConfig, LossConfig
from townlet.config.reward_transform_config import RewardTransformConfig
from townlet.training.q_targets import RewardScale, legal_td_target, target_rewards
from townlet.training.replay_contract import ReplayBatch
from townlet.training.telemetry import LEARNER_UPDATE_FIELDS


@dataclass(frozen=True, slots=True)
class DQNUpdate:
    """One optimizer update. ``stats`` is a float64 device vector named by ``stat_fields``."""

    errors: torch.Tensor
    td_mean: float
    loss: torch.Tensor
    stats: torch.Tensor
    stat_fields: tuple[str, ...]
    parameter_updates: tuple[int, ...]


class _StreamCapture:
    """Dueling value and centred-advantage outputs of the online forwards that predict Q."""

    def __init__(self, network: QNetwork) -> None:
        assert network.value_stream is not None and network.advantage_stream is not None
        self.active = False
        self.value_sum: torch.Tensor | None = None
        self.spread_sum: torch.Tensor | None = None
        self.rows = 0
        self._value: torch.Tensor | None = None
        network.value_stream.register_forward_hook(self._on_value)
        network.advantage_stream.register_forward_hook(self._on_advantage)

    @contextmanager
    def capturing(self) -> Iterator[None]:
        self.active = True
        try:
            yield
        finally:
            self.active = False
            self._value = None

    def reset(self) -> None:
        self.value_sum = self.spread_sum = None
        self.rows = 0

    def _on_value(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        if self.active:
            self._value = output.detach()

    def _on_advantage(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        if not self.active:
            return
        value = self._value
        assert value is not None
        advantage = output.detach().double()
        spread = (advantage - advantage.mean(dim=-1, keepdim=True)).abs().mean(dim=-1).sum()
        values = value.double().sum()
        if self.value_sum is None or self.spread_sum is None:
            self.value_sum, self.spread_sum = values, spread
        else:
            self.value_sum, self.spread_sum = self.value_sum + values, self.spread_sum + spread
        self.rows += value.numel()
        self._value = None


class DQNLearner:
    """Learns from an owned replay batch, independent of population and world clocks."""

    def __init__(
        self,
        *,
        algorithm: DQNConfig,
        reward_transform: RewardTransformConfig,
        loss: LossConfig,
        max_grad_norm: float,
        recurrent: bool,
        online: nn.Module,
        target: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> None:
        self.algorithm = algorithm
        self.reward_transform = reward_transform
        self.reward_scale = RewardScale.initial(reward_transform, updates=0)
        self.loss = loss
        self.max_grad_norm = max_grad_norm
        self.recurrent = recurrent
        self.online = online
        self.target = target
        self.optimizer = optimizer
        self.device = device
        groups = cast(QNetwork, online).telemetry_groups()
        self._parameters = tuple(parameter for group in optimizer.param_groups for parameter in group["params"])
        position = {id(parameter): index for index, parameter in enumerate(self._parameters)}
        self._group_names = tuple(name for name, _ in groups)
        self._group_rows = tuple(
            torch.tensor([position[id(parameter)] for parameter in members], dtype=torch.long, device=device) for _, members in groups
        )
        self._streams: _StreamCapture | None = None
        if cast(QNetwork, online).value_stream is not None:
            self._streams = _StreamCapture(cast(QNetwork, online))
        self.stat_fields = (
            *LEARNER_UPDATE_FIELDS,
            *(f"grad_norm/{name}" for name in self._group_names),
            *(f"weight_norm/{name}" for name in self._group_names),
            *(("stream/Value", "stream/Advantage_Spread") if self._streams is not None else ()),
        )

    def _loss_values(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = self.loss
        if loss.type == "huber":
            return F.huber_loss(predictions, targets, reduction="none", delta=loss.huber_delta)
        if loss.type == "smooth_l1":
            return F.smooth_l1_loss(predictions, targets, reduction="none")
        return F.mse_loss(predictions, targets, reduction="none")

    def restart_reward_scale(self, *, updates: int) -> None:
        """Forget the rewards sampled so far. The next update's own rewards start the new scale."""
        self.reward_scale = RewardScale.initial(self.reward_transform, updates=updates)

    def sync_target(self, *, updates: int) -> bool:
        if updates % self.algorithm.target_sync_updates != 0:
            return False
        self.target.load_state_dict(self.online.state_dict())
        return True

    def _recurrent_online_successors(self, online: QNetwork, observations: torch.Tensor, successors: torch.Tensor) -> torch.Tensor:
        """Select from one eval unroll over the stored prefixes and their exact successors."""
        trajectory = torch.cat((observations, successors[:, -1:]), dim=1)
        # A successor can share the main unroll when it is also the next observation.
        # Otherwise give it a batch row with the same real prefix and its own successor.
        lanes, steps = torch.nonzero((observations[:, 1:] != successors[:, :-1]).any(dim=-1), as_tuple=True)
        branches = trajectory[lanes]
        branch_rows = torch.arange(len(lanes), device=self.device)
        branches[branch_rows, steps + 1] = successors[lanes, steps]
        sequences = torch.cat((trajectory, branches), dim=0)
        online.eval()
        try:
            with torch.no_grad():
                values, _ = online(sequences, online.initial_hidden(len(sequences), self.device))
                result: torch.Tensor = values[: len(trajectory), 1:]
                result[lanes, steps] = values[len(trajectory) + branch_rows, steps + 1]
                return result
        finally:
            online.train()

    def _recurrent_predictions(self, batch: ReplayBatch, rewards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate real prefixes with the rewards already transformed for the entire optimizer batch.

        Each bootstrap branches to its exact stored successor. Replay retains the delivered rewards.
        """
        online = cast(QNetwork, self.online)
        target = cast(QNetwork, self.target)
        predictions = torch.zeros_like(batch.rewards)
        targets = torch.zeros_like(batch.rewards)
        for length in batch.lengths.unique().tolist():
            rows = torch.nonzero(batch.lengths == length, as_tuple=False).flatten()
            online_hidden = online.initial_hidden(len(rows), self.device)
            target_hidden = target.initial_hidden(len(rows), self.device)
            online_successors = None
            if self.algorithm.double:
                online_successors = self._recurrent_online_successors(
                    online, batch.observations[rows, :length], batch.next_observations[rows, :length]
                )
            current_predictions, current_targets = [], []
            for t in range(length):
                observation = batch.observations[rows, t : t + 1]
                with self._capturing():
                    values, online_hidden = online(observation, online_hidden)
                current_predictions.append(values[:, 0].gather(1, batch.actions[rows, t, None]).squeeze(-1))
                with torch.no_grad():
                    _, target_hidden = target(observation, target_hidden)
                    successor = batch.next_observations[rows, t : t + 1]
                    target_next, _ = target(successor, target_hidden)
                    current_targets.append(
                        legal_td_target(
                            rewards[rows, t],
                            batch.dones[rows, t],
                            online_successors[:, t] if online_successors is not None else None,
                            target_next[:, 0],
                            batch.next_action_masks[rows, t],
                            gamma=self.algorithm.gamma,
                            double_dqn=self.algorithm.double,
                        )
                    )
            predictions[rows, :length] = torch.stack(current_predictions, dim=1)
            targets[rows, :length] = torch.stack(current_targets, dim=1)
        return predictions, targets

    @contextmanager
    def _capturing(self) -> Iterator[None]:
        if self._streams is None:
            yield
        else:
            with self._streams.capturing():
                yield

    def _group_norms(self, tensors: list[torch.Tensor | None]) -> torch.Tensor:
        """Each telemetry group's L2 norm over its parameters' tensors (a missing grad is zero)."""
        filled = [torch.zeros((), device=self.device) if tensor is None else tensor for tensor in tensors]
        squares = torch.stack(torch._foreach_norm(filled)).double().square()
        return torch.stack([squares[rows].sum() for rows in self._group_rows]).sqrt()

    def update(self, batch: ReplayBatch, *, parameter_updates: tuple[int, ...]) -> DQNUpdate:
        if self._streams is not None:
            self._streams.reset()
        if self.recurrent:
            real = torch.arange(batch.observations.shape[1], device=self.device)[None, :] < batch.lengths[:, None]
        else:
            real = torch.ones_like(batch.dones)
        rewards, next_scale = target_rewards(batch.rewards, real, policy=self.reward_transform, scale=self.reward_scale)
        if self.recurrent:
            predictions, targets = self._recurrent_predictions(batch, rewards)
            selected = batch.loss_mask
            losses = self._loss_values(predictions[selected], targets[selected])
            # Each selected step owns one cell, so the per-unit sum is a plain reduction: deterministic on every
            # device, unlike an atomic scatter-add.
            step_losses = torch.zeros(selected.shape, dtype=torch.float64, device=self.device)
            step_losses[selected] = losses.double()
            unit_losses = step_losses.sum(dim=1) / selected.sum(dim=1)
        else:
            with self._capturing():
                predictions = self.online(batch.observations).gather(1, batch.actions[:, None]).squeeze(-1)
            with torch.no_grad():
                online_next = None
                if self.algorithm.double:
                    # Action selection reads the policy as rollout does: no dropout mask.
                    self.online.eval()
                    try:
                        online_next = self.online(batch.next_observations)
                    finally:
                        self.online.train()
                target_next = self.target(batch.next_observations)
                targets = legal_td_target(
                    rewards,
                    batch.dones,
                    online_next,
                    target_next,
                    batch.next_action_masks,
                    gamma=self.algorithm.gamma,
                    double_dqn=self.algorithm.double,
                )
            unit_losses = self._loss_values(predictions, targets)
        loss = (unit_losses * batch.weights.detach()).mean()
        # Select the unweighted real rows once (each boolean-mask select is a device sync), promote each operand before
        # subtraction, then reduce the selected rows.
        real_predictions = predictions[real].detach().double()
        real_targets = targets[real].detach().double()
        real_errors = real_predictions - real_targets
        errors = torch.zeros_like(batch.rewards, dtype=torch.float64)
        errors[real] = real_errors
        td_mean = real_errors.abs().mean().item()
        with torch.no_grad():
            absolute = real_errors.abs()
            update_stats = [
                loss.detach().double(),
                absolute.mean(),
                absolute.max(),
                real_predictions.mean(),
                real_predictions.abs().max(),
                real_targets.mean(),
            ]
        self.optimizer.zero_grad()
        loss.backward()
        with torch.no_grad():
            grad_norms = self._group_norms([parameter.grad for parameter in self._parameters])
        total_norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=self.max_grad_norm, error_if_nonfinite=True)
        parameters = (parameter for group in self.optimizer.param_groups for parameter in group["params"])
        next_parameter_updates = tuple(
            count + int(parameter.grad is not None) for count, parameter in zip(parameter_updates, parameters, strict=True)
        )
        self.optimizer.step()
        self.reward_scale = next_scale
        with torch.no_grad():
            # clip_grad_norm_ multiplies by min(max_norm / (total_norm + 1e-6), 1): it shrinks exactly when that is below 1.
            coefficient = self.max_grad_norm / (total_norm.detach() + 1e-6)
            update_stats += [total_norm.detach().double(), (coefficient < 1.0).double()]
            parts = [torch.stack(update_stats), grad_norms, self._group_norms([parameter.detach() for parameter in self._parameters])]
            if self._streams is not None:
                assert self._streams.value_sum is not None and self._streams.spread_sum is not None
                parts.append(torch.stack((self._streams.value_sum, self._streams.spread_sum)) / self._streams.rows)
            stats = torch.cat(parts)
        return DQNUpdate(errors, td_mean, loss.detach(), stats, self.stat_fields, next_parameter_updates)
