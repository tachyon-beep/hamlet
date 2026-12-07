"""DQN targets, losses and a single online optimizer update."""

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from townlet.agent.networks import QNetwork
from townlet.config.learner_config import DQNConfig, LossConfig
from townlet.training.q_targets import legal_td_target
from townlet.training.replay_contract import ReplayBatch


@dataclass(frozen=True, slots=True)
class DQNUpdate:
    errors: torch.Tensor
    td_mean: float
    loss: torch.Tensor
    q_mean: float
    parameter_updates: tuple[int, ...]


class DQNLearner:
    """Learns from an owned replay batch, independent of population and world clocks."""

    def __init__(
        self,
        *,
        algorithm: DQNConfig,
        loss: LossConfig,
        max_grad_norm: float,
        recurrent: bool,
        online: nn.Module,
        target: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> None:
        self.algorithm = algorithm
        self.loss = loss
        self.max_grad_norm = max_grad_norm
        self.recurrent = recurrent
        self.online = online
        self.target = target
        self.optimizer = optimizer
        self.device = device

    def _loss_values(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = self.loss
        if loss.type == "huber":
            return F.huber_loss(predictions, targets, reduction="none", delta=loss.huber_delta)
        if loss.type == "smooth_l1":
            return F.smooth_l1_loss(predictions, targets, reduction="none")
        return F.mse_loss(predictions, targets, reduction="none")

    def sync_target(self, *, updates: int) -> None:
        if updates % self.algorithm.target_sync_updates == 0:
            self.target.load_state_dict(self.online.state_dict())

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

    def _recurrent_predictions(self, batch: ReplayBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate only real prefixes; each bootstrap branches to its exact stored successor."""
        online = cast(QNetwork, self.online)
        target = cast(QNetwork, self.target)
        predictions = torch.zeros_like(batch.rewards)
        targets = torch.zeros_like(batch.rewards)
        real = torch.arange(batch.observations.shape[1], device=self.device)[None, :] < batch.lengths[:, None]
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
                values, online_hidden = online(observation, online_hidden)
                current_predictions.append(values[:, 0].gather(1, batch.actions[rows, t, None]).squeeze(-1))
                with torch.no_grad():
                    _, target_hidden = target(observation, target_hidden)
                    successor = batch.next_observations[rows, t : t + 1]
                    target_next, _ = target(successor, target_hidden)
                    current_targets.append(
                        legal_td_target(
                            batch.rewards[rows, t],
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
        return predictions, targets, real

    def update(self, batch: ReplayBatch, *, parameter_updates: tuple[int, ...]) -> DQNUpdate:
        if self.recurrent:
            predictions, targets, real = self._recurrent_predictions(batch)
            selected = batch.loss_mask
            losses = self._loss_values(predictions[selected], targets[selected])
            # Each selected step owns one cell, so the per-unit sum is a plain reduction: deterministic on every
            # device, unlike an atomic scatter-add.
            step_losses = torch.zeros(selected.shape, dtype=torch.float64, device=self.device)
            step_losses[selected] = losses.double()
            unit_losses = step_losses.sum(dim=1) / selected.sum(dim=1)
        else:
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
                    batch.rewards,
                    batch.dones,
                    online_next,
                    target_next,
                    batch.next_action_masks,
                    gamma=self.algorithm.gamma,
                    double_dqn=self.algorithm.double,
                )
            real = torch.ones_like(batch.dones, dtype=torch.bool)
            unit_losses = self._loss_values(predictions, targets)
        loss = (unit_losses * batch.weights.detach()).mean()
        # Promote each operand before subtraction, then select/reduce unweighted real rows.
        errors = torch.zeros_like(batch.rewards, dtype=torch.float64)
        errors[real] = predictions[real].detach().double() - targets[real].double()
        td_mean = errors[real].abs().mean().item()
        q_mean = predictions[real].detach().double().mean().item()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=self.max_grad_norm, error_if_nonfinite=True)
        parameters = (parameter for group in self.optimizer.param_groups for parameter in group["params"])
        next_parameter_updates = tuple(
            count + int(parameter.grad is not None) for count, parameter in zip(parameter_updates, parameters, strict=True)
        )
        self.optimizer.step()
        return DQNUpdate(errors, td_mean, loss.detach(), q_mean, next_parameter_updates)
