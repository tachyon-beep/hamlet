"""Learner transforms apply to the reward term of every real sampled target."""

import math

import numpy as np
import pytest
import torch

from tests.test_townlet._fixtures.brain_configs import flat_brain
from townlet.agent.networks import QNetwork
from townlet.config.brain_config import LSTMConfig
from townlet.config.learner_config import DQNConfig, MSELossConfig
from townlet.config.reward_transform_config import ClipRewardConfig, NoRewardTransformConfig, RunningScaleConfig
from townlet.training.dqn_learner import DQNLearner
from townlet.training.q_targets import RewardScale, target_rewards
from townlet.training.replay_contract import ReplayBatch, SamplingReceipt


def _learner(policy, *, recurrent=False, double=True):
    brain = flat_brain(hidden=[4], activation="relu", dropout=0.0, layer_norm=False)
    if recurrent:
        brain.memory = LSTMConfig(type="lstm", hidden_size=4, num_layers=1, dropout=0.0)
    online = QNetwork(brain, obs_dim=2, action_dim=2, token_spec=None)
    target = QNetwork(brain, obs_dim=2, action_dim=2, token_spec=None)
    with torch.no_grad():
        for network in (online, target):
            for parameter in network.parameters():
                parameter.zero_()
        head = [layer for layer in target.modules() if isinstance(layer, torch.nn.Linear)][-1]
        head.bias.copy_(torch.tensor([4.0, 99.0]))  # Only the first action is legal.
    return DQNLearner(
        algorithm=DQNConfig(type="dqn", gamma=0.5, double=double, target_sync_updates=100),
        reward_transform=policy,
        loss=MSELossConfig(type="mse"),
        max_grad_norm=1.0,
        recurrent=recurrent,
        online=online,
        target=target.eval(),
        optimizer=torch.optim.SGD(online.parameters(), lr=0.0),  # Fixed predictions across updates.
        device=torch.device("cpu"),
    )


def _sample(rewards):
    values = torch.tensor(rewards, dtype=torch.float32)
    recurrent = values.ndim == 2
    real = torch.tensor([[True, True], [True, False]]) if recurrent else torch.tensor([True, True])
    dones = torch.tensor([[False, True], [False, False]]) if recurrent else torch.tensor([False, True])
    selected = torch.tensor([[False, True], [True, False]]) if recurrent else real
    observations = torch.zeros((*values.shape, 2))
    weights = torch.tensor([2.0, 0.5], dtype=torch.float64)
    return ReplayBatch(
        reward_layout=None,
        reward_evidence=None,
        observations=observations,
        next_observations=observations,
        rewards=values,
        actions=torch.zeros_like(values, dtype=torch.long),
        dones=dones,
        next_action_masks=torch.stack((real & ~dones, torch.zeros_like(real)), dim=-1),
        legality_recorded=real,
        loss_mask=selected,
        lengths=torch.tensor([2, 1] if recurrent else [1, 1]),
        unit_ids=torch.tensor([1, 2]),
        weights=weights,
        sampling=SamplingReceipt(
            indices=np.array([0, 1]),
            weights=weights.numpy(),
            conditional_draw_probabilities=np.array([0.2, 0.8]),
            objective_unit="anchor_transition" if recurrent else "transition",
            population_size=2,
            weight_rule="importance",
        ),
    )


def _update(learner, batch):
    return learner.update(batch, parameter_updates=tuple(0 for _ in learner.online.parameters()))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")])],
)
def test_disabled_is_bit_exact_and_zero_history_uses_float64_floor(device):
    rewards = torch.tensor([[0.0, -0.0], [0.0, float("nan")]], device=device)
    original = rewards.view(torch.int32).clone()
    real = torch.tensor([[True, True], [True, False]], device=device)
    unchanged, state = target_rewards(rewards, real, policy=NoRewardTransformConfig(type="none"), scale=None)
    assert torch.equal(unchanged.view(torch.int32), original) and state is None
    policy = RunningScaleConfig(type="running_scale", min_scale=1e-60)
    scaled, state = target_rewards(rewards, real, policy=policy, scale=RewardScale.initial(policy, updates=0))
    assert scaled.device == rewards.device and scaled.dtype == rewards.dtype
    assert torch.equal(scaled, torch.zeros_like(rewards))
    assert state == RewardScale(count=3, sum_squares=0.0, origin_updates=0)


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize(
    ("policy", "errors"),
    [
        (NoRewardTransformConfig(type="none"), [5.0, -1.0, -7.0]),
        (ClipRewardConfig(type="clip", min=-2.0, max=0.5), [0.0, -0.5, -2.5]),
        (RunningScaleConfig(type="running_scale", min_scale=0.01), [-0.6, -0.2, -3.0]),
    ],
)
def test_optimizer_transforms_only_real_rewards_once(policy, errors, recurrent, double):
    """Predictions are zero, bootstrap adds 2 except at the terminal, and both batches have RMS 5."""
    learner = _learner(policy, recurrent=recurrent, double=double)
    batch = _sample([[-7, 1], [5, float("nan")]] if recurrent else [-7, 1])
    delivered = batch.rewards.clone()
    result = _update(learner, batch)
    expected = [[errors[0], errors[1]], [errors[2], 0.0]] if recurrent else errors[:2]
    torch.testing.assert_close(result.errors, torch.tensor(expected, dtype=torch.float64), rtol=1e-6, atol=0)
    selected = errors[1:] if recurrent else errors[:2]
    assert result.loss.item() == pytest.approx((2 * selected[0] ** 2 + 0.5 * selected[1] ** 2) / 2)
    torch.testing.assert_close(batch.rewards, delivered, equal_nan=True, rtol=0, atol=0)
    assert not result.errors.requires_grad and all(parameter.grad is None for parameter in learner.target.parameters())


def test_running_scale_uses_all_previous_successful_updates():
    learner = _learner(RunningScaleConfig(type="running_scale", min_scale=0.01))
    _update(learner, _sample([-7, 1]))
    result = _update(learner, _sample([1, -1]))
    # Four samples have sum of squares 52.
    assert result.errors.tolist() == pytest.approx([-2 - 1 / math.sqrt(13), 1 / math.sqrt(13)])


def test_running_scale_floors_the_divisor_and_squares_in_double_precision():
    learner = _learner(RunningScaleConfig(type="running_scale", min_scale=4))
    assert _update(learner, _sample([0, 0])).errors.tolist() == [-2.0, 0.0]
    assert _update(learner, _sample([-1, 1])).errors.tolist() == [-1.75, -0.25]
    large = torch.finfo(torch.float32).max
    assert _update(learner, _sample([-large, large])).errors.tolist() == pytest.approx([math.sqrt(3) - 2, -math.sqrt(3)])


def test_failed_update_does_not_publish_running_scale():
    learner = _learner(RunningScaleConfig(type="running_scale", min_scale=0.01))

    def refuse(*_args):
        raise RuntimeError("optimizer failed")

    with learner.optimizer.register_step_pre_hook(refuse), pytest.raises(RuntimeError, match="optimizer failed"):
        _update(learner, _sample([-7, 1]))
    assert _update(learner, _sample([1, -1])).errors.tolist() == [-3.0, 1.0]


@pytest.mark.parametrize("policy", [ClipRewardConfig(type="clip", min=-1, max=1), RunningScaleConfig(type="running_scale", min_scale=0.01)])
def test_transform_cannot_hide_nonfinite_real_rewards(policy):
    learner = _learner(policy)
    batch = _sample([-7, 1])
    batch.rewards[0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        _update(learner, batch)
    assert _update(learner, _sample([1, -1])).errors.tolist() == [-3.0, 1.0]
