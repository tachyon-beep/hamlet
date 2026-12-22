"""Drive all four replay types through one scripted history and record what they draw.

``replay_trace.json`` beside this file holds the recording made before examples carried a collection stage.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import random
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from tests.test_townlet.regressions.bac.test_learning_path import _pack, _run
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.prioritized_replay_buffer import PrioritizedReplayBuffer
from townlet.training.replay_buffer import ReplayBuffer
from townlet.training.replay_contract import (
    AnchorTransitionPriority,
    FlatReplayRequest,
    PrioritizedReplayPolicy,
    SequentialPrioritizedReplayPolicy,
    SequentialReplayRequest,
    SequentialUniformReplayPolicy,
    UniformReplayPolicy,
    WindowMeanPriority,
)
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer

RECORDING = Path(__file__).with_name("replay_trace.json")
CPU = torch.device("cpu")
ACTIONS = 3
WITHOUT, WITH = "successive_without_replacement", "independent_with_replacement"

# name -> replay type, sampling mode, sequence mode, retention, objective
BUFFERS: dict[str, tuple[str, str | None, str | None, str | None, str | None]] = {
    "uniform": ("uniform", None, None, None, None),
    "prioritized_without_replacement": ("prioritized", WITHOUT, None, None, None),
    "prioritized_with_replacement": ("prioritized", WITH, None, None, None),
    "sequential_uniform_full": ("sequential_uniform", None, "fixed_full", "whole_episode", "window_mean"),
    "sequential_uniform_prefix": ("sequential_uniform", None, "adaptive_prefix", "transition_tail", "anchor_transition"),
    "sequential_prioritized_full": ("sequential_prioritized", WITH, "fixed_full", "transition_tail", "window_mean"),
    "sequential_prioritized_prefix": ("sequential_prioritized", WITHOUT, "adaptive_prefix", "whole_episode", "anchor_transition"),
}


def new_buffer(name: str, *, capacity: int = 24) -> Any:
    kind, sampling, mode, retention, objective = BUFFERS[name]
    if kind == "uniform":
        return ReplayBuffer(capacity, CPU)
    rng = np.random.Generator(np.random.PCG64(11))
    if kind == "prioritized":
        return PrioritizedReplayBuffer(capacity, 0.6, 0.4, True, CPU, sampling_mode=str(sampling), rng=rng)
    policy = sequence_policy(name)
    if isinstance(policy, SequentialUniformReplayPolicy):
        return SequentialReplayBuffer.for_replay(capacity, CPU, options=policy, action_dim=ACTIONS, legality_mode="captured")
    return SequentialReplayBuffer.for_prioritized_replay(
        capacity,
        CPU,
        options=policy,
        action_dim=ACTIONS,
        legality_mode="captured",
        alpha=0.6,
        beta=0.4,
        beta_annealing=True,
        beta_episode_horizon=20,
        completed_episodes=0,
        rng=rng,
        origin="authored",
    )


def sequence_policy(name: str) -> Any:
    kind, sampling, mode, retention, objective = BUFFERS[name]
    if kind == "sequential_uniform":
        return SequentialUniformReplayPolicy(type=kind, sequence_mode=mode, retention_mode=retention, sequence_objective=objective)
    priority = AnchorTransitionPriority(type="anchor_transition")
    if objective == "window_mean":
        priority = WindowMeanPriority(type="window_mean", priority_reduction="max_abs")
    return SequentialPrioritizedReplayPolicy(
        type=kind, sampling_mode=sampling, sequence_mode=mode, retention_mode=retention, sequence_objective=priority
    )


def new_request(name: str, *, batch: int = 4, minimum: int = 5, length: int = 3) -> Any:
    kind, sampling, *_ = BUFFERS[name]
    if kind == "uniform":
        return FlatReplayRequest(batch, minimum, UniformReplayPolicy(type="uniform"))
    if kind == "prioritized":
        return FlatReplayRequest(batch, minimum, PrioritizedReplayPolicy(type="prioritized", sampling_mode=sampling))
    return SequentialReplayRequest(batch, minimum, length, sequence_policy(name))


def rows(start: int, count: int) -> dict[str, torch.Tensor]:
    """An unfinished run of transitions whose reward names the row."""
    marks = torch.arange(start, start + count, dtype=torch.float32)
    return {
        "observations": torch.stack((marks, -marks), dim=1),
        "actions": torch.arange(start, start + count) % ACTIONS,
        "rewards": marks,
        "next_observations": torch.stack((marks + 1, -marks - 1), dim=1),
        "dones": torch.zeros(count, dtype=torch.bool),
    }


def add_rows(name: str, buffer: Any, start: int, count: int, **stage: int) -> None:
    """Admit one episode of ``count`` rows, or the same rows as one flat batch."""
    data, masks = rows(start, count), torch.ones(count, ACTIONS, dtype=torch.bool)
    if name.startswith("sequential"):
        buffer.store_captured_episode(data, next_action_masks=masks, legality_recorded=torch.ones(count, dtype=torch.bool), **stage)
    else:
        buffer.push_recorded(**data, next_action_masks=masks, **stage)


def learn_from(name: str, buffer: Any, batch: Any) -> None:
    """Give prioritized replay the kind of error update a learner would."""
    errors = batch.rewards.double() * 0.25 + 0.5
    if name.startswith("sequential_prioritized"):
        buffer.update_priorities(batch.unit_ids, errors, loss_mask=batch.loss_mask)
    elif name.startswith("prioritized"):
        buffer.update_unit_priorities(batch.unit_ids.numpy().copy(), errors)


def digest(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value)).hexdigest()


def generators(name: str, buffer: Any) -> str:
    """Every generator a draw can move: Python's, Torch's and the buffer's own."""
    kind = BUFFERS[name][0]
    owned = None
    if kind == "prioritized":
        owned = buffer._sampler.rng.bit_generator.state
    elif kind == "sequential_prioritized":
        owned = buffer._priority.rng.bit_generator.state
    return digest(json.dumps([random.getstate(), torch.get_rng_state().tolist(), owned], default=str))


def draw(name: str, buffer: Any, request: Any) -> tuple[Any, dict[str, Any]]:
    batch = buffer.sample_batch(request, lineage=None)
    receipt = batch.sampling
    return batch, {
        "indices": receipt.indices.tolist(),
        "units": batch.unit_ids.tolist(),
        "rewards": batch.rewards.tolist(),
        "population": receipt.population_size,
        "weights": receipt.weights.tolist(),
        "probabilities": receipt.conditional_draw_probabilities.tolist(),
        "generators": generators(name, buffer),
    }


def buffer_trace(name: str, **stage: int) -> list[dict[str, Any]]:
    """Fill, wrap and learn from a small buffer."""
    random.seed(5)
    torch.manual_seed(5)
    buffer, request, start, trace = new_buffer(name), new_request(name), 0, []
    for count in (2, 4, 5, 3, 6, 1, 7, 4, 5):
        add_rows(name, buffer, start, count, **stage)
        start += count
        if not buffer.readiness(request).ready:
            continue
        for _ in range(2):
            batch, record = draw(name, buffer, request)
            learn_from(name, buffer, batch)
            trace.append(record)
    return trace


LEARNERS = {
    "uniform": ("feedforward", False),
    "prioritized": ("feedforward", True),
    "sequential_uniform": ("recurrent", False),
    "sequential_prioritized": ("recurrent", True),
}


def scaled(learner: dict[str, Any]) -> None:
    learner["reward_transform"] = {"type": "running_scale", "min_scale": 0.01}


def learner_run(name: str, root: Path) -> tuple[list[dict[str, Any]], Any]:
    """Train the real runner and record each update's draw, with the runner for its final state."""
    family, prioritized = LEARNERS[name]
    pack = _pack(root / "pack", family, training=scaled, worlds=2, episodes=8, capacity=48, prioritized=prioritized)
    updates: list[dict[str, Any]] = []
    with _recording(updates):
        runner = _run(pack, root / "work")
    return updates, runner


def _recording(updates: list[dict[str, Any]]) -> Any:
    original: Callable[..., None] = VectorizedPopulation._update

    def observed(population: VectorizedPopulation, batch: Any) -> None:
        original(population, batch)
        updates.append({"units": batch.unit_ids.tolist(), "td_error": population.last_td_error})

    return patch.object(VectorizedPopulation, "_update", observed)


def weights(runner: Any) -> Iterator[float]:
    for value in runner.population.q_network.state_dict().values():
        yield float(value.double().square().sum())
