"""Compiled authored lanes with controlled selection and real brain forwards."""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from tests.test_townlet.regressions.fixtures.training_parent import ParentFixture, make_configured_parent
from townlet.config.exploration_policy import ExplorationRuntime
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.training.state import BatchedAgentState
from townlet.universe.compiler import UniverseCompiler

EPISODE_LANE_CONFIG = Path(__file__).resolve().parents[4] / "configs/test/episode_lanes"
LEVEL_NAME = "L0_test"
UNEQUAL_ENDINGS = (
    ("WAIT", "WAIT"),
    ("END_LANE", "WAIT"),
    ("WAIT", "WAIT"),
    ("WAIT", "WAIT"),
    ("WAIT", "END_LANE"),
)


def copy_authored_config(destination: Path, *, lifespan: int, num_agents: int) -> Path:
    """Copy the whole authored pack and declare test-specific training controls."""
    shutil.copytree(EPISODE_LANE_CONFIG, destination)
    training_path = destination / "levels" / LEVEL_NAME / "training.yaml"
    payload = yaml.safe_load(training_path.read_text())
    payload["training"]["population"]["size"] = num_agents
    payload["training"]["training_loop"]["max_steps_per_episode"] = lifespan
    training_path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return destination


def compile_authored_environment(config_dir: Path, *, num_agents: int) -> VectorizedHamletEnv:
    """Compile supported YAML without cache or runtime state injection."""
    universe = UniverseCompiler().compile(config_dir, primary_level=LEVEL_NAME, use_cache=False)
    ids = tuple(f"authored-lane-{i}" for i in range(num_agents))
    return universe.create_environment(
        num_agents=num_agents,
        level_name=LEVEL_NAME,
        device=torch.device("cpu"),
        world_roster=WorldRosterDeclaration(ids),
        training_seed=universe.get_level(LEVEL_NAME).training.seed,
        lane_world_ids=ids,
    )


def build_authored_parent(config_dir: Path, worlds: tuple[str, ...], *, level_name: str = LEVEL_NAME) -> ParentFixture:
    """Use selected authored learner, service policy, and replay cadence throughout."""
    compiled = UniverseCompiler().compile(config_dir, primary_level=level_name, use_cache=False)
    effective = compiled.effective_run
    training = effective.training
    loop = training.training_loop
    return make_configured_parent(
        compiled,
        worlds,
        effective.exploration,
        train_frequency=loop.train_frequency,
        batch_size=training.replay_buffer.batch_size,
        sequence_length=loop.sequence_length,
        max_grad_norm=loop.max_grad_norm,
        max_episodes=loop.max_episodes,
        horizon=loop.max_steps_per_episode,
        min_transitions=training.replay_buffer.min_size,
    )


def action_ids(env: VectorizedHamletEnv, names: Sequence[str]) -> torch.Tensor:
    """Resolve names from the compiled action space, never fixed numeric IDs."""
    return torch.tensor([env.action_ids[name] for name in names], dtype=torch.long, device=env.device)


@dataclass
class SelectionWitness:
    """Actual eligible provider outputs and full-world authored action schedules."""

    q_values: list[torch.Tensor] = field(default_factory=list)
    actions: list[torch.Tensor] = field(default_factory=list)


@contextmanager
def controlled_action_schedule(
    exploration: ExplorationRuntime, env: VectorizedHamletEnv, schedule: Sequence[Sequence[str]]
) -> Iterator[SelectionWitness]:
    """Control only selection; population still calls the real network/exploration."""
    witness = SelectionWitness()
    stream = iter(schedule)

    select_real = exploration.select_actions

    def select(q_values: torch.Tensor, agent_states: BatchedAgentState, action_masks: torch.Tensor | None) -> torch.Tensor:
        select_real(q_values, agent_states, action_masks)
        eligible = torch.nonzero(~env.dones, as_tuple=False).flatten()
        count = eligible.numel()
        assert q_values.shape == (count, env.action_dim)
        assert torch.isfinite(q_values).all()
        assert agent_states.observations.shape[0] == count
        actions = action_ids(env, next(stream))
        assert actions.shape == (env.num_agents,)
        selected = actions[eligible]
        assert selected.shape == (count,)
        assert action_masks is not None
        assert action_masks.shape == (count, env.action_dim)
        assert action_masks[torch.arange(count, device=env.device), selected].all()
        witness.q_values.append(q_values.detach().clone())
        witness.actions.append(actions.clone())
        return selected

    with patch.object(exploration, "select_actions", side_effect=select):
        yield witness


@dataclass
class LaneTick:
    """Independent pre/post sticky-done evidence and actual published readings."""

    active_before: torch.Tensor
    new_done: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    info: dict
    world_tick: int


@contextmanager
def observe_environment_steps(env: VectorizedHamletEnv) -> Iterator[list[LaneTick]]:
    """Collect owned readings without replacing environment transition execution."""
    ticks: list[LaneTick] = []
    original_step = env.step

    def step(actions: torch.Tensor, depletion_multiplier: float, *, vector_step):
        previous = env.dones.clone()
        result = original_step(actions, depletion_multiplier, vector_step=vector_step)
        _, rewards, dones, info = result
        snapshot = {
            key: {name: value.clone() for name, value in item.items()} if isinstance(item, dict) else item.clone()
            for key, item in info.items()
            if isinstance(item, torch.Tensor) or key == "reward_components"
        }
        ticks.append(LaneTick(~previous, ~previous & dones, actions.clone(), rewards.clone(), dones.clone(), snapshot, env.global_tick))
        return result

    with patch.object(env, "step", side_effect=step):
        yield ticks
