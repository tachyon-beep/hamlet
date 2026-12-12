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

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.manual_episode import walk_to_positions
from tests.test_townlet.regressions.fixtures.training_parent import ParentFixture, make_configured_parent
from townlet.config.exploration_policy import ExplorationRuntime
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.training.state import BatchedAgentState
from townlet.universe.compiled import CompiledUniverse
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


def include_end_lane_action(pack: Path, level: str, *other_levels: str) -> None:
    """Declare the energy-depletion action and enable it on the test's levels."""
    path = pack / "actions.yaml"
    actions = yaml.safe_load(path.read_text())
    source = yaml.safe_load((EPISODE_LANE_CONFIG / "actions.yaml").read_text())
    actions["actions"]["custom_actions"].append(
        next(action for action in source["actions"]["custom_actions"] if action["name"] == "END_LANE")
    )
    path.write_text(yaml.safe_dump(actions, sort_keys=False))
    for name in (level, *other_levels):
        curriculum_path = pack / "levels" / name / "curriculum.yaml"
        curriculum = yaml.safe_load(curriculum_path.read_text())
        curriculum["curriculum"]["enabled_actions"]["custom"].append("END_LANE")
        curriculum_path.write_text(yaml.safe_dump(curriculum, sort_keys=False))


def copy_authored_config(destination: Path, *, lifespan: int, num_agents: int) -> Path:
    """Copy the whole authored pack and declare test-specific training controls."""
    shutil.copytree(EPISODE_LANE_CONFIG, destination)
    level = destination / "levels" / LEVEL_NAME
    documents = read_level_documents(level)
    documents["run"]["identity"]["worlds"] = num_agents
    documents["curriculum"]["episode"]["time_limit"] = lifespan
    write_level_documents(level, documents)
    return destination


def compile_authored_environment(config_dir: Path, *, num_agents: int) -> VectorizedHamletEnv:
    """Compile supported YAML without cache or runtime state injection."""
    universe = UniverseCompiler().compile(config_dir, use_cache=False)
    ids = tuple(f"authored-lane-{i}" for i in range(num_agents))
    return VectorizedHamletEnv.from_universe(
        universe,
        num_agents=num_agents,
        level_name=LEVEL_NAME,
        device=torch.device("cpu"),
        world_roster=WorldRosterDeclaration(ids),
        training_seed=universe.get_level(LEVEL_NAME).run.identity.seed,
        lane_world_ids=ids,
    )


def build_authored_parent(config_dir: Path, worlds: tuple[str, ...], *, level_name: str = LEVEL_NAME) -> ParentFixture:
    """Use selected authored learner, service policy, and replay cadence throughout."""
    compiled = UniverseCompiler().compile(config_dir, use_cache=False)
    return build_compiled_parent(compiled, worlds, level_name=level_name)


def build_compiled_parent(
    compiled: CompiledUniverse, worlds: tuple[str, ...], *, level_name: str, world_roster: WorldRosterDeclaration | None = None
) -> ParentFixture:
    """Construct the authored learner of one level from the exact compiled or cache-loaded artifact."""
    name = level_name
    level = compiled.get_level(name)
    learner = level.learner
    return make_configured_parent(
        compiled,
        worlds,
        compiled.exploration_policy_for_level(name),
        train_frequency=learner.update.train_frequency,
        batch_size=learner.replay.batch_size,
        sequence_length=learner.update.sequence_length or 1,
        max_grad_norm=learner.update.max_grad_norm,
        max_episodes=level.run.identity.episodes,
        horizon=level.curriculum.curriculum.episode.time_limit,
        min_transitions=learner.replay.min_size,
        level_name=name,
        world_roster=world_roster,
    )


def start_pack_parent(source: Path, destination: Path, level: str, worlds: tuple[str, ...]) -> ParentFixture:
    """Start the copied pack with one population member per declared world."""
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".compiled"))
    path = destination / "levels" / level / "run.yaml"
    data = yaml.safe_load(path.read_text())
    data["run"]["identity"]["worlds"] = len(worlds)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    parent = build_authored_parent(destination, worlds, level_name=level)
    parent.enter()
    return parent


def step_named_actions(parent: ParentFixture, actions: tuple[str, ...]) -> BatchedAgentState:
    with controlled_action_schedule(parent.runtime, parent.env, (actions,)):
        return parent.population.step_population(parent.env)


def walk_training_lanes(parent: ParentFixture, targets: torch.Tensor) -> None:
    def step(actions):
        return step_named_actions(parent, tuple(parent.env.action_space.get_action_by_id(i).name for i in actions.tolist()))

    walk_to_positions(parent.env, step, targets)


def resumed_scheduled_parents(tmp_path: Path) -> tuple[ParentFixture, ParentFixture]:
    """Resume an independently constructed learner after three real optimizer updates."""
    pack = copy_authored_config(tmp_path / "scheduled", lifespan=5, num_agents=1)
    level = pack / "levels/L0_test/learner.yaml"
    config = yaml.safe_load(level.read_text())
    config["learner"]["update"]["train_frequency"] = 1
    config["learner"]["replay"].update(batch_size=1, min_size=1)
    config["learner"]["optimizer"]["schedule"] = dict(type="step_decay", step_size=2, gamma=0.5)
    level.write_text(yaml.safe_dump(config, sort_keys=False))
    worlds = ("learner",)
    source = build_authored_parent(pack, worlds)
    source.enter()
    with controlled_action_schedule(source.runtime, source.env, (("WAIT",),) * 3):
        for _ in range(3):
            source.population.step_population(source.env)
    source.complete()
    target = build_authored_parent(pack, worlds)
    assert target.population.training_step_counter == 0
    target.restore_completed(source.completed_transport())
    return source, target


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

    def select(
        q_values: torch.Tensor, agent_states: BatchedAgentState, action_masks: torch.Tensor | None, *, draws: torch.Tensor
    ) -> torch.Tensor:
        select_real(q_values, agent_states, action_masks, draws=draws)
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

    def step(actions: torch.Tensor, *, vector_step):
        previous = env.dones.clone()
        result = original_step(actions, vector_step=vector_step)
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
