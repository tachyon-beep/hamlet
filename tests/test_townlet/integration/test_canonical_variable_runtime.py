"""Canonical declarations drive state, named consumers and cache behavior."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import terminal_pay_terms
from tests.test_townlet.helpers.group_declarations import add_item
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from tests.test_townlet.regressions.fixtures.episode_lanes import build_compiled_parent, controlled_action_schedule
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

LEVEL = "L0_simple"


def _pack(tmp_path: Path, declarations: list[dict]) -> Path:
    pack = tmp_path / "world"
    shutil.copytree(Path("configs/simple"), pack)
    # These tests explicitly author a complete canonical catalog, independent of
    # whatever variables the demonstration happens to contain, beyond the meters its bars drive.
    payload = {
        "variables": {
            "version": "1.0",
            "traits": {},
            "declarations": declarations,
        }
    }
    if any(declaration["scope"] == "item" for declaration in declarations):
        add_item(pack, "default_item", ground=2, bag=0)
    payload = keep_pack_meters(pack, payload)
    (pack / "variables.yaml").unlink()
    (pack / "concepts").mkdir()
    (pack / "concepts/state.yml").write_text(yaml.safe_dump(payload, sort_keys=False))
    return pack


def _variable(identifier: str, *, scope: str = "global", lifetime: str = "episode", initial: float = 2.0) -> dict:
    return {
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "id": identifier,
        "scope": scope,
        "type": "scalar",
        "lifetime": lifetime,
        "expression": None,
        "bounds": None,
        "initial_value": initial,
        "exposed_to": [],
    }


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


@pytest.mark.parametrize("scope", ["global", "agent"])
@pytest.mark.parametrize("cached", [False, True])
def test_declared_mutation_and_named_reward_consume_the_same_state(tmp_path: Path, scope: str, cached: bool) -> None:
    score = _variable("score", scope=scope)
    if scope == "global":
        # Global state is updated by its supported derived-state evaluator;
        # per-agent action masks cannot target a scalar global write.
        score["expression"] = "3.0"
    pack = _pack(tmp_path, [score])
    actions_path = pack / "actions.yaml"
    actions = yaml.safe_load(actions_path.read_text())
    actions["actions"]["custom_actions"][0]["writes"] = [
        {
            "variable_id": "score",
            "expression": "1.0",
            "condition": None,
            "composition": "additive_delta",
            "phase": "after_completions",
            "priority": 0,
            "clamp": None,
            "telemetry_label": "advance_score",
        }
    ]
    if scope == "global":
        actions["actions"]["custom_actions"][0]["writes"] = []
    actions_path.write_text(yaml.safe_dump(actions, sort_keys=False))
    drive_path = pack / "levels" / LEVEL / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["extrinsic"] = [
        {"weight": "1.0", "eligibility": "continuing", "id": "score", "kind": "step", "when": "true", "value": "0.0 + 0.5 * score"}
    ]
    drive["drive"]["extrinsic"] += terminal_pay_terms(pack / "levels" / LEVEL)
    drive["drive"]["shaping"] = []
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    universe = _compile(pack)
    if cached:
        artifact = tmp_path / "world.msgpack"
        universe.save_to_cache(artifact)
        universe = CompiledUniverse.load_from_cache(artifact)
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("variable-0", "variable-1"))
    result = step("WAIT")
    rewards, dones, info = result.rewards, result.dones, result.info
    assert not dones.any()
    assert torch.all(env.vfs_registry.get("score", reader="engine") == 3.0)
    assert torch.allclose(rewards, torch.full((2,), 1.5))
    assert torch.allclose(info["reward_components"]["extrinsic"], rewards.double())


@pytest.mark.parametrize("cached", [False, True])
def test_lifetime_and_derived_state_do_not_depend_on_transport(tmp_path: Path, cached: bool, monkeypatch) -> None:
    derived = _variable("derived", initial=4.0)
    derived["expression"] = "tick + 4.0"
    declarations = [
        _variable("per_tick", lifetime="tick", initial=1.0),
        _variable("per_episode", lifetime="episode", initial=2.0),
        _variable("persistent", lifetime="persistent", initial=3.0),
        derived,
    ]
    pack = _pack(tmp_path, declarations)
    path = pack / "levels" / LEVEL / "run.yaml"
    training = yaml.safe_load(path.read_text())
    training["run"]["identity"]["worlds"] = 2
    path.write_text(yaml.safe_dump(training, sort_keys=False))
    universe = _compile(pack)
    if cached:
        universe = CompiledUniverse.from_dict(universe.to_dict())
    parent = build_compiled_parent(universe, ("variable-0", "variable-1"), level_name=LEVEL)
    parent.enter()
    env = parent.env
    reset_tick = env.vfs_registry.reset_tick_scoped
    inputs = []

    def write_before_tick_reset(draws, *, live):
        for identifier in ("per_tick", "per_episode", "persistent"):
            original = env.vfs_registry.get(identifier, reader="engine")
            env.vfs_registry.set_engine_value(identifier, torch.full_like(original, 9.0))
        inputs.append(env.global_tick)
        reset_tick(draws, live=live)

    def wait():
        with controlled_action_schedule(parent.runtime, env, [("WAIT", "WAIT")]):
            parent.population.step_population(env)

    with monkeypatch.context() as patch:
        patch.setattr(env.vfs_registry, "reset_tick_scoped", write_before_tick_reset)
        wait()
    assert len(inputs) == 1
    # Globals hold one row per world (S1); every row moves together here.
    assert env.vfs_registry.get("per_tick", reader="engine").tolist() == [1.0] * 2
    assert env.vfs_registry.get("per_episode", reader="engine").tolist() == [9.0] * 2
    assert env.vfs_registry.get("persistent", reader="engine").tolist() == [9.0] * 2
    assert env.vfs_registry.get("derived", reader="engine").tolist() == [5.0] * 2  # evaluated at the advanced clock: tick 1 + 4
    wait()
    assert env.vfs_registry.get("derived", reader="engine").tolist() == [6.0] * 2
    parent.complete()
    parent.enter(batch=1)
    assert env.vfs_registry.get("per_tick", reader="engine").tolist() == [1.0] * 2
    assert env.vfs_registry.get("per_episode", reader="engine").tolist() == [2.0] * 2
    assert env.vfs_registry.get("persistent", reader="engine").tolist() == [9.0] * 2
    assert env.vfs_registry.get("derived", reader="engine").tolist() == [4.0] * 2
