"""Two-row/two-episode config witness for static observation and engine-only state."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.regressions.fixtures.episode_lanes import build_compiled_parent, step_named_actions
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

PACK = Path("configs/static_epistemic_access")
LEVEL = "L0_simple"


def _rows(env, observation):
    layout = env.token_spec.compact_layout().get_type("variable_element")
    assert layout is not None
    return observation[:, layout.start : layout.start + layout.capacity * layout.compact_row_width].reshape(
        env.num_agents, layout.capacity, layout.compact_row_width
    ), layout.dynamic_features.index("value_0")


@pytest.mark.parametrize("cached", [False, True])
def test_witness_public_observation_hidden_named_reward_and_immutable_state(tmp_path, cached):
    pack = tmp_path / "two-worlds"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels" / LEVEL / "run.yaml"
    training = yaml.safe_load(path.read_text())
    training["run"]["identity"]["worlds"] = 2
    path.write_text(yaml.safe_dump(training, sort_keys=False))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    if cached:
        artifact = tmp_path / "world.msgpack"
        universe.save_to_cache(artifact)
        universe = CompiledUniverse.load_from_cache(artifact)
    parent = build_compiled_parent(universe, ("first", "second"), level_name=LEVEL)
    env = parent.env
    bindings = env.token_spec.get_type("variable_element").slot_bindings
    # Every exposed variable publishes, in declaration order: the pack's four meters, then the
    # one exposed non-meter; the unexposed variables publish nothing.
    assert [binding.filler_ref for binding in bindings] == ["energy", "health", "money", "sustenance", "public_state"]
    public = next(binding.slot_index for binding in bindings if binding.filler_ref == "public_state")
    assert [(term.kind, getattr(term, "terminal", None), term.value) for term in universe.get_level(LEVEL).drive.extrinsic] == [
        ("step", None, "0.0 + 0.5 * hidden_score"),
        ("terminal", "energy_lethal_min", "0.0"),
        ("terminal", "health_lethal_min", "0.0"),
        ("terminal", "sustenance_lethal_min", "0.0"),
    ]
    for episode in range(2):
        parent.enter(batch=episode)
        observations = parent.record.observation
        rows, value_lane = _rows(env, observations)
        assert torch.all(rows[:, public, 0] == 1)
        assert torch.all(rows[:, public, value_lane] == 0)
        with pytest.raises(PermissionError, match="hidden_score"):
            env.vfs_registry.get("hidden_score", reader="agent")
        assert torch.all(env.vfs_registry.get("readable_unexposed", reader="agent") == 7)
        with pytest.raises(PermissionError, match="immutable_scale"):
            env.vfs_registry.set_engine_value("immutable_scale", torch.tensor(0.5))
        state = step_named_actions(parent, ("ADVANCE", "WAIT"))
        assert not state.dones.any()
        assert torch.equal(env.vfs_registry.get("hidden_score", reader="engine"), torch.tensor([3.0, 2.0]))
        assert torch.equal(state.info["reward_components"]["extrinsic"], torch.tensor([1.5, 1.0]))
        rows, value_lane = _rows(env, state.observations)
        assert torch.equal(rows[:, public, value_lane], torch.tensor([0.25, 0.0]))
        state = step_named_actions(parent, ("WAIT", "ADVANCE"))
        assert not state.dones.any()
        assert torch.equal(state.info["reward_components"]["extrinsic"], torch.tensor([1.5, 1.5]))
        assert env.vfs_registry.get("immutable_scale", reader="engine").tolist() == [0.5, 0.5]  # one row per world
        assert torch.all(env.vfs_registry.get("readable_unexposed", reader="engine") == 7)
        parent.complete()


def test_exposure_contradiction_refuses_at_declared_source(tmp_path):
    pack = tmp_path / "invalid"
    shutil.copytree(PACK, pack)
    path = pack / "groups.yaml"
    payload = yaml.safe_load(path.read_text())
    next(d for d in agent_members(payload) if d["id"] == "public_state")["readable_by"] = ["engine"]
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(str(path) in issue.location and "exposure requires read" in issue.message for issue in caught.value.issues)
