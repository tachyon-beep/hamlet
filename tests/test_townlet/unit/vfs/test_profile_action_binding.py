"""A launch owns device literals and profile plans. Every tick reads live registry values."""

from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import copy_config_pack
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs import evaluator, profiles


def _launches(tmp_path: Path) -> tuple[CompiledUniverse, CompiledUniverse]:
    pack = copy_config_pack(Path("configs/static_epistemic_access"), tmp_path)
    agents = pack / "groups.yaml"
    groups = yaml.safe_load(agents.read_text())
    derived = next(member for member in agent_members(groups) if member["id"] == "scaled_public")
    derived["expression"] = "public_state + 17.125"
    agents.write_text(yaml.safe_dump(groups))

    world = pack / "variables.yaml"
    variables = yaml.safe_load(world.read_text())
    variables["variables"]["declarations"].extend(
        [
            {**derived, "id": "bonus", "expression": "tick + 17.125"},
            {**derived, "id": "sample", "expression": "uniform(0.0, 1.0) + 17.125"},
        ]
    )
    world.write_text(yaml.safe_dump(variables))

    actions = pack / "actions.yaml"
    commands = yaml.safe_load(actions.read_text())
    advance = next(action for action in commands["actions"]["custom_actions"] if action["name"] == "ADVANCE")
    score = next(write for write in advance["writes"] if write["variable_id"] == "hidden_score")
    score.update(expression="scaled_public + scaled_public + bonus", condition="scaled_public > 17.125")
    actions.write_text(yaml.safe_dump(commands))

    compiler = UniverseCompiler()
    fresh = compiler.compile(pack)
    return fresh, CompiledUniverse.load_from_cache(compiler.cache_artifact_path(pack, fresh.metadata.provenance_id))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")])],
)
def test_action_and_profile_literals_are_bound_before_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    snapshots = []
    for universe in _launches(tmp_path):
        env = create_world_environment(universe, level="L0_simple", worlds=("left", "right"), device=device)
        tensor = torch.tensor
        allocations = []

        def track_literal(data, *args, **kwargs):
            if isinstance(data, float) and data == 17.125:
                allocations.append(data)
            return tensor(data, *args, **kwargs)

        samples = []
        advance, wait = env.action_ids["ADVANCE"], env.action_ids["WAIT"]
        with monkeypatch.context() as patch:
            patch.setattr(torch, "tensor", track_literal)
            _, step = start_manual_episode(env)
            # The simultaneous score and public-state writes both read the entry state.
            for actions, scores in [
                ([advance, wait], [2.0, 2.0]),
                ([advance, advance], [56.375, 2.0]),
                ([wait, advance], [56.375, 57.375]),
            ]:
                step(tensor(actions, device=device))
                assert env.vfs_registry.get("hidden_score", reader="engine").tolist() == scores
                samples.append(env.vfs_registry.get("sample", reader="engine").clone())
        assert not torch.equal(samples[0], samples[1])
        snapshots.append(torch.stack(samples))
        assert allocations == []
    assert torch.equal(*snapshots)


def test_profiles_prepare_draws_and_bind_only_their_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, restored = _launches(tmp_path)
    env = create_world_environment(restored, level="L0_simple", worlds=("one",), device="cpu")
    checked = []
    scan = profiles.unserved_requirement
    placed = set()
    bind = evaluator.bind_reads

    def track_requirements(node, carried):
        checked.append(node)
        return scan(node, carried)

    def track_inputs(frame, symbols, values):
        placed.update(symbols)
        return bind(frame, symbols, values)

    monkeypatch.setattr(profiles, "unserved_requirement", track_requirements)
    monkeypatch.setattr(evaluator, "bind_reads", track_inputs)
    _, step = start_manual_episode(env)
    step(torch.tensor([env.action_ids["ADVANCE"]]))
    assert checked == []
    assert {"tick", "public_state"} <= placed
    assert "hidden_score" not in placed  # An action target outside both profile formulas.


def test_profile_writeback_reuses_compiled_bindings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, restored = _launches(tmp_path)
    env = create_world_environment(restored, level="L0_simple", worlds=("one",), device="cpu")
    scans = []

    class TrackedVariables(list):
        def __iter__(self):
            scans.append(len(self))
            return super().__iter__()

    for profile in (env.vfs_profiles.global_profile, env.vfs_profiles.agent_profile):
        monkeypatch.setattr(profile, "variables", TrackedVariables(profile.variables))
    _, step = start_manual_episode(env)
    step(torch.tensor([env.action_ids["ADVANCE"]]))
    assert env.vfs_registry.get("scaled_public", reader="engine").item() == 18.125
    assert env.vfs_registry.get("bonus", reader="engine").item() == 18.125
    assert scans == []
