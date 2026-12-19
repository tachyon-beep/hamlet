"""Policy-only edits must refuse exact resume and serving before weights change."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members, group
from tests.test_townlet.integration.test_live_inference_checkpoint_identity import (
    LEVEL,
    SOURCE_PACK,
    _copy_pack,
    _make_server,
    _q_state_snapshot,
    _write_checkpoint,
)
from townlet.demo.runner import DemoRunner
from townlet.universe.compiled import CompiledUniverse

TOKEN_BRAIN = SOURCE_PACK.parents[1] / "benchmarks/l2_token_regression/brain_templates/token_feedforward_mean.yaml"


def _policy_pack(tmp_path: Path, name: str, architecture: str) -> Path:
    pack = _copy_pack(tmp_path, name)
    groups = yaml.safe_load((pack / "groups.yaml").read_text())
    agent_members(groups).append({"id": "bag", "type": "collection", "capacity": 1, "holds": ["policy_cell"]})
    members = []
    members.append(
        {
            "id": "policy_charge",
            "type": "scalar",
            "lifetime": "episode",
            "expression": None,
            "bounds": None,
            "initial_value": 2.0,
            "exposed_to": [],
            "readable_by": ["engine", "agent"],
            "writable_by": ["engine"],
        }
    )
    members.append(
        {
            "id": "public_charge",
            "type": "scalar",
            "lifetime": "episode",
            "expression": None,
            "semantic_type": "custom",
            "bounds": None,
            "initial_value": 3.0,
            "exposed_to": ["agent"],
            "readable_by": ["engine", "agent"],
            "writable_by": ["engine"],
            "normalization": {"kind": "minmax", "min": 0.0, "max": 20.0, "clip": True},
        }
    )
    items_path = pack / "items.yaml"
    items = yaml.safe_load(items_path.read_text())
    items["items"].update(max_items_in_world=2, arena_capacity=3, actions=[], projection=None)
    groups["groups"]["groups"].append(group("policy_cell", "item", members, capacity=3, identity="interchangeable"))
    items["items"]["item_types"] = [
        {
            "id": "policy_cell",
            "name": "Policy cell",
            "icon": "P",
            "description": "Permission identity fixture",
            "duration": None,
            "cooldown": None,
            "programs": {},
        }
    ]
    items_path.write_text(yaml.safe_dump(items, sort_keys=False))
    (pack / "groups.yaml").write_text(yaml.safe_dump(groups, sort_keys=False))
    if architecture == "token_set":
        shutil.copyfile(TOKEN_BRAIN, pack / "brain.yaml")
    return pack


def _policy_edit(pack: Path, target: str, permission: str) -> None:
    path = pack / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    name = {"public": "deficit_energy", "hidden": "position", "item": "policy_charge", "public_item": "public_charge"}[target]
    declaration = next(member for row in groups["groups"]["groups"] for member in row["members"] if member["id"] == name)
    if permission == "writer":
        declaration["writable_by"] = []
    else:
        declaration["readable_by"] = ["engine"]
    path.write_text(yaml.safe_dump(groups, sort_keys=False))


@pytest.mark.asyncio
@pytest.mark.parametrize("architecture", ["feedforward", "token_set"])
@pytest.mark.parametrize(
    "target,permission",
    [("public", "writer"), ("hidden", "reader"), ("hidden", "writer"), ("item", "reader"), ("item", "writer"), ("public_item", "writer")],
)
async def test_policy_only_change_refuses_serving_and_resume_before_weight_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
    target: str,
    permission: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    base_pack = _policy_pack(tmp_path, "base", architecture)
    changed_pack = _policy_pack(tmp_path, "changed", architecture)
    _policy_edit(changed_pack, target, permission)
    checkpoint_dir = tmp_path / "checkpoints"
    base = _make_server(base_pack, checkpoint_dir)
    _write_checkpoint(checkpoint_dir, base)
    changed = _make_server(changed_pack, checkpoint_dir)
    before = _q_state_snapshot(changed)
    old_level = base.compiled_universe.get_level(LEVEL)
    new_level = changed.compiled_universe.get_level(LEVEL)
    assert old_level.variable_schema_hash != new_level.variable_schema_hash
    assert old_level.vfs_hash != new_level.vfs_hash
    assert old_level.token_type_schema_hash == new_level.token_type_schema_hash
    assert old_level.layout_hash == new_level.layout_hash
    assert old_level.token_spec.total_dims == new_level.token_spec.total_dims

    with pytest.raises(ValueError, match="vfs_hash mismatch"):
        await changed._check_and_load_checkpoint()
    assert all(torch.equal(before[k], changed.population.q_network.state_dict()[k]) for k in before)
    assert changed.current_checkpoint_path is None

    # Check the training receiver's own weights immediately around its real restore.
    with DemoRunner(changed_pack, tmp_path / "training.db", checkpoint_dir, level_name=LEVEL) as runner:
        load = runner.load_checkpoint
        attempted = []

        def check_load():
            weights = {key: tensor.clone() for key, tensor in runner.population.q_network.state_dict().items()}
            try:
                return load()
            finally:
                attempted.append(True)
                assert all(torch.equal(value, runner.population.q_network.state_dict()[key]) for key, value in weights.items())

        monkeypatch.setattr(runner, "load_checkpoint", check_load)
        with pytest.raises(ValueError, match="vfs_hash mismatch"):
            runner.run()
        assert attempted == [True] and runner.current_episode == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("architecture", ["feedforward", "token_set"])
async def test_equivalent_role_order_reloads_and_serves_the_same_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    architecture: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    base_pack = _policy_pack(tmp_path, "base", architecture)
    reordered_pack = _policy_pack(tmp_path, "reordered", architecture)
    path = reordered_pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    for row in data["groups"]["groups"]:
        for member in row["members"]:
            if member["type"] != "collection":
                member["readable_by"].reverse()
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    checkpoint_dir = tmp_path / "checkpoints"
    base = _make_server(base_pack, checkpoint_dir)
    _write_checkpoint(checkpoint_dir, base)
    reordered = _make_server(reordered_pack, checkpoint_dir)
    assert base.compiled_universe.get_level(LEVEL).variable_schema_hash == reordered.compiled_universe.get_level(LEVEL).variable_schema_hash
    # Coherence accepts an exact MessagePack-style reconstruction as well.
    artifact = tmp_path / "reordered.msgpack"
    reordered.compiled_universe.save_to_cache(artifact)
    rebuilt = CompiledUniverse.load_from_cache(artifact)
    assert rebuilt.get_level(LEVEL).vfs_hash == base.compiled_universe.get_level(LEVEL).vfs_hash
    before = _q_state_snapshot(reordered)
    assert await reordered._check_and_load_checkpoint()
    assert any(not torch.equal(before[k], reordered.population.q_network.state_dict()[k]) for k in before)
