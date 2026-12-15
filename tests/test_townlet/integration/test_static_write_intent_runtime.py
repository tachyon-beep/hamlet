"""Transition commit preflights selected writes without rewriting read-only snapshots."""

import shutil

import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, step_named_actions
from townlet.vfs.transition_schedule import VTCTransitionState


def _declaration(identifier, scope, lifetime, writers):
    return dict(
        id=identifier,
        scope=scope,
        lifetime=lifetime,
        type="scalar",
        expression=None,
        semantic_type="custom",
        bounds=None,
        initial_value=3.0,
        readable_by=["engine"],
        writable_by=writers,
        exposed_to=[],
    )


def _parent(tmp_path, declarations):
    pack = tmp_path / "pack"
    shutil.copytree("configs/simple", pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "variables.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["variables"]["declarations"].extend(declarations)
    path.write_text(yaml.safe_dump(payload))
    path = pack / "levels" / "L0_simple" / "run.yaml"
    training = yaml.safe_load(path.read_text())
    training["run"]["identity"]["worlds"] = 2
    path.write_text(yaml.safe_dump(training))
    return build_authored_parent(pack, ("writer-a", "writer-b"), level_name="L0_simple")


@pytest.fixture
def env(tmp_path):
    parent = _parent(tmp_path, [_declaration("allowed", "agent", "episode", ["engine"]), _declaration("literal", "agent", "episode", [])])
    parent.enter()
    return parent.env


def test_denied_transition_target_prevents_all_bar_vfs_done_mutation(env):
    energy = env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]]
    before = energy.clone()
    state = VTCTransitionState(
        vfs_state={"allowed": torch.tensor([8.0, 8.0]), "literal": torch.tensor([3.0, 3.0]), "energy": torch.tensor([0.0, 0.0])},
        written_targets=frozenset({"allowed", "literal", "energy"}),
    )
    with pytest.raises(PermissionError, match="literal"):
        env._commit_vtc_transition_state(state)
    assert torch.equal(energy, before)
    assert not env.dones.any()
    assert torch.equal(env.vfs_registry.get("allowed", reader="engine"), torch.tensor([3.0, 3.0]))


def test_unused_immutable_snapshot_is_not_written(env):
    state = VTCTransitionState(
        vfs_state={"allowed": torch.tensor([8.0, 8.0]), "literal": torch.tensor([3.0, 3.0]), "energy": torch.tensor([0.0, 0.0])},
        written_targets=frozenset({"allowed", "energy"}),
    )
    env._commit_vtc_transition_state(state)
    assert torch.equal(env.vfs_registry.get("allowed", reader="engine"), torch.tensor([8.0, 8.0]))
    assert torch.equal(env.vfs_registry.get("literal", reader="engine"), torch.tensor([3.0, 3.0]))
    assert torch.all(env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]] == 0.0)
    assert not env.dones.any()  # Transition writes no longer own the terminal decision.


def test_immutable_global_agent_literals_survive_wait_and_reset_lifecycle(tmp_path):
    literals = [
        _declaration(f"literal_{scope}_{lifetime}", scope, lifetime, [])
        for scope in ("global", "agent")
        for lifetime in ("tick", "episode", "persistent")
    ]
    parent = _parent(tmp_path, literals)
    for batch in range(2):
        parent.enter(batch=batch)
        step_named_actions(parent, ("WAIT", "WAIT"))
        for declaration in literals:
            assert torch.all(parent.env.vfs_registry.get(declaration["id"], reader="engine") == 3.0)
        parent.complete()
