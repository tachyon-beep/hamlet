"""S1: a world's interactions and shaping reward follow its own executed action, never a peer's."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from townlet.universe.compiler import UniverseCompiler


@pytest.fixture(scope="module")
def authored_pack(tmp_path_factory):
    pack = tmp_path_factory.mktemp("world_local_affordance_history") / "pack"
    shutil.copytree(Path("configs/aspatial_test"), pack, ignore=shutil.ignore_patterns(".compiled"))

    def edit(relative_path, field, change):
        path = pack / relative_path
        document = yaml.safe_load(path.read_text())
        change(document[field])
        path.write_text(yaml.safe_dump(document, sort_keys=False))

    edit(
        "levels/L0/drive.yaml",
        "drive",
        lambda config: config["shaping"].append(
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "completed_bed",
                "kind": "step",
                "when": 'completed("Bed")',
                "value": "0.25",
            }
        ),
    )
    edit_meter_variable(pack, "money", initial_value=1.0)

    def price_bed(config):
        # A price of 0.25 money: a ``requires`` conjunct and a leading on_start command.
        bed = config["affordances"][0]
        assert bed["name"] == "Bed" and bed["requires"] == "true"
        bed["requires"] = "money >= 0.25"
        bed["interactions"]["on_start"].insert(0, {"modify": "money", "value": "money - 0.25"})

    edit("levels/L0/affordances.yaml", "affordances", price_bed)
    return pack


@pytest.fixture(scope="module")
def universe(authored_pack):
    return UniverseCompiler().compile(authored_pack, use_cache=False)


def _actions(env, *action_names):
    return torch.tensor([env.action_ids[name] for name in action_names], dtype=torch.long)


def _advance(env, step, *action_names):
    return step(_actions(env, *action_names))


def test_peer_first_interaction_does_not_define_waiting_world_history(universe):
    control, control_step = start_vector_action_episode(universe, level="L0", worlds=("changed", "same"))
    treated, treated_step = start_vector_action_episode(universe, level="L0", worlds=("changed", "same"))
    _advance(control, control_step, "WAIT", "WAIT")
    result = _advance(treated, treated_step, "INTERACT", "WAIT")
    assert result.info["successful_interactions"] == {0: "Bed"}
    assert result.info["reward_components"]["shaping"].tolist() == [0.25, 0.0]


def test_waiting_world_history_and_reward_are_independent_of_peer_interact(universe):
    solo, solo_step = start_vector_action_episode(universe, level="L0", worlds=("same",))
    control, control_step = start_vector_action_episode(universe, level="L0", worlds=("changed", "same"))
    treated, treated_step = start_vector_action_episode(universe, level="L0", worlds=("changed", "same"))
    # Four paid interactions, separated by WAIT. The fifth attempt cannot pay.
    timeline = (
        ("INTERACT", "WAIT", "Bed", 1, 0.25),
        ("INTERACT", "WAIT", "Bed", 2, 0.25),
        ("WAIT", "INTERACT", None, 0, 0.0),
        ("INTERACT", "WAIT", "Bed", 1, 0.25),
        ("INTERACT", "WAIT", "Bed", 2, 0.25),
        ("INTERACT", "INTERACT", None, 0, 0.0),
        ("WAIT", "WAIT", None, 0, 0.0),
    )
    for local_action, changed_action, last_affordance, _streak, shaping in timeline:
        solo_result = _advance(solo, solo_step, local_action)
        control_result = _advance(control, control_step, "WAIT", local_action)
        treated_result = _advance(treated, treated_step, changed_action, local_action)
        assert control_result.info["successful_interactions"].get(1) == treated_result.info["successful_interactions"].get(1)
        if changed_action == "INTERACT":
            assert treated_result.info["successful_interactions"][0] == "Bed"
        assert (
            control_result.info["reward_components"]["shaping"][1].item() == treated_result.info["reward_components"]["shaping"][1].item()
        )
        for result, row in ((solo_result, 0), (control_result, 1), (treated_result, 1)):
            assert result.info["successful_interactions"].get(row) == last_affordance
            assert result.info["active_on_entry"][row].item()
            assert result.info["reward_components"]["shaping"][row].item() == pytest.approx(shaping)
        assert torch.equal(control.vfs_registry.agent_state()[1], treated.vfs_registry.agent_state()[1])


def test_terminal_causing_interaction_records_and_freezes_its_world(authored_pack, tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(authored_pack, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels/L0/affordances.yaml"
    document = yaml.safe_load(path.read_text())
    document["affordances"]["affordances"][0]["interactions"]["on_start"].append({"modify": "health", "value": "health - 1.0"})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_vector_action_episode(universe, level="L0", worlds=("finish", "keep-going"))
    terminal = _advance(env, step, "INTERACT", "WAIT")
    assert terminal.info["active_on_entry"].tolist() == [True, True]
    assert terminal.info["newly_terminal"].tolist() == [True, False]
    assert terminal.info["successful_interactions"] == {0: "Bed"}
    for action in ("WAIT", "INTERACT"):
        result = _advance(env, step, action, "WAIT")
        assert result.info["active_on_entry"].tolist() == [False, True]
        assert result.info["newly_terminal"].tolist() == [False, False]
        assert result.info["successful_interactions"] == {}
        assert result.info["reward_components"]["shaping"].tolist() == [0.0, 0.0]
