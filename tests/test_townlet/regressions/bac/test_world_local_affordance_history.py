"""S1 affordance history follows the executed action of each world."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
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

    edit("stratum.yaml", "stratum", lambda config: config.update(temporal_support="enabled"))
    edit("levels/L0/curriculum.yaml", "curriculum", lambda config: config.update(active_temporal=True, day_length=24))
    edit(
        "levels/L0/drive.yaml",
        "drive",
        lambda config: config["shaping"].append(
            {
                "type": "timing_bonus",
                "weight": 0.25,
                "time_ranges": [{"start_hour": 0, "end_hour": 23, "affordance": "Bed", "multiplier": 1.0}],
            }
        ),
    )
    edit("levels/L0/bars.yaml", "bars", lambda config: next(m for m in config["meters"] if m["name"] == "money").update(initial=1.0))
    edit("levels/L0/affordances.yaml", "affordances", lambda config: config["affordances"][0].update(costs={"money": 0.25}))
    return pack


@pytest.fixture(scope="module")
def universe(authored_pack):
    return UniverseCompiler().compile(authored_pack, primary_level="L0", use_cache=False)


def _actions(env, *action_names):
    return torch.tensor([env.action_ids[name] for name in action_names], dtype=torch.long)


def _advance(env, step, *action_names):
    return step(_actions(env, *action_names))


def _history(env, row):
    return (
        env._last_affordances[row],
        {name: values[row].item() for name, values in env._affordance_streaks.items()},
        env._unique_affordances_count[row].item(),
        frozenset(env._affordances_seen[row]),
    )


def test_peer_first_interaction_does_not_define_waiting_world_history(universe):
    control, control_step = start_vector_action_episode(universe, level="L0", worlds=("changed", "same"))
    treated, treated_step = start_vector_action_episode(universe, level="L0", worlds=("changed", "same"))
    _advance(control, control_step, "WAIT", "WAIT")
    result = _advance(treated, treated_step, "INTERACT", "WAIT")
    assert result.info["successful_interactions"] == {0: "Bed"}
    assert _history(control, 1) == _history(treated, 1)


def test_waiting_world_history_and_reward_are_independent_of_peer_interact(universe):
    solo, solo_step = start_vector_action_episode(universe, level="L0", worlds=("same",))
    control, control_step = start_vector_action_episode(universe, level="L0", worlds=("changed", "same"))
    treated, treated_step = start_vector_action_episode(universe, level="L0", worlds=("changed", "same"))
    # Four paid interactions, separated by WAIT. The fifth attempt cannot pay.
    # A tick without a successful interaction breaks the streak.
    timeline = (
        ("INTERACT", "WAIT", "Bed", 1, 0.25),
        ("INTERACT", "WAIT", "Bed", 2, 0.25),
        ("WAIT", "INTERACT", None, 0, 0.0),
        ("INTERACT", "WAIT", "Bed", 1, 0.25),
        ("INTERACT", "WAIT", "Bed", 2, 0.25),
        ("INTERACT", "INTERACT", None, 0, 0.0),
        ("WAIT", "WAIT", None, 0, 0.0),
    )
    for local_action, changed_action, last_affordance, streak, shaping in timeline:
        solo_result = _advance(solo, solo_step, local_action)
        control_result = _advance(control, control_step, "WAIT", local_action)
        treated_result = _advance(treated, treated_step, changed_action, local_action)
        assert control_result.info["successful_interactions"].get(1) == treated_result.info["successful_interactions"].get(1)
        if changed_action == "INTERACT":
            assert treated_result.info["successful_interactions"][0] == "Bed"
        assert (_history(control, 1), control_result.info["reward_components"]["shaping"][1].item()) == (
            _history(treated, 1),
            treated_result.info["reward_components"]["shaping"][1].item(),
        )
        assert _history(control, 1) == _history(solo, 0)
        assert _history(solo, 0) == (last_affordance, {"Bed": streak}, 1, frozenset({"Bed"}))
        for result, row in ((solo_result, 0), (control_result, 1), (treated_result, 1)):
            assert result.info["successful_interactions"].get(row) == last_affordance
            assert result.info["active_on_entry"][row].item()
            assert result.info["reward_components"]["shaping"][row].item() == pytest.approx(shaping)
        assert torch.equal(control.meters[1], treated.meters[1])


def test_terminal_causing_interaction_records_and_freezes_its_world(authored_pack, tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(authored_pack, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels/L0/affordances.yaml"
    document = yaml.safe_load(path.read_text())
    document["affordances"]["affordances"][0]["interactions"]["on_start"].append({"modify": "bar.health", "value": "bar.health - 1.0"})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    universe = UniverseCompiler().compile(pack, primary_level="L0", use_cache=False)
    env, step = start_vector_action_episode(universe, level="L0", worlds=("finish", "keep-going"))
    terminal = _advance(env, step, "INTERACT", "WAIT")
    assert terminal.info["active_on_entry"].tolist() == [True, True]
    assert terminal.info["newly_terminal"].tolist() == [True, False]
    assert terminal.info["successful_interactions"] == {0: "Bed"}
    history = _history(env, 0)
    assert history == ("Bed", {"Bed": 1}, 1, frozenset({"Bed"}))
    for action in ("WAIT", "INTERACT"):
        result = _advance(env, step, action, "WAIT")
        assert result.info["active_on_entry"].tolist() == [False, True]
        assert result.info["newly_terminal"].tolist() == [False, False]
        assert result.info["successful_interactions"] == {}
        assert result.info["reward_components"]["shaping"].tolist() == [0.0, 0.0]
        assert _history(env, 0) == history
