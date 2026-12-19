"""Exercise the reference packs through legal actions in unmodified declared worlds."""

from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.config_builder import copy_config_pack
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler

REFERENCE = Path(__file__).resolve().parents[3] / "configs/reference"


def episode(pack: Path):
    compiled = UniverseCompiler().compile(pack, write_cache=False)
    worlds = compiled.get_level("L0").run.identity.world_roster.world_ids
    env, step = start_vector_action_episode(compiled, level="L0", worlds=worlds)

    def play(*names):
        action_ids = torch.tensor([env.action_ids[name] for name in names])
        assert env.get_action_masks()[torch.arange(len(worlds)), action_ids].all(), names
        return step(action_ids)

    return env, play


def allowed(env, name):
    return bool(env.get_action_masks()[0, env.action_ids[name]])


def values(env, *names):
    return [env.vfs_registry.get(name, reader="engine").item() for name in names]


def test_lunchbox_eats_one_serving_and_times_out_without_removing_the_box():
    env, play = episode(REFERENCE / "lunchbox")
    eat = "ITEM_INVENTORY_LUNCHBOX_EAT"
    assert not allowed(env, eat)
    play("GET")
    inventory = env.item_manager.collections
    box = inventory.get(0, "bag", 0, owner=None)
    row = box.vfs_index
    assert env.vfs_registry.read_item("lunchbox", "servings", row, reader="engine") == 1
    play(eat)
    assert env.vfs_registry.read_item("lunchbox", "servings", row, reader="engine") == 0
    assert values(env, "energy", "boost") == [1, 1]
    play(eat)  # The empty box cannot renew the three-tick effect.
    assert values(env, "energy", "boost") == [2, 1]
    play("WAIT")
    assert values(env, "energy", "boost") == [3, 0]
    assert inventory.get(0, "bag", 0, owner=None) == box
    play("DROP_SLOT_0")
    assert inventory.get(0, "bag", 0, owner=None) is None and not allowed(env, eat)
    play("GET")
    play(eat)
    assert values(env, "energy", "boost") == [3, 0]


@pytest.mark.parametrize(("waits", "energy"), [(1, [1, 2, 3]), (2, [1, 1, 1])])
def test_lunchbox_duration_is_set_at_the_eating_step(tmp_path, waits, energy):
    pack = copy_config_pack(REFERENCE / "lunchbox", tmp_path)
    meal = pack / "meal.yaml"
    meal.write_text(meal.read_text().replace("duration: 3", 'duration: "where(tick < 3, 3, 1)"'))
    env, play = episode(pack)
    play("GET")
    for _ in range(waits):
        play("WAIT")
    for action, expected in zip(("ITEM_INVENTORY_LUNCHBOX_EAT", "WAIT", "WAIT"), energy, strict=True):
        play(action)
        assert values(env, "energy") == [expected]


def test_workshop_harvest_cooldown_regrowth_and_wages_keep_separate_clocks():
    env, play = episode(REFERENCE / "workshop")
    assert not allowed(env, "BUY_BLANK")
    play("HARVEST")
    assert values(env, "branches", "wood", "coins") == [1, 1, 0]
    assert not allowed(env, "HARVEST")
    play("WAIT")
    assert values(env, "branches", "coins") == [2, 0]
    assert not allowed(env, "HARVEST")
    play("WAIT")
    assert allowed(env, "HARVEST") and allowed(env, "BUY_BLANK")
    assert values(env, "coins") == [2]
    play("HARVEST")
    play("WAIT")
    assert values(env, "branches", "wood", "coins") == [2, 2, 2]
    play("WAIT")
    assert values(env, "coins") == [4]


def test_workshop_spends_two_ingredients_once_and_requires_a_key_to_open_the_door():
    env, play = episode(REFERENCE / "workshop")
    assert not allowed(env, "OPEN_DOOR")
    play("WAIT")
    play("WAIT")
    play("WAIT")
    play("BUY_BLANK")
    assert values(env, "coins", "blank") == [0, 1]
    assert not allowed(env, "BUY_BLANK") and not allowed(env, "CRAFT_KEY")
    play("HARVEST")
    assert not allowed(env, "OPEN_DOOR")
    play("CRAFT_KEY")
    assert values(env, "wood", "blank", "key") == [0, 0, 1]
    assert not allowed(env, "CRAFT_KEY")
    assert play("OPEN_DOOR").dones.item()
    assert values(env, "key", "door_open") == [0, 1]
    assert env.terminal_for_lane(0) == ("through_door", "success")


def test_solitaire_planet_yields_and_builds_are_local_to_each_of_four_galaxies():
    env, play = episode(REFERENCE / "orbital_foundry")
    assert not allowed(env, "SMELT") and not allowed(env, "BUILD")
    play("RIGHT", "WAIT", "WAIT", "WAIT")
    play("INTERACT", "INTERACT", "INTERACT", "INTERACT")
    assert env.vfs_registry.get("minerals", reader="engine").tolist() == [4, 2, 2, 2]
    play("SMELT", "WAIT", "WAIT", "WAIT")
    assert not allowed(env, "BUILD")
    play("SMELT", "WAIT", "WAIT", "WAIT")
    assert env.vfs_registry.get("minerals", reader="engine").tolist() == [0, 2, 2, 2]
    assert env.vfs_registry.get("alloys", reader="engine").tolist() == [2, 0, 0, 0]
    assert env.vfs_registry.get("galaxy_alloys", reader="engine").tolist() == [2, 0, 0, 0]
    result = play("BUILD", "WAIT", "WAIT", "WAIT")
    assert result.dones.tolist() == [True, False, False, False]
    assert env.terminal_for_lane(0) == ("dominance", "success")
    assert env.vfs_registry.get("alloys", reader="engine").tolist() == [0, 0, 0, 0]
    assert env.vfs_registry.get("influence", reader="engine").tolist() == [1, 0, 0, 0]
