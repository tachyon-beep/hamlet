"""Exercise the inventory authored in the smoke pack via ordinary object dispatch."""

import pytest
import torch


def test_get_action_picks_up_item(object_env):
    env = object_env()
    manager = env.item_manager
    (item,) = manager.items_at(0, env.positions[0])
    assert env.item_handler.execute("GET", world=0, current_tick=1)
    assert manager.collections.get(0, "bag", 0, owner=None) is item
    assert not manager.is_placed(item)
    assert manager.collections.counts("bag", None, owner_group=None).tolist() == [1, 0]


def test_get_action_fails_when_inventory_full(object_env):
    env = object_env()
    manager = env.item_manager
    for _ in range(3):
        assert manager.spawn_item(0, "apple", (0, 0), 1) is not None
        assert env.item_handler.execute("GET", world=0, current_tick=1)
    assert manager.collections.count(0, "bag", None, owner=None) == 3
    before = manager.items_at(0, env.positions[0])
    assert len(before) == 1
    assert not env.item_handler.execute("GET", world=0, current_tick=1)
    assert manager.items_at(0, env.positions[0]) == before


def test_get_action_fails_when_no_item_at_position(object_env):
    env = object_env()
    env.positions[0, :] = 2
    assert not env.item_handler.execute("GET", world=0, current_tick=2)
    assert env.item_manager.collections.count(0, "bag", None, owner=None) == 0


def test_use_slot_action_succeeds_when_slot_occupied(object_env):
    env = object_env()
    assert env.item_handler.execute("GET", world=0, current_tick=2)
    energy = env.vfs_registry.get("energy", reader="engine")
    before = torch.full_like(energy, 0.2)
    env.vfs_registry.set("energy", before, writer="engine")
    assert env.item_handler.execute("USE_SLOT_0", world=0, current_tick=3)
    torch.testing.assert_close(env.vfs_registry.get("energy", reader="engine"), before + torch.tensor([0.3, 0.0]))


@pytest.mark.parametrize("name", ["USE_SLOT_0", "DROP_SLOT_0"])
def test_empty_slot_action_refuses_without_writes(object_env, name):
    env = object_env()
    before = env.vfs_registry.agent_state().clone()
    assert not env.item_handler.execute(name, world=0, current_tick=1)
    assert torch.equal(env.vfs_registry.agent_state(), before)
    assert not env.get_action_masks()[:, env.action_ids[name]].any()


def test_drop_slot_action_removes_reference_and_places_at_current_position(object_env):
    env = object_env()
    (item,) = env.item_manager.items_in_world(0)
    assert env.item_handler.execute("GET", world=0, current_tick=1)
    env.positions[0, :] = 2
    assert env.item_handler.execute("DROP_SLOT_0", world=0, current_tick=2)
    assert env.item_manager.collections.items(0, "bag", owner=None) == ()
    assert env.item_manager.items_at(0, env.positions[0]) == [item]
    assert tuple(item.position) == (2, 2)
