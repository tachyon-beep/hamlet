"""Movement and membership are independent authored decisions."""

import pytest


@pytest.mark.parametrize("leave_placed", [True, False])
def test_two_policies_share_the_same_commands_and_identities(object_env, catalog_data, leave_placed):
    if leave_placed:
        apple = next(it for it in catalog_data["item_types"] if it["id"] == "apple")
        for name, op in [("take", "attach"), ("release", "place")]:
            apple["programs"][name] = [cmd for cmd in apple["programs"][name] if op not in cmd]
    env = object_env(catalog=catalog_data)
    manager = env.item_manager
    store = manager.collections
    (item,) = manager.items_in_world(0)
    assert env.item_handler.execute("GET", world=0, current_tick=0)
    assert manager.is_placed(item) == leave_placed
    assert store.contains(0, "bag", item, owner=None)
    assert not env.item_handler.execute("GET", world=0, current_tick=1)
    assert store.count(0, "bag", None, owner=None) == 1
    assert manager.items_in_world(0) == [item]
    env.positions[0, :] = 1
    assert env.item_handler.execute("DROP_SLOT_0", world=0, current_tick=2)
    assert not store.contains(0, "bag", item, owner=None)
    assert manager.is_placed(item)
    assert tuple(item.position) == ((0, 0) if leave_placed else (1, 1))


def test_an_agent_cannot_pick_up_another_worlds_item(object_env):
    env = object_env()
    (first,) = env.item_manager.items_in_world(0)
    (second,) = env.item_manager.items_in_world(1)
    assert not env.item_manager.collections.add(1, "bag", first, owner=None, slot=None)
    assert env.item_handler.execute("GET", world=1, current_tick=3)
    assert env.item_manager.collections.get(1, "bag", 0, owner=None) is second
    assert env.item_manager.is_placed(first)
