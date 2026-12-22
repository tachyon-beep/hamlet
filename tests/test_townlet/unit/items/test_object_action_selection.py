"""Object action candidates keep world and source order across batched predicate reads."""

import pytest
import torch
import yaml

from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import Evaluator


def _bind(env, *names):
    return env.item_handler.bind_actions(torch.tensor([env.action_ids[name] for name in names]), env.action_ids, env.dones)


def _observe_batches(monkeypatch, action):
    sizes = []
    evaluate = Evaluator.evaluate

    def record(self, node):
        if node is action.where.ast:
            sizes.append(self.frame.worlds)
        return evaluate(self, node)

    monkeypatch.setattr(Evaluator, "evaluate", record)
    return sizes


def test_one_membership_lookup_per_candidate_without_slot_rescans(object_env, monkeypatch):
    env = object_env()
    manager = env.item_manager
    store = manager.collections
    for w in range(2):
        (first,) = manager.items_in_world(w)
        assert store.add(w, "bag", first, slot=0, owner=None)
    second = manager.spawn_item(0, "apple", (0, 0), 0)
    third = manager.spawn_item(0, "apple", (0, 0), 0)
    assert second is not None and third is not None
    sizes = _observe_batches(monkeypatch, env.item_handler.actions["GET"])
    scans = []
    slot_of = store.slot_of

    def scan(*args, **kwargs):
        scans.append(args)
        return slot_of(*args, **kwargs)

    monkeypatch.setattr(store, "slot_of", scan)
    assert env._build_action_masks()[:, env.action_ids["GET"]].tolist() == [True, False]
    (selected,) = _bind(env, "GET", "GET")
    assert selected.world == 0 and selected.item is second
    assert env.item_handler.execute("GET", world=0, current_tick=0)
    assert store.get(0, "bag", 1, owner=None) is second
    assert sizes == [4, 4, 3]
    assert not scans


def test_filtered_counts_and_slot_order_follow_live_rows(object_env, catalog_data):
    use = next(a for a in catalog_data["actions"] if a["name"] == "USE_SLOT_0")
    use["source"]["slot"] = None
    use["where"] = "occupied(bag, 2) and count(bag, apple) == 1 and contains(bag, item)"
    env = object_env(catalog=catalog_data)
    manager = env.item_manager
    store = manager.collections
    (apple,) = manager.items_in_world(0)
    coin = manager.spawn_item(0, "coin", (0, 0), 0)
    assert coin is not None
    assert store.add(0, "bag", apple, slot=2, owner=None)
    assert store.add(0, "bag", coin, slot=1, owner=None)
    assert env._build_action_masks()[:, env.action_ids["USE_SLOT_0"]].tolist() == [True, False]
    selections = _bind(env, "USE_SLOT_0", "GET")
    assert [s.world for s in selections] == [0, 1]
    assert selections[0].item is coin
    assert store.remove(0, "bag", coin, owner=None)
    (selection,) = _bind(env, "USE_SLOT_0", "USE_SLOT_0")
    assert selection.item is apple


@pytest.mark.parametrize("denominator", ["count(bag) - 1", "item.condition - 100.0"])
def test_skip_poison_after_a_match_and_in_inactive_worlds(object_env, catalog_data, denominator):
    get = next(a for a in catalog_data["actions"] if a["name"] == "GET")
    get["where"] = f"not contains(bag, item) or 1.0 / ({denominator}) > 0.0"
    env = object_env(catalog=catalog_data)
    manager = env.item_manager
    (first,) = manager.items_in_world(0)
    later = manager.spawn_item(0, "apple", (0, 0), 0)
    assert later is not None
    assert manager.collections.add(0, "bag", later, slot=0, owner=None)
    (other,) = manager.items_in_world(1)
    assert manager.collections.add(1, "bag", other, slot=0, owner=None)
    env.dones[1] = True
    assert env._build_action_masks()[:, env.action_ids["GET"]].tolist() == [True, False]
    (selection,) = _bind(env, "GET", "GET")
    assert selection.item is first
    env.dones[1] = False
    for operation in (
        env._build_action_masks,
        lambda: _bind(env, "GET", "GET"),
        lambda: env.item_handler.execute("GET", world=1, current_tick=0),
    ):
        with pytest.raises(ExpressionDomainError) as error:
            operation()
        assert error.value.worlds == (1,)


def test_bad_index_in_a_candidate_batch_reports_its_original_world_and_source(object_env, catalog_data):
    get = next(a for a in catalog_data["actions"] if a["name"] == "GET")
    get["where"] = "gather(one_hot(0, 2), count(bag) + 1) > 0.0"
    env = object_env(catalog=catalog_data)
    manager = env.item_manager
    # The first two candidates inhabit world 0. The third row belongs to world 1.
    assert manager.spawn_item(0, "apple", (0, 0), 0) is not None
    (other,) = manager.items_in_world(1)
    assert manager.collections.add(1, "bag", other, slot=0, owner=None)
    with pytest.raises(ExpressionDomainError) as caught:
        env._build_action_masks()
    assert caught.value.worlds == (1,)
    message = str(caught.value)
    assert "world 1 index 2 into width 2" in message
    assert "items.yaml:" in message and ".where" in message and "gather" in message


def test_no_candidate_needs_no_predicate_evaluation(object_env, monkeypatch):
    env = object_env()
    sizes = _observe_batches(monkeypatch, env.item_handler.actions["GET"])
    env.positions[0, :] = 1
    env.dones[1] = True
    assert not env._build_action_masks()[:, env.action_ids["GET"]].any()
    assert _bind(env, "GET", "GET") == ()
    assert not env.item_handler.execute("GET", world=0, current_tick=0)
    assert not sizes


def test_one_static_count_across_actions_and_candidate_batches(object_env, catalog_data, monkeypatch):
    use = next(a for a in catalog_data["actions"] if a["name"] == "USE_SLOT_0")
    use["where"] = "count(bag) > 0 and contains(bag, item)"
    env = object_env(catalog=catalog_data)
    manager = env.item_manager
    store = manager.collections
    (first,) = manager.items_in_world(0)
    second = manager.spawn_item(0, "apple", (0, 0), 0)
    third = manager.spawn_item(0, "apple", (0, 0), 0)
    assert second is not None and third is not None
    assert store.add(0, "bag", first, slot=0, owner=None)
    assert store.add(0, "bag", second, slot=1, owner=None)
    monkeypatch.setattr("townlet.items.action_handlers._CANDIDATE_BATCH_SIZE", 2)
    sizes = _observe_batches(monkeypatch, env.item_handler.actions["GET"])
    counts = store.counts
    paths = []

    def count(path, group, *, owner_group):
        paths.append(path)
        return counts(path, group, owner_group=owner_group)

    monkeypatch.setattr(store, "counts", count)
    mask = env._build_action_masks()
    assert mask[:, env.action_ids["GET"]].tolist() == [True, True]
    assert mask[:, env.action_ids["USE_SLOT_0"]].tolist() == [True, False]
    assert sizes == [2, 2]
    assert paths == ["bag"]
    selections = _bind(env, "GET", "GET")
    assert selections[0].item is third and selections[1].world == 1
    assert sizes == [2, 2, 2, 2]
    assert paths == ["bag", "bag"]


def test_error_order_is_by_world_then_action_even_when_masks_batch_by_action(object_env, catalog_data):
    failure = "1.0 / (count(bag) - 1) > 0.0"
    get = next(a for a in catalog_data["actions"] if a["name"] == "GET")
    get["where"] = f"not contains(bag, item) or {failure}"
    use = next(a for a in catalog_data["actions"] if a["name"] == "USE_SLOT_0")
    use["where"] = failure
    env = object_env(catalog=catalog_data)
    manager = env.item_manager
    extra = manager.spawn_item(0, "apple", (1, 1), 0)
    assert extra is not None and manager.collections.add(0, "bag", extra, slot=0, owner=None)
    (other,) = manager.items_in_world(1)
    assert manager.collections.add(1, "bag", other, slot=0, owner=None)
    with pytest.raises(ExpressionDomainError, match="USE_SLOT_0") as failure_in_first_world:
        env._build_action_masks()
    assert failure_in_first_world.value.worlds == (0,)
    env.dones[0] = True
    with pytest.raises(ExpressionDomainError, match="GET") as failure_in_second_world:
        env._build_action_masks()
    assert failure_in_second_world.value.worlds == (1,)


@pytest.mark.parametrize("condition", ["item.condition > 0.0", "energy > 0.0", "tick < 5", "fraction(energy) > 0.0", "placed(item)"])
def test_dynamic_predicates_do_not_scan_slots_per_provider(object_env, catalog_data, monkeypatch, condition):
    get = next(a for a in catalog_data["actions"] if a["name"] == "GET")
    get["where"] = f"{condition} and not contains(bag, item)"
    env = object_env(catalog=catalog_data)
    manager = env.item_manager
    store = manager.collections
    for w in range(2):
        (first,) = manager.items_in_world(w)
        assert store.add(w, "bag", first, slot=0, owner=None)
        for index in (1, 2):
            other = manager.spawn_item(w, "coin", (0, 0), 0)
            assert other is not None and store.add(w, "bag", other, slot=index, owner=None)
    sizes = _observe_batches(monkeypatch, env.item_handler.actions["GET"])
    scans = []
    slot_of = store.slot_of

    def scan(*args, **kwargs):
        scans.append(args)
        return slot_of(*args, **kwargs)

    monkeypatch.setattr(store, "slot_of", scan)
    assert not env._build_action_masks()[:, env.action_ids["GET"]].any()
    assert _bind(env, "GET", "GET") == ()
    assert not env.item_handler.execute("GET", world=1, current_tick=0)
    assert not scans
    assert sizes == [6, 6, 3]


@pytest.mark.parametrize(
    "predicate, width",
    [
        ("gather(one_hot(count(bag), 8), 1) > 0.0", 8),
        ("argmax(energy, 2, 3, 4, 5, 6, 7, 8) == 0", 8),
        ("nearest(one_hot(0, 4), where(energy > 0.05, rows_x, columns_y)) == 1", 16),
    ],
)
def test_batch_limit_includes_nested_temporary_shapes(object_pack, object_env, catalog_data, monkeypatch, predicate, width):
    # Six candidates fit individually. Materializing all six vectors, stacked
    # arguments or broadcast matrices at once would exceed this small budget.
    monkeypatch.setattr("townlet.items.action_handlers._CANDIDATE_BATCH_ELEMENTS", 20)
    if "rows_x" in predicate:
        path = object_pack / "groups.yaml"
        document = yaml.safe_load(path.read_text())
        agent = next(group for group in document["groups"]["groups"] if group["kind"] == "agent")
        for name, shape in (("rows_x", [4, 1]), ("columns_y", [1, 4])):
            agent["members"].append(
                {
                    "id": name,
                    "type": "tensor2d",
                    "shape": shape,
                    "expression": None,
                    "lifetime": "episode",
                    "initial_value_mode": "zeros",
                    "bounds": None,
                    "readable_by": ["engine"],
                    "writable_by": ["engine"],
                    "exposed_to": [],
                }
            )
        path.write_text(yaml.safe_dump(document, sort_keys=False))
    get = next(action for action in catalog_data["actions"] if action["name"] == "GET")
    get["where"] = predicate
    env = object_env(catalog=catalog_data)
    for world in range(2):
        for _ in range(2):
            assert env.item_manager.spawn_item(world, "coin", (0, 0), 0) is not None
    sizes = _observe_batches(monkeypatch, env.item_handler.actions["GET"])
    assert not env._build_action_masks()[:, env.action_ids["GET"]].any()
    assert sum(sizes) == 6 and max(sizes) * width <= 20
    sizes.clear()
    assert _bind(env, "GET", "GET") == ()
    assert sum(sizes) == 6 and max(sizes) * width <= 20


def test_candidate_binds_the_profile_column_and_original_world_even_after_row_reuse(object_env, catalog_data, monkeypatch):
    get = next(a for a in catalog_data["actions"] if a["name"] == "GET")
    get["where"] = "item.condition > 0.0 and energy > 0.5 and tick < 5 and not contains(bag, item)"
    env = object_env(catalog=catalog_data)
    manager, registry = env.item_manager, env.vfs_registry
    (apple,) = manager.items_in_world(0)
    registry.write_item("apple", "condition", 0.0, apple.vfs_index, writer="engine")
    coin = manager.spawn_item(0, "coin", (0, 0), 0)
    assert coin is not None
    registry.set("energy", torch.tensor([1.0, 0.1]), writer="engine")
    sizes = _observe_batches(monkeypatch, env.item_handler.actions["GET"])
    assert env._build_action_masks()[:, env.action_ids["GET"]].tolist() == [True, False]
    (selection,) = _bind(env, "GET", "GET")
    assert selection.world == 0 and selection.item is coin
    manager.despawn_item(coin.instance_id, 0)
    assert not env.item_handler.execute_bound(selection, current_tick=0)
    replacement = manager.spawn_item(0, "medkit", (0, 0), 1, initial_state={"condition": 0.0})
    assert replacement is not None and replacement.vfs_index == coin.vfs_index
    registry.set("energy", torch.tensor([1.0, 1.0]), writer="engine")
    assert env._build_action_masks()[:, env.action_ids["GET"]].tolist() == [False, True]
    assert sizes == [3, 3, 3]


def test_candidate_fraction_and_distance_use_its_own_bounds_and_layout(object_env, object_pack, catalog_data):
    path = object_pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    for group in data["groups"]["groups"]:
        for member in group["members"]:
            if member["id"] == "condition":
                member["bounds"] = [0.0, 200.0 if group["name"] == "apple" else 100.0]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    get = next(a for a in catalog_data["actions"] if a["name"] == "GET")
    get["where"] = 'fraction(item.condition) > 0.75 and in_range("energy_station", 0.5) and not contains(bag, item)'
    env = object_env(catalog=catalog_data)
    coins = [env.item_manager.spawn_item(world, "coin", (0, 0), 0) for world in range(2)]
    for near in (0, 1):
        station = env.affordance_positions[:, env.affordance_slots["energy_station"]]
        station.fill_(2)
        station[near].zero_()
        assert env._build_action_masks()[:, env.action_ids["GET"]].tolist() == [near == 0, near == 1]
        (choice,) = _bind(env, "GET", "GET")
        assert choice.world == near and choice.item is coins[near]


def test_item_row_gathers_validate_profile_and_permissions_and_restore_declared_dtype():
    from tests.test_townlet.helpers.meter_registry import meter_registry
    from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable

    def member(name, kind, readers):
        return CompiledVariable(
            name=name,
            type=kind,
            lifetime="episode",
            readable_by=readers,
            writable_by=("engine",),
            exposed_to=(),
            bounds=None,
            initial_value=0,
        )

    profiles = {
        "a": CompiledItemProfile("a", [member("flag", "bool", ("engine", "agent")), member("owner", "agent_ref", ("engine",))]),
        "b": CompiledItemProfile("b", [member("owner", "agent_ref", ("engine",)), member("flag", "bool", ("engine",))]),
    }
    registry, _ = meter_registry({"m": torch.ones(2)}, items_per_world=1, item_profiles=profiles)
    registry.register_item_instance(0, "a")
    registry.register_item_instance(1, "b")
    registry.write_item("a", "flag", 1.0, 0, writer="engine")
    registry.write_item("b", "owner", 1.0, 1, writer="engine")
    rows = (("b", 1), ("a", 0), ("b", 1))
    flags = registry.read_item_rows("flag", rows, reader="engine")
    owners = registry.read_item_rows("owner", rows, reader="engine")
    assert flags.dtype == torch.bool and flags.tolist() == [False, True, False]
    assert owners.dtype == torch.long and owners.tolist() == [1, 0, 1]
    flags.fill_(False)
    assert registry.read_item("a", "flag", 0, reader="engine") == 1
    with pytest.raises(PermissionError, match="b.flag"):
        registry.read_item_rows("flag", rows, reader="agent")
    with pytest.raises(PermissionError, match="profile"):
        registry.read_item_rows("flag", (("a", 1),), reader="engine")
    with pytest.raises(IndexError, match="row"):
        registry.read_item_rows("flag", (("a", -1),), reader="engine")
