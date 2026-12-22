"""Live collection reads in authored agent expressions, predicates and loops."""

import re
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers import command_pack
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.item_episode import place_agents_at_origin, place_start_item_at_origin
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.namespace import ACTION_PREDICATE, AGENT_EXPRESSION, GLOBAL_EXPRESSION, INTERACTION_PIPELINE, Namespace
from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr
from townlet.world.expression.functions import REQUIRES_COLLECTIONS


def _check(text: str, context, namespace: Namespace):
    return check_expr(text, Origin.synthetic("<test>", "expression"), context, namespace)


def _namespace() -> Namespace:
    member = CollectionSpec("agent", "agent", "bag", 3, ("apple", "coin"))
    return Namespace(variables=[], item_profiles={}).with_collections(collections=(member,), item_groups=("apple", "coin", "pebble"))


@pytest.mark.parametrize("context", [AGENT_EXPRESSION, ACTION_PREDICATE, INTERACTION_PIPELINE])
@pytest.mark.parametrize("text", ["count(bag)", "count(bag, apple)"])
def test_count_binds_identifiers_without_reading_variables(text, context) -> None:
    expr = _check(text, context, _namespace())
    assert expr.type == "int"
    assert expr.rows == "agent"
    assert not expr.reads
    assert REQUIRES_COLLECTIONS in expr.context.carries


@pytest.mark.parametrize("context", [AGENT_EXPRESSION, ACTION_PREDICATE, INTERACTION_PIPELINE])
def test_unrelated_compiled_expressions_do_not_consume_or_hash_collections(context) -> None:
    expr = _check("true", context, _namespace())
    assert REQUIRES_COLLECTIONS not in expr.context.carries


@pytest.mark.parametrize(
    "text,reason",
    [
        ("count(missing)", "unknown collection"),
        ("count('bag')", "unquoted"),
        ("count(bag, 'apple')", "unquoted"),
        ("count(bag, apple + 1)", "unquoted"),
        ("count(bag, pear)", "unknown item group"),
        ("count(bag, pebble)", "holds"),
        ("count(bag, apple, coin)", "count"),
        ("count()", "count"),
    ],
)
def test_count_refuses_undeclared_collections_and_non_members(text: str, reason: str) -> None:
    with pytest.raises(ExpressionCheckError, match=reason):
        _check(text, ACTION_PREDICATE, _namespace())


def test_count_requires_a_declared_collection_and_a_served_read_site() -> None:
    with pytest.raises(ExpressionCheckError, match="unknown collection 'bag'"):
        _check("count(bag)", AGENT_EXPRESSION, Namespace(variables=[], item_profiles={}))
    with pytest.raises(ExpressionCheckError, match="does not carry"):
        _check("count(bag)", GLOBAL_EXPRESSION, _namespace())


@pytest.mark.parametrize("name", ["count", "capacity", "contains", "occupied", "placed", "located"])
def test_collection_operations_cannot_shadow_variables(name: str) -> None:
    with pytest.raises(ValueError, match="reserved"):
        Namespace(variables=[(name, "agent", "int", ())], item_profiles={})


def _pack(tmp_path: Path) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/items_smoke"), pack, ignore=shutil.ignore_patterns(".compiled"))
    place_start_item_at_origin(pack, "L0_smoke", "apple")
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    members = agent_members(data)
    for name, expression in (("bag_size", "count(bag)"), ("apple_count", "count(bag, apple)")):
        members.append(
            dict(
                id=name,
                type="int",
                lifetime="episode",
                expression=expression,
                bounds=None,
                initial_value=0,
                readable_by=["engine"],
                writable_by=["engine"],
                exposed_to=[],
            )
        )
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    path = pack / "actions.yaml"
    data = yaml.safe_load(path.read_text())
    for name, predicate, commands in (
        ("EAT", "count(bag, apple) > 0", [{"for_each": "bag", "do": [{"remove_item": "item"}]}]),
        ("COINS", "count(bag, coin) > 0", []),
        ("MATCH", "bag_size == count(bag) and apple_count == count(bag, apple) and capacity(bag) == 3", []),
        ("FIRST", "occupied(bag, 0)", []),
    ):
        data["actions"]["custom_actions"].append(
            dict(name=name, when=predicate, description=name, writes=[], source_affordance=None, commands=commands)
        )
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    path = pack / "levels" / "L0_smoke" / "level.yaml"
    data = yaml.safe_load(path.read_text())
    data["level"]["enabled_actions"]["custom"] = ["WAIT", "EAT", "COINS", "MATCH", "FIRST"]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return pack


def _episode(pack: Path, monkeypatch, *, cached: bool):
    universe = UniverseCompiler().compile(pack, use_cache=False)
    if cached:
        artifact = pack.parent / "bag.msgpack"
        universe.save_to_cache(artifact)
        universe = CompiledUniverse.load_from_cache(artifact)
    env = create_world_environment(universe, level="L0_smoke", worlds=("quiet", "active"), device="cpu")
    place_agents_at_origin(env, monkeypatch)
    _, step = start_manual_episode(env)
    return env, step


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("name", ["bag", "seed_tray"])
def test_agent_counts_and_action_when_follow_get_drop_and_removal_on_the_same_step(tmp_path, monkeypatch, cached, name) -> None:
    pack = _pack(tmp_path)
    if name != "bag":
        for path in pack.rglob("*.yaml"):
            path.write_text(re.sub(r"\bbag\b", name, path.read_text()))
    env, step = _episode(pack, monkeypatch, cached=cached)
    ids = env.action_ids

    def check(mask, apple):
        for name in ("bag_size", "apple_count"):
            counts = env.vfs_registry.get(name, reader="engine")
            assert counts.dtype == torch.long
            assert counts.tolist() == [0, int(apple)]
        assert mask[:, ids["EAT"]].tolist() == [False, apple]
        assert mask[:, ids["FIRST"]].tolist() == [False, apple]
        assert mask[:, ids["COINS"]].tolist() == [False, False]
        assert mask[:, ids["MATCH"]].tolist() == [True, True]

    check(env.get_action_masks(), False)
    for action, held in (("GET", True), ("DROP_SLOT_0", False), ("GET", True), ("EAT", False)):
        result = step(torch.tensor([ids["WAIT"], ids[action]]))
        check(result.info["successor_action_masks"], held)
    assert not env.item_manager.items_in_world(1)
    assert len(env.item_manager.items_in_world(0)) == 1


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("projection", ["bag", None])
def test_placement_predicates_follow_attachment_detachment_and_ground_placement(
    tmp_path: Path, monkeypatch, cached: bool, projection: str | None
):
    """A collection can refer to the same instance through all three spatial states."""
    pack = _pack(tmp_path)
    path = pack / "items.yaml"
    data = yaml.safe_load(path.read_text())
    catalog = data["items"]
    catalog["projection"] = projection
    apple = next(item for item in catalog["item_types"] if item["id"] == "apple")
    apple["programs"]["take"] = [
        {"insert": "item", "into": "bag", "slot": 0},
        {"attach": "item", "to": "target"},
        {"spawn_effect": "wear_and_tear", "target": "self", "intensity": 1.0},
    ]
    get = next(action for action in catalog["actions"] if action["name"] == "GET")
    get["where"] = "placed(item) and located(item) and not contains(bag, item)"
    for name, condition, commands in (
        ("DETACH", "located(item) and not placed(item)", [{"unplace": "item"}]),
        ("RESTORE", "not located(item)", [{"place": "item", "position": "target"}]),
        ("ON_GROUND", "placed(item)", []),
    ):
        source = {"type": "collection", "path": "bag", "slot": 0}
        catalog["actions"].append(dict(name=name, source=source, run=name.lower(), where=condition, description=None))
        apple["programs"][name.lower()] = commands
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    path = pack / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    wear = next(effect for effect in data["effects"]["effect_definitions"] if effect["id"] == "wear_and_tear")
    wear["duration"] = "where(located(item), 3, 1)"
    wear["on_spawn"] = [{"modify": "money", "value": "money + where(located(item) and not placed(item), 1.0, 0.0)"}]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    path = pack / "actions.yaml"
    data = yaml.safe_load(path.read_text())
    action = next(action for action in data["actions"]["custom_actions"] if action["name"] == "MATCH")
    read = {"modify": "money", "value": "money + where(placed(item), 4.0, where(located(item), 2.0, 1.0))"}
    action["commands"] = [{"for_each": "bag", "do": [read]}]
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    env, step = _episode(pack, monkeypatch, cached=cached)
    ids = env.action_ids
    for action, enabled, total in (("GET", "DETACH", 3.0), ("DETACH", "RESTORE", 4.0), ("RESTORE", "ON_GROUND", 8.0)):
        result = step(torch.tensor([ids["WAIT"], ids[action]]))
        mask = result.info["successor_action_masks"]
        for name in ("DETACH", "RESTORE", "ON_GROUND"):
            assert mask[:, ids[name]].tolist() == [False, name == enabled]
        assert mask[:, ids["GET"]].tolist() == [True, False]
        assert env.item_manager.collections.counts("bag", "apple", owner_group=None).tolist() == [0, 1]
        step(torch.tensor([ids["WAIT"], ids["MATCH"]]))
        assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, total]


@pytest.mark.parametrize("cached", [False, True])
def test_expiry_updates_stored_and_live_counts_in_the_same_successor(tmp_path: Path, monkeypatch, cached: bool) -> None:
    pack = _pack(tmp_path)
    catalog = pack / "items.yaml"
    data = yaml.safe_load(catalog.read_text())
    next(item for item in data["items"]["item_types"] if item["id"] == "apple")["duration"] = 1
    catalog.write_text(yaml.safe_dump(data, sort_keys=False))
    appearance = pack / "levels" / "L0_smoke" / "items.yaml"
    data = yaml.safe_load(appearance.read_text())
    (rule,) = data["items_appearance"]["items"]
    rule["schedule"] = {"type": "periodic", "period": 1}
    appearance.write_text(yaml.safe_dump(data, sort_keys=False))

    env, step = _episode(pack, monkeypatch, cached=cached)
    ids = env.action_ids
    evaluated = []
    evaluate = env._evaluate_vfs_profiles

    def record_evaluation():
        evaluated.append(env.global_tick)
        evaluate()

    monkeypatch.setattr(env, "_evaluate_vfs_profiles", record_evaluation)
    # The apple reaches zero on pickup, expires on the next tick and respawns
    # one tick later. The other world's apple stays on the ground until expiry.
    for action, held in (("GET", True), ("WAIT", False), ("WAIT", False)):
        result = step(torch.tensor([ids["WAIT"], ids[action]]))
        mask = result.info["successor_action_masks"]
        assert env.item_manager.collections.counts("bag", group=None, owner_group=None).tolist() == [0, int(held)]
        for member in ("bag_size", "apple_count"):
            assert env.vfs_registry.get(member, reader="engine").tolist() == [0, int(held)]
        assert mask[:, ids["EAT"]].tolist() == [False, held]
        assert mask[:, ids["MATCH"]].tolist() == [True, True]
    assert evaluated == [1, 2, 3]
    for world in (0, 1):
        (apple,) = env.item_manager.items_in_world(world)
        assert apple.spawn_tick == 3 and apple.duration_remaining == 1


def test_unknown_group_is_refused_at_the_authored_action(tmp_path) -> None:
    pack = _pack(tmp_path)
    path = pack / "actions.yaml"
    path.write_text(path.read_text().replace("count(bag, coin)", "count(bag, typo)"))
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    assert "actions.yaml" in str(refusal.value) and "unknown item group 'typo'" in str(refusal.value)


def test_commands_and_counts_require_a_declared_collection_even_when_item_groups_exist(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    members = agent_members(data)
    next(m for m in members if m["id"] == "bag_size")["expression"] = "count(missing)"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    path = pack / "actions.yaml"
    path.write_text(path.read_text().replace("for_each: bag", "for_each: missing"))
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    message = str(refusal.value)
    assert "unknown collection 'missing'" in message
    assert "actions.yaml" in message and "groups.yaml" in message


@pytest.mark.parametrize("name", ["count", "capacity", "occupied", "contains", "placed", "located"])
def test_agent_member_cannot_claim_a_collection_operation_name(tmp_path: Path, name: str) -> None:
    pack = _pack(tmp_path)
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    members = agent_members(data)
    next(member for member in members if member["id"] == "bag_size")["id"] = name
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    assert "reserved" in str(refusal.value) and repr(name) in str(refusal.value)


def test_a_local_cannot_shadow_a_declared_agent_collection_in_a_loop(tmp_path: Path):
    pack = _pack(tmp_path)
    path = pack / "actions.yaml"
    data = yaml.safe_load(path.read_text())
    action = next(action for action in data["actions"]["custom_actions"] if action["name"] == "MATCH")
    action["commands"] = [
        {"let": "bag", "value": "1.0"},
        {"for_each": "bag", "do": [{"modify": "money", "value": "money + bag + count(bag)"}]},
    ]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if "let: bag" in text)
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    message = str(refusal.value)
    assert f"actions.yaml:{line}" in message and "let 'bag'" in message and "collection" in message


def _owner_pack(tmp_path: Path) -> Path:
    """An affordance stages a coin. An apple can link to the same coin while it stays on the ground."""
    pack = _pack(tmp_path)
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    groups = {group["name"]: group for group in data["groups"]["groups"]}
    groups["energy_station"]["members"].append(dict(id="queue", type="collection", holds=["coin"], capacity=1))
    groups["apple"]["members"].append(dict(id="links", type="collection", holds=["coin"], capacity=2))
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    path = pack / "levels" / "L0_smoke" / "items.yaml"
    data = yaml.safe_load(path.read_text())
    (apple,) = data["items_appearance"]["items"]
    data["items_appearance"]["items"].append({**apple, "item_type": "coin", "placement": {"mode": "fixed", "fixed_positions": [[1, 0]]}})
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    path = pack / "items.yaml"
    data = yaml.safe_load(path.read_text())
    catalog = data["items"]
    programs = {kind["id"]: kind["programs"] for kind in catalog["item_types"]}
    programs["coin"]["stage"] = [{"insert": "item", "into": "energy_station.queue", "slot": 0}]
    programs["apple"]["link"] = [
        {
            "for_each": "energy_station.queue",
            "do": [
                {"insert": "item", "into": "self.links", "slot": 1},
                {"modify": "money", "value": "money + where(contains(self.links, item), 1.0, 0.0)"},
            ],
        }
    ]
    programs["apple"]["unlink"] = [
        {
            "for_each": "self.links",
            "do": [
                {
                    "if": "contains(energy_station.queue, item) and contains(self.links, item)",
                    "then": [{"discard": "item", "from": "self.links"}],
                    "else": [],
                }
            ],
        }
    ]
    source = {"type": "collection", "path": "bag", "slot": 0}
    for name, run, candidates, condition in (
        ("STAGE", "stage", {"type": "ground", "at": "anywhere"}, "not contains(energy_station.queue, item)"),
        ("LINK", "link", source, "occupied(energy_station.queue, 0) and count(item.links, coin) == 0"),
        ("UNLINK", "unlink", source, "occupied(item.links, 1)"),
    ):
        catalog["actions"].append(dict(name=name, run=run, description=None, source=dict(candidates), where=condition))
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return pack


@pytest.mark.parametrize("cached", [False, True])
def test_affordance_availability_requirement_and_command_read_their_own_world(tmp_path: Path, monkeypatch, cached: bool):
    pack = _owner_pack(tmp_path)
    level = pack / "levels" / "L0_smoke"
    path = level / "arena.yaml"
    data = yaml.safe_load(path.read_text())
    data["arena"]["placement"]["affordances"]["energy_station"]["at"] = [0, 0]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    path = level / "affordances.yaml"
    data = yaml.safe_load(path.read_text())
    (station,) = data["affordances"]["affordances"]
    station["available_when"] = "occupied(energy_station.queue, 0)"
    station["requires"] = "count(bag, apple) > 0"
    credit = {"modify": "money", "value": "money + where(placed(item), count(energy_station.queue, coin), 0)"}
    station["interactions"]["on_start"] = [{"for_each": "energy_station.queue", "do": [credit]}]
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    env, step = _episode(pack, monkeypatch, cached=cached)
    ids = env.action_ids
    assert env.get_action_masks()[:, ids["INTERACT"]].tolist() == [False, False]
    # Staging opens the station. Interacting still requires the apple.
    for action, amount in (("STAGE", 0.0), ("INTERACT", 0.0), ("GET", 0.0), ("INTERACT", 1.0)):
        result = step(torch.tensor([ids["WAIT"], ids[action]]))
        assert result.info["successor_action_masks"][:, ids["INTERACT"]].tolist() == [False, True]
        assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, amount]


@pytest.mark.parametrize("cached", [False, True])
def test_affordance_loop_can_store_an_element_on_its_original_item_and_read_both(tmp_path: Path, monkeypatch, cached: bool):
    env, step = _episode(_owner_pack(tmp_path), monkeypatch, cached=cached)
    ids = env.action_ids
    store = env.item_manager.collections

    def act(name):
        result = step(torch.tensor([ids["WAIT"], ids[name]]))
        return result.info["successor_action_masks"]

    assert act("STAGE")[:, ids["STAGE"]].tolist() == [True, False]
    assert store.counts("energy_station.queue", "coin", owner_group=None).tolist() == [0, 1]
    assert act("GET")[:, ids["LINK"]].tolist() == [False, True]
    (owner,) = store.items(1, "bag", owner=None)
    (coin,) = store.items(1, "energy_station.queue", owner=None)
    mask = act("LINK")
    assert mask[:, ids["LINK"]].tolist() == [False, False]
    assert mask[:, ids["UNLINK"]].tolist() == [False, True]
    assert store.get(1, "item.links", 1, owner=owner) is coin
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 1.0]
    assert act("UNLINK")[:, ids["LINK"]].tolist() == [False, True]
    assert store.items(1, "item.links", owner=owner) == ()
    assert store.items(1, "energy_station.queue", owner=None) == (coin,)
    assert env.item_manager.worlds[1].active[coin.instance_id] is coin


@pytest.mark.parametrize("cached", [False, True])
def test_an_inner_owned_collection_restores_the_outer_item_on_exit(tmp_path: Path, monkeypatch, cached: bool):
    """An apple follows the queued coin's receipts before the coin is linked back to the apple."""
    pack = _owner_pack(tmp_path)
    path = pack / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    coin = next(group for group in groups["groups"]["groups"] if group["name"] == "coin")
    bag = next(member for member in agent_members(groups) if member["id"] == "bag")
    coin["members"].append(dict(id="receipts", type="collection", holds=list(bag["holds"]), capacity=3))
    path.write_text(yaml.safe_dump(groups, sort_keys=False))

    path = pack / "items.yaml"
    data = yaml.safe_load(path.read_text())
    programs = {kind["id"]: kind["programs"] for kind in data["items"]["item_types"]}
    programs["coin"]["stage"].append({"for_each": "bag", "do": [{"insert": "item", "into": "self.receipts", "slot": None}]})
    (outer,) = programs["apple"]["link"]
    inner = {
        "for_each": "item.receipts",
        "do": [{"modify": "money", "value": "money + where(contains(bag, item), 10.0, 0.0)"}],
    }
    outer["do"].insert(0, inner)
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    env, step = _episode(pack, monkeypatch, cached=cached)
    ids = env.action_ids
    for action in ("GET", "STAGE", "LINK"):
        step(torch.tensor([ids["WAIT"], ids[action]]))
    store = env.item_manager.collections
    (apple,) = store.items(1, "bag", owner=None)
    (coin,) = store.items(1, "energy_station.queue", owner=None)
    assert store.items(1, "item.receipts", owner=coin) == (apple,)
    assert store.items(1, "item.links", owner=apple) == (coin,)
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 11.0]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("operation", ["read", "loop", "insert", "discard"])
def test_a_departed_self_cannot_redirect_reads_or_edits_to_a_reused_row(tmp_path: Path, monkeypatch, operation: str, cached: bool):
    pack = _owner_pack(tmp_path)
    path = pack / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    apple_group = next(group for group in groups["groups"]["groups"] if group["name"] == "apple")
    links = next(member for member in apple_group["members"] if member["id"] == "links")
    links["holds"] = list(next(member for member in agent_members(groups) if member["id"] == "bag")["holds"])
    path.write_text(yaml.safe_dump(groups, sort_keys=False))

    # The apple removes itself on the first iteration. The live coin may
    # still credit the agent, but the old apple's links no longer exist.
    path = pack / "items.yaml"
    data = yaml.safe_load(path.read_text())
    programs = {kind["id"]: kind["programs"] for kind in data["items"]["item_types"]}
    programs["coin"]["stage"].append({"insert": "item", "into": "bag", "slot": 1})
    stale = {
        "read": {"modify": "money", "value": "money + 2.0 + count(self.links)"},
        "loop": {"for_each": "self.links", "do": [{"modify": "money", "value": "money + 4.0"}]},
        "insert": {"insert": "item", "into": "self.links", "slot": None},
        "discard": {"discard": "item", "from": "self.links"},
    }[operation]
    branch = {
        "if": "not contains(energy_station.queue, item)",
        "then": [{"remove_item": "item"}],
        "else": [
            {"spawn_item": "apple", "position": "target", "quantity": 1, "do": []},
            {"modify": "money", "value": "money + 1.0"},
            stale,
            {"modify": "money", "value": "money + 8.0"},
        ],
    }
    programs["apple"]["use"] = [{"for_each": "bag", "do": [branch]}]
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    env, step = _episode(pack, monkeypatch, cached=cached)
    ids = env.action_ids
    for action in ("GET", "STAGE"):
        step(torch.tensor([ids["WAIT"], ids[action]]))
    store = env.item_manager.collections
    apple, coin = store.items(1, "bag", owner=None)
    step(torch.tensor([ids["WAIT"], ids["USE_SLOT_0"]]))
    replacement = env.item_manager.item_at_row(apple.vfs_index)
    assert replacement is not None and replacement.item_type == "apple" and replacement is not apple
    assert store.items(1, "item.links", owner=replacement) == ()
    assert store.items(1, "bag", owner=None) == (coin,)
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 1.0]


def test_an_item_effect_requires_every_possible_owner_to_declare_a_member(tmp_path: Path):
    pack = _owner_pack(tmp_path)
    path = pack / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    wear = next(e for e in data["effects"]["effect_definitions"] if e["id"] == "wear_and_tear")
    wear["duration"] = "count(self.links) + 2"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    message = str(refusal.value)
    assert "effects.yaml" in message and "self.links" in message and "coin" in message and "medkit" in message


def _enable_temporal(pack: Path) -> None:
    path = pack / "stratum.yaml"
    data = yaml.safe_load(path.read_text())
    data["stratum"]["temporal_support"] = "enabled"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    path = pack / "levels" / "L0_smoke" / "level.yaml"
    data = yaml.safe_load(path.read_text())
    data["level"].update(active_temporal=True, day_length=24)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("selector", ["all_agents", "who"])
@pytest.mark.parametrize("owner", ["item", "agent"])
def test_agent_loop_preserves_the_outer_item_and_original_owner_through_a_delay(
    tmp_path: Path, monkeypatch, cached: bool, selector: str, owner: str
):
    """World 1 selects its own agent inside a loop over an affordance's coins."""
    pack = _owner_pack(tmp_path)
    _enable_temporal(pack)
    path = pack / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    coin_group = next(group for group in groups["groups"]["groups"] if group["name"] == "coin")
    coin_group["members"].append(dict(id="tickets", type="collection", holds=["coin"], capacity=1))
    agent_members(groups).append(command_pack.member("who", None, type="agent_ref"))
    path.write_text(yaml.safe_dump(groups, sort_keys=False))
    # Each world's own agent, bound on the first tick.
    write = dict(variable_id="who", expression="agent_id", composition="overwrite")
    write.update(dict.fromkeys(("phase", "priority", "telemetry_label", "condition", "clamp")))
    rule = dict(id="bind_who", priority=None, phase="tick", condition=None, writes=[write])
    command_pack.edit_yaml(pack / "levels" / "L0_smoke" / "rules.yaml", lambda data: data["rules"]["rules"].append(rule))

    # Only the coin has tickets. Only the original apple has links.
    condition = "contains(item.tickets, item)"
    if owner == "item":
        condition += " and contains(self.links, item)"
    read = {"modify": "money", "value": "money + count(item.tickets)"}
    delayed = {
        "if": condition,
        "then": [{"modify": "money", "value": "money + 4.0"}],
        "else": [],
    }
    inner = {"for_each": selector, "do": [read, {"delay": "1", "do": [delayed]}]}
    outer = {"for_each": "energy_station.queue", "do": [inner]}
    path = pack / "items.yaml"
    data = yaml.safe_load(path.read_text())
    programs = {kind["id"]: kind["programs"] for kind in data["items"]["item_types"]}
    programs["coin"]["stage"].append({"insert": "item", "into": "item.tickets", "slot": 0})
    if owner == "item":
        outer["do"].insert(0, {"insert": "item", "into": "self.links", "slot": 1})
        programs["apple"]["link"] = [outer]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    if owner == "agent":
        path = pack / "actions.yaml"
        data = yaml.safe_load(path.read_text())
        action = next(action for action in data["actions"]["custom_actions"] if action["name"] == "MATCH")
        action["commands"] = [outer]
        path.write_text(yaml.safe_dump(data, sort_keys=False))

    env, step = _episode(pack, monkeypatch, cached=cached)
    ids = env.action_ids
    for action in ("STAGE", "GET", "LINK" if owner == "item" else "MATCH"):
        step(torch.tensor([ids["WAIT"], ids[action]]))
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 1.0]
    step(torch.tensor([ids["WAIT"], ids["WAIT"]]))
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 5.0]


@pytest.mark.parametrize("cached", [False, True])
def test_effect_duration_and_delayed_membership_use_the_target_items_world(tmp_path: Path, monkeypatch, cached: bool):
    pack = _owner_pack(tmp_path)
    path = pack / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    for group in groups["groups"]["groups"]:
        if group["kind"] == "item" and group["name"] != "apple":
            group["members"].append(dict(id="links", type="collection", holds=["coin"], capacity=2))
    path.write_text(yaml.safe_dump(groups, sort_keys=False))
    _enable_temporal(pack)
    path = pack / "items.yaml"
    data = yaml.safe_load(path.read_text())
    apple = next(t for t in data["items"]["item_types"] if t["id"] == "apple")
    apple["programs"]["link"].append({"spawn_effect": "wear_and_tear", "target": "self", "intensity": 1.0})
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    path = pack / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    wear = next(e for e in data["effects"]["effect_definitions"] if e["id"] == "wear_and_tear")
    wear["duration"] = "count(self.links) + 2"
    delayed = {
        "if": "contains(self.links, item) and contains(energy_station.queue, item)",
        "then": [{"modify": "money", "value": "money + 4.0"}],
        "else": [],
    }
    wear["on_spawn"] = [
        {"modify": "money", "value": "money + count(item.links, coin)"},
        {"for_each": "self.links", "do": [{"delay": "1", "do": [delayed]}]},
    ]
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    env, step = _episode(pack, monkeypatch, cached=cached)
    ids = env.action_ids
    for action in ("STAGE", "GET", "LINK"):
        step(torch.tensor([ids["WAIT"], ids[action]]))
    assert not env.effect_manager.effects_in_world(0)
    (effect,) = env.effect_manager.effects_in_world(1)
    assert effect.duration_total == 3
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 2.0]
    step(torch.tensor([ids["WAIT"], ids["WAIT"]]))
    assert env.vfs_registry.get("money", reader="engine").tolist() == [0.0, 6.0]
