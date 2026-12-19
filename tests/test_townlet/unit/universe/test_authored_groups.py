"""Pack schema 5.0 admission and structural lowering."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from townlet.config.groups_config import GroupsConfig, WorldVariablesConfig
from townlet.config.items_config import AuthoredItemsConfig
from townlet.vfs.schema import VariableScope


def variable(name: str, value: float = 0.0) -> dict:
    return dict(
        id=name,
        type="scalar",
        lifetime="episode",
        initial_value=value,
        expression=None,
        readable_by=["engine"],
        writable_by=["engine"],
        exposed_to=[],
        bounds=None,
    )


def group(name, kind, members, identity="observed", capacity=1):
    return dict(name=name, kind=kind, capacity=capacity, identity=identity, members=members)


def authored():
    return dict(
        version="1.0",
        traits={"fresh": ["fruit"]},
        member_traits={"source": ["human:energy", "fruit:value"]},
        groups=[
            group("human", "agent", [variable("energy"), dict(type="collection", id="bag", holds=["fruit"], capacity=2)]),
            group("fruit", "item", [variable("value")], capacity=3),
            group("stone", "item", [], identity="interchangeable"),
            group("Rest", "affordance", [variable("yield_amount", 0.25)]),
            group("Work", "affordance", [variable("yield_amount", 0.75)]),
        ],
    )


def behaviors():
    def item(name):
        return dict(
            id=name,
            name=name,
            icon="F",
            duration=None,
            cooldown=None,
            programs={},
        )

    return dict(
        version="1.0", max_items_in_world=1, arena_capacity=3, projection="bag", actions=[], item_types=[item("stone"), item("fruit")]
    )


def test_registry_lowering_keeps_group_order_and_member_ownership():
    groups = GroupsConfig.model_validate(authored())
    world = WorldVariablesConfig.model_validate(dict(version="1.0", traits={"source": ["day"]}, declarations=[variable("day")]))
    variables = groups.lower_variables(world)
    assert [(v.id, v.scope) for v in variables.declarations] == [
        ("energy", VariableScope.AGENT),
        ("yield_amount", VariableScope.AFFORDANCE),
        ("day", VariableScope.GLOBAL),
        ("value", VariableScope.ITEM),
    ]
    assert variables.declarations[1].initial_value == {"Rest": 0.25, "Work": 0.75}
    assert variables.item_profiles == ["fruit", "stone"]
    assert variables.declarations[-1].item_profile == "fruit"
    assert variables.traits["source"] == ["day", "energy", "fruit:value"]
    assert groups.collections[0].holds == ("fruit",)
    items = groups.lower_items(AuthoredItemsConfig.model_validate(behaviors()))
    assert items.collections[0].capacity == 2 and items.projection == "bag"
    assert items.collections[0].holds == ("fruit",)
    assert [(item.id, item.capacity) for item in items.item_types] == [("stone", 1), ("fruit", 3)]


@pytest.mark.parametrize(
    "index,key,value,reason",
    [
        (0, "capacity", 2, "A45"),
        (0, "name", "capacity", "reserved"),
        (1, "name", "count", "reserved"),
        (0, "capacity", True, "integer"),
        (0, "identity", "interchangeable", "observed"),
        (1, "capacity", 0, "greater than or equal to 1"),
        (1, "capacity", 4, "arena"),
        (1, "identity", "interchangeable", "interchangeable"),
        (1, "members", [{**variable("state"), "expression": "1"}], "expression"),
        (1, "members", [{**variable("state"), "type": "int"}], "item-arena"),
        (2, "name", "fruit", "uplicate"),
        (3, "capacity", 2, "affordance"),
        (3, "identity", "interchangeable", "observed"),
        (3, "members", [], "roster"),
    ],
)
def test_group_admission(index, key, value, reason):
    data = authored()
    data["groups"][index][key] = value
    with pytest.raises(ValueError, match=reason):
        groups = GroupsConfig.model_validate(data)
        groups.lower_items(AuthoredItemsConfig.model_validate(behaviors()))
        groups.lower_variables(WorldVariablesConfig(version="1.0", traits={}, declarations=[]))


@pytest.mark.parametrize("holds", [["ghost"], ["fruit", "fruit"], ["Rest"], []])
def test_bag_may_only_name_distinct_item_groups(holds):
    data = authored()
    data["groups"][0]["members"][1]["holds"] = holds
    with pytest.raises(ValueError, match="holds"):
        GroupsConfig.model_validate(data)


def test_every_group_must_be_linked_to_a_behavior_definition_and_back():
    data = behaviors()
    groups = GroupsConfig.model_validate(authored())
    data["item_types"][0]["id"] = "tree"
    with pytest.raises(ValueError, match="stone.*tree|tree.*stone"):
        groups.lower_items(AuthoredItemsConfig.model_validate(data))
    with pytest.raises(ValueError, match="fruit"):
        groups.lower_items(None)


def test_collection_members_are_local_to_each_owner_and_distinct():
    data = authored()
    member = data["groups"][0]["members"][1]
    for target in (1, 3):
        data["groups"][target]["members"].append(deepcopy(member))
    groups = GroupsConfig.model_validate(data)
    assert [spec.kind for spec in groups.collections] == ["agent", "item", "affordance"]
    for target in (0, 1, 3):
        duplicate = deepcopy(data)
        duplicate["groups"][target]["members"].append(deepcopy(member))
        with pytest.raises(ValueError, match="Duplicate"):
            GroupsConfig.model_validate(duplicate)


def test_pre_migration_fields_are_not_authoring_aliases():
    for field, value in [("scope", "agent"), ("item_profile", "fruit")]:
        with pytest.raises(ValidationError, match=field):
            WorldVariablesConfig(version="1.0", traits={}, declarations=[{**variable("x"), field: value}])
    with pytest.raises(ValidationError, match="item_profiles"):
        WorldVariablesConfig(version="1.0", traits={}, declarations=[], item_profiles=[])
    data = behaviors()
    data["item_types"][0]["item_profile"] = "stone"
    data["max_items_per_agent"] = 1
    with pytest.raises(ValidationError, match="item_profile") as exc:
        AuthoredItemsConfig.model_validate(data)
    assert "max_items_per_agent" in str(exc.value)


def test_hidden_and_nonmember_traits_are_rejected():
    for field, invalid in (("traits", "stone"), ("traits", "Rest"), ("member_traits", "energy"), ("member_traits", "human:bag")):
        data = authored()
        data[field] = {"role": [invalid]}
        with pytest.raises(ValueError, match=invalid):
            GroupsConfig.model_validate(data)
