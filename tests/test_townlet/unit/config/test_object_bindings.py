"""The language binds object actions to declared members and programs."""

import pytest
from pydantic import ValidationError

from townlet.config.groups_config import GroupBindingError, GroupsConfig
from townlet.config.items_config import AuthoredItemsConfig


def _group(name, kind, *members):
    return dict(name=name, kind=kind, identity="observed", capacity=1, members=list(members))


def _member(name):
    return dict(id=name, type="collection", capacity=3, holds=["signal"])


def _groups():
    return GroupsConfig.model_validate(
        dict(
            version="1.0",
            traits={},
            member_traits={},
            groups=[
                _group("worker", "agent", _member("pinned"), _member("review")),
                _group("Desk", "affordance", _member("inbox")),
                _group("signal", "item", _member("links")),
            ],
        )
    )


def _items(**overrides):
    fields = dict(
        version="1.0",
        max_items_in_world=1,
        arena_capacity=2,
        projection=None,
        actions=[],
        item_types=[
            dict(
                id="signal",
                name="Signal",
                icon="!",
                duration=None,
                cooldown=None,
                programs={"flag": [{"insert": "item", "into": "pinned", "slot": None}]},
            )
        ],
    )
    return AuthoredItemsConfig.model_validate(fields | overrides)


def _action(**overrides):
    return (
        dict(
            name="FLAG",
            source=dict(type="collection", path="Desk.inbox", slot=None),
            description=None,
            where="not contains(pinned, item)",
            run="flag",
        )
        | overrides
    )


def test_no_implicit_actions_or_pooled_rows_from_reference_members():
    groups = _groups()
    catalog = groups.lower_items(_items())
    assert catalog.arena_capacity == 2
    assert tuple(spec.path for spec in catalog.collections) == ("pinned", "review", "Desk.inbox", "item.links")
    assert catalog.projection is None
    assert catalog.action_names() == ()


def test_a_named_object_action_selects_only_providers_and_preserves_explicit_null():
    catalog = _groups().lower_items(_items(actions=[_action()]))
    assert catalog.action_names() == ("FLAG",)
    assert catalog.candidates(catalog.actions[0]) == ("signal",)
    body = catalog.item_types[0].programs["flag"][0]
    assert body.model_dump(by_alias=True) == {"insert": "item", "into": "pinned", "slot": None}


@pytest.mark.parametrize(
    "changes,pattern",
    [
        (dict(projection="Desk.inbox"), "agent collection"),
        (dict(actions=[_action(run="bogus")]), "provider"),
        (dict(actions=[_action(source=dict(type="collection", path="item.links", slot=None))]), "collection"),
        (dict(actions=[_action(source=dict(type="collection", path="review", slot=3))]), "slot"),
        (dict(actions=[_action(source=dict(type="collection", path="missing", slot=None))]), "collection"),
    ],
)
def test_unbound_action_refuses_at_declaration(changes, pattern):
    with pytest.raises(GroupBindingError, match=pattern):
        _groups().lower_items(_items(**changes))


@pytest.mark.parametrize("name", ["all_agents", "capacity", "tick", "0bad", "item", "if", "review"])
def test_collection_names_must_resolve_unambiguously(name):
    data = _groups().model_dump()
    data["groups"][0]["members"][0]["id"] = name
    with pytest.raises(ValidationError):
        GroupsConfig.model_validate(data)


def test_arena_capacity_is_a_live_storage_limit():
    assert _items(arena_capacity=1010).arena_capacity == 1010
    with pytest.raises(ValidationError, match="arena_capacity"):
        _items(arena_capacity=1011)
