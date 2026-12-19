"""Unit tests for items configuration DTOs."""

import pytest
from pydantic import ValidationError

from tests.test_townlet.helpers.item_catalog import smoke_item_catalog
from townlet.config.items_config import (
    AuthoredItemsConfig,
    CollectionSource,
    GroundSource,
    ItemAppearanceRuleConfig,
    ItemsAppearanceConfig,
    ItemsCatalogConfig,
    ItemTypeConfig,
    ObjectAction,
)
from townlet.vfs.collections import CollectionSpec


def _apple(**overrides):
    return ItemTypeConfig.model_validate(
        {
            "capacity": 13,
            "id": "apple",
            "name": "Apple",
            "icon": "🍎",
            "item_profile": "apple",
            "duration": None,
            "cooldown": None,
            "programs": {},
            **overrides,
        }
    )


def test_item_type_minimal():
    item = _apple()
    assert item.id == "apple"
    assert item.item_profile == "apple"
    assert item.programs == {}


def test_item_type_with_lifecycle():
    item = _apple(duration=100, cooldown=50)
    assert item.duration == 100
    assert item.cooldown == 50


def test_item_programs_use_effects_syntax():
    item = _apple(
        programs={
            "store": [{"modify": "has_food", "value": "true"}],
            "eat": [
                {"modify": "energy", "value": "energy + 0.3"},
                {"spawn_effect": "ate_food", "target": "self", "intensity": 1.0},
            ],
            "empty": [{"modify": "has_food", "value": "false"}],
        }
    )
    assert len(item.programs["eat"]) == 2
    assert item.programs["eat"][0].modify == "energy"
    assert item.programs["eat"][1].spawn_effect == "ate_food"


def test_custom_program_does_not_implicitly_publish_an_action():
    catalog = ItemsCatalogConfig(
        collections=(),
        projection=None,
        actions=[],
        version="1.0",
        item_types=[_apple(programs={"unwrap": [{"modify": "energy", "value": "1.0"}]})],
        arena_capacity=13,
        max_items_in_world=10,
    )
    assert catalog.action_names() == ()
    assert tuple(catalog.item_types[0].programs) == ("unwrap",)


def test_items_catalog_minimal():
    catalog = ItemsCatalogConfig(
        collections=(),
        projection=None,
        actions=[],
        version="1.0",
        item_types=[_apple()],
        arena_capacity=13,
        max_items_in_world=10,
    )
    assert catalog.item_types[0].id == "apple"
    assert catalog.max_items_in_world == 10
    assert catalog.arena_capacity == 13
    assert catalog.projection is None
    assert not catalog.collections


def test_items_catalog_rejects_duplicate_ids():
    with pytest.raises(ValidationError, match="Duplicate item type IDs"):
        AuthoredItemsConfig(
            projection=None,
            actions=[],
            version="1.0",
            item_types=[_apple(), _apple(duration=100)],
            arena_capacity=13,
            max_items_in_world=10,
        )


def test_items_appearance_minimal():
    """ItemsAppearanceConfig defines level-specific spawn rules."""
    appearance = ItemsAppearanceConfig(
        version="1.0",
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=3,
                placement={"mode": "random"},
                max_total=None,
                schedule={"type": "periodic", "period": 100},
                when=None,
            ),
        ],
    )

    assert len(appearance.items) == 1
    assert appearance.items[0].item_type == "apple"
    assert appearance.items[0].spawn_count == 3


def test_items_appearance_accepts_when():
    """Spawn conditions can be declared on appearance rules."""
    appearance = ItemsAppearanceConfig(
        version="1.0",
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=1,
                max_total=None,
                schedule=None,
                when="energy > 0.5",
                placement={"mode": "random"},
            ),
        ],
    )

    assert appearance.items[0].when == "energy > 0.5"
    assert appearance.items[0].when_ast is None


def test_items_appearance_empty_allowed():
    """Level can have no items (appearance.items = [])."""
    appearance = ItemsAppearanceConfig(version="1.0", items=[])
    assert appearance.items == []


def test_items_catalog_from_yaml():
    """Load items catalog from YAML file."""
    catalog = smoke_item_catalog()
    assert catalog.collections == (CollectionSpec("agent", "agent", "bag", 3, ("apple", "medkit", "coin")),)
    assert catalog.projection == "bag"
    assert catalog.arena_capacity == 13
    assert all(item.capacity == 13 and item.item_profile == item.id for item in catalog.item_types)
    assert len(catalog.item_types) == 3
    assert catalog.item_types[0].id == "apple"
    assert catalog.item_types[0].duration is None  # Permanent
    assert catalog.item_types[1].id == "medkit"
    assert catalog.item_types[1].duration == 100  # Despawns after 100 ticks
    assert catalog.item_types[2].id == "coin"


def test_items_appearance_from_yaml():
    """Load items appearance from YAML file."""
    from pathlib import Path

    import yaml

    appearance_path = Path("configs/test/items_smoke/levels/L0_smoke/items.yaml")
    with open(appearance_path) as f:
        data = yaml.safe_load(f)

    appearance = ItemsAppearanceConfig.model_validate(data["items_appearance"])

    assert len(appearance.items) == 3
    assert appearance.items[0].item_type == "apple"
    assert appearance.items[0].spawn_count == 3
    assert appearance.items[0].schedule is not None
    assert appearance.items[0].schedule.type == "periodic"
    assert appearance.items[0].schedule.period == 100


@pytest.mark.parametrize("key", ["version", "max_items_in_world", "arena_capacity", "actions", "projection", "collections"])
def test_items_catalog_requires_version_limits_and_bindings(key):
    fields = smoke_item_catalog().model_dump(by_alias=True, exclude_unset=True)
    del fields[key]
    with pytest.raises(ValidationError) as error:
        ItemsCatalogConfig.model_validate(fields)
    assert error.value.errors()[0]["loc"] == (key,)
    assert error.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize("extra", ["bogus", "max_items_per_agent", "bag_holds"])
def test_items_catalog_rejects_unknown_fields(extra):
    fields = smoke_item_catalog().model_dump(by_alias=True, exclude_unset=True)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ItemsCatalogConfig.model_validate({**fields, extra: 123})


@pytest.mark.parametrize("extra", ["interactions", "exclusive"])
def test_item_types_reject_implicit_interactions(extra):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _apple(**{extra: True})


def test_named_actions_bind_ground_or_a_specific_slot_without_renaming():
    actions = [
        ObjectAction(name="CHECK", description=None, source=GroundSource(type="ground", at="anywhere"), where="true", run="inspect"),
        ObjectAction(
            name="OPEN", description=None, source=CollectionSource(type="collection", path="drawer", slot=1), where="true", run="inspect"
        ),
    ]
    catalog = ItemsCatalogConfig(
        collections=(CollectionSpec("agent", "agent", "drawer", 2, ("apple",)),),
        projection=None,
        actions=actions,
        version="1.0",
        item_types=[_apple(programs={"inspect": []})],
        arena_capacity=13,
        max_items_in_world=10,
    )
    assert catalog.action_names() == ("CHECK", "OPEN")
    assert catalog.candidates(actions[0]) == catalog.candidates(actions[1]) == ("apple",)
    with pytest.raises(ValidationError, match="Duplicate object action names"):
        ItemsCatalogConfig.model_validate({**catalog.model_dump(by_alias=True, exclude_unset=True), "actions": [actions[0], actions[0]]})


def test_programs_reject_distribution_alias():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _apple(programs={"roll": [{"distribution": "uniform"}]})


def test_program_name_must_be_an_identifier():
    with pytest.raises(ValidationError, match="identifier"):
        _apple(programs={"not a name": []})
