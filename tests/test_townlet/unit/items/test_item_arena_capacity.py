"""Ground spawn limits, live arena capacity and collection membership are independent."""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.item_catalog import smoke_item_catalog
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.config.items_config import ItemsCatalogConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

ITEMS_SMOKE = Path("configs/test/items_smoke")
LEVEL = "L0_smoke"


def _without_bag(tmp_path: Path, *, ground_capacity: int) -> Path:
    pack = tmp_path / "items_smoke"
    shutil.copytree(ITEMS_SMOKE, pack, ignore=shutil.ignore_patterns(".compiled"))
    items_path = pack / "items.yaml"
    items = yaml.safe_load(items_path.read_text())
    items["items"].update(max_items_in_world=ground_capacity, arena_capacity=ground_capacity, projection=None, actions=[])
    for item in items["items"]["item_types"]:
        del item["programs"]["take"], item["programs"]["release"]
    items_path.write_text(yaml.safe_dump(items, sort_keys=False))
    groups_path = pack / "groups.yaml"
    groups = yaml.safe_load(groups_path.read_text())
    members = agent_members(groups)
    members.remove(next(member for member in members if member["id"] == "bag"))
    for group in groups["groups"]["groups"]:
        if group["kind"] == "item":
            group["capacity"] = max(1, ground_capacity)
    groups_path.write_text(yaml.safe_dump(groups, sort_keys=False))
    return pack


def test_items_on_the_ground_with_no_inventory_compile_and_spawn(tmp_path: Path) -> None:
    """Inventory is absent when the agent has no bag."""
    pack = _without_bag(tmp_path, ground_capacity=10)

    compiled = UniverseCompiler().compile(pack, use_cache=False)

    assert compiled.items_catalog is not None
    assert compiled.items_catalog.projection is None
    assert compiled.items_catalog.arena_capacity == 10
    assert compiled.items_catalog.collections == ()
    assert compiled.items_hash is not None
    assert compiled.get_level(LEVEL).items_appearance is not None

    env, step = start_vector_action_episode(compiled, level=LEVEL, worlds=("a", "b"))
    assert env.item_manager is not None
    assert Counter(item.item_type for item in env.item_manager.worlds[0].active.values()) == Counter({"apple": 3, "medkit": 1})

    # A program without an action stays dormant.
    action_names = {action.name for action in compiled.get_level(LEVEL).runtime_action_space.actions}
    assert "GET" not in action_names
    assert not {name for name in action_names if name.startswith(("USE_SLOT_", "DROP_SLOT_"))}


def test_item_types_declared_into_an_empty_arena_refuse_at_parse(tmp_path: Path) -> None:
    pack = _without_bag(tmp_path, ground_capacity=0)

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)

    issues = caught.value.issues
    assert len(issues) == 2, str(caught.value)
    groups = pack / "groups.yaml"
    lines = [line.strip() for line in groups.read_text().splitlines()]
    capacity_line = lines.index("capacity: 1", lines.index("- name: apple")) + 1
    catalog = pack / "items.yaml"
    arena_line = [line.strip() for line in catalog.read_text().splitlines()].index("arena_capacity: 0") + 1
    assert {issue.location for issue in issues} == {f"{groups}:{capacity_line}", f"{catalog}:{arena_line}"}
    for issue in issues:
        assert issue.code == ErrorCode.LOAD_ERROR
        assert "above the pooled arena size 0" in issue.message
        assert "items.arena_capacity" in issue.message


def test_catalog_dto_states_the_arena_rule() -> None:
    base = {
        "version": "1.0",
        "item_types": [],
        "collections": (),
        "projection": None,
        "actions": [],
        "arena_capacity": 0,
        "max_items_in_world": 0,
    }
    item = smoke_item_catalog().item_types[0].model_copy(update={"capacity": 1, "programs": {}})

    assert not ItemsCatalogConfig.model_validate(base).has_arena
    detached = ItemsCatalogConfig.model_validate({**base, "item_types": [item], "arena_capacity": 1})
    assert detached.has_arena and detached.max_items_in_world == 0
    with pytest.raises(ValidationError, match="max_items_in_world exceeds arena_capacity"):
        ItemsCatalogConfig.model_validate({**base, "max_items_in_world": 1})


def test_empty_catalog_with_no_arena_lowers_to_no_catalog(test_config_pack_path: Path) -> None:
    """`configs/test/model_config/items.yaml` declares `item_types: []` at 0/0: no items, exactly
    as an absent declaration says."""
    compiled = UniverseCompiler().compile(test_config_pack_path, use_cache=False)

    assert compiled.items_catalog is None
    assert compiled.items_hash is None
