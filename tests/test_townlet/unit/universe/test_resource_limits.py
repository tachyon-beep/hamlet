"""Guardrail tests for config size limits."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import copy_config_pack, prepare_config_dir
from tests.test_townlet.helpers.group_declarations import agent_members, group, object_catalog, simple_behavior
from tests.test_townlet.helpers.item_catalog import collection_manager
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.validation import limits
from townlet.universe.validation.limits import MAX_ACTIVE_EFFECTS_PER_SCOPE, MAX_ITEM_TYPES, MAX_VFS_PROFILES
from townlet.vfs.collections import MAX_COLLECTION_SIZE, CollectionSpec
from townlet.vfs.limits import MAX_TENSOR_ELEMENTS

ITEMS_PACK = Path("configs/test/items_smoke")


def _write_items(config_dir: Path, count: int) -> None:
    names = [f"item_{idx}" for idx in range(count)]
    path = config_dir / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    groups["groups"]["groups"].extend(group(name, "item", []) for name in names)
    path.write_text(yaml.safe_dump(groups, sort_keys=False))
    items = object_catalog([simple_behavior(name) for name in names], ground=50, arena=50, projection=None)
    (config_dir / "items.yaml").write_text(yaml.safe_dump({"items": items}))


def test_item_catalog_rejects_more_than_max_item_types(tmp_path: Path) -> None:
    """items.yaml should fail fast when item_types exceeds MAX_ITEM_TYPES."""
    config_dir = prepare_config_dir(tmp_path, name="too_many_items")
    _write_items(config_dir, MAX_ITEM_TYPES + 1)

    compiler = UniverseCompiler()
    with pytest.raises(CompilationError, match="item_types exceeds safety limit"):
        compiler.compile(config_dir, use_cache=False)


def test_item_catalog_limit_is_enforced_by_limits_validation_after_dto_load(tmp_path: Path) -> None:
    """Stage 1 should load DTOs; the limits validator should own safety limit policy."""
    config_dir = prepare_config_dir(tmp_path, name="too_many_items_limits_module")
    _write_items(config_dir, MAX_ITEM_TYPES + 1)

    raw = ParsedPack.from_experiment_dir(config_dir)

    with pytest.raises(CompilationError, match="item_types exceeds safety limit"):
        limits.validate_pack_limits(raw, config_dir, source_map=None)


def test_item_profile_group_count_is_capped(tmp_path: Path) -> None:
    """Named item groups are bounded independently of their variable counts."""
    config_dir = prepare_config_dir(tmp_path, name="too_many_profiles")
    # The agent profile plus MAX_VFS_PROFILES empty item groups crosses only the profile limit.
    _write_items(config_dir, MAX_VFS_PROFILES)
    compiler = UniverseCompiler()
    with pytest.raises(CompilationError, match="Variable storage profile count exceeds safety limit") as caught:
        compiler.compile(config_dir, use_cache=False)
    assert f"{MAX_VFS_PROFILES + 1} (max {MAX_VFS_PROFILES})" in str(caught.value)
    assert caught.value.issues[0].code == "CONFIG_LIMIT_EXCEEDED"
    assert caught.value.issues[0].location == f"{config_dir / 'groups.yaml'}:1"


EFFECTS_PACK = Path(__file__).resolve().parents[4] / "configs" / "test" / "effects_smoke"


@pytest.mark.parametrize("budget", [MAX_ACTIVE_EFFECTS_PER_SCOPE + 1, 5_000_000])
def test_effect_scope_budget_is_capped(tmp_path: Path, budget: int) -> None:
    """Each scope's effect budget multiplies into the observation width; an unbounded one
    (`agent: 5000000` compiled to a 30M-wide observation) is refused at the limits stage."""
    config_dir = tmp_path / "effect_budget"
    shutil.copytree(EFFECTS_PACK, config_dir, ignore=shutil.ignore_patterns(".compiled"))
    path = config_dir / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    data["effects"]["max_active_effects"]["agent"] = budget
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    with pytest.raises(CompilationError, match="max_active_effects") as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)
    assert f"agent: {budget} (max {MAX_ACTIVE_EFFECTS_PER_SCOPE})" in str(caught.value)
    assert caught.value.issues[0].code == "CONFIG_LIMIT_EXCEEDED"
    assert caught.value.issues[0].location.startswith(str(config_dir / "effects.yaml"))


def test_effect_scope_budget_at_the_cap_compiles(tmp_path: Path) -> None:
    config_dir = tmp_path / "effect_budget_cap"
    shutil.copytree(EFFECTS_PACK, config_dir, ignore=shutil.ignore_patterns(".compiled"))
    path = config_dir / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    data["effects"]["max_active_effects"]["agent"] = MAX_ACTIVE_EFFECTS_PER_SCOPE
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    UniverseCompiler().compile(config_dir, use_cache=False)


def test_object_actions_share_the_authored_action_limit_and_cite_the_first_excess_action(tmp_path: Path) -> None:
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    path = pack / "items.yaml"
    document = yaml.safe_load(path.read_text())
    actions = document["items"]["actions"]
    # This pack already declares one custom action (WAIT).
    actions[:] = [{**actions[0], "name": f"TAKE_{index}"} for index in range(limits.MAX_ACTIONS - 1)]
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    raw = ParsedPack.from_experiment_dir(pack)
    limits.validate_pack_limits(raw, pack, raw.source_map)

    actions.append({**actions[0], "name": "EXCESS"})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    line = next(index for index, text in enumerate(path.read_text().splitlines(), 1) if "name: EXCESS" in text)
    with pytest.raises(CompilationError, match="Too many actions") as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.location == f"{path}:{line}"
    assert issue.code == "CONFIG_LIMIT_EXCEEDED"
    assert f"{limits.MAX_ACTIONS + 1} (max {limits.MAX_ACTIONS})" in issue.message


def test_collections_share_the_vfs_declaration_limit_and_cite_the_excess_member(tmp_path: Path) -> None:
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    raw = ParsedPack.from_experiment_dir(pack)
    available = limits.MAX_VARIABLES - len(raw.variables.declarations) - len(raw.groups.collections)
    path = pack / "groups.yaml"
    document = yaml.safe_load(path.read_text())
    members = agent_members(document)
    for index in range(available):
        members.append({"id": f"list_{index}", "type": "collection", "capacity": 1, "holds": ["coin"]})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    raw = ParsedPack.from_experiment_dir(pack)
    limits.validate_pack_limits(raw, pack, raw.source_map)

    # A member of an item counts once, regardless of how many owners may be live.
    medkit = next(group for group in document["groups"]["groups"] if group["name"] == "medkit")
    medkit["members"].append({"id": "extras", "type": "collection", "capacity": 2, "holds": ["apple"]})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    line = next(index for index, text in enumerate(path.read_text().splitlines(), 1) if "id: extras" in text)
    with pytest.raises(CompilationError, match="Too many declarations") as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.location == f"{path}:{line}"
    assert issue.code == "CONFIG_LIMIT_EXCEEDED"
    assert f"{limits.MAX_VARIABLES + 1} (max {limits.MAX_VARIABLES})" in issue.message


def test_collection_tensor_counts_only_the_widest_dynamic_group_plus_static_members(tmp_path: Path) -> None:
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    groups = pack / "groups.yaml"
    document = yaml.safe_load(groups.read_text())
    for owner in document["groups"]["groups"]:
        if owner["kind"] == "item":
            owner["members"].append({"id": "bounded", "type": "collection", "capacity": MAX_COLLECTION_SIZE, "holds": ["coin"]})
    groups.write_text(yaml.safe_dump(document, sort_keys=False))
    run = pack / "levels" / "L0_smoke" / "run.yaml"
    settings = yaml.safe_load(run.read_text())
    # Three static slots. A dynamic row holds one owner pair and 256 slots shared
    # by all possible item groups. Every slot holds two tensor elements.
    elements = 2 * (3 + 13 * (1 + MAX_COLLECTION_SIZE))
    worlds = MAX_TENSOR_ELEMENTS // elements
    settings["run"]["identity"]["worlds"] = worlds
    run.write_text(yaml.safe_dump(settings, sort_keys=False))
    raw = ParsedPack.from_experiment_dir(pack)
    limits.validate_pack_limits(raw, pack, raw.source_map)
    settings["run"]["identity"]["worlds"] += 1
    run.write_text(yaml.safe_dump(settings, sort_keys=False))
    line = next(index for index, text in enumerate(run.read_text().splitlines(), 1) if "worlds:" in text)
    with pytest.raises(CompilationError, match="Collection storage") as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.location == f"{run}:{line}"
    assert issue.code == "CONFIG_LIMIT_EXCEEDED"
    assert f"{elements * (worlds + 1)} elements" in issue.message


def test_runtime_collection_budget_uses_actual_worlds_and_charges_only_dynamic_members_for_arena_rows() -> None:
    # The two-world fixture uses eight rows per world. Static lists are allocated
    # once per world and fit, while the same lists per arena row would overflow.
    specs = tuple(CollectionSpec("reader", "agent", f"list_{index}", MAX_COLLECTION_SIZE, ("pass",)) for index in range(125))
    manager = collection_manager(specs=specs, projection=None)
    assert manager.collections.counts("list_124", group=None, owner_group=None).tolist() == [0, 0]
    dynamic = tuple(CollectionSpec("binder", "item", spec.name, spec.capacity, spec.holds) for spec in specs)
    with pytest.raises(ValueError, match="Collection storage"):
        collection_manager(specs=dynamic, projection=None)
