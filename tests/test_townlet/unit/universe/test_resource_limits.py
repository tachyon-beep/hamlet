"""Guardrail tests for config size limits."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import copy_config_pack, prepare_config_dir
from tests.test_townlet.helpers.group_declarations import agent_members, group, object_catalog, simple_behavior
from tests.test_townlet.helpers.item_catalog import collection_manager
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.demo.runner import DemoRunner
from townlet.universe.authoring import compile_result
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.validation import limits
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.limits import MAX_TENSOR_ELEMENTS

ITEMS_PACK = Path("configs/test/items_smoke")
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


def _write_items(config_dir: Path, count: int) -> None:
    names = [f"item_{idx}" for idx in range(count)]
    path = config_dir / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    groups["groups"]["groups"].extend(group(name, "item", []) for name in names)
    path.write_text(yaml.safe_dump(groups, sort_keys=False))
    items = object_catalog([simple_behavior(name) for name in names], ground=50, arena=50, projection=None)
    (config_dir / "items.yaml").write_text(yaml.safe_dump({"items": items}))


@pytest.mark.parametrize("count", [200, 201])
def test_each_catalog_index_reports_its_own_budget_and_source(tmp_path, monkeypatch, count):
    pack = prepare_config_dir(tmp_path)
    _write_items(pack, count)
    raw = ParsedPack.from_experiment_dir(pack)
    monkeypatch.setattr(limits, "MAX_INDEX_ENTRIES", 200)
    with pytest.raises(CompilationError) as caught:
        limits.validate_pack_limits(raw, pack, raw.source_map)
    messages = {issue.code: issue for issue in caught.value.issues}
    profile = messages["CONFIG_LIMIT_EXCEEDED"]
    assert f"Storage profile index needs {count+1} entries" in profile.message
    assert profile.location.startswith(str(pack / "groups.yaml"))
    if count == 200:
        assert len(messages) == 1
    else:
        catalog = messages["ITEM_TYPES_LIMIT_EXCEEDED"]
        assert "Item catalog index needs 201 entries" in catalog.message and "index budget 200" in catalog.message
        assert catalog.location.startswith(str(pack / "items.yaml"))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count", [199, 200, 201])
def test_catalog_and_profile_counts_warn_but_a_small_pool_still_runs(tmp_path: Path, count: int, device: str) -> None:
    pack = prepare_config_dir(tmp_path)
    _write_items(pack, count)
    result = compile_result(pack, cache="off")
    assert result.universe is not None, result.diagnostics
    notices = " ".join(d.message for d in result.diagnostics if d.code == "RESOURCE_WARNING")
    assert (f"{count} item types" in notices) == (count > 200)
    assert (f"{count + 1} storage profiles" in notices) == (count >= 200)
    env = create_world_environment(result.universe, level="L0_test", worlds=tuple(map(str, range(8))), device=device)
    obs, _ = start_manual_episode(env)
    assert obs.shape[0] == 8 and obs.device.type == device
    assert env.item_manager is not None and env.item_manager.items_per_world == 50
    assert len(env.vfs_registry.item_profiles) == count


def test_small_catalog_with_expensive_item_state_is_checked_before_allocation(tmp_path, monkeypatch):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    result = compile_result(pack, cache="off")
    assert result.universe is not None, result.diagnostics
    env = create_world_environment(result.universe, level="L0_smoke", worlds=("a", "b", "c", "d"), device="cpu")
    start_manual_episode(env)
    storage = env.vfs_registry.item_vfs
    assert storage.shape == (4 * 13, 2)
    assert any(
        d.code == "RESOURCE_ESTIMATE"
        and f"Pooled item state uses 4 × 13 × 2 = {storage.numel()} elements ({storage.nbytes} bytes" in d.message
        for d in result.diagnostics
    )
    raw = ParsedPack.from_experiment_dir(pack)
    # Isolate this budget from the larger effect rows in the example.
    raw = replace(raw, family_values={**raw.family_values, "effects": None})
    # Two columns in the widest item profile. All three types use the same pool.
    worlds = raw.levels["L0_smoke"].run.identity.worlds
    size = worlds * 13 * 2
    monkeypatch.setattr(limits, "MAX_TENSOR_ELEMENTS", size)
    limits.validate_pack_limits(raw, pack, raw.source_map)
    monkeypatch.setattr(limits, "MAX_TENSOR_ELEMENTS", size - 1)
    with pytest.raises(CompilationError, match="item state") as caught:
        limits.validate_pack_limits(raw, pack, raw.source_map)
    (issue,) = caught.value.issues
    assert f"{worlds} × 13 × 2 = {size}" in issue.message
    assert issue.location.startswith(str(pack / "items.yaml"))


def test_oversized_field_identifies_the_variable_and_shape_before_launch(tmp_path):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    agent_members(doc).append(
        {
            "id": "wide_history",
            "type": "tensor1d",
            "shape": [250_001],
            "initial_value_mode": "zeros",
            "expression": None,
            "lifetime": "episode",
            "bounds": None,
            "exposed_to": [],
            "readable_by": ["engine"],
            "writable_by": ["engine"],
        }
    )
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    result = compile_result(pack, cache="off")
    assert result.universe is None
    (issue,) = [d for d in result.diagnostics if d.code == "CONFIG_LIMIT_EXCEEDED"]
    assert "wide_history" in issue.message and "4 × 250001 = 1000004" in issue.message
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if "id: wide_history" in text)
    assert issue.location == f"{path}:{line}"


@pytest.mark.parametrize("device", DEVICES)
def test_large_collection_roster_preserves_all_columns_and_warns_again_before_launch(tmp_path, caplog, device):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    agent_members(doc).extend({"id": f"list_{i}", "type": "collection", "capacity": 1, "holds": ["coin"]} for i in range(257))
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    result = compile_result(pack, cache="off")
    assert result.universe is not None, result.diagnostics
    (notice,) = (d for d in result.diagnostics if d.code == "RESOURCE_WARNING")
    assert "268 declarations" in notice.message and "258 collections" in notice.message
    env = create_world_environment(result.universe, level="L0_smoke", worlds=("a", "b", "c", "d"), device=device)
    start_manual_episode(env)
    assert env.item_manager.collections.snapshot()._cells.numel() == 2080
    assert len(result.universe.get_level("L0_smoke").group_table.collections) == 258
    with DemoRunner(
        config_dir=pack, level_name="L0_smoke", db_path=tmp_path / "run.db", checkpoint_dir=tmp_path / "saves", max_episodes=0
    ) as runner:
        preflight = []
        runner.on_outputs_preflight = lambda: preflight.extend(caplog.messages)
        runner.run()
        assert any(notice.message in message for message in preflight)


@pytest.mark.parametrize("device", DEVICES)
def test_large_offer_roster_checks_real_position_storage(tmp_path, monkeypatch, device):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    level = pack / "levels/L0_smoke"
    names = ["energy_station", *(f"station_{i}" for i in range(100))]
    for path in (pack / "groups.yaml", level / "affordances.yaml", level / "level.yaml", level / "arena.yaml"):
        doc = yaml.safe_load(path.read_text())
        if "groups" in doc:
            doc["groups"]["groups"].extend(group(name, "affordance", []) for name in names[1:])
        if "affordances" in doc:
            rows = doc["affordances"]["affordances"]
            rows.extend({**deepcopy(rows[0]), "name": name} for name in names[1:])
        if "level" in doc:
            doc["level"]["enabled_affordances"] = names
        if "arena" in doc:
            doc["arena"]["placement"]["affordances"] = {name: {"type": "fixed", "at": [1, 1]} for name in names}
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
    result = compile_result(pack, cache="off")
    assert result.universe is not None, result.diagnostics
    assert any(d.code == "RESOURCE_WARNING" and "101 affordances" in d.message for d in result.diagnostics)
    env = create_world_environment(result.universe, level="L0_smoke", worlds=("a", "b", "c", "d"), device=device)
    start_manual_episode(env)
    assert env.affordance_positions.shape == (4, 101, 2)
    monkeypatch.setattr(limits, "MAX_TENSOR_ELEMENTS", env.affordance_positions.numel() - 1)
    with pytest.raises(CompilationError, match="4 × 101 × 2 = 808"):
        UniverseCompiler().compile(pack, use_cache=False)


EFFECTS_PACK = Path(__file__).resolve().parents[4] / "configs" / "test" / "effects_smoke"


@pytest.mark.parametrize("budget", [64, 65, 5_000_000])
def test_effect_slots_charge_the_actual_observation_batch(tmp_path: Path, budget: int) -> None:
    config_dir = copy_config_pack(EFFECTS_PACK, tmp_path)
    path = config_dir / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    data["effects"]["max_active_effects"]["agent"] = budget
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    result = compile_result(config_dir, cache="off")
    if budget > MAX_TENSOR_ELEMENTS:
        (issue,) = [d for d in result.diagnostics if d.code == "CONFIG_LIMIT_EXCEEDED"]
        assert result.universe is None and "max_active_effects" in issue.message
        assert f"× {budget} × 6" in issue.message and str(MAX_TENSOR_ELEMENTS) in issue.message
        assert issue.location.startswith(str(path))
        return
    universe = result.universe
    assert universe is not None
    level = universe.get_level("L0_effects")
    assert level.token_spec.census["effect"] == budget
    (estimate,) = [d for d in result.diagnostics if d.code == "RESOURCE_ESTIMATE"]
    assert f"{budget} effect slots" in estimate.message
    assert any(d.code == "RESOURCE_WARNING" and "effect rows per batch" in d.message for d in result.diagnostics) == (budget > 64)
    worlds = tuple(map(str, range(level.run.identity.worlds)))
    env = create_world_environment(universe, level="L0_effects", worlds=worlds, device="cpu")
    observed, _ = start_manual_episode(env)
    assert observed.shape == (len(worlds), level.token_spec.total_dims)


@pytest.mark.parametrize("count", [294, 295])
def test_object_actions_contribute_to_the_actual_mask_and_movement_table(tmp_path: Path, count: int, monkeypatch) -> None:
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    path = pack / "items.yaml"
    document = yaml.safe_load(path.read_text())
    actions = document["items"]["actions"]
    actions[:] = [{**actions[0], "name": f"TAKE_{index}"} for index in range(count)]
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    result = compile_result(pack, cache="off")
    assert result.universe is not None, result.diagnostics
    env = create_world_environment(result.universe, level="L0_smoke", worlds=("a", "b", "c", "d"), device="cpu")
    start_manual_episode(env)
    # Four moves, INTERACT and the author's WAIT.
    assert env.get_action_masks().shape == (4, 6 + count)
    assert any(f"{6 + count} actions including 4 moves" in d.message for d in result.diagnostics)
    assert any(d.code == "RESOURCE_WARNING" and "movement entries" in d.message for d in result.diagnostics) == (6 + count > 300)
    monkeypatch.setattr(limits, "MAX_TENSOR_ELEMENTS", 4 * (6 + count) - 1)
    with pytest.raises(CompilationError, match="legal action mask") as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(issue.location.startswith(str(path)) and f"4 × {6 + count}" in issue.message for issue in caught.value.issues)


def test_collections_share_the_vfs_declaration_limit_and_cite_the_excess_member(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(limits, "MAX_INDEX_ENTRIES", 200)
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    raw = ParsedPack.from_experiment_dir(pack)
    available = limits.MAX_INDEX_ENTRIES - len(raw.variables.declarations) - len(raw.groups.collections)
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
    with pytest.raises(CompilationError, match="VFS declaration index") as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.location == f"{path}:{line}"
    assert issue.code == "CONFIG_LIMIT_EXCEEDED"
    assert f"{limits.MAX_INDEX_ENTRIES + 1} entries (index budget {limits.MAX_INDEX_ENTRIES})" in issue.message


@pytest.mark.parametrize("slots", [256, 257])
def test_collection_tensor_tracks_eligible_owners_in_a_large_pool(tmp_path: Path, slots: int) -> None:
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    for path in (pack / "groups.yaml", pack / "items.yaml", pack / "levels/L0_smoke/run.yaml"):
        doc = yaml.safe_load(path.read_text())
        if "groups" in doc:
            groups = {g["name"]: g for g in doc["groups"]["groups"]}
            groups["coin"]["capacity"] = 512
            groups["medkit"]["capacity"] = 1
            groups["medkit"]["members"].append({"id": "contents", "type": "collection", "capacity": slots, "holds": ["coin"]})
        elif "items" in doc:
            doc["items"]["arena_capacity"] = 512
        else:
            doc["run"]["identity"]["worlds"] = 4
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
    result = compile_result(pack, cache="off")
    assert result.universe is not None, result.diagnostics
    assert any(d.code == "RESOURCE_WARNING" and f"reserves {slots} slots" in d.message for d in result.diagnostics) == (slots > 256)
    env = create_world_environment(result.universe, level="L0_smoke", worlds=("w0", "w1", "w2", "w3"), device="cpu")
    assert env.item_manager is not None
    cells = env.item_manager.collections.snapshot()._cells
    assert cells.numel() == 4 * (3 + 1 + slots) * 2
    assert any(d.code == "RESOURCE_ESTIMATE" and f"{cells.nbytes} tensor bytes" in d.message for d in result.diagnostics)


def test_collection_tensor_counts_only_the_widest_dynamic_group_plus_static_members(tmp_path: Path) -> None:
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    groups = pack / "groups.yaml"
    document = yaml.safe_load(groups.read_text())
    for owner in document["groups"]["groups"]:
        if owner["kind"] == "item":
            owner["members"].append({"id": "bounded", "type": "collection", "capacity": 256, "holds": ["coin"]})
    groups.write_text(yaml.safe_dump(document, sort_keys=False))
    run = pack / "levels" / "L0_smoke" / "run.yaml"
    settings = yaml.safe_load(run.read_text())
    # Three static slots. A dynamic row holds one owner pair and 256 slots shared
    # by all possible item groups. Every slot holds two tensor elements.
    elements = 2 * (3 + 13 * (1 + 256))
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
    specs = tuple(CollectionSpec("reader", "agent", f"list_{index}", 256, ("pass",)) for index in range(125))
    manager = collection_manager(specs=specs, projection=None)
    assert manager.collections.counts("list_124", group=None, owner_group=None).tolist() == [0, 0]
    # At most four binders, however many pooled items exist. Four now fit.
    dynamic = tuple(CollectionSpec("binder", "item", spec.name, spec.capacity, spec.holds) for spec in specs)
    assert collection_manager(specs=dynamic, projection=None).collections.snapshot()._cells.numel() == 2 * 4 * (1 + 125 * 256) * 2
    dynamic += tuple(CollectionSpec("binder", "item", f"more_{i}", 256, ("pass",)) for i in range(125))
    with pytest.raises(ValueError, match="Collection storage"):
        collection_manager(specs=dynamic, projection=None)
