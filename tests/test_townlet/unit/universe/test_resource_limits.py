"""What a large declaration costs, what the compiled form cannot hold and what a device cannot."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import copy_config_pack, prepare_config_dir
from tests.test_townlet.helpers.group_declarations import agent_members, group, object_catalog, simple_behavior
from tests.test_townlet.helpers.item_catalog import collection_manager
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.agent.networks import QNetwork
from townlet.config.brain_config import BrainConfig
from townlet.demo.runner import DemoRunner
from townlet.universe import storage
from townlet.universe.authoring import compile_result
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs.collections import CollectionSpec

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


def test_pooled_item_state_is_estimated_at_the_size_it_takes(tmp_path):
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


def _wide_field(pack: Path, shape: int) -> str:
    """Declare one hidden vector of ``shape`` values and return its source location."""
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    agent_members(doc).append(
        {
            "id": "wide_field",
            "type": "tensor1d",
            "shape": [shape],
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
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if "id: wide_field" in text)
    return f"{path}:{line}"


def test_a_field_past_a_million_elements_compiles_and_runs(tmp_path):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    _wide_field(pack, 300_000)
    env = create_world_environment(
        UniverseCompiler().compile(pack, use_cache=False), level="L0_smoke", worlds=("a", "b", "c", "d"), device="cpu"
    )
    start_manual_episode(env)
    assert env.vfs_registry.get("wide_field", reader="engine").shape == (4, 300_000)


def test_a_launch_is_refused_when_its_total_storage_exceeds_the_device(tmp_path, monkeypatch):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    location = _wide_field(pack, 1000)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    needs = storage.world_storage(universe, universe.get_level("L0_smoke"), worlds=4)
    total = sum(need.bytes for need in needs)
    assert total > max(need.bytes for need in needs) == 4 * 1000 * 4

    def launch():
        return create_world_environment(universe, level="L0_smoke", worlds=("a", "b", "c", "d"), device="cpu")

    monkeypatch.setattr(storage, "available_bytes", lambda device: total)
    launch()
    monkeypatch.setattr(storage, "available_bytes", lambda device: total - 1)
    allocated = []
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: allocated.append(args))
    with pytest.raises(storage.StorageRefusalError) as caught:
        launch()
    message = str(caught.value)
    assert f"declares {total} bytes of storage and cpu has {total - 1} bytes available" in message
    assert f"State of wide_field 4 × 1000 × 4 bytes = 16000 bytes (wide_field, {location})" in message
    assert not allocated


@pytest.mark.parametrize("size", [10**12, 10**20])
def test_a_mistyped_size_compiles_and_the_trainer_refuses_it_before_opening_outputs(tmp_path, size):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    location = _wide_field(pack, size)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    with pytest.raises(storage.StorageRefusalError, match=f"× {size} × 4 bytes") as caught:
        with DemoRunner(
            config_dir=pack, level_name="L0_smoke", db_path=outputs / "run.db", checkpoint_dir=outputs / "saves", max_episodes=1
        ) as runner:
            runner.run()
    assert location in str(caught.value)
    assert list(outputs.iterdir()) == []


def test_the_trainer_counts_replay_and_network_with_the_worlds(tmp_path):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    level = universe.get_level("L0_smoke")
    policy = universe.exploration_policy_for_level("L0_smoke")

    def rows(transitions, device):
        needs = storage.learner_storage(level, policy, worlds=4, transitions=transitions, device=torch.device(device))
        return next(need for need in needs if need.what == "Replay").shape[0]

    capacity = level.learner.replay.capacity
    assert level.learner.replay.type == "uniform"
    # A host fills reserved pages as rows arrive. An accelerator takes the whole buffer at once.
    assert (rows(10, "cpu"), rows(capacity + 10, "cpu"), rows(10, "cuda")) == (10, capacity, capacity)


STORED_PACKS = [
    ("configs/test/items_smoke", "L0_smoke"),
    ("configs/test/effects_smoke", "L0_effects"),
    ("configs/test/action_space/continuous1d", "L0"),
    ("configs/default_curriculum", "L3_temporal_mechanics"),
]


@pytest.mark.parametrize(("pack", "name"), STORED_PACKS)
def test_the_storage_list_matches_the_tensors_an_environment_holds(pack, name):
    universe = UniverseCompiler().compile(Path(pack), use_cache=False, write_cache=False)
    listed = {need.what: need for need in storage.world_storage(universe, universe.get_level(name), worlds=3)}
    env = create_world_environment(universe, level=name, worlds=("a", "b", "c"), device="cpu")
    observed, _ = start_manual_episode(env)
    held = {
        "Observations": observed,
        "Legal action masks": env.get_action_masks(),
        "Affordance positions": env.affordance_positions,
        **{f"State of {v.id}": env.vfs_registry.get(v.id, reader="engine") for v in universe.get_level(name).vfs_variables},
    }
    if env.item_manager is not None:
        held["Item state"] = env.vfs_registry.item_vfs
        held["Collection references"] = env.item_manager.collections.snapshot()._cells
    for what, tensor in held.items():
        assert listed[what].bytes == tensor.nbytes, what


@pytest.mark.parametrize(
    ("pack", "name"),
    [
        *STORED_PACKS,
        ("configs/test/brain_variants/recurrent", "L0_0_minimal"),
        ("configs/test/token_set_smoke", None),
        ("configs/test/trait_roles_a", None),
    ],
)
@pytest.mark.parametrize("change", ["declared", "six_layers", "dueling", "linear"])
def test_parameter_count_is_the_network_that_is_built(pack, name, change):
    universe = UniverseCompiler().compile(Path(pack), use_cache=False, write_cache=False)
    level = universe.get_level(name or next(iter(universe.all_levels)))
    data = level.brain.model_dump()
    if change == "six_layers":
        data["memory"] = {"type": "lstm", "hidden_size": 12, "num_layers": 6, "dropout": 0.1}
    elif change != "declared":
        hidden = [7, 5] if change == "dueling" else []
        stream = {"hidden": hidden, "activation": "relu"}
        data["head"] = {"type": "dueling_q", "value_stream": stream, "advantage_stream": stream, "layer_norm": True}
        if change == "linear" and data["encoder"]["type"] == "flat_mlp":
            data["encoder"] = {"type": "flat_mlp", "hidden": []}
    brain = BrainConfig.model_validate(data)
    actions = len(level.runtime_action_space.actions)
    network = QNetwork(brain, obs_dim=level.token_spec.total_dims, action_dim=actions, token_spec=level.token_spec)
    assert storage.parameter_count(brain, level.token_spec, actions) == sum(p.numel() for p in network.parameters())


@pytest.mark.parametrize("family", ["items", "effects"])
def test_a_mistyped_row_count_is_refused_from_the_declaration_alone(tmp_path, family):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    path = pack / f"{family}.yaml"
    doc = yaml.safe_load(path.read_text())
    if family == "items":
        doc["items"]["arena_capacity"] = 10**12
        doc["items"]["max_items_in_world"] = 10**12
    else:
        doc["effects"]["max_active_effects"] = {"global": 0, "agent": 10**12, "item": 0, "affordance": 0}
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(CompilationError, match="holds a separate record for each") as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.code == "CONFIG_LIMIT_EXCEEDED" and str(10**12) in issue.message
    assert issue.location.startswith(str(pack / "effects.yaml") if family == "effects" else str(pack))


def test_a_pack_of_two_thousand_items_runs(tmp_path):
    pack = copy_config_pack(ITEMS_PACK, tmp_path)
    for path, change in (
        (pack / "items.yaml", lambda doc: doc["items"].update(arena_capacity=2005, max_items_in_world=2005)),
        (pack / "groups.yaml", lambda doc: [g.update(capacity=2005) for g in doc["groups"]["groups"] if g["kind"] == "item"]),
        (pack / "levels/L0_smoke/items.yaml", lambda doc: doc["items_appearance"]["items"][0].update(spawn_count=2000)),
        (pack / "levels/L0_smoke/arena.yaml", lambda doc: doc["arena"].update(axes=[{"size": 64, "boundary": "clamp"}] * 2)),
    ):
        doc = yaml.safe_load(path.read_text())
        change(doc)
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env = create_world_environment(universe, level="L0_smoke", worlds=("a",), device="cpu")
    _, step = start_manual_episode(env)
    rows = [item.vfs_index for item in env.item_manager.live_items.values()]
    assert len(rows) >= 2000 and sorted(rows) == list(range(len(rows)))
    step(torch.tensor([env.action_ids["WAIT"]]))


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
def test_large_offer_roster_warns_and_places_every_offer(tmp_path, device):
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


EFFECTS_PACK = Path(__file__).resolve().parents[4] / "configs" / "test" / "effects_smoke"


@pytest.mark.parametrize("budget", [64, 65])
def test_effect_slots_charge_the_actual_observation_batch(tmp_path: Path, budget: int) -> None:
    config_dir = copy_config_pack(EFFECTS_PACK, tmp_path)
    path = config_dir / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    data["effects"]["max_active_effects"]["agent"] = budget
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    result = compile_result(config_dir, cache="off")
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
def test_object_actions_contribute_to_the_actual_mask_and_movement_table(tmp_path: Path, count: int) -> None:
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
    # Three static slots. A dynamic row holds one owner pair and 256 slots shared
    # by all possible item groups. Every slot holds two tensor elements.
    elements = 2 * (3 + 13 * (1 + 256))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    needs = storage.world_storage(universe, universe.get_level("L0_smoke"), worlds=5)
    (references,) = (need for need in needs if need.what == "Collection references")
    assert references.bytes == 5 * elements * 8
    assert ".bounded.capacity" in references.field and universe.source_map.lookup(references.key).startswith(f"{groups}:")


def test_collection_storage_uses_actual_worlds_and_charges_only_dynamic_members_for_arena_rows() -> None:
    # The two-world fixture uses eight rows per world. Static lists are allocated
    # once per world.
    specs = tuple(CollectionSpec("reader", "agent", f"list_{index}", 256, ("pass",)) for index in range(125))
    manager = collection_manager(specs=specs, projection=None)
    assert manager.collections.counts("list_124", group=None, owner_group=None).tolist() == [0, 0]
    # At most four binders, however many pooled items exist.
    dynamic = tuple(CollectionSpec("binder", "item", spec.name, spec.capacity, spec.holds) for spec in specs)
    assert collection_manager(specs=dynamic, projection=None).collections.snapshot()._cells.numel() == 2 * 4 * (1 + 125 * 256) * 2
