"""Check projected geometry and joins at the network boundary, including on CUDA."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.agent.networks import TokenSetEncoder
from townlet.agent.token_input import TokenInputAssembler
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import identity_keys
from townlet.universe.errors import CompilationError

DEVICES = ("cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]))


def _observed(env, type_name):
    spec = env.token_spec
    layout = spec.compact_layout().get_type(type_name)
    observation = env._get_observations()
    compact = observation[:, layout.start : layout.end].view(len(env.world_ids), layout.capacity, layout.compact_row_width)
    rows = TokenInputAssembler(spec).to(env.device).expand_type(type_name, compact)
    features = ("presence",) + spec.get_type(type_name).payload_features
    return {name: rows[:, :, i] for i, name in enumerate(features)}, rows


@pytest.mark.parametrize("device", DEVICES)
def test_ground_items_join_their_own_state_in_each_world(tmp_path, device):
    pack = shutil.copytree("configs/test/item_profile_rows", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    # A non-power-of-two capacity exercises exact float32 equality on CUDA.
    catalog = pack / "items.yaml"
    catalog.write_text(
        catalog.read_text().replace("max_items_in_world: 2", "max_items_in_world: 7").replace("arena_capacity: 2", "arena_capacity: 7")
    )
    groups = pack / "groups.yaml"
    groups.write_text(groups.read_text().replace("capacity: 2", "capacity: 7"))
    appearance = pack / "levels/L0_items/items.yaml"
    appearance.write_text(appearance.read_text().replace("spawn_count: 2", "spawn_count: 7"))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env = create_world_environment(universe, level="L0_items", worlds=("first", "second"), device=device)
    start_manual_episode(env)
    # Each item slot has different values in the two worlds.
    values = torch.arange(1, 15, device=device).view(2, 7).float() / 16
    env.vfs_registry.item_vfs[:, 0] = values.flatten()
    items, _ = _observed(env, "item")
    variables, _ = _observed(env, "variable_element")
    assert items["presence"].all() and not items["carried"].any()
    assert not items["owner_slot_applicable"].any() and not items["owner_slot"].any()
    expected = torch.tensor([slot / 7 for slot in range(7)], dtype=torch.float32, device=device)
    assert torch.equal(items["item_slot"], expected.expand(2, -1))
    # Reverse state rows before joining. Only the payload is available to the brain.
    match = variables["owner_slot_applicable"].bool() & variables["presence"].bool()
    joined = (items["item_slot"][:, :, None] == variables["owner_slot"].flip(1)[:, None, :]) & match.flip(1)[:, None, :]
    assert (joined.sum(-1) == 1).all()
    assert torch.equal((joined * variables["value_0"].flip(1)[:, None, :]).sum(-1), values)
    keys = identity_keys(env.token_spec)
    assert not keys["item"]
    assert keys["variable_element"][1] == keys["variable_element"][2]


def _walls(tmp_path: Path, cells, *, cap, boundary="clamp"):
    pack = shutil.copytree("configs/test/effects_smoke", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels/L0_effects/arena.yaml"
    doc = yaml.safe_load(path.read_text())
    arena = doc["arena"]
    arena["axes"] = [{"size": 40, "boundary": boundary}, {"size": 40, "boundary": "clamp"}]
    arena["blocked"] = cells
    arena["max_structure_regions"] = cap
    path.write_text(yaml.safe_dump(doc))
    return pack


def test_cap_counts_components_and_refuses_diagonal_contact(tmp_path):
    pack = _walls(tmp_path, [[8, 8], [9, 9]], cap=1)
    with pytest.raises(CompilationError, match=r"2 blocked regions.*max_structure_regions"):
        UniverseCompiler().compile(pack, use_cache=False)


@pytest.mark.parametrize("device", DEVICES)
def test_one_large_wall_reports_only_each_observers_visible_cells(tmp_path, device):
    cells = [[x, y] for x in range(8, 38) for y in range(8, 38)]
    pack = _walls(tmp_path, cells[::-1] + [[8, 8]], cap=1)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    restored = CompiledUniverse.from_dict(universe.to_dict())
    env = create_world_environment(restored, level="L0_effects", worlds=("left", "right", "far"), device=device)
    start_manual_episode(env)
    env.positions[:] = torch.tensor([[7, 8], [38, 37], [0, 0]], device=device)
    assert env.token_spec.census["structure"] == 1
    full, _ = _observed(env, "structure")
    assert full["presence"].all()
    assert full["position_0"][:, 0].tolist() == pytest.approx([8 / 39] * 3)
    assert full["extent_max_1"][:, 0].tolist() == pytest.approx([29 / 39] * 3)
    assert full["log_visible_cells"][:, 0].tolist() == pytest.approx([math.log1p(900) / (1.0 + math.log1p(900))] * 3)
    env.partial_observability = True
    env.vision_range = 0.05  # Manhattan radius one, one cell on each side and none at (0, 0).
    partial, rows = _observed(env, "structure")
    assert partial["presence"][:, 0].tolist() == [1.0, 1.0, 0.0]
    assert not rows[2].any()
    for axis in (0, 1):
        assert partial[f"position_{axis}"][:, 0].tolist() == pytest.approx([8 / 39, 37 / 39, 0.0])
        assert not partial[f"extent_min_{axis}"].any() and not partial[f"extent_max_{axis}"].any()
    assert partial["egocentric_0"][:, 0].tolist() == pytest.approx([1 / 39, -1 / 39, 0.0])
    assert partial["log_visible_cells"][:, 0].tolist() == pytest.approx([math.log1p(1) / (1.0 + math.log1p(1))] * 2 + [0.0])
    # Extending the wall out of range cannot move any payload lane.
    other = UniverseCompiler().compile(_walls(tmp_path / "small", [[8, 8]], cap=1), use_cache=False)
    small = create_world_environment(other, level="L0_effects", worlds=("left",), device=device)
    start_manual_episode(small)
    small.positions[:] = env.positions[:1]
    small.partial_observability = True
    small.vision_range = 0.05
    assert torch.equal(_observed(small, "structure")[1], rows[:1])


@pytest.mark.parametrize("device", DEVICES)
def test_partial_wall_segments_stay_separate_across_worlds_and_the_wrap_seam(tmp_path, device):
    pack = _walls(tmp_path, [[38, 15], [39, 15], [0, 15], [3, 15]], cap=2, boundary="wrap")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env = create_world_environment(universe, level="L0_effects", worlds=("seam", "near", "middle", "far"), device=device)
    start_manual_episode(env)
    env.positions[:] = torch.tensor([[39, 16], [2, 15], [1, 15], [15, 20]], device=device)
    env.partial_observability = True
    env.vision_range = 0.1  # Manhattan radius two.
    obs, rows = _observed(env, "structure")
    assert torch.equal(rows, _observed(env, "structure")[1])
    assert obs["presence"].tolist() == [[1, 0], [1, 1], [1, 1], [0, 0]]
    assert not rows[3].any() and not rows[0, 1].any()
    assert obs["extent_min_0"][:, 0].tolist() == pytest.approx([-2 / 39, 0, -1 / 39, 0])
    assert not obs["extent_max_0"].any() and not obs["extent_min_0"][:, 1].any()
    for index, counts in enumerate(((3, 0), (1, 1), (2, 1), (0, 0))):
        assert obs["log_visible_cells"][index].tolist() == pytest.approx([math.log1p(n) / (1.0 + math.log1p(n)) for n in counts])


@pytest.mark.parametrize("device", DEVICES)
def test_wrap_is_orthogonal_contact_but_diagonal_is_a_separate_region(tmp_path, device):
    pack = _walls(tmp_path, [[39, 9], [0, 9], [1, 10]], cap=3, boundary="wrap")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env = create_world_environment(universe, level="L0_effects", worlds=("one",), device=device)
    start_manual_episode(env)
    env.positions[:] = torch.tensor([[39, 8]], device=device)
    full, _ = _observed(env, "structure")
    assert full["position_0"][0].tolist() == pytest.approx([0.0, 1 / 39])
    assert full["egocentric_0"][0].tolist() == pytest.approx([1 / 39, 2 / 39])
    assert full["extent_min_0"][0].tolist() == pytest.approx([-1 / 39, 0.0])
    assert not full["extent_max_0"].any()
    env.partial_observability = True
    env.vision_range = 0.05
    partial, rows = _observed(env, "structure")
    assert partial["position_0"][0].tolist() == [1.0, 0.0]
    assert not partial["extent_min_0"].any()
    assert not rows[0, 1].any()


@pytest.mark.parametrize("mapped", [True, False])
@pytest.mark.parametrize("invalid", ["missing", None, True, -1, 1.0, "2"])
def test_each_grid_spelling_requires_explicit_nonnegative_integer_cap(tmp_path, mapped, invalid):
    name = "two_rooms" if mapped else "effects_smoke"
    pack = shutil.copytree(Path("configs/test") / name, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = next(pack.glob("levels/*/arena.yaml"))
    doc = yaml.safe_load(path.read_text())
    if invalid == "missing":
        del doc["arena"]["max_structure_regions"]
    else:
        doc["arena"]["max_structure_regions"] = invalid
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(CompilationError, match=r"arena\.yaml.*max_structure_regions"):
        UniverseCompiler().compile(pack, use_cache=False)


def test_map_over_cap_names_inherited_declaration_and_rejects_invalid_cache(tmp_path):
    pack = shutil.copytree("configs/test/two_rooms", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    source = next(pack.glob("levels/*/arena.yaml")).rename(pack / "floor.yml")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    payload = universe.to_dict()
    payload["all_levels"]["L1_two_rooms"]["arena"]["arena"]["max_structure_regions"] = 1
    with pytest.raises(ValueError, match=r"2 blocked regions.*max_structure_regions=1"):
        CompiledUniverse.from_dict(payload)
    source.write_text(source.read_text().replace("max_structure_regions: 2", "max_structure_regions: 1"))
    line = next(n for n, s in enumerate(source.read_text().splitlines(), 1) if "max_structure_regions" in s)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(
        issue.location == f"{source}:{line}" and "2 blocked regions" in issue.message and "max_structure_regions=1" in issue.message
        for issue in caught.value.issues
    ), str(caught.value)


def test_nd_regions_and_keys_are_canonical_and_cover_every_cell(tmp_path):
    pack = shutil.copytree("configs/test/gridnd_4d_pack", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels/L0_test/arena.yaml"
    doc = yaml.safe_load(path.read_text())

    def compile_cells(cells, cap):
        doc["arena"].update(blocked=cells, max_structure_regions=cap)
        path.write_text(yaml.safe_dump(doc))
        return UniverseCompiler().compile(pack, use_cache=False).get_level("L0_test")

    # Connected in the third and fourth dimensions. Only diagonal contact with the last cell.
    cells = [[0, 0, 1, 1], [0, 0, 2, 1], [0, 0, 2, 2], [0, 0, 3, 3]]
    base = compile_cells(cells, 2)
    assert base.token_spec.census["structure"] == 2
    same = compile_cells(cells[::-1] + cells[:1], 2)
    assert (same.arena_hash, same.layout_hash, same.token_spec) == (base.arena_hash, base.layout_hash, base.token_spec)
    extra_room = compile_cells(cells, 9)
    assert extra_room.arena_hash != base.arena_hash and extra_room.token_spec == base.token_spec
    # Keep the first coordinate, count and bounding box, move an interior member.
    reshaped = compile_cells([cells[0], [0, 0, 1, 2], *cells[2:]], 2)
    assert reshaped.layout_hash != base.layout_hash and reshaped.token_type_schema_hash == base.token_type_schema_hash
    before = identity_keys(base.token_spec)["structure"]
    after = identity_keys(reshaped.token_spec)["structure"]
    assert before[0] != after[0] and before[1] == after[1]


def test_equal_shaped_regions_are_positioned_under_none_and_distinct_under_learned(tmp_path):
    pack = shutil.copytree("configs/test/token_none_distinct", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels/L0_distinct/arena.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["arena"].update(blocked=[[0, 0], [0, 1], [4, 0], [4, 1]], max_structure_regions=2)
    path.write_text(yaml.safe_dump(doc))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env = create_world_environment(universe, level="L0_distinct", worlds=("one",), device="cpu")
    obs, _ = start_manual_episode(env)
    spec = env.token_spec
    layout = spec.compact_layout().get_type("structure")
    swapped = obs.clone()
    walls = obs[:, layout.start : layout.end].view(1, 2, layout.compact_row_width)
    assert walls[0, :, layout.dynamic_features.index("position_0")].tolist() == [0.0, 1.0]
    swapped[:, layout.start : layout.end] = walls.flip(1).flatten(1)
    config = env.level.brain.encoder
    assert config.slot_identity == "none"
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        none = TokenSetEncoder(spec, config).double()
        assert none.slot_embeddings is None
        torch.testing.assert_close(none(obs.double()), none(swapped.double()), atol=1e-12, rtol=0)
        learned = TokenSetEncoder(spec, config.model_copy(update={"slot_identity": "learned"})).double()
        assert learned.slot_embeddings["structure"].shape[0] == 2
        learned.slot_embeddings["structure"].normal_()
        assert (learned(obs.double()) - learned(swapped.double())).abs().max() > 1e-6


def _tool_pair(tmp_path, worlds, disclosure, *, vision=None, device="cpu"):
    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit

    pack = shutil.copytree("configs/test/items_smoke", tmp_path / "pair", ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / "L0_smoke"
    with edit(level / "arena.yaml") as doc:
        doc["arena"]["spawn"] = {"type": "fixed", "at": [1, 1]}
    if vision is not None:
        with edit(level / "level.yaml") as doc:
            doc["level"].update(active_vision="partial", vision_range=vision)
    with edit(level / "items.yaml") as doc:
        for row in doc["items_appearance"]["items"]:
            row["spawn_count"] = 2 if row["item_type"] == "medkit" else 0
    with edit(pack / "groups.yaml") as doc:
        agent = next(group for group in doc["groups"]["groups"] if group["kind"] == "agent")
        agent["members"].append(dict(id="locker", type="collection", holds=["medkit"], capacity=2))
    with edit(pack / "effects.yaml") as doc:
        for definition in doc["effects"]["effect_definitions"]:
            definition["subject_disclosure"] = disclosure
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    restored = CompiledUniverse.from_dict(compiled.to_dict())
    env = create_world_environment(restored, level="L0_smoke", worlds=worlds, device=device)
    start_manual_episode(env)
    manager = env.item_manager
    for lane, _ in enumerate(worlds):
        first, second = manager.items_in_world(lane)
        for tool, wear, x in ((first, 25.0, 1), (second, 75.0, 4)):
            assert manager.place_item(tool.instance_id, (x, 1)) is tool
            env.vfs_registry.write_item("medkit", "durability", wear, tool.vfs_index, writer="engine")
        assert manager.collections.add(lane, "bag", first, slot=2, owner=None)
    return env


def _apply_tool_effect(env, lane, index, intensity=1.0):
    tool = env.item_manager.items_in_world(lane)[index]
    return env.effect_manager.spawn_effect(
        "wear_and_tear",
        tool.vfs_index,
        intensity,
        env.global_tick,
        vfs_registry=env.vfs_registry,
        item_manager=env.item_manager,
        world=lane,
    )


@pytest.mark.parametrize("worlds", [("left", "right"), ("right", "left")])
@pytest.mark.parametrize("device", DEVICES)
def test_effect_and_wear_join_by_live_item_independent_of_projection(tmp_path, worlds, device):
    env = _tool_pair(tmp_path, worlds, "visible", device=device)
    for lane, world in enumerate(worlds):
        _apply_tool_effect(env, lane, int(world == "right"))
    slots = env._effect_slot_batch()
    assert slots.owner_slot.tolist() == [[int(world == "right")] for world in worlds]
    manager = env.item_manager
    for swapped in (False, True):
        if swapped:
            for lane, _ in enumerate(worlds):
                first, second = manager.items_in_world(lane)
                manager.place_item(first.instance_id, (4, 1))
                manager.place_item(second.instance_id, (1, 1))
                assert manager.collections.remove(lane, "bag", first, owner=None)
                assert manager.collections.add(lane, "locker", first, slot=1, owner=None)
                assert manager.collections.add(lane, "bag", second, slot=0, owner=None)
        items, _ = _observed(env, "item")
        wear, _ = _observed(env, "variable_element")
        effects, rows = _observed(env, "effect")
        for lane, world in enumerate(worlds):
            subject = int(world == "right")
            assert effects["owner_slot_applicable"][lane, 0].item() == 1.0
            assert not rows[lane, 1:].any()
            join = effects["owner_slot"][lane, 0]
            assert join == items["item_slot"][lane, subject]
            state = (wear["owner_slot"][lane] == join) & wear["owner_slot_applicable"][lane].bool()
            assert wear["value_0"][lane, state].tolist() == ([0.75] if subject else [0.25])
            assert items["owner_slot_applicable"][lane, :2].tolist() == ([0.0, 1.0] if swapped else [1.0, 0.0])
            assert items["owner_slot"][lane, int(swapped)].item() == pytest.approx(0.0 if swapped else 2 / 3)


def test_hidden_associations_leave_every_policy_input_unchanged(tmp_path):
    def read(root, subject):
        env = _tool_pair(root, ("worker",), "hidden")
        # Hold the first target fixed, then vary whether the next effect shares a subject.
        _apply_tool_effect(env, 0, 1, 2.0)
        _apply_tool_effect(env, 0, 0, 1.0)
        definition = env.effect_manager.catalog.effects["food_decay"]
        env.effect_manager.spawn_effect(
            definition.id,
            env.item_manager.items_in_world(0)[subject].vfs_index,
            3.0,
            0,
            vfs_registry=env.vfs_registry,
            item_manager=env.item_manager,
            world=0,
        )
        effects, rows = _observed(env, "effect")
        assert effects["presence"].sum() == 3 and not rows[0, 3:].any()
        assert not effects["owner_slot_applicable"].any() and not effects["owner_slot"].any()
        return env._get_observations(), env.get_action_masks(), env.effect_records_for_lane(0)

    left = read(tmp_path / "left", 0)
    right = read(tmp_path / "right", 1)
    assert torch.equal(left[0].view(torch.int32), right[0].view(torch.int32))
    assert torch.equal(left[1], right[1])
    for slot, record in enumerate((left[2], right[2])):
        (entry,) = [effect for effect in record if effect["effect"] == "food_decay"]
        assert entry["subject_slot"] == slot and entry["item_instance"] == slot


def test_subject_permissions_are_hashed_and_revalidated_on_load(tmp_path):
    visible = _tool_pair(tmp_path / "visible", ("worker",), "visible")
    hidden = _tool_pair(tmp_path / "hidden", ("worker",), "hidden")
    assert visible.universe.effects_hash != hidden.universe.effects_hash
    assert visible.level.layout_hash == hidden.level.layout_hash
    payload = hidden.universe.to_dict()
    payload["compiled_effect_catalog"]["effects"]["wear_and_tear"]["subject_disclosure"] = "visible"
    with pytest.raises(ValueError, match="compiled_effect_catalog"):
        CompiledUniverse.from_dict(payload)
    payload = hidden.universe.to_dict()
    payload["all_levels"]["L0_smoke"]["token_spec"]["encoding_version"] = "token-2.1"
    with pytest.raises(ValueError, match="encoding"):
        CompiledUniverse.from_dict(payload)


def test_visible_association_is_withheld_outside_sight_and_restored_when_carried(tmp_path):
    env = _tool_pair(tmp_path, ("worker",), "visible", vision=0.25)
    _apply_tool_effect(env, 0, 1)
    effects, _ = _observed(env, "effect")
    assert effects["presence"].sum() == 1
    assert not effects["owner_slot_applicable"].any() and not effects["owner_slot"].any()
    second = env.item_manager.items_in_world(0)[1]
    env.item_manager.attach_item(second.instance_id, index=0, is_item=False)
    effects, _ = _observed(env, "effect")
    assert effects["owner_slot_applicable"][0, 0] == 1
    assert effects["owner_slot"][0, 0].item() == pytest.approx(1 / env.items_per_world)


@pytest.mark.parametrize("disclosure", ["visible", "hidden"])
def test_affordance_subject_uses_compiled_slot_and_the_same_visibility_as_its_owner(tmp_path, disclosure):
    from tests.test_townlet.helpers.group_declarations import agent_members
    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit

    pack = shutil.copytree("configs/default_curriculum", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    with edit(pack / "effects.yaml") as doc:
        doc["effects"]["max_active_effects"] = {"agent": 0, "item": 0, "affordance": 1, "global": 0}
        doc["effects"]["effect_definitions"].append(
            dict(
                id="marker",
                scope="affordance",
                duration=3,
                reapply_policy="renew",
                observable=True,
                subject_disclosure=disclosure,
                on_spawn=[],
                on_tick=[],
                on_despawn=[],
                on_interrupt=[],
            )
        )
    with edit(pack / "affordances.yaml") as doc:
        doc["affordances"]["affordances"].reverse()
        declared = [entry["name"] for entry in doc["affordances"]["affordances"]]
    level = "L2_partial_observability"
    with edit(pack / "groups.yaml") as doc:
        agent_members(doc).append(
            dict(
                id="offer_index",
                type="int",
                initial_value=0,
                lifetime="episode",
                expression=None,
                bounds=None,
                readable_by=["engine"],
                writable_by=["engine"],
                exposed_to=[],
            )
        )
    subjects = {"a": "EAT", "b": "DOCTOR"}
    commands = {
        f"MARK_{name}": [
            dict(modify="offer_index", value=str(declared.index(name))),
            dict(spawn_effect="marker", target="offer_index", intensity=1.0),
        ]
        for name in subjects.values()
    }
    commands["CLEAR_MARK"] = [dict(interrupt_effect="marker", target="offer_index", which="all", if_absent="error")]
    with edit(pack / "actions.yaml") as doc:
        for action, command in commands.items():
            doc["actions"]["custom_actions"].append(
                dict(name=action, when="true", source_affordance=None, writes=[], commands=command, description=action)
            )
    with edit(pack / "levels" / level / "level.yaml") as doc:
        doc["level"]["enabled_actions"]["custom"].extend(commands)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    observations = {}
    for worlds in (("a", "b"), ("b", "a")):
        env = create_world_environment(universe, level=level, worlds=worlds, device="cpu")
        _, step = start_manual_episode(env)
        assert env.affordance_names == declared
        marking = torch.tensor([env.action_ids[f"MARK_{subjects[world]}"] for world in worlds])
        step(marking)
        assert len(env.effect_manager.get_all_active_effects()) == 2
        step(torch.full((2,), env.action_ids["CLEAR_MARK"]))
        assert not env.effect_manager.get_all_active_effects()
        step(marking)
        for lane, world in enumerate(worlds):
            name = subjects[world]
            slot = env.affordance_slots[name]
            assert env.token_spec.get_type("affordance").slot_bindings[slot].filler_ref == name
            assert slot == {"EAT": 13, "DOCTOR": 0}[name]
            env.positions[lane] = env.affordance_positions[lane, slot]
            assert env.effect_records_for_lane(lane)[0]["subject_slot"] == slot
        effects, rows = _observed(env, "effect")
        targets, _ = _observed(env, "affordance")
        for lane, world in enumerate(worlds):
            slot = env.affordance_slots[subjects[world]]
            assert targets["presence"][lane, slot] == 1
            assert effects["presence"][lane, 0] == 1 and not rows[lane, 1:].any()
            assert effects["owner_slot_applicable"][lane, 0] == float(disclosure == "visible")
            expected = slot / env.token_spec.census["affordance"] if disclosure == "visible" else 0
            assert effects["owner_slot"][lane, 0].item() == pytest.approx(expected)
            if world in observations:
                assert torch.equal(rows[lane], observations[world])
            observations[world] = rows[lane].clone()
            env.positions[lane] = (env.positions[lane] + 4) % 8
        effects, _ = _observed(env, "effect")
        assert effects["presence"].sum() == 2 and not effects["owner_slot_applicable"].any()
