"""Visibility belongs to one publication, even when its input tensors are reused."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import copy_config_pack
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack
from townlet.environment import token_publishers as publishers
from townlet.environment.observation_encoder import TokenObservationEncoder
from townlet.environment.token_publishers import ItemSlotBatch, TokenPublishContext
from townlet.environment.vectorized_env import VectorizedHamletEnv


def _mixed_pack(tmp_path: Path) -> Path:
    """Expose station yield alongside the medkit's durability."""
    pack = copy_config_pack(Path("configs/test/items_smoke"), tmp_path)
    variables = pack / "groups.yaml"
    data = yaml.safe_load(variables.read_text())
    source = yaml.safe_load(Path("configs/test/affordance_yield/groups.yaml").read_text())
    station = next(g for g in data["groups"]["groups"] if g["name"] == "energy_station")
    declaration = next(m for g in source["groups"]["groups"] for m in g["members"] if m["id"] == "yield_amount")
    declaration["initial_value"] = 0.5
    station["members"].append(declaration)
    variables.write_text(yaml.safe_dump(data, sort_keys=False))
    return pack


@pytest.fixture
def env(tmp_path: Path) -> VectorizedHamletEnv:
    env = make_vectorized_env_from_pack(_mixed_pack(tmp_path), level_name="L0_smoke", num_agents=2)
    start_manual_episode(env)
    return env


def _encode_separately(env: VectorizedHamletEnv, ctx: TokenPublishContext) -> torch.Tensor:
    """Give each token type a separate publication, so no companion can reuse its owner's mask."""
    parts = []
    for schema in env.token_spec.types:
        if schema.capacity:
            spec = replace(env.token_spec, types=(schema,))
            group = env._observation_encoder._publishers[schema.type_name]
            encoder = TokenObservationEncoder(spec, group, env.device)
            parts.append(encoder.encode(env.num_agents, ctx))
    return torch.cat(parts, dim=1)


@pytest.mark.parametrize("vision", [None, 0.2], ids=["global", "partial"])
def test_each_mask_is_computed_once_and_refreshed_on_republication(env: VectorizedHamletEnv, vision: float | None) -> None:
    # One sparse column. Only world 0 carries the otherwise distant medkit.
    items = [env.item_manager.spawn_item(w, "medkit", (4, 4), current_tick=0) for w in range(2)]
    slot = items[0].vfs_index
    assert slot > 0 and items[1].vfs_index == env.items_per_world + slot
    batch = ItemSlotBatch(
        group_indices=None,
        slot_indices=torch.tensor([slot]),
        active=torch.tensor([[True], [True]]),
        positions=torch.tensor([[[4, 4]], [[4, 4]]]),
        vfs_rows=torch.tensor([[item.vfs_index] for item in items]),
        carried=torch.tensor([[True], [False]]),
        owner_slot=torch.tensor([[1], [-1]]),
    )
    ctx = replace(
        env._build_token_publish_context(),
        positions=torch.tensor([[4, 0], [1, 1]]),
        vision_range=vision,
        item_slots=batch,
    )
    with (
        patch.object(publishers, "item_slot_visibility", wraps=publishers.item_slot_visibility) as item,
        patch.object(publishers, "affordance_slot_visibility", wraps=publishers.affordance_slot_visibility) as station,
    ):
        expected = _encode_separately(env, ctx)
        assert (item.call_count, station.call_count) == (2, 2)  # Owner-only and state-only publications.
        item.reset_mock()
        station.reset_mock()
        first = env._observation_encoder.encode(2, ctx)
        assert torch.equal(first.view(torch.int32), expected.view(torch.int32))
        assert (item.call_count, station.call_count) == (1, 1)

        # New observation, same context. The station goes away, the carrier drops
        # its item and the other world loses its item altogether.
        ctx.affordance_deployed.zero_()
        batch.carried.zero_()
        batch.owner_slot.fill_(-1)
        batch.active[1, 0] = False
        second = env._observation_encoder.encode(2, ctx)
        assert (item.call_count, station.call_count) == (2, 2)

    assert not torch.equal(first, second)
    assert torch.equal(second.view(torch.int32), _encode_separately(env, ctx).view(torch.int32))
    rows = {
        env.token_spec.get_type(name).slot_bindings[index].filler_ref: (first[:, start:end], second[:, start:end])
        for name, index, start, end in env.token_spec.row_layout()
        if name == "variable_element"
    }
    durability, after_drop = rows[f"medkit.durability[{slot}]"]
    yield_amount, undeployed = rows["yield_amount[0]"]
    assert durability[:, 1].tolist() == [1.0, 1.0 if vision is None else 0.0]
    assert yield_amount[:, 1].tolist() == [0.5 if vision is None else 0.0, 0.5]
    assert after_drop[:, 1].tolist() == [1.0 if vision is None else 0.0, 0.0]
    assert not undeployed.any()


@pytest.mark.parametrize("empty", [False, True], ids=["missing", "empty"])
def test_no_live_columns_skip_item_visibility_for_both_publishers(env: VectorizedHamletEnv, empty: bool) -> None:
    batch = None
    if empty:
        batch = ItemSlotBatch(
            group_indices=None,
            slot_indices=torch.empty(0, dtype=torch.long),
            active=torch.empty((2, 0), dtype=torch.bool),
            positions=torch.empty((2, 0, 2), dtype=torch.long),
            vfs_rows=torch.empty((2, 0), dtype=torch.long),
            carried=torch.empty((2, 0), dtype=torch.bool),
            owner_slot=torch.empty((2, 0), dtype=torch.long),
        )
    ctx = replace(env._build_token_publish_context(), item_slots=batch, vision_range=0.2)
    with patch.object(publishers, "item_slot_visibility", wraps=publishers.item_slot_visibility) as item:
        observation = env._observation_encoder.encode(2, ctx)
        assert item.call_count == 0
    assert torch.equal(observation, _encode_separately(env, ctx))


def _wall_pack(tmp_path: Path, *, joined: bool, disclosure: str | None, capacity: int = 3) -> Path:
    """The visible ends and legal moves agree. Only the cells outside vision differ."""
    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit

    pack = copy_config_pack(Path("configs/test/effects_smoke"), tmp_path)
    level = pack / "levels" / "L0_effects"
    walls = [[x, y] for x in (2, 4) for y in (1, 2, 3)]
    if joined:
        walls.extend([[3, 1], [6, 6]])
        walls.reverse()
    with edit(level / "arena.yaml") as doc:
        arena = doc["arena"]
        arena.update(
            axes=[{"size": 7, "boundary": "clamp"}] * 2,
            blocked=walls,
            max_structure_regions=capacity,
            spawn={"type": "fixed", "at": [3, 3]},
        )
        if disclosure is None:
            arena.pop("structure_disclosure", None)
        else:
            arena["structure_disclosure"] = disclosure
        arena["placement"]["affordances"]["BED"]["at"] = [0, 0]
    with edit(level / "level.yaml") as doc:
        doc["level"].update(active_vision="partial", vision_range=0.25)
    return pack


@pytest.mark.parametrize("disclosure", ["local", "whole_region"])
def test_hidden_connection_changes_only_the_requested_region_report(tmp_path: Path, disclosure: str) -> None:
    from tests.test_townlet.helpers.manual_episode import create_world_environment
    from townlet.agent.token_input import TokenInputAssembler
    from townlet.universe.advisories import level_advisories
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.compiler import UniverseCompiler
    from townlet.universe.dto.token_spec import identity_keys

    def read(joined: bool):
        pack = _wall_pack(tmp_path / str(joined), joined=joined, disclosure=disclosure)
        product = UniverseCompiler().compile(pack, use_cache=False)
        restored = CompiledUniverse.from_dict(product.to_dict())
        level = restored.get_level("L0_effects")
        notices = [
            note.message
            for note in level_advisories(restored, level, restored.source_map, episodes=level.run.identity.episodes)
            if note.code.value == "SPATIAL_DISCLOSURE"
        ]
        assert any("connections outside vision" in note for note in notices) is (disclosure == "whole_region")
        env = create_world_environment(restored, level="L0_effects", worlds=("worker", "other"), device="cpu")
        start_manual_episode(env)
        assert env.positions.tolist() == [[3, 3], [3, 3]]
        env.positions[1] = torch.tensor([0, 6])  # Both layouts have no wall here.
        inputs = env._get_observations()
        schema = env.token_spec
        layout = schema.compact_layout().get_type("structure")
        compact = inputs[:, layout.start : layout.end].view(2, layout.capacity, layout.compact_row_width)
        rows = TokenInputAssembler(schema).expand_type("structure", compact)
        assert not rows[1].any()
        if disclosure == "local":
            assert layout.capacity == 3
            assert rows[0, :, 0].tolist() == [1.0, 1.0, 0.0]
            assert not rows[0, 2].any()
            assert all("region:" not in slot.filler_ref for slot in schema.get_type("structure").slot_bindings)
        else:
            assert rows[0, :, 0].tolist() == ([1.0, 0.0] if joined else [1.0, 1.0])
        return schema, identity_keys(schema), inputs, rows, env.get_action_masks()

    initial = read(False)
    changed = read(True)
    assert torch.equal(initial[4], changed[4])
    if disclosure == "local":
        assert initial[:2] == changed[:2]
        for index in (2, 3):
            assert torch.equal(initial[index].view(torch.int32), changed[index].view(torch.int32))
    else:
        assert initial[1] != changed[1]
        assert not torch.equal(initial[2], changed[2])


@pytest.mark.parametrize("disclosure", [None, "implicit"])
def test_structure_disclosure_is_required_even_without_walls(tmp_path: Path, disclosure: str | None) -> None:
    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
    from townlet.universe.compiler import UniverseCompiler
    from townlet.universe.errors import CompilationError

    pack = _wall_pack(tmp_path, joined=True, disclosure=disclosure)
    with edit(pack / "levels/L0_effects/arena.yaml") as doc:
        doc["arena"]["blocked"] = []
    with pytest.raises(CompilationError, match=r"arena.yaml.*structure_disclosure"):
        UniverseCompiler().compile(pack, use_cache=False)


def test_one_region_can_require_three_local_rows_away_from_spawn(tmp_path: Path) -> None:
    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
    from townlet.universe.compiler import UniverseCompiler
    from townlet.universe.errors import CompilationError

    pack = _wall_pack(tmp_path, joined=True, disclosure="local", capacity=2)
    path = pack / "levels/L0_effects/arena.yaml"
    with edit(path) as doc:
        doc["arena"]["blocked"].remove([6, 6])
    with pytest.raises(CompilationError, match=r"3 visible fragments at \[3, 2\].*max_structure_regions=2") as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if "max_structure_regions" in text)
    assert f"{path}:{line}" in str(caught.value)
    with edit(path) as doc:
        doc["arena"]["max_structure_regions"] = 3
    universe = UniverseCompiler().compile(pack, use_cache=False)
    assert universe.get_level("L0_effects").token_spec.census["structure"] == 3


@pytest.mark.parametrize("boundaries", [("clamp", "clamp"), ("wrap", "wrap"), ("wrap", "sticky")])
def test_local_order_and_connectivity_agree_with_visible_components(boundaries):
    from itertools import product

    from townlet.config.arena_config import blocked_regions
    from townlet.substrate.grid_fragments import VisibleFragments

    sizes = (4, 3)
    cells = tuple(product(range(4), range(3)))
    # Exhaust every induced subgraph, including disjoint fragments sharing a hidden bridge.
    masks = torch.tensor(list(product((False, True), repeat=len(cells))))
    actual = VisibleFragments(cells, sizes, boundaries, torch.device("cpu")).slots(masks)
    expected = []
    for visible in masks.tolist():
        selected = tuple(c for c, included in zip(cells, visible, strict=True) if included)
        regions = blocked_regions(selected, sizes, boundaries)
        slots = {cell: i for i, region in enumerate(regions) for cell in region}
        expected.append([slots.get(cell, 0) for cell in cells])
    assert actual.tolist() == expected


@pytest.mark.parametrize("metric", ["manhattan", "euclidean", "chebyshev"])
def test_local_capacity_against_every_free_observer(metric):
    from itertools import product
    from random import Random

    from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
    from townlet.config.arena_config import blocked_regions
    from townlet.substrate.grid2d import Grid2DSubstrate
    from townlet.universe.validation.grid_visibility import local_overflow

    rng = Random(773)
    for _ in range(40):
        sizes = rng.randint(2, 8), rng.randint(2, 7)
        boundaries = tuple(rng.choice(("clamp", "wrap", "sticky", "bounce")) for _ in sizes)
        cells = tuple(product(*(range(n) for n in sizes)))
        walls = tuple(sorted(rng.sample(cells, rng.randrange(1, len(cells)))))
        free = sorted(set(cells) - set(walls))
        vision = rng.choice((0.0, 0.3, 0.5, 1.0))
        grid = Grid2DSubstrate(
            width=sizes[0],
            height=sizes[1],
            boundaries=boundaries,
            topology="square",
            enable_diagonals=False,
            distance_metric=metric,
            blocked=walls,
        )
        masks = grid.visible(torch.tensor(free), torch.tensor(walls), vision).tolist()
        counts = {
            point: len(blocked_regions(tuple(cell for cell, seen in zip(walls, mask, strict=True) if seen), sizes, boundaries))
            for point, mask in zip(free, masks, strict=True)
        }
        needed = max(counts.values())
        arena = geometry_only_arena(
            axes=[{"size": n, "boundary": b} for n, b in zip(sizes, boundaries, strict=True)],
            blocked=walls,
            max_structure_regions=needed,
            structure_disclosure="local",
        ).arena
        assert local_overflow(arena, grid, vision) is None
        point, count = local_overflow(arena.model_copy(update={"max_structure_regions": needed - 1}), grid, vision)
        assert counts[point] == count == needed


def test_sparse_high_rank_local_capacity_prunes_disjoint_sight_ranges(monkeypatch):
    from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
    from townlet.substrate.gridnd import GridNDSubstrate
    from townlet.universe.validation import grid_visibility

    def check(second):
        walls = ((0,) * 100, (0,) * (100 - len(second)) + second)
        grid = GridNDSubstrate([3] * 100, ("clamp",) * 100, "euclidean", "hypercube", blocked=walls)
        arena = geometry_only_arena(
            axes=[{"size": 3, "boundary": "clamp"}] * 100,
            blocked=walls,
            max_structure_regions=1,
            structure_disclosure="local",
        ).arena
        return grid_visibility.local_overflow(arena, grid, 1.0)

    original = grid_visibility._bounds
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1
        assert calls <= 8, "expanded unrelated dimensions before separating the walls"
        return original(*args)

    # At radius two the two squared distances can sum to at most eight.
    # A one-cell axis difference costs at least one even on a diagonal.
    with monkeypatch.context() as patch:
        patch.setattr(grid_visibility, "_bounds", count)
        for second in ((1,) * 17, (1,) * 9, (1, 2, 2, 2, 2)):
            assert check(second) is None
    assert check((2, 2, 2, 2)) == ((0,) * 96 + (1,) * 4, 2)


def test_local_capacity_uses_the_exact_distance_at_the_edge_of_sight():
    from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
    from townlet.substrate.grid2d import Grid2DSubstrate
    from townlet.universe.validation.grid_visibility import local_overflow

    # The two walls are just over two radii apart. Rounding a diagonal
    # distance of sqrt(4096**2 + 1) to float32 would require an extra row.
    walls = ((0, 0), (8192, 1))
    grid = Grid2DSubstrate(16384, 2, ("clamp", "clamp"), "euclidean", "square", False, blocked=walls)
    arena = geometry_only_arena(
        axes=[{"size": size, "boundary": "clamp"} for size in grid.sizes],
        blocked=walls,
        max_structure_regions=1,
        structure_disclosure="local",
    ).arena
    assert grid.visible(torch.tensor([[4096, 0], [4096, 1]]), torch.tensor(walls), 0.5).tolist() == [[True, False], [False, True]]
    assert local_overflow(arena, grid, 0.5) is None
    assert local_overflow(arena, grid, 0.5001) is not None


def test_local_capacity_can_be_smaller_than_the_number_of_whole_walls(tmp_path: Path) -> None:
    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit

    pack = _wall_pack(tmp_path, joined=False, disclosure="local", capacity=1)
    with edit(pack / "levels/L0_effects/arena.yaml") as doc:
        doc["arena"]["blocked"] = [[0, 1], [6, 6]]
    env = make_vectorized_env_from_pack(pack, level_name="L0_effects", num_agents=3)
    start_manual_episode(env)
    env.positions[:] = torch.tensor([[0, 0], [5, 6], [3, 3]])
    layout = env.token_spec.compact_layout().get_type("structure")
    assert layout.capacity == 1
    report = env._get_observations()[:, layout.start : layout.end]
    assert report[:, 0].tolist() == [1.0, 1.0, 0.0]
    assert not report[2].any()


def _instrument_pack(tmp_path: Path, *, distance: int, report: str, vision: float, mask: bool = False) -> Path:
    from tests.test_townlet.helpers.group_declarations import append_members
    from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
    from tests.test_townlet.unit.vfs.test_spatial_expression_variables import _decl

    pack = offer_pack(tmp_path, spatial=True)
    with edit(pack / "levels" / OFFER_LEVEL / "level.yaml") as doc:
        doc["level"].update(active_vision="partial", vision_range=vision)
    with edit(pack / "levels" / OFFER_LEVEL / "arena.yaml") as doc:
        arena = doc["arena"]
        arena["spawn"] = {"type": "fixed", "at": [0, 2]}
        arena["placement"]["affordances"] = {
            "Job": {"type": "fixed", "at": [distance, 2]},
            "Bed": {"type": "fixed", "at": [0, 0]},
        }
        arena["structure_disclosure"] = "local"
    if mask:
        with edit(pack / "actions.yaml") as doc:
            doc["actions"]["custom_actions"][0]["when"] = "private_range > 3.0"
    append_members(
        pack,
        [
            _decl("private_range", expression='distance_to_affordance("Job")', readable_by=["engine"]),
            _decl(
                "report",
                expression=report,
                exposed_to=["agent"],
                semantic_type="custom",
                normalization={"kind": "minmax", "min": 0.0, "max": 4.0, "clip": True},
            ),
        ],
    )
    return pack


def _instrument_inputs(pack: Path) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
    from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL
    from tests.test_townlet.unit.vfs.test_spatial_expression_variables import _variable_rows

    env = make_vectorized_env_from_pack(pack, level_name=OFFER_LEVEL, num_agents=1)
    start_manual_episode(env)
    obs = env._get_observations()
    variables, value, names = _variable_rows(env, obs)
    assert "private_range" not in names
    with pytest.raises(PermissionError, match="private_range"):
        env.vfs_registry.get("private_range", reader="agent")
    layout = env.token_spec.compact_layout().get_type("affordance")
    slot = next(b.slot_index for b in env.token_spec.get_type("affordance").slot_bindings if b.filler_ref == "Job")
    present = bool(obs[0, layout.start + slot * layout.compact_row_width])
    return obs, env.get_action_masks(), float(variables[0, names.index("report"), value]), present


def test_intentional_reading_is_reported_at_compile_inspection_and_preflight(tmp_path, caplog, capsys):
    import logging

    from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL
    from townlet.demo.runner import DemoRunner
    from townlet.universe.__main__ import main
    from townlet.universe.authoring import compile_result

    pack = _instrument_pack(tmp_path, distance=4, report="private_range", vision=0.25, mask=True)
    result = compile_result(pack, cache="read_write")
    assert result.universe is not None, result.diagnostics
    disclosures = [d for d in result.diagnostics if d.code == "SPATIAL_DISCLOSURE"]
    assert len(disclosures) == 2
    assert any("report" in d.message and "Job" in d.message and "groups.yaml" in d.location for d in disclosures)
    assert any("WAIT" in d.message and "mask" in d.message and "actions.yaml" in d.location for d in disclosures)
    assert main(["inspect", str(pack), "--level", OFFER_LEVEL]) == 0
    text = capsys.readouterr().out
    assert "SPATIAL_DISCLOSURE" in text and "ordinary target" in text and "report" in text
    caplog.set_level(logging.INFO, logger="townlet.demo.runner")
    with DemoRunner(
        config_dir=pack, level_name=OFFER_LEVEL, db_path=tmp_path / "run.db", checkpoint_dir=tmp_path / "save", max_episodes=1
    ) as runner:
        caplog.clear()
        runner._report_preflight()
        assert all(d.message in caplog.text for d in disclosures)
    _, _, report, present = _instrument_inputs(pack)
    assert report == 1.0 and not present


def test_a_filtered_reading_leaves_the_ordinary_target_row_alone(tmp_path: Path) -> None:
    from townlet.universe.authoring import compile_result

    report = 'where(gather(direction_to_affordance("Job"), 0) < 0.0, private_range, 0.0)'
    pack = _instrument_pack(tmp_path, distance=2, report=report, vision=0.8)
    _, _, scalar, present = _instrument_inputs(pack)
    assert scalar == 0.0 and present
    (issue,) = [d for d in compile_result(pack, cache="off").diagnostics if d.code == "SPATIAL_DISCLOSURE"]
    assert "ordinary target" in issue.message and "report" in issue.message and "Job" in issue.message


def test_a_distant_target_does_not_escape_a_restricted_report(tmp_path: Path) -> None:
    report = 'where(in_range("Job", 1.0), private_range, 0.0)'
    left = _instrument_inputs(_instrument_pack(tmp_path / "a", distance=3, report=report, vision=0.25))
    right = _instrument_inputs(_instrument_pack(tmp_path / "b", distance=4, report=report, vision=0.25))
    assert left[2:] == right[2:] == (0.0, False)
    assert torch.equal(left[0].view(torch.int32), right[0].view(torch.int32))
    assert torch.equal(left[1], right[1])


def test_equal_width_whole_region_bindings_cannot_replace_a_local_layout(tmp_path: Path) -> None:
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.compiler import UniverseCompiler

    def build(mode: str):
        pack = _wall_pack(tmp_path / mode, joined=False, disclosure=mode, capacity=2)
        return UniverseCompiler().compile(pack, use_cache=False)

    whole, local = build("whole_region"), build("local")
    before, after = whole.get_level("L0_effects"), local.get_level("L0_effects")
    assert before.token_type_schema_hash == after.token_type_schema_hash
    assert before.token_spec.total_dims == after.token_spec.total_dims
    assert before.layout_hash != after.layout_hash
    assert before.observation_schema_hash != after.observation_schema_hash
    assert before.arena_hash != after.arena_hash

    def structure(payload):
        rows = payload["all_levels"]["L0_effects"]["token_spec"]["types"]
        return next(row for row in rows if row["type_name"] == "structure")

    stale = local.to_dict()
    structure(stale)["slot_bindings"] = structure(whole.to_dict())["slot_bindings"]
    with pytest.raises(ValueError, match="structure slot bindings disagree"):
        CompiledUniverse.from_dict(stale)
