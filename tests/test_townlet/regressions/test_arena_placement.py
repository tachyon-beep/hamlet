"""Arena placement, spawn and zone authoring share one spatial contract."""

import shutil
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.config_builder import drop_meter_tick_drain
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from tests.test_townlet.helpers.meter_variables import declared_meters
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.config.arena_config import GridArena
from townlet.environment import arena_placement
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationErrorCollector
from townlet.universe.validation.semantics import _validate_grid_capacity
from townlet.vfs.random_draws import VFSWorldContext

EFFECTS_LEVEL = "L0_effects"


def _compile(pack):
    return UniverseCompiler().compile(pack, use_cache=False)


def _refuses_at(pack, level, file, message, code=None):
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    for issue in caught.value.issues:
        path, _, line = (issue.location or "").rpartition(":")
        if path == str(file) and line.isdecimal() and message in issue.message and (code is None or issue.code == code):
            return
    pytest.fail(f"Expected {code} {message!r} at {file}:line. Got {caught.value}")


@pytest.fixture
def effects(tmp_path):
    pack = shutil.copytree("configs/test/effects_smoke", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    return pack, pack / "levels" / EFFECTS_LEVEL / "arena.yaml"


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing", "missing enabled affordances: ['FOOD']"),
        ("disabled", "not enabled: ['FOOD']"),
        ("undeclared", "undeclared affordances: ['GHOST']"),
        ("rank", "has 3 coordinate(s)"),
        ("outside", "lies outside the grid"),
        ("fractional-grid", "integer coordinates"),
        ("fixed-missing-at", ".placement.affordances.BED.fixed.at): Field required"),
        ("random-with-at", ".placement.affordances.BED.random.at): Extra inputs are not permitted"),
        ("missing-resample", ".placement.resample): Field required"),
        ("missing-affordances", ".placement.affordances): Field required"),
        ("missing-placement", ".placement): Field required"),
        ("missing-spawn", ".spawn): Field required"),
        ("missing-avoidance", ".spawn.random.avoid_affordances): Field required"),
        ("missing-spawn-type", ".spawn): Unable to extract tag using discriminator 'type'"),
    ],
)
def test_invalid_placement_refuses_at_arena(effects, case, message):
    pack, arena_file = effects
    placement = {
        "resample": "every_episode",
        "affordances": {"BED": {"type": "fixed", "at": [2, 2]}, "FOOD": {"type": "fixed", "at": [4, 4]}},
    }
    spawn = {"type": "random", "zone": None, "avoid_affordances": False}
    entries = placement["affordances"]
    if case == "missing":
        del entries["FOOD"]
    elif case == "disabled":
        with edit(arena_file.with_name("level.yaml")) as doc:
            doc["level"]["enabled_affordances"].remove("FOOD")
    elif case == "undeclared":
        entries["GHOST"] = {"type": "fixed", "at": [0, 0]}
    elif case == "rank":
        entries["BED"]["at"] = [2, 2, 2]
    elif case == "outside":
        entries["BED"]["at"] = [5, 2]
    elif case == "fractional-grid":
        entries["BED"]["at"] = [2.5, 2]
    elif case == "fixed-missing-at":
        del entries["BED"]["at"]
    elif case == "random-with-at":
        entries["BED"]["type"] = "random"
    elif case == "missing-resample":
        del placement["resample"]
    elif case == "missing-affordances":
        del placement["affordances"]
    elif case == "missing-avoidance":
        del spawn["avoid_affordances"]
    elif case == "missing-spawn-type":
        del spawn["type"]
    with edit(arena_file) as doc:
        arena = doc["arena"]
        arena["placement"] = placement
        arena["spawn"] = spawn
        if case == "missing-placement":
            del arena["placement"]
        elif case == "missing-spawn":
            del arena["spawn"]
    # A wrapper's actual source, not the canonical filename, owns its diagnostics.
    moved = arena_file.with_name("space.yaml")
    arena_file.rename(moved)
    position_cases = {"rank", "outside", "fractional-grid"}
    code = ErrorCode.AFFORDANCE_POSITION_SUBSTRATE if case in position_cases else None
    _refuses_at(pack, EFFECTS_LEVEL, moved, message, code)


@pytest.mark.parametrize(("file", "field"), [("affordances", "deployment"), ("level", "randomize_affordances")])
def test_deleted_placement_keys_refuse_as_extra(effects, file, field):
    pack, arena_file = effects
    source = arena_file.with_name(f"{file}.yaml")
    with edit(source) as doc:
        if field == "deployment":
            doc[file]["affordances"][0][field] = {"type": "fixed", "positions": [[2, 2]]}
        else:
            doc[file][field] = False
    _refuses_at(pack, EFFECTS_LEVEL, source, f"{field}): Extra inputs are not permitted")


def test_continuous_fixed_position_accepts_fraction_inside_bounds_then_refuses_outside(tmp_path):
    pack = shutil.copytree("configs/test/action_space/continuous1d", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    arena_file = pack / "levels/L0/arena.yaml"
    with edit(arena_file) as doc:
        doc["arena"]["placement"] = {"resample": "every_episode", "affordances": {"Bed": {"type": "fixed", "at": [2.5]}}}
        doc["arena"]["spawn"] = {"type": "random", "zone": None, "avoid_affordances": False}
    env, _ = start_vector_action_episode(_compile(pack), level="L0", worlds=("one", "two"))
    assert env.affordance_positions[:, env.affordance_slots["Bed"]].tolist() == [[2.5], [2.5]]
    with edit(arena_file) as doc:
        doc["arena"]["placement"]["affordances"]["Bed"]["at"] = [10.5]
    _refuses_at(pack, "L0", arena_file, "lies outside the continuous bounds", ErrorCode.AFFORDANCE_POSITION_SUBSTRATE)


def test_continuous_fixed_position_is_checked_before_the_float32_policy_conversion(tmp_path):
    pack = shutil.copytree("configs/test/action_space/continuous1d", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    arena_file = pack / "levels/L0/arena.yaml"
    with edit(arena_file) as doc:
        doc["arena"]["bounds"] = [[0.5, 10.0]]
        # The old float32 conversion rounded this onto the endpoint.
        doc["arena"]["placement"]["affordances"]["Bed"]["at"] = [0.49999999]
    _refuses_at(pack, "L0", arena_file, "lies outside the continuous bounds", ErrorCode.AFFORDANCE_POSITION_SUBSTRATE)
    with edit(arena_file) as doc:
        doc["arena"]["placement"]["affordances"]["Bed"]["at"] = [1.0e-50]
    _refuses_at(pack, "L0", arena_file, "lies outside the continuous bounds", ErrorCode.AFFORDANCE_POSITION_SUBSTRATE)


def test_l5_colocation_uses_affordance_declaration_order():
    level = "L5_multi_agent"
    universe = _compile(Path("configs") / level)
    env, step = start_vector_action_episode(universe, level=level, worlds=("one", "two"))
    targets = torch.full_like(env.positions, 2)
    for name in ("WORK", "COOK"):
        assert torch.equal(env.affordance_positions[:, env.affordance_slots[name]], targets)
    walk_to_positions(env, step, targets)
    result = step(torch.full((2,), env.action_ids["INTERACT"], dtype=torch.long))
    assert result.info["successful_interactions"] == {0: "WORK", 1: "WORK"}


def test_continuous_random_placement_never_declares_spawn_avoidance(tmp_path):
    """A continuous arena draws independent coordinates, so its spawn avoids nothing and must say so."""
    pack = shutil.copytree("configs/test/action_space/continuous1d", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    arena_file = pack / "levels/L0/arena.yaml"
    with edit(arena_file) as doc:
        doc["arena"]["placement"] = {"resample": "every_episode", "affordances": {"Bed": {"type": "random", "zone": None}}}
        doc["arena"]["spawn"] = {"type": "random", "zone": None, "avoid_affordances": True}
    _refuses_at(pack, "L0", arena_file, "continuous arena cannot avoid affordances", ErrorCode.ARENA_INVALID)
    with edit(arena_file) as doc:
        doc["arena"]["spawn"]["avoid_affordances"] = False
    env, _ = start_vector_action_episode(_compile(pack), level="L0", worlds=("one", "two"))
    bed = env.affordance_positions[:, env.affordance_slots["Bed"]]
    assert bed[0].item() != bed[1].item()  # drawn per world, not the declared fixed cell
    assert bool(((bed >= 0.0) & (bed <= 10.0)).all())


def _two_zones(arena, *, resample="every_episode", avoid=True):
    arena["zones"] = {"home": {"box": [[0, 0], [1, 1]]}, "work": {"box": [[1, 0], [2, 1]]}}
    arena["placement"] = {
        "resample": resample,
        "affordances": {"BED": {"type": "random", "zone": "home"}, "FOOD": {"type": "fixed", "at": [1, 0]}},
    }
    arena["spawn"] = {"type": "random", "zone": "work", "avoid_affordances": avoid}


@pytest.mark.parametrize("avoid", [True, False])
def test_mixed_zoned_layout_and_spawn_across_episodes(effects, avoid):
    pack, arena_file = effects
    with edit(arena_file) as doc:
        _two_zones(doc["arena"], avoid=avoid)
    with edit(arena_file.with_name("run.yaml")) as doc:
        doc["run"]["identity"]["worlds"] = 4
    ids = ("a", "b", "c", "d")
    parent = build_authored_parent(pack, ids, level_name=EFFECTS_LEVEL)
    env = parent.env
    saw_sharing = False
    saw_layout_change = False
    for batch in range(6):
        parent.enter(batch=batch)
        fixed = env.affordance_layout["FOOD"]
        random = env.affordance_layout["BED"]
        assert fixed.tolist() == [[1, 0]] * 4
        assert bool(((random >= 0) & (random <= 1)).all())
        assert not bool((fixed == random).all(dim=-1).any())
        assert bool(((env.positions >= torch.tensor([1, 0])) & (env.positions <= torch.tensor([2, 1]))).all())
        sharing = (env.positions.unsqueeze(1) == env.affordance_positions).all(dim=-1)
        if avoid:
            assert not bool(sharing.any())
        saw_sharing |= bool(sharing.any())
        if batch == 0:
            initial_layout = random.clone()
        else:
            saw_layout_change |= not torch.equal(initial_layout, random)
        with controlled_action_schedule(parent.runtime, env, [("WAIT",) * 4]):
            parent.population.step_population(env)
        parent.complete()
    assert saw_sharing is not avoid
    assert saw_layout_change


@pytest.mark.parametrize("lifetime", ["never", "every_episode"])
def test_two_targets_exhaust_ab_but_c_remains_for_worker(effects, lifetime):
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["zones"] = {"ab": {"box": [[0, 0], [1, 0]]}, "bc": {"box": [[1, 0], [2, 0]]}}
        arena["placement"] = {
            "resample": lifetime,
            "affordances": {name: {"type": "random", "zone": "ab"} for name in ("BED", "FOOD")},
        }
        arena["spawn"] = {"type": "random", "zone": "bc", "avoid_affordances": True}
    with edit(path.with_name("run.yaml")) as doc:
        doc["run"]["identity"]["worlds"] = 12
    parent = build_authored_parent(pack, tuple(map(str, range(12))), level_name=EFFECTS_LEVEL)
    parent.enter(batch=0)
    assert parent.env.positions.tolist() == [[2, 0]] * 12
    assert set(map(tuple, parent.env.affordance_positions[:, :, 0].tolist())) == {(0, 1), (1, 0)}
    with controlled_action_schedule(parent.runtime, parent.env, [("WAIT",) * 12]):
        parent.population.step_population(parent.env)
    parent.complete()
    with edit(path) as doc:
        doc["arena"]["zones"]["bc"] = {"box": [[1, 0], [1, 0]]}
    _refuses_at(pack, EFFECTS_LEVEL, path, "Earlier draws (2 × zone 'ab')", ErrorCode.GRID_CAPACITY_EXCEEDED)


def test_zone_capacity_matches_every_possible_earlier_draw_on_a_strip():
    strip = tuple((i, 0) for i in range(4))
    sets = {str(i): frozenset(cells) for i, cells in enumerate(combinations(strip, 2))}
    sets["only_b"] = frozenset([strip[1]])
    arena = GridArena.model_validate(
        {
            "axes": [{"size": size, "boundary": "clamp"} for size in (4, 1)],
            "zones": {key: {"cells": tuple(cells)} for key, cells in sets.items()},
            "placement": {"resample": "every_episode", "affordances": {}},
            "spawn": {"type": "random", "zone": None, "avoid_affordances": True},
            "blocked": [],
            "structure_disclosure": "whole_region",
            "max_structure_regions": 0,
        }
    )
    domains = {**sets, None: frozenset(strip)}

    def guaranteed(draws, available):
        if not draws:
            return True
        options = available & domains[draws[0]]
        return bool(options) and all(guaranteed(draws[1:], available - {cell}) for cell in options)

    for fixed in (set(), {strip[0]}):
        for draws in product(domains, repeat=4):
            errors = CompilationErrorCollector()
            _validate_grid_capacity(arena, list(draws), fixed, "arena", errors)
            assert (not errors.issues) == guaranteed(draws, set(strip) - fixed), (draws, fixed)


def test_overlapping_random_placements_are_distinct_and_fixed_spawn_can_share(effects):
    pack, arena_file = effects
    with edit(arena_file) as doc:
        arena = doc["arena"]
        _two_zones(arena)
        arena["zones"]["home"]["box"] = [[1, 1], [1, 1]]
        arena["placement"]["affordances"]["FOOD"] = {"type": "random", "zone": "work"}
        arena["spawn"] = {"type": "fixed", "at": [1, 1]}
    env, _ = start_vector_action_episode(_compile(pack), level=EFFECTS_LEVEL, worlds=("a", "b", "c", "d"))
    assert env.positions.tolist() == env.affordance_layout["BED"].tolist() == [[1, 1]] * 4
    assert not bool((env.affordance_layout["BED"] == env.affordance_layout["FOOD"]).all(dim=-1).any())


@pytest.mark.parametrize(
    ("change", "code", "message"),
    [
        ("outside", ErrorCode.ARENA_INVALID, "home has a corner outside the grid"),
        ("rank", ErrorCode.ARENA_INVALID, "home must have rank 2"),
        ("inverted", ErrorCode.ARENA_INVALID, "home has inverted corners"),
        ("unknown-affordance", ErrorCode.ARENA_INVALID, "unknown zone 'absent'"),
        ("unknown-spawn", ErrorCode.ARENA_INVALID, "unknown zone 'absent'"),
        ("capacity-fixed", ErrorCode.GRID_CAPACITY_EXCEEDED, "zone 'home'"),
        ("capacity-spawn", ErrorCode.GRID_CAPACITY_EXCEEDED, "zone 'home'"),
        ("capacity-overlap", ErrorCode.GRID_CAPACITY_EXCEEDED, "zone 'work'"),
        ("fixed-spawn-outside", ErrorCode.ARENA_INVALID, "Spawn fixed position [9, 0] lies outside the grid"),
        ("missing-zones", ErrorCode.LEVEL_LOAD_ERROR, ".zones): Field required"),
        ("missing-placement-zone", ErrorCode.LEVEL_LOAD_ERROR, ".BED.random.zone): Field required"),
        ("missing-spawn-zone", ErrorCode.LEVEL_LOAD_ERROR, ".spawn.random.zone): Field required"),
    ],
)
def test_zoned_arena_refusals_are_located(effects, change, code, message):
    pack, arena_file = effects
    with edit(arena_file) as doc:
        arena = doc["arena"]
        _two_zones(arena)
        home = arena["zones"]["home"]
        entries = arena["placement"]["affordances"]
        if change == "outside":
            home["box"][1] = [5, 1]
        elif change == "rank":
            home["box"][1] = [1]
        elif change == "inverted":
            home["box"][0] = [2, 0]
        elif change == "unknown-affordance":
            entries["BED"]["zone"] = "absent"
        elif change == "unknown-spawn":
            arena["spawn"]["zone"] = "absent"
        elif change == "capacity-fixed":
            home["box"] = [[1, 0], [1, 0]]
        elif change == "capacity-spawn":
            home["box"] = [[0, 0], [1, 0]]  # one free cell, but BED and spawn both need it
            arena["spawn"]["zone"] = "home"
        elif change == "capacity-overlap":
            arena["zones"]["work"]["box"] = [[1, 1], [1, 1]]  # BED could consume the only spawn cell
        elif change == "fixed-spawn-outside":
            arena["spawn"] = {"type": "fixed", "at": [9, 0]}
        elif change == "missing-zones":
            del arena["zones"]
        elif change == "missing-placement-zone":
            del entries["BED"]["zone"]
        elif change == "missing-spawn-zone":
            del arena["spawn"]["zone"]
    _refuses_at(pack, EFFECTS_LEVEL, arena_file, message, code)


def test_continuous_zones_refuse_at_arena(tmp_path):
    pack = shutil.copytree("configs/test/action_space/continuous1d", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    arena_file = pack / "levels/L0/arena.yaml"
    with edit(arena_file) as doc:
        doc["arena"]["zones"] = {"room": {"box": [[0], [1]]}}
    _refuses_at(pack, "L0", arena_file, "continuous arena requires zones: {}", ErrorCode.ARENA_INVALID)


@pytest.mark.parametrize("change", ["box", "placement-zone", "resample"])
def test_arena_hash_tracks_zone_geometry_binding_and_resample(effects, change):
    pack, arena_file = effects
    with edit(arena_file) as doc:
        _two_zones(doc["arena"])
    base = _compile(pack).get_level(EFFECTS_LEVEL)
    with edit(arena_file) as doc:
        arena = doc["arena"]
        if change == "box":
            arena["zones"]["home"]["box"][1] = [0, 1]
        elif change == "placement-zone":
            arena["placement"]["affordances"]["BED"]["zone"] = "work"
        else:
            arena["placement"]["resample"] = "never"
    changed = _compile(pack).get_level(EFFECTS_LEVEL)
    assert changed.arena_hash != base.arena_hash
    assert changed.layout_hash == base.layout_hash
    assert changed.token_type_schema_hash == base.token_type_schema_hash


def _sparse_arena(sizes, *, zones, resample="every_episode", blocked=()):
    return GridArena.model_validate(
        {
            "axes": [{"size": size, "boundary": "clamp"} for size in sizes],
            "structure_disclosure": "whole_region",
            "max_structure_regions": len(blocked),
            "blocked": blocked,
            "zones": zones,
            "placement": {"resample": resample, "affordances": {"A": {"type": "random", "zone": None}}},
            "spawn": {"type": "random", "zone": None, "avoid_affordances": True},
        }
    ).lower_zones()


@pytest.mark.parametrize("width", [3, 10**8])
def test_shared_order_overlapping_zones_has_the_same_six_outcomes(width, monkeypatch):
    from townlet.substrate import grid_sampling

    arena = _sparse_arena([width, 1], zones={"ab": {"box": [[0, 0], [1, 0]]}, "bc": {"box": [[1, 0], [2, 0]]}})
    # Fix the spawn so only the two overlapping targets use this ranking.
    arena.spawn = arena_placement.FixedPlacement(type="fixed", at=(0, 0))
    ctx = VFSWorldContext(training_seed=75, world_ids=("one",), world_episode_seqs=(4,))
    pairs = Counter()
    for ranking in permutations(range(3)):
        priorities = iter(map(ranking.index, range(3)))
        monkeypatch.setattr(grid_sampling, "_next_priority", lambda *args: next(priorities))
        monkeypatch.setattr(arena_placement, "_rank_cells", lambda *a, **kw: torch.tensor([ranking]))
        placed, _ = arena_placement.draw_grid_positions(arena, ctx, zones=["ab", "bc"], fixed_cells=(), device=torch.device("cpu"))
        pairs[tuple(placed[0, :, 0].tolist())] += 1
    assert pairs == {(0, 1): 1, (0, 2): 2, (1, 2): 3}


@pytest.mark.parametrize("lifetime", ["never", "every_episode"])
def test_sparse_placement_uses_world_and_episode_not_lane_or_flat_index(lifetime, monkeypatch):
    arena = _sparse_arena((2,) * 100, zones={"half": {"box": [(0,) * 100, (0,) + (1,) * 99]}}, resample=lifetime)
    monkeypatch.setattr(arena_placement, "_rank_cells", lambda *a, **kw: pytest.fail("ranked an open grid"))
    monkeypatch.setattr(GridArena, "zone_cells", lambda *a: pytest.fail("enumerated an open grid"))

    def sample(ids, sequences):
        context = VFSWorldContext(training_seed=42, world_ids=ids, world_episode_seqs=sequences)
        return arena_placement.draw_grid_positions(
            arena, context, zones=["half", None], fixed_cells=((0,) * 100,), device=torch.device("cpu")
        )

    layout, spawn = sample(("x", "y"), (7, 3))
    assert layout.shape == (2, 2, 100) and spawn.shape == (2, 100)
    assert layout[:, 0, 0].tolist() == [0, 0]
    assert (layout[:, 0] != layout[:, 1]).any(-1).all()
    assert (layout != spawn[:, None]).any(-1).all()
    swapped, respawn = sample(("y", "x"), (3, 7))
    assert torch.equal(layout, swapped.flip(0)) and torch.equal(spawn, respawn.flip(0))
    new_layout, new_spawn = sample(("x", "y"), (8, 4))
    assert torch.equal(layout, new_layout) == (lifetime == "never")
    assert not torch.equal(spawn, new_spawn)
    alone, resumed = sample(("y",), (3,))
    assert torch.equal(layout[1], alone[0]) and torch.equal(spawn[1], resumed[0])


@pytest.mark.parametrize("edge", [8, 403])
def test_sparse_selection_maps_every_free_ordinal_once_after_walls_and_fixed_targets(edge):
    from townlet.substrate.grid_sampling import draw_ordered, placement_regions

    arena = _sparse_arena((10**8, 1), zones={"a": {"box": [[0, 0], [edge - 1, 0]]}}, blocked=((1, 0), (2, 0), (7, 0)))
    regions = placement_regions(arena, ["a"])

    class Choice:
        def __init__(self, ordinal):
            self.ordinal = ordinal

        def randrange(self, count):
            assert count == edge - 5
            return self.ordinal

    fixed = {(1, 0), (3, 0), (6, 0)}
    assert [draw_ordered(regions, ["a"], fixed, Choice(i))[0] for i in range(edge - 5)] == [
        (i, 0) for i in range(edge) if i not in (1, 2, 3, 6, 7)
    ]


def test_non_avoiding_spawn_does_not_reuse_the_layout_ranking():
    """A spawn that may share cells draws its own stream, not the uniforms that ranked the layout cells."""
    from townlet.config.arena_config import GridArena
    from townlet.environment import arena_placement
    from townlet.vfs.random_draws import VFSWorldContext

    arena = GridArena.model_validate(
        {
            "structure_disclosure": "whole_region",
            "max_structure_regions": 0,
            "blocked": [],
            "axes": [{"size": 6, "boundary": "clamp"}, {"size": 6, "boundary": "clamp"}],
            "zones": {},
            "placement": {"resample": "every_episode", "affordances": {"A": {"type": "random", "zone": None}}},
            "spawn": {"type": "random", "zone": None, "avoid_affordances": False},
        }
    )
    worlds = tuple(f"w{i}" for i in range(64))
    context = VFSWorldContext(training_seed=7, world_ids=worlds, world_episode_seqs=(3,) * len(worlds))
    device = torch.device("cpu")
    _, spawn = arena_placement.draw_grid_positions(arena, context, zones=[None], fixed_cells=(), device=device)
    # The first two ranking uniforms, read as a per-axis spawn: what a shared stream would give.
    ranking = arena_placement._uniforms(context, draws=2, device=device, world_lifetime=False, counter=0)
    coupled = (ranking.double() * 6).to(torch.long)
    assert int((spawn == coupled).all(dim=1).sum()) < 16  # independent streams agree on about 1 world in 36


def test_continuous_bound_without_a_float32_value_refuses_at_arena(tmp_path):
    pack = shutil.copytree("configs/test/action_space/continuous1d", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    arena_file = pack / "levels/L0/arena.yaml"
    with edit(arena_file) as doc:
        doc["arena"]["bounds"] = [[1.0e-50, 10.0]]
        doc["arena"]["placement"]["affordances"]["Bed"] = {"type": "random", "zone": None}
        doc["arena"]["spawn"] = {"type": "fixed", "at": [1]}
    _refuses_at(pack, "L0", arena_file, "float32", ErrorCode.ARENA_INVALID)


def _walled_items_pack(tmp_path):
    pack = shutil.copytree("configs/test/items_smoke", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / "L0_smoke"
    with edit(level / "arena.yaml") as doc:
        # Wall off every cell but a 2x2 corner and the fixed station's cell, so items have few free cells.
        free = {(0, 0), (0, 1), (1, 0), (1, 1)}
        doc["arena"]["max_structure_regions"] = 1
        doc["arena"]["blocked"] = [[x, y] for x in range(5) for y in range(5) if (x, y) not in free]
    with edit(level / "level.yaml") as doc:
        doc["level"]["episode"]["time_limit"] = 450  # outlast the 100- and 200-tick respawn periods
    for meter in declared_meters(pack):
        drop_meter_tick_drain(level, meter)  # a waiting agent lives through every respawn
    return pack, level


def test_items_never_spawn_on_walls(tmp_path):
    """Random item placement draws from free cells only, at start and on every respawn."""
    pack, _ = _walled_items_pack(tmp_path)
    universe = _compile(pack)
    env, step = start_vector_action_episode(universe, level="L0_smoke", worlds=("one", "two", "three"))
    walls = {tuple(cell) for cell in universe.get_level("L0_smoke").arena.arena.blocked}
    wait = torch.full((3,), env.action_ids["WAIT"], dtype=torch.long)
    seen = 0
    for tick in range(420):  # spans the 100- and 200-tick respawn periods
        for world in range(3):
            for item in env.item_manager.world_state(world).active.values():
                assert tuple(int(c) for c in item.position) not in walls
                seen += 1
        if bool(step(wait).dones.any()):
            break
    assert seen > 0 and tick >= 400, (seen, tick)


def test_grid_item_rule_visits_only_its_requested_lattice_prefix(tmp_path, monkeypatch):
    from townlet.substrate.grid2d import Grid2DSubstrate

    pack = shutil.copytree("configs/test/items_smoke", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    folder = pack / "levels/L0_smoke"
    with edit(folder / "arena.yaml") as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": 10**7, "boundary": "clamp"}] * 2
        arena["blocked"] = [[0, 0]]
        arena["max_structure_regions"] = 1
    with edit(folder / "items.yaml") as doc:
        rule = doc["items_appearance"]["items"][0]
        rule["placement"] = {"mode": "grid", "grid_spacing": 10**6}
        assert rule["spawn_count"] == 3
    monkeypatch.setattr(Grid2DSubstrate, "get_all_positions", lambda self: pytest.fail("enumerated a sparse grid"))
    env, _ = start_vector_action_episode(_compile(pack), level="L0_smoke", worlds=("x", "y", "z", "w"))
    for lane in range(4):
        items = list(env.item_manager.world_state(lane).active.values())
        assert [tuple(item.position) for item in items[:3]] == [(0, 10**6), (0, 2 * 10**6), (0, 3 * 10**6)]


def test_grid_free_cells_and_uniform_draw_exclude_walls(tmp_path):
    pack, _ = _walled_items_pack(tmp_path)
    substrate = _compile(pack).get_level("L0_smoke").substrate
    assert sorted(substrate.free_cells()) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    generator = torch.Generator().manual_seed(3)
    drawn = substrate.initialize_positions(500, torch.device("cpu"), generator=generator)
    assert {tuple(row) for row in drawn.tolist()} == {(0, 0), (0, 1), (1, 0), (1, 1)}


@pytest.mark.parametrize(
    "placement",
    [{"mode": "fixed", "fixed_positions": [[3, 3]]}, {"mode": "scripted", "script": [{"tick": 5, "position": [3, 3]}]}],
    ids=["fixed", "scripted"],
)
def test_authored_item_cell_on_a_wall_refuses(tmp_path, placement):
    pack, level = _walled_items_pack(tmp_path)
    source = next(level.glob("items*.yaml"))
    with edit(source) as doc:
        doc["items_appearance"]["items"][0]["placement"] = placement
        if placement["mode"] == "scripted":  # a scripted rule's script is its only spawn list and timing
            doc["items_appearance"]["items"][0].update(spawn_count=0, schedule=None)
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    assert any(
        issue.code == ErrorCode.ITEM_PLACEMENT_SUBSTRATE and "blocked cell" in issue.message for issue in caught.value.issues
    ), caught.value


def test_a_stored_item_cell_on_a_wall_refuses_on_load(tmp_path):
    """Loading re-checks item cells against the stored arena, not only the source compiler."""
    from townlet.universe.compiled import CompiledUniverse

    pack, level = _walled_items_pack(tmp_path)
    with edit(next(level.glob("items*.yaml"))) as doc:
        doc["items_appearance"]["items"][0]["placement"] = {"mode": "fixed", "fixed_positions": [[0, 0]]}
    data = _compile(pack).to_dict()
    data["all_levels"]["L0_smoke"]["items_appearance"]["items"][0]["placement"]["fixed_positions"] = [[3, 3]]
    with pytest.raises(ValueError, match=r"fixed placement cell \[3, 3\] is a blocked cell"):
        CompiledUniverse.from_dict(data)
