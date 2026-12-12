"""Arena placement, spawn and zone authoring share one spatial contract."""

import shutil
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.config_builder import drop_meter_tick_drain
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from tests.test_townlet.helpers.meter_variables import declared_meters
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

EFFECTS_LEVEL = "L0_effects"


def _compile(pack, level):
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=False)


def _refuses_at(pack, level, file, message, code=None):
    with pytest.raises(CompilationError) as caught:
        _compile(pack, level)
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
        with edit(arena_file.with_name("curriculum.yaml")) as doc:
            doc["curriculum"]["enabled_affordances"].remove("FOOD")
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


@pytest.mark.parametrize(("file", "field"), [("affordances", "deployment"), ("curriculum", "randomize_affordances")])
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
    env, _ = start_vector_action_episode(_compile(pack, "L0"), level="L0", worlds=("one", "two"))
    assert env.affordance_positions[:, env.affordance_slots["Bed"]].tolist() == [[2.5], [2.5]]
    with edit(arena_file) as doc:
        doc["arena"]["placement"]["affordances"]["Bed"]["at"] = [10.5]
    _refuses_at(pack, "L0", arena_file, "lies outside the continuous bounds", ErrorCode.AFFORDANCE_POSITION_SUBSTRATE)


def test_continuous_fixed_position_is_checked_as_the_float32_value_the_runtime_stores(tmp_path):
    pack = shutil.copytree("configs/test/action_space/continuous1d", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    arena_file = pack / "levels/L0/arena.yaml"
    with edit(arena_file) as doc:
        doc["arena"]["bounds"] = [[0.5, 10.0]]
        # 0.49999999 rounds to 0.5 in float32: inside once stored, so accepted.
        doc["arena"]["placement"]["affordances"]["Bed"]["at"] = [0.49999999]
    env, _ = start_vector_action_episode(_compile(pack, "L0"), level="L0", worlds=("one", "two"))
    assert env.affordance_positions[:, env.affordance_slots["Bed"]].tolist() == [[0.5], [0.5]]
    with edit(arena_file) as doc:
        doc["arena"]["placement"]["affordances"]["Bed"]["at"] = [1.0e-50]
    _refuses_at(pack, "L0", arena_file, "no float32 runtime value", ErrorCode.AFFORDANCE_POSITION_SUBSTRATE)


def test_l5_colocation_uses_affordance_declaration_order():
    level = "L5_multi_agent"
    universe = _compile(Path("configs") / level, level)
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
    env, _ = start_vector_action_episode(_compile(pack, "L0"), level="L0", worlds=("one", "two"))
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


def test_overlapping_random_placements_are_distinct_and_fixed_spawn_can_share(effects):
    pack, arena_file = effects
    with edit(arena_file) as doc:
        arena = doc["arena"]
        _two_zones(arena)
        arena["zones"]["home"]["box"] = [[1, 1], [1, 1]]
        arena["placement"]["affordances"]["FOOD"] = {"type": "random", "zone": "work"}
        arena["spawn"] = {"type": "fixed", "at": [1, 1]}
    env, _ = start_vector_action_episode(_compile(pack, EFFECTS_LEVEL), level=EFFECTS_LEVEL, worlds=("a", "b", "c", "d"))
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
    base = _compile(pack, EFFECTS_LEVEL).get_level(EFFECTS_LEVEL)
    with edit(arena_file) as doc:
        arena = doc["arena"]
        if change == "box":
            arena["zones"]["home"]["box"][1] = [0, 1]
        elif change == "placement-zone":
            arena["placement"]["affordances"]["BED"]["zone"] = "work"
        else:
            arena["placement"]["resample"] = "never"
    changed = _compile(pack, EFFECTS_LEVEL).get_level(EFFECTS_LEVEL)
    assert changed.arena_hash != base.arena_hash
    assert changed.layout_hash == base.layout_hash
    assert changed.token_type_schema_hash == base.token_type_schema_hash


def test_non_avoiding_spawn_does_not_reuse_the_layout_ranking():
    """A spawn that may share cells draws its own stream, not the uniforms that ranked the layout cells."""
    from townlet.config.arena_config import GridArena
    from townlet.environment import arena_placement
    from townlet.vfs.random_draws import VFSWorldContext

    arena = GridArena.model_validate(
        {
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
        doc["arena"]["blocked"] = [[x, y] for x in range(5) for y in range(5) if (x, y) not in free]
    with edit(level / "curriculum.yaml") as doc:
        doc["curriculum"]["episode"]["time_limit"] = 450  # outlast the 100- and 200-tick respawn periods
    for meter in declared_meters(pack):
        drop_meter_tick_drain(level, meter)  # a waiting agent lives through every respawn
    return pack, level


def test_items_never_spawn_on_walls(tmp_path):
    """Random item placement draws from free cells only, at start and on every respawn."""
    pack, _ = _walled_items_pack(tmp_path)
    universe = _compile(pack, "L0_smoke")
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


def test_grid_free_cells_and_uniform_draw_exclude_walls(tmp_path):
    pack, _ = _walled_items_pack(tmp_path)
    substrate = _compile(pack, "L0_smoke").get_level("L0_smoke").substrate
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
        _compile(pack, "L0_smoke")
    assert any(
        issue.code == ErrorCode.ITEM_PLACEMENT_SUBSTRATE and "blocked cell" in issue.message for issue in caught.value.issues
    ), caught.value


def test_a_stored_item_cell_on_a_wall_refuses_on_load(tmp_path):
    """Loading re-checks item cells against the stored arena, not only the source compiler."""
    from townlet.universe.compiled import CompiledUniverse

    pack, level = _walled_items_pack(tmp_path)
    with edit(next(level.glob("items*.yaml"))) as doc:
        doc["items_appearance"]["items"][0]["placement"] = {"mode": "fixed", "fixed_positions": [[0, 0]]}
    data = _compile(pack, "L0_smoke").to_dict()
    data["all_levels"]["L0_smoke"]["items_appearance"]["items"][0]["placement"]["fixed_positions"] = [[3, 3]]
    with pytest.raises(ValueError, match=r"fixed placement cell \[3, 3\] is a blocked cell"):
        CompiledUniverse.from_dict(data)
