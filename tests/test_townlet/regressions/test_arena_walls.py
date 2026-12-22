"""Grid walls constrain physics and placement and publish region tokens."""

import asyncio
import shutil
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.meter_registry import env_field
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from tests.test_townlet.regressions.test_arena_placement import EFFECTS_LEVEL, _compile, _refuses_at
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from tests.test_townlet.utils.recording_config import recording_config
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.runner import DemoRunner
from townlet.recording.replay import ReplayManager
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import compilation_advisories

WORLDS = ("a", "b", "c", "d")


@pytest.fixture
def effects(tmp_path):
    pack = shutil.copytree("configs/test/effects_smoke", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels" / EFFECTS_LEVEL / "arena.yaml"
    with edit(path) as doc:
        doc["arena"]["max_structure_regions"] = 3  # the grids below add up to three disjoint walls
    return pack, path


def _grid(pack, rank, diagonals):
    with edit(pack / "stratum.yaml") as doc:
        doc["stratum"]["substrate"]["grid"].update(topology="square" if rank == 2 else "cubic", diagonals=diagonals)


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("diagonals", [False, True])
@pytest.mark.parametrize("wrap", [False, True])
def test_wall_masks_only_moves_ending_in_it_and_executor_cannot_enter(effects, rank, diagonals, wrap):
    pack, path = effects
    _grid(pack, rank, diagonals)
    tail = [1] if rank == 3 else []
    origin = [0 if wrap else 1, 1, *tail]
    target = [4 if wrap else 2, 1, *tail]
    travel = "LEFT" if wrap else "RIGHT"
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": 5, "boundary": "wrap" if i == 0 and wrap else "clamp"} for i in range(rank)]
        arena["blocked"] = [target]
        if diagonals:
            arena["blocked"].append([target[0], 2, *tail])
        for entry in arena["placement"]["affordances"].values():
            entry["at"] = [3, 3, *tail]
        arena["spawn"] = {"type": "fixed", "at": origin}
    env, _ = start_vector_action_episode(_compile(pack), level=EFFECTS_LEVEL, worlds=("a",))
    blocked_moves = {travel}
    if diagonals:
        blocked_moves.add(f"DOWN_{travel}")
    mask = env.get_action_masks()[0]
    assert {action.name for action in env.action_space.actions if action.type == "movement" and not mask[action.id]} == blocked_moves
    # Enter at the executor, bypassing admission. In particular, UP_<travel>
    # remains legal even though one of its corner cells is blocked.
    env._action_executor._execute_actions(torch.tensor([env.action_ids[travel]]))
    assert env.positions.tolist() == [origin]


def _small_grid(arena, *, avoid, resample):
    arena["axes"] = [{"size": 3, "boundary": "clamp"}] * 2
    arena["blocked"] = [[1, 1], [2, 0], [2, 2]]
    arena["zones"] = {"home": {"box": [[0, 0], [1, 2]]}}
    arena["placement"] = {
        "resample": resample,
        "affordances": {"BED": {"type": "random", "zone": "home"}, "FOOD": {"type": "random", "zone": None}},
    }
    arena["spawn"] = {"type": "random", "zone": "home", "avoid_affordances": avoid}


@pytest.mark.parametrize("avoid", [False, True])
@pytest.mark.parametrize("resample", ["every_episode", "never"])
def test_walled_layout_and_spawn_stay_free_across_episodes(effects, avoid, resample):
    pack, path = effects
    with edit(path) as doc:
        _small_grid(doc["arena"], avoid=avoid, resample=resample)
        # Leave a path from the home zone to the last free cell in the right column.
        doc["arena"]["blocked"].remove([2, 2])
    with edit(path.with_name("run.yaml")) as doc:
        doc["run"]["identity"]["worlds"] = 4
    parent = build_authored_parent(pack, WORLDS, level_name=EFFECTS_LEVEL)
    env = parent.env
    home = {(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)}
    free = home | {(2, 1), (2, 2)}
    for batch in range(8):
        parent.enter(batch=batch)
        assert set(map(tuple, env.affordance_layout["BED"].tolist())) <= home
        assert set(map(tuple, env.affordance_layout["FOOD"].tolist())) <= free
        assert set(map(tuple, env.positions.tolist())) <= home
        assert not (env.affordance_layout["BED"] == env.affordance_layout["FOOD"]).all(dim=-1).any()
        if avoid:
            assert not (env.positions[:, None] == env.affordance_positions).all(dim=-1).any()
        with controlled_action_schedule(parent.runtime, env, [("WAIT",) * 4]):
            parent.population.step_population(env)
        parent.complete()


def _map(arena):
    arena.pop("axes")
    arena.pop("zones")
    arena.pop("blocked", None)
    arena["boundary"] = ["clamp", "clamp"]
    arena["map"] = {
        "rows": ["aa#bb", "aa.bb", "aa#bb"],
        "legend": {"a": {"zone": "home"}, "b": {"zone": "work"}, "#": "blocked", ".": "free"},
    }
    arena["placement"]["affordances"] = {"BED": {"type": "random", "zone": "home"}, "FOOD": {"type": "fixed", "at": [4, 1]}}
    arena["spawn"] = {"type": "random", "zone": "home", "avoid_affordances": True}


def test_map_lowers_like_explicit_axes_walls_and_box_zones(effects):
    pack, path = effects
    with edit(path) as doc:
        _map(doc["arena"])
    mapped = _compile(pack)
    restored = CompiledUniverse.from_dict(mapped.to_dict())
    with edit(path) as doc:
        arena = doc["arena"]
        del arena["boundary"], arena["map"]
        arena["axes"] = [{"size": size, "boundary": "clamp"} for size in (5, 3)]
        arena["blocked"] = [[2, 2], [2, 0]]
        arena["zones"] = {"home": {"box": [[0, 0], [1, 2]]}, "work": {"box": [[3, 0], [4, 2]]}}
    explicit = _compile(pack).get_level(EFFECTS_LEVEL)
    for universe in (mapped, restored):
        level = universe.get_level(EFFECTS_LEVEL)
        assert level.arena == explicit.arena
        assert level.arena_hash == explicit.arena_hash
        assert level.substrate.apply_movement(torch.tensor([[1, 2]]), torch.tensor([[1, 0]])).tolist() == [[1, 2]]
    with edit(path) as doc:
        doc["arena"]["blocked"] = []
    open_grid = _compile(pack).get_level(EFFECTS_LEVEL)
    assert open_grid.arena_hash != explicit.arena_hash
    # The two disconnected regions affect layout. The transfer contract is shared.
    assert explicit.token_spec.census["structure"] == 2 and open_grid.token_spec.census["structure"] == 0
    assert open_grid.layout_hash != explicit.layout_hash
    assert open_grid.token_type_schema_hash == explicit.token_type_schema_hash


def test_two_rooms_run_through_door_then_closed_door_refuses_food(effects):
    pack, path = effects
    with edit(path) as doc:
        _map(doc["arena"])
        doc["arena"]["spawn"] = {"type": "fixed", "at": [0, 1]}
    env, step = start_vector_action_episode(_compile(pack), level=EFFECTS_LEVEL, worlds=("a",))
    for x in range(1, 5):
        step(torch.tensor([env.action_ids["RIGHT"]]))
        assert env.positions.tolist() == [[x, 1]]
    with edit(path) as doc:
        doc["arena"]["map"]["rows"][1] = "aa#bb"
    _refuses_at(pack, EFFECTS_LEVEL, path, "Affordance 'FOOD' fixed position [4, 1] is unreachable", ErrorCode.ARENA_INVALID)


@pytest.mark.parametrize(
    ("case", "code", "message"),
    [
        ("missing-blocked", ErrorCode.LEVEL_LOAD_ERROR, ".blocked): Field required"),
        ("outside", ErrorCode.ARENA_INVALID, "Blocked cell [5, 1] lies outside the grid"),
        ("rank", ErrorCode.ARENA_INVALID, "Blocked cell [1] must have rank 2"),
        ("fixed-placement", ErrorCode.AFFORDANCE_POSITION_SUBSTRATE, "Affordance 'BED' fixed position [2, 2] is blocked"),
        ("fixed-spawn", ErrorCode.ARENA_INVALID, "Spawn fixed position [1, 1] is blocked"),
        ("capacity", ErrorCode.GRID_CAPACITY_EXCEEDED, "zone 'home'"),
        ("ragged", ErrorCode.LEVEL_LOAD_ERROR, "same width"),
        ("unknown", ErrorCode.LEVEL_LOAD_ERROR, "unknown map character"),
        ("axes", ErrorCode.LEVEL_LOAD_ERROR, "map cannot also declare axes"),
        ("blocked-with-map", ErrorCode.LEVEL_LOAD_ERROR, "map cannot also declare blocked"),
        ("zones-with-map", ErrorCode.LEVEL_LOAD_ERROR, "map cannot also declare zones"),
        ("map-rank", ErrorCode.ARENA_INVALID, "must declare 3 axes"),
    ],
)
def test_wall_and_map_refusals_are_located(effects, case, code, message):
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["blocked"] = []
        if case == "missing-blocked":
            del arena["blocked"]
        elif case == "outside":
            arena["blocked"] = [[5, 1]]
        elif case == "rank":
            arena["blocked"] = [[1]]
        elif case == "fixed-placement":
            arena["blocked"] = [[2, 2]]
        elif case == "fixed-spawn":
            arena["blocked"] = [[1, 1]]
            arena["spawn"] = {"type": "fixed", "at": [1, 1]}
        elif case == "capacity":
            arena["blocked"] = [[1, 0]]
            arena["zones"] = {"home": {"box": [[0, 0], [1, 0]]}}
            arena["placement"]["affordances"]["BED"] = {"type": "random", "zone": "home"}
            arena["spawn"] = {"type": "random", "zone": "home", "avoid_affordances": True}
        else:
            _map(arena)
            if case == "ragged":
                arena["map"]["rows"][0] = "aa"
            elif case == "unknown":
                arena["map"]["rows"][0] = "aa?bb"
            elif case == "axes":
                arena["axes"] = [{"size": 5, "boundary": "clamp"}] * 2
            elif case == "blocked-with-map":
                arena["blocked"] = []
            elif case == "zones-with-map":
                arena["zones"] = {}
            else:
                _grid(pack, 3, False)
    _refuses_at(pack, EFFECTS_LEVEL, path, message, code)


@pytest.mark.parametrize("field", ["blocked", "map", "max_structure_regions"])
def test_continuous_arena_refuses_grid_structure(tmp_path, field):
    pack = shutil.copytree("configs/test/action_space/continuous1d", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels/L0/arena.yaml"
    with edit(path) as doc:
        doc["arena"][field] = {"blocked": [], "map": {"rows": ["#"], "legend": {"#": "blocked"}}, "max_structure_regions": 0}[field]
    _refuses_at(pack, "L0", path, field, ErrorCode.LEVEL_LOAD_ERROR)


@pytest.mark.parametrize(("rule", "expected"), [("clamp", False), ("wrap", True), ("diagonal", True)])
def test_reachability_follows_wrap_and_diagonal_deltas(effects, rule, expected):
    pack, path = effects
    _grid(pack, 2, rule == "diagonal")
    target = [1, 1] if rule == "diagonal" else [2, 0]
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": 3, "boundary": "wrap" if rule == "wrap" else "clamp"}, {"size": 2, "boundary": "clamp"}]
        arena["blocked"] = [[x, y] for x in range(3) for y in range(2) if [x, y] not in ([0, 0], target)]
        arena["placement"]["affordances"] = {name: {"type": "fixed", "at": target} for name in ("BED", "FOOD")}
        arena["spawn"] = {"type": "fixed", "at": [0, 0]}
    if expected:
        _compile(pack)
    else:
        _refuses_at(pack, EFFECTS_LEVEL, path, "Affordance 'BED' fixed position [2, 0] is unreachable", ErrorCode.ARENA_INVALID)


@pytest.mark.parametrize("entry", ["spawn", "affordance"])
def test_reachability_checks_all_cells_in_random_zones(effects, entry):
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        _map(arena)
        arena["map"]["rows"][1] = "aa#bb"
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [0, 0]}, "FOOD": {"type": "fixed", "at": [0, 1]}}
        if entry == "spawn":
            # Whole-grid spawn includes both components.
            arena["spawn"] = {"type": "random", "zone": None, "avoid_affordances": False}
            message = "Spawn zone: null is not connected"
        else:
            arena["placement"]["affordances"]["FOOD"] = {"type": "random", "zone": "work"}
            message = "Affordance 'FOOD' zone 'work'"
    expected = message if entry == "spawn" else f"{message} is unreachable"
    _refuses_at(pack, EFFECTS_LEVEL, path, expected, ErrorCode.ARENA_INVALID)


def test_walled_worlds_preserve_s1_and_batch_size_independence(effects):
    pack, path = effects
    with edit(path) as doc:
        _map(doc["arena"])
    universe = _compile(pack)
    a, step_a = start_vector_action_episode(universe, level=EFFECTS_LEVEL, worlds=WORLDS)
    b, step_b = start_vector_action_episode(universe, level=EFFECTS_LEVEL, worlds=WORLDS)
    single, step_single = start_vector_action_episode(universe, level=EFFECTS_LEVEL, worlds=(WORLDS[1],))

    def assert_independent():
        for field in ("positions", "affordance_positions", "meters", "dones"):
            assert torch.equal(env_field(a, field)[1:], env_field(b, field)[1:])
            assert torch.equal(env_field(a, field)[1:2], env_field(single, field))
        assert torch.equal(a.get_action_masks()[1:], b.get_action_masks()[1:])
        assert torch.equal(a.get_action_masks()[1:2], single.get_action_masks())

    assert_independent()
    moves = [action.id for action in a.action_space.actions if action.type == "movement"]
    for _ in range(6):
        actions = torch.tensor([next(move for move in moves if mask[move]) for mask in a.get_action_masks()])
        left = step_a(actions)
        right = step_b(torch.cat((torch.tensor([b.action_ids["WAIT"]]), actions[1:])))
        solo = step_single(actions[1:2])
        for field in ("observations", "rewards", "dones"):
            assert torch.equal(getattr(left, field)[1:], getattr(right, field)[1:])
            assert torch.equal(getattr(left, field)[1:2], getattr(solo, field))
        assert_independent()
    assert not torch.equal(a._velocity[0], b._velocity[0])


def test_worked_two_room_pack_records_and_serves(tmp_path, monkeypatch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from townlet.recording.video_renderer import EpisodeVideoRenderer

    level = "L1_two_rooms"
    pack = shutil.copytree(Path("configs/test/two_rooms"), tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    monkeypatch.chdir(tmp_path)
    with edit(pack / "levels" / level / "run.yaml") as doc:
        doc["run"]["envelope"]["recording"] = recording_config().model_dump(mode="json")
    db_path, checkpoints = tmp_path / "demo.db", tmp_path / "checkpoints"
    with DemoRunner(pack, db_path, checkpoints, max_episodes=1, level_name=level) as runner:
        runner.run()
        run_id, recordings = runner.training_run.run_id, runner.recordings_root
    replay = ReplayManager(db_path, recordings, run_id=run_id, lane=0)
    assert replay.load_episode(0)
    recorded = replay.get_metadata()
    assert "grid_extent" not in recorded
    assert recorded["substrate"]["sizes"] == [7, 3]
    assert recorded["substrate"]["blocked"] == [[3, 0], [3, 2]]
    assert recorded["state_names"] == ["energy", "health", "money"]
    assert replay.get_total_steps() > 0
    assert all(tuple(step["position"]) not in {(3, 0), (3, 2)} for step in replay.steps)

    figures = []
    draw = FigureCanvasAgg.draw

    def capture(canvas):
        figures.append(canvas.figure)
        return draw(canvas)

    monkeypatch.setattr(FigureCanvasAgg, "draw", capture)
    renderer = EpisodeVideoRenderer(width=7, height=3, presentation=None, dpi=30, style="dark")
    assert renderer.render_frame(replay.steps[0], recorded, replay.get_affordances()).shape == (270, 480, 3)
    grid_panel, meter_panel = figures[0].axes[:2]
    assert [label.get_text() for label in meter_panel.get_yticklabels()] == ["energy", "health", "money"]
    assert {patch.get_xy() for patch in grid_panel.patches if patch.get_hatch()} == {(2.5, -0.5), (2.5, 1.5)}

    server = LiveInferenceServer(
        checkpoints,
        config_dir=pack,
        level_name=level,
        world_roster=runner.world_roster,
        source_run_id=run_id,
        source_db_path=db_path,
    )

    class ViewerClient:
        def __init__(self):
            self.messages = []

        async def send_json(self, message):
            self.messages.append(message)

    try:
        server._initialize_components()
        assert asyncio.run(server._check_and_load_checkpoint())
        start = server._begin_served_episode()
        assert start["substrate"] == recorded["substrate"]
        messages = server._advance_served_episode()
        assert messages[0]["type"] == "state_update"
        assert messages[0]["grid"]["blocked"] == [[3, 0], [3, 2]]
        client = ViewerClient()
        server.clients.add(client)
        asyncio.run(server._handle_load_replay(client, {"run_id": run_id, "lane": 0, "episode_id": 0}))
        assert client.messages[-2]["type"] == "replay_loaded"
        assert client.messages[-1]["substrate"] == recorded["substrate"]
        assert client.messages[-1]["grid"]["blocked"] == [[3, 0], [3, 2]]
    finally:
        asyncio.run(server.shutdown())


def _walled_substrate(rng, *, blocked):
    from townlet.substrate.grid2d import Grid2DSubstrate
    from townlet.substrate.grid3d import Grid3DSubstrate
    from townlet.substrate.gridnd import GridNDSubstrate

    rank = rng.choice([2, 3, 4])
    sizes = [rng.randint(1, 4) for _ in range(rank)]
    boundaries = tuple(rng.choice(["clamp", "wrap", "bounce", "sticky"]) for _ in range(rank))
    walls = tuple(blocked(sizes))
    if rank == 2:
        common = {"boundaries": boundaries, "distance_metric": "manhattan", "topology": "square", "blocked": walls}
        return Grid2DSubstrate(width=sizes[0], height=sizes[1], enable_diagonals=rng.random() < 0.5, **common), sizes
    if rank == 3:
        common = {"boundaries": boundaries, "distance_metric": "manhattan", "topology": "cubic", "blocked": walls}
        return Grid3DSubstrate(width=sizes[0], height=sizes[1], depth=sizes[2], enable_diagonals=rng.random() < 0.5, **common), sizes
    return (
        GridNDSubstrate(dimension_sizes=sizes, boundaries=boundaries, distance_metric="manhattan", topology="hypercube", blocked=walls),
        sizes,
    )


def test_mask_and_executor_agree_with_walls_under_every_boundary_mode():
    """Every unmasked move goes exactly where the unwalled grid would and ends on a free cell;
    every move whose target is a wall is masked and, if forced, leaves the agent in place."""
    import itertools
    import random

    checked = 0
    for seed in range(300):
        rng = random.Random(seed)
        cells_of = lambda sizes: list(itertools.product(*(range(size) for size in sizes)))  # noqa: E731
        walled, sizes = _walled_substrate(rng, blocked=lambda sizes: [cell for cell in cells_of(sizes) if rng.random() < 0.3])
        rng = random.Random(seed)  # replay the same draws for the unwalled twin
        plain, _ = _walled_substrate(rng, blocked=lambda sizes: [cell for cell in cells_of(sizes) if rng.random() < 0.3 and False])
        walls = set(walled.free_cells()) ^ set(cells_of(sizes))
        free = walled.free_cells()
        if not free:
            continue
        deltas = torch.tensor([a.delta for a in walled.get_default_actions() if a.type == "movement"], dtype=torch.long)
        assert int(deltas.abs().max()) <= 1, "a movement delta longer than one cell could jump a wall"
        positions = torch.tensor(free, dtype=torch.long)
        mask = torch.ones((len(free), len(deltas)), dtype=torch.bool)
        walled.mask_blocked_moves(mask, positions, deltas)
        plain_mask = torch.ones_like(mask)
        plain.mask_blocked_moves(plain_mask, positions, deltas)
        landed = walled.apply_movement(positions[:, None, :], deltas)
        unwalled = plain.apply_movement(positions[:, None, :], deltas)
        for i, origin in enumerate(free):
            for a in range(len(deltas)):
                target, open_target = tuple(landed[i, a].tolist()), tuple(unwalled[i, a].tolist())
                assert target not in walls
                if open_target in walls:
                    assert not mask[i, a] and target == origin, (seed, origin, deltas[a].tolist())
                else:
                    assert bool(mask[i, a]) == bool(plain_mask[i, a]) and target == open_target, (seed, origin, deltas[a].tolist())
                checked += 1
    assert checked > 5000


def test_an_unused_pocket_is_allowed_without_scattered_items(effects):
    """A free pocket that no spawn, placement or item can use is harmless."""
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        _map(arena)
        arena["map"]["rows"][1] = "aa#bb"
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [0, 0]}, "FOOD": {"type": "fixed", "at": [0, 1]}}
        arena["spawn"] = {"type": "fixed", "at": [0, 0]}
    _compile(pack)


@pytest.mark.parametrize("placement", [{"mode": "random"}, {"mode": "grid", "grid_spacing": 2}], ids=["random", "grid"])
def test_an_enclosed_pocket_only_refuses_when_scattered_items_can_spawn(tmp_path, placement):
    from tests.test_townlet.regressions.test_arena_placement import _walled_items_pack

    pack, level = _walled_items_pack(tmp_path)
    arena = level / "arena.yaml"
    with edit(arena) as doc:
        doc["arena"]["blocked"] = [cell for cell in doc["arena"]["blocked"] if cell != [4, 4]]
        doc["arena"]["spawn"] = {"type": "fixed", "at": [0, 0]}
    items = next(level.glob("items*.yaml"))
    with edit(items) as doc:
        for rule in doc["items_appearance"]["items"]:
            rule.update(placement=placement, spawn_count=0)
    CompiledUniverse.from_dict(_compile(pack).to_dict())
    with edit(items) as doc:
        doc["items_appearance"]["items"][-1]["spawn_count"] = 1
    _refuses_at(pack, "L0_smoke", arena, "Free cell [4, 4] is unreachable from spawn cell", ErrorCode.ARENA_INVALID)


def _return_warning(pack):
    compiled = _compile(pack)
    for view in [compiled, CompiledUniverse.from_dict(compiled.to_dict())]:
        (warning,) = [issue for issue in compilation_advisories(view, view.source_map) if issue.code == ErrorCode.GRID_TRAVEL]
        assert "return" in warning.message
        assert str(pack / "levels" / EFFECTS_LEVEL / "level.yaml") in warning.location
    return compiled


def test_one_way_course_warns_and_admits_the_trip(effects):
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": size, "boundary": "clamp"} for size in (3, 1)]
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [1, 0]}, "FOOD": {"type": "fixed", "at": [2, 0]}}
        arena["spawn"] = {"type": "fixed", "at": [0, 0]}
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["RIGHT", "INTERACT", "WAIT"]}
    env, step = start_vector_action_episode(_return_warning(pack), level=EFFECTS_LEVEL, worlds=("a",))
    for x in (1, 2):
        step(torch.tensor([env.action_ids["RIGHT"]]))
        assert env.positions.tolist() == [[x, 0]]
    assert not env.get_action_masks()[0, env.action_ids["RIGHT"]]
    assert step(torch.tensor([env.action_ids["INTERACT"]])).info["successful_interactions"] == {0: "FOOD"}

    # At this spawn no enabled choice is possible, even though RIGHT would be possible elsewhere.
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["LEFT", "INTERACT"]}
    _refuses_at(pack, EFFECTS_LEVEL, path.parent / "level.yaml", "No enabled action", ErrorCode.NO_LEGAL_ACTION)


def test_stationary_course_needs_a_live_choice(effects):
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": 1, "boundary": "clamp"}] * 2
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [0, 0]}, "FOOD": {"type": "fixed", "at": [0, 0]}}
        arena["spawn"] = {"type": "fixed", "at": [0, 0]}
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["INTERACT", "WAIT"]}
    env, step = start_vector_action_episode(_compile(pack), level=EFFECTS_LEVEL, worlds=("a",))
    assert {a.name for a in env.action_space.actions if env.get_action_masks()[0, a.id]} == {"INTERACT", "WAIT"}
    assert step(torch.tensor([env.action_ids["WAIT"]])).info["successful_interactions"] == {}
    assert step(torch.tensor([env.action_ids["INTERACT"]])).info["successful_interactions"] == {0: "BED"}
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["RIGHT"]}
    _refuses_at(pack, EFFECTS_LEVEL, path.parent / "level.yaml", "No enabled action", ErrorCode.NO_LEGAL_ACTION)


def test_a_random_spawn_zone_may_be_one_way(effects):
    """Review case: spawn over a two-cell room walked with RIGHT only strands the left affordance."""
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": size, "boundary": "clamp"} for size in (3, 1)]
        arena["zones"] = {"room": {"box": [[0, 0], [1, 0]]}}
        arena["blocked"] = [[2, 0]]
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [0, 0]}, "FOOD": {"type": "fixed", "at": [0, 0]}}
        arena["spawn"] = {"type": "random", "zone": "room", "avoid_affordances": False}
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["RIGHT", "INTERACT", "WAIT"]}
    _return_warning(pack)


def test_a_walled_spawn_can_use_nonmovement_actions(effects):
    """Review case: one free cell walled on every side leaves no movement action at reset."""
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": size, "boundary": "clamp"} for size in (3, 3)]
        arena["zones"] = {}
        arena["blocked"] = [[x, y] for x in range(3) for y in range(3) if (x, y) != (1, 1)]
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [1, 1]}, "FOOD": {"type": "fixed", "at": [1, 1]}}
        arena["spawn"] = {"type": "fixed", "at": [1, 1]}
    _compile(pack)
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["RIGHT", "LEFT"]}
    _refuses_at(pack, EFFECTS_LEVEL, path.parent / "level.yaml", "No enabled action", ErrorCode.NO_LEGAL_ACTION)


@pytest.mark.parametrize("diagonals", [True, False])
@pytest.mark.parametrize("boundary", ["wrap", "clamp", "bounce", "sticky"])
def test_sparse_wall_routes_agree_with_per_cell_travel(diagonals, boundary):
    from itertools import product

    from townlet.config.arena_config import GridArena
    from townlet.substrate.grid2d import Grid2DSubstrate
    from townlet.universe.validation.grid_routes import isolated_boxes

    cells = set(product(range(5), range(3)))
    generator = torch.Generator().manual_seed(879)
    for _ in range(20):
        walls = tuple(cell for cell in sorted(cells - {(0, 0)}) if torch.rand((), generator=generator).item() < 0.5)
        arena = GridArena.model_validate(
            {
                "axes": [{"size": 5, "boundary": boundary}, {"size": 3, "boundary": "wrap"}],
                "zones": {},
                "blocked": walls,
                "structure_disclosure": "whole_region",
                "max_structure_regions": 15,
                "placement": {"resample": "never", "affordances": {}},
                "spawn": {"type": "fixed", "at": [0, 0]},
            }
        )
        space = Grid2DSubstrate(
            width=5,
            height=3,
            boundaries=(boundary, "wrap"),
            distance_metric="manhattan",
            topology="square",
            enable_diagonals=diagonals,
            blocked=walls,
        )
        free = sorted(cells - set(walls))
        positions = torch.tensor(free)
        deltas = torch.tensor([a.delta for a in space.get_default_actions() if a.type == "movement"], dtype=torch.long)
        legal = torch.ones((len(free), len(deltas)), dtype=torch.bool)
        space.mask_blocked_moves(legal, positions, deltas)
        targets = space.apply_movement(positions[:, None], deltas)
        edges = {cell: set(map(tuple, row[mask].tolist())) for cell, row, mask in zip(free, targets, legal, strict=True)}
        reachable, pending = {(0, 0)}, [(0, 0)]
        while pending:
            new = edges[pending.pop()] - reachable
            reachable.update(new)
            pending.extend(new)
        isolated = isolated_boxes(arena, diagonals)
        boxes = () if isolated is None else isolated[1]
        assert {cell for lo, hi in boxes for cell in product(range(lo[0], hi[0] + 1), range(lo[1], hi[1] + 1))} == set(free) - reachable


def test_walls_do_not_require_a_dense_grid(monkeypatch):
    from townlet.substrate.gridnd import GridNDSubstrate

    def refuse_scan(*args):
        pytest.fail("A sparse wall must not require every cell")

    for sizes in ([1000] * 7, [2] * 7):
        wall = [0] * 6 + [1]
        space = GridNDSubstrate(
            dimension_sizes=sizes,
            boundaries=("clamp",) * 7,
            distance_metric="manhattan",
            topology="hypercube",
            blocked=(tuple(wall), (1,) * 7, (0, 1, 0, 0, 1, 0, 0)),
        )
        monkeypatch.setattr(space, "get_all_positions", refuse_scan)
        position = torch.zeros((1, 7), dtype=torch.long)
        delta = torch.tensor([wall])
        mask = torch.ones((1, 1), dtype=torch.bool)
        space.mask_blocked_moves(mask, position, delta)
        assert not mask.item() and torch.equal(space.apply_movement(position, delta), position)
        draws = space.initialize_positions(4096, torch.device("cpu"), generator=torch.Generator().manual_seed(48))
        assert not (draws[:, None] == torch.tensor(space.describe()["blocked"])).all(dim=-1).any()


def test_unwalled_free_cells_keep_each_substrates_own_cell_order():
    """`mode: grid` items walk free_cells(); with no walls it must be get_all_positions() exactly."""
    from townlet.substrate.grid2d import Grid2DSubstrate
    from townlet.substrate.grid3d import Grid3DSubstrate
    from townlet.substrate.gridnd import GridNDSubstrate

    substrates = [
        Grid2DSubstrate(
            width=3, height=4, boundaries=("clamp",) * 2, distance_metric="manhattan", topology="square", enable_diagonals=False, blocked=()
        ),
        Grid3DSubstrate(
            width=2,
            height=3,
            depth=2,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=False,
            blocked=(),
        ),
        GridNDSubstrate(
            dimension_sizes=[2, 3, 2, 2], boundaries=("clamp",) * 4, distance_metric="manhattan", topology="hypercube", blocked=()
        ),
    ]
    for substrate in substrates:
        assert substrate.free_cells() == [tuple(cell) for cell in substrate.get_all_positions()]


@pytest.mark.parametrize("case", ["spawn_zone_walled", "placement_zone_walled", "every_cell_walled"])
def test_fully_walled_zones_and_arenas_refuse_located(effects, case):
    """Zero free cells is a located refusal, never a bare exception from the reachability pass."""
    from townlet.universe.errors import CompilationError

    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": size, "boundary": "clamp"} for size in (5, 3)]
        arena["zones"] = {"home": {"box": [[0, 0], [1, 2]]}, "work": {"box": [[3, 0], [4, 2]]}}
        arena["blocked"] = [[x, y] for x in range(2, 5) for y in range(3)]
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [0, 0]}, "FOOD": {"type": "fixed", "at": [1, 0]}}
        arena["spawn"] = {"type": "random", "zone": "home", "avoid_affordances": True}
        if case == "spawn_zone_walled":
            arena["spawn"] = {"type": "random", "zone": "work", "avoid_affordances": False}
        elif case == "placement_zone_walled":
            arena["placement"]["affordances"]["FOOD"] = {"type": "random", "zone": "work"}
        else:
            arena["blocked"] = [[x, y] for x in range(5) for y in range(3)]
            arena["placement"]["affordances"] = {"BED": {"type": "random", "zone": None}, "FOOD": {"type": "random", "zone": None}}
            arena["spawn"] = {"type": "random", "zone": None, "avoid_affordances": True}
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    assert caught.value.issues and all(str(path) in str(issue.location) for issue in caught.value.issues), caught.value


def test_reachability_uses_only_the_levels_enabled_moves(effects):
    """A level that disables moves makes the move graph directed. A one-row corridor walked with
    RIGHT only reaches every cell from spawn, yet nothing can come back, so it warns."""
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": size, "boundary": "clamp"} for size in (5, 3)]
        arena["zones"] = {}
        arena["blocked"] = [[x, y] for x in range(5) for y in (0, 2)]
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [1, 1]}, "FOOD": {"type": "fixed", "at": [4, 1]}}
        arena["spawn"] = {"type": "fixed", "at": [0, 1]}
    _compile(pack)  # every move enabled: the corridor is two-way
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["RIGHT", "INTERACT", "WAIT"]}
    _return_warning(pack)
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["LEFT", "RIGHT", "INTERACT", "WAIT"]}
    _compile(pack)  # UP and DOWN are disabled, but they only led into walls


@pytest.mark.parametrize(
    "placement",
    [{"mode": "fixed", "fixed_positions": [[4, 4]]}, {"mode": "scripted", "script": [{"tick": 5, "position": [4, 4]}]}],
    ids=["fixed", "scripted"],
)
def test_an_authored_item_cell_outside_the_spawn_component_refuses(tmp_path, placement):
    from tests.test_townlet.regressions.test_arena_placement import _walled_items_pack

    pack, level = _walled_items_pack(tmp_path)
    arena = level / "arena.yaml"
    with edit(arena) as doc:
        doc["arena"]["blocked"] = [cell for cell in doc["arena"]["blocked"] if cell != [4, 4]]
        doc["arena"]["spawn"] = {"type": "fixed", "at": [0, 0]}
    with edit(next(level.glob("items*.yaml"))) as doc:
        for rule in doc["items_appearance"]["items"]:
            rule["placement"] = {"mode": "fixed", "fixed_positions": [[0, 1]]}
        doc["items_appearance"]["items"][0]["placement"] = placement
        if placement["mode"] == "scripted":  # a scripted rule's script is its only spawn list and timing
            doc["items_appearance"]["items"][0].update(spawn_count=0, schedule=None)
    _refuses_at(pack, "L0_smoke", arena, f"{placement['mode']} placement cell [4, 4] is not connected", ErrorCode.ARENA_INVALID)


def test_open_grid_with_disabled_moves_checks_two_way_reachability(effects):
    pack, path = effects
    with edit(path) as doc:
        arena = doc["arena"]
        arena["axes"] = [{"size": size, "boundary": "clamp"} for size in (5, 3)]
        arena["zones"] = {}
        arena["blocked"] = []
        arena["placement"]["affordances"] = {"BED": {"type": "fixed", "at": [1, 1]}, "FOOD": {"type": "fixed", "at": [4, 1]}}
        arena["spawn"] = {"type": "fixed", "at": [0, 1]}
    _compile(pack)
    with edit(path.parent / "level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["RIGHT", "INTERACT", "WAIT"]}
    _return_warning(pack)


def test_grid_items_cannot_land_in_a_pocket_off_the_spacing_lattice(tmp_path):
    from tests.test_townlet.regressions.test_arena_placement import _walled_items_pack

    pack, level = _walled_items_pack(tmp_path)
    with edit(level / "arena.yaml") as doc:
        # (1, 1) is isolated under the pack's axis-only movement.
        free = {(1, 1), (3, 0), (4, 0)}
        arena = doc["arena"]
        arena["blocked"] = [[x, y] for x in range(5) for y in range(5) if (x, y) not in free]
        arena["placement"]["affordances"]["energy_station"] = {"type": "fixed", "at": [3, 0]}
        arena["spawn"] = {"type": "fixed", "at": [4, 0]}
    with edit(next(level.glob("items*.yaml"))) as doc:
        for rule in doc["items_appearance"]["items"]:
            rule["placement"] = {"mode": "grid", "grid_spacing": 2}
    _compile(pack)
    with edit(next(level.glob("items*.yaml"))) as doc:
        doc["items_appearance"]["items"][0]["placement"]["grid_spacing"] = 1
    _refuses_at(pack, "L0_smoke", level / "arena.yaml", "Free cell [1, 1] is unreachable", ErrorCode.ARENA_INVALID)


def test_reordered_meters_keep_recorded_values_under_compiled_meter_names(tmp_path, monkeypatch):
    """Declaration order is the meter order; reordering the variables keeps each value under its own name."""
    level = "L1_two_rooms"
    pack = shutil.copytree("configs/test/two_rooms", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / level
    with edit(pack / "groups.yaml") as doc:
        declarations = agent_members(doc)
        first, third = (index for index, declaration in enumerate(declarations) if declaration["id"] in ("energy", "money"))
        declarations[first], declarations[third] = declarations[third], declarations[first]
        assert [d["id"] for d in declarations][:3] == ["money", "health", "energy"]
    edit_meter_variable(pack, "energy", initial_value=0.625)
    with edit(level_dir / "run.yaml") as doc:
        doc["run"]["envelope"]["recording"] = recording_config().model_dump(mode="json")
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "demo.db"
    with DemoRunner(pack, db, tmp_path / "checkpoints", max_episodes=1, level_name=level) as runner:
        runner.run()
        run_id, recordings = runner.training_run.run_id, runner.recordings_root

    replay = ReplayManager(db, recordings, run_id=run_id, lane=0)
    assert replay.load_episode(0)
    assert dict(zip(replay.get_metadata()["state_names"], replay.steps[0]["state"], strict=True)) == {
        "energy": 0.625,
        "health": 1.0,
        "money": 0.0,
    }
