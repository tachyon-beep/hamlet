"""Strata geometry and action contracts through the compiled CPU environment."""

import math
import shutil
from fractions import Fraction

import pytest
import torch

from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.config.stratum_config import SubstrateConfig
from townlet.substrate.factory import SubstrateFactory
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL = "L0_smoke"
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def isolate_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield


def continuous(dim=1, *, delta=0.5, span=10, radius=1, boundary="clamp", metric="euclidean", directions=8):
    spec = {
        "type": "continuous" if dim <= 3 else "continuousnd",
        "continuous": {
            "dimensions": dim,
            "movement_delta": delta,
            "interaction_radius": radius,
            "distance_metric": metric,
        },
        "arena": {"bounds": [[0, span]] * dim, "boundary": boundary},
    }
    if dim == 2:
        spec["continuous"]["action_discretization"] = {"num_directions": directions, "num_magnitudes": 3}
    return spec


def grid(boundary="clamp", width=5):
    return {
        "type": "grid",
        "grid": {
            "topology": "square",
            "diagonals": False,
            "distance_metric": "manhattan",
        },
        "arena": {
            "structure_disclosure": "whole_region",
            "max_structure_regions": 0,
            "blocked": [],
            "axes": [{"size": size, "boundary": boundary} for size in (width, 5)],
        },
    }


def substrate(spec):
    config = SubstrateConfig.model_validate({k: v for k, v in spec.items() if k != "arena"})
    return SubstrateFactory.build(config, geometry_only_arena(**spec["arena"]))


def pack_at(tmp_path, spec, dim=2, preset="gaming"):
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    with edit(pack / f"levels/{LEVEL}/evaluation.yaml") as doc:
        del doc["evaluation"]["baselines"]["wait"]  # Geometry cases can remove WAIT from the action set.
    with edit(pack / "stratum.yaml") as doc:
        doc["stratum"]["substrate"] = {k: v for k, v in spec.items() if k != "arena"}
    with edit(pack / f"levels/{LEVEL}/arena.yaml") as doc:
        arena = doc["arena"]
        del arena["axes"], arena["blocked"], arena["max_structure_regions"], arena["structure_disclosure"]
        arena.update(spec["arena"])
        arena["placement"]["affordances"]["energy_station"]["at"] = [0] * dim
    with edit(pack / "actions.yaml") as doc:
        doc["actions"]["labels"]["preset"] = preset
    return pack


def session(pack):
    u = UniverseCompiler().compile(pack, use_cache=False)
    return start_vector_action_episode(u, level=LEVEL, worlds=("actor", "peer"))


@pytest.mark.parametrize(("dim", "delta"), [(1, 0.5), (2, 1.0), (2, 0.5), (2, 2.0)])
def test_full_speed_is_one_authored_step(tmp_path, dim, delta):
    env, step = session(pack_at(tmp_path, continuous(dim, delta=delta, radius=2), dim))
    before = env.positions.clone()
    sign = 1 if before[0, 0] < 5 else -1
    if dim == 2:
        name = "MOVE_0_2" if sign == 1 else "MOVE_4_2"
    else:
        name = "RIGHT" if sign == 1 else "LEFT"
    result = step(torch.tensor([env.action_ids[name], env.action_ids["WAIT"]]))
    assert not result.dones.any()
    assert torch.equal(env.positions[1], before[1])
    observed = (env.positions[0, 0] - before[0, 0]).item()
    assert observed == pytest.approx(sign * delta, abs=1e-5)


@pytest.mark.parametrize("mode", ["clamp", "wrap", "bounce", "sticky"])
def test_policy_can_take_moving_edge_action(tmp_path, mode):
    env, step = session(pack_at(tmp_path, grid(mode)))
    target = env.positions.clone()
    target[0, 0] = 0
    walk_to_positions(env, step, target)
    left = env.action_ids["LEFT"]
    projected = env.substrate.apply_movement(target[:1], torch.tensor([[-1, 0]]))
    expected = not torch.equal(projected, target[:1])
    legal = env.get_action_masks()[0, left].item()
    assert legal == expected, (mode, projected.tolist(), legal)
    if legal:
        step(torch.tensor([left, env.action_ids["WAIT"]]))
        assert torch.equal(env.positions[:1], projected)
        assert torch.equal(env.positions[1], target[1])


@pytest.mark.parametrize("mode", ["clamp", "wrap"])
def test_single_right_step_publishes_bounded_velocity(tmp_path, mode):
    env, step = session(pack_at(tmp_path, grid(mode)))
    target = env.positions.clone()
    target[0, 0] = 4 if mode == "wrap" else 3
    walk_to_positions(env, step, target)
    result = step(torch.tensor([env.action_ids["RIGHT"], env.action_ids["WAIT"]]))
    assert env.positions[0, 0].item() == (0 if mode == "wrap" else 4)
    layout = env.token_spec.compact_layout().get_type("self")
    lane = layout.start + layout.dynamic_features.index("velocity_0")
    assert result.observations[1, lane].item() == 0
    velocity = result.observations[0, lane].item()
    assert velocity == pytest.approx(1 / 4)


@pytest.mark.parametrize(("name", "axis"), [("RIGHT", 0), ("UP", 1), ("DOWN", 1)])
def test_math_label_matches_compiled_vector(tmp_path, name, axis):
    env, _ = session(pack_at(tmp_path, grid(), preset="math"))
    action = next(a for a in env.action_space.actions if a.name == name)
    expected = "XY"[axis] + ("_POS" if action.delta[axis] > 0 else "_NEG")
    assert env.get_action_label_names()[action.id] == expected


@pytest.mark.parametrize("width", [1, 5])
def test_bounce_keeps_a_unit_move_in_the_grid(width):
    s = substrate(grid("bounce", width))
    result = s.apply_movement(torch.tensor([[0, 2]]), torch.tensor([[-1, 0]]))
    assert result[0].tolist() == [0 if width == 1 else 1, 2]


@pytest.mark.parametrize(
    ("dim", "metric", "scale"),
    [(1, "euclidean", 1), (1, "euclidean", 1e20), (4, "euclidean", 1e20), (1, "manhattan", 1e20), (1, "euclidean", 1e-25)],
)
def test_metric_preserves_representable_axis_distance(dim, metric, scale):
    s = substrate(continuous(dim, span=10 * scale, radius=2 * scale, delta=scale, metric=metric))
    origin = torch.zeros(1, dim)
    entity = origin.clone()
    entity[0, 0] = scale
    d = s.compute_distance(origin, entity).item()
    near, far = s.visible(origin, entity, 0.5).item(), s.visible(origin, entity, 0.1).item()
    assert math.isclose(d, scale, rel_tol=1e-5) and near and not far, (d, near, far)


@pytest.mark.parametrize("wait", [True, False])
def test_admitted_one_cell_world_can_act(tmp_path, wait):
    spec = grid(width=1)
    spec["arena"]["axes"][1]["size"] = 1
    pack = pack_at(tmp_path, spec)
    with edit(pack / f"levels/{LEVEL}/level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["LEFT", "RIGHT", "UP", "DOWN"] + (["WAIT"] if wait else [])}
    if not wait:
        with pytest.raises(CompilationError, match="NO_LEGAL_ACTION"):
            session(pack)
        return

    env, step = session(pack)
    mask = env.get_action_masks()
    assert mask.any(dim=1).all(), (env.positions.tolist(), mask.tolist())
    choice = mask.to(torch.long).argmax(dim=1)
    step(choice)


@pytest.mark.parametrize("dim", [1, 3, 4])
def test_axis_action_families_refuse_direction_bins(dim):
    spec = continuous(dim)
    spec["continuous"]["action_discretization"] = {"num_directions": 16, "num_magnitudes": 3}
    with pytest.raises(ValueError, match="action_discretization"):
        substrate(spec)


@pytest.mark.parametrize(("span", "delta", "radius"), [(1e-48, 1e-48, 1e-48), (10, 1e40, 1.0), (10, 1e-48, 1.0)])
def test_runtime_scalars_must_be_representable(span, delta, radius):
    with pytest.raises(ValueError, match="float32"):
        substrate(continuous(2, span=span, delta=delta, radius=radius))


@pytest.mark.parametrize("bins", [8, 16])
def test_plane_bins_select_the_emitted_moves(bins):
    plane = substrate(continuous(2, directions=bins))
    actions = [action for action in plane.get_default_actions() if action.type == "movement"]
    assert len(actions) == 2 * bins
    assert actions[0].delta == pytest.approx([0.5, 0])
    assert actions[-1].name == f"MOVE_{bins - 1}_2"


@pytest.mark.parametrize("dim", [1, 4])
@pytest.mark.parametrize(("mode", "expected"), [("wrap", 1e38), ("bounce", 2e38)])
def test_large_admitted_step_resolves_before_rounding(dim, mode, expected):
    space = substrate(continuous(dim, span=3e38, delta=2e38, radius=2e38, boundary=mode))
    moved = space.apply_movement(torch.full((1, dim), 2e38), torch.ones(1, dim))
    assert moved.dtype == torch.float32
    assert moved[0].tolist() == pytest.approx([expected] * dim)


def test_state_dependent_empty_initial_mask_refuses_activation(tmp_path):
    # A continuous arena admits the configuration, leaving the inventory guard to activation.
    pack = pack_at(tmp_path, continuous(), 1)
    # An empty inventory makes DROP_SLOT_0 illegal.
    with edit(pack / f"levels/{LEVEL}/level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["DROP_SLOT_0"]}
    with pytest.raises(ValueError, match="nonterminal reset has no legal action"):
        session(pack)


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("metric", ["manhattan", "euclidean", "chebyshev"])
def test_periodic_reach_uses_per_axis_spans_and_declared_metric(dim, metric):
    spec = continuous(dim, boundary="wrap", metric=metric, radius=0.5)
    bounds = [[-5, 5]] + [[15, 19]] * (dim - 1)
    spec["arena"]["bounds"] = bounds
    space = substrate(spec)
    target = torch.tensor([low for low, _ in bounds], dtype=torch.float32)
    near = target.clone()
    near[0] = 4.5  # Exactly 0.5 from the target across the first axis.
    diagonal = near.clone()
    if dim > 1:
        diagonal[1] = 18.625  # Another 0.375 across the four-unit axis.
    positions = torch.stack([near, diagonal, target])
    distance = {"manhattan": 0.875, "euclidean": 0.625, "chebyshev": 0.5}[metric] if dim > 1 else 0.5
    assert space.compute_distance(positions, target).tolist() == pytest.approx([0.5, distance, 0])
    assert space.compute_distance(target, positions).tolist() == pytest.approx([0.5, distance, 0])
    assert space.is_on_position(positions, target).tolist() == [True, distance <= 0.5, True]
    # Matched lane targets use one distance per row, while visibility also supports shared entities.
    assert space.compute_distance(positions, positions.flip(0)).tolist() == pytest.approx([0.5, 0, 0.5])
    assert space.visible(positions, target[None], vision_range=0.1).squeeze(-1).tolist() == [True, distance <= 0.5, True]


@pytest.mark.parametrize("mode", ["wrap", "clamp", "bounce", "sticky"])
def test_affordance_reach_and_approach_reward_at_continuous_edge(tmp_path, mode):
    pack = pack_at(tmp_path, continuous(boundary=mode), dim=1)
    with edit(pack / f"levels/{LEVEL}/drive.yaml") as doc:
        doc["drive"]["shaping"] = [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "approach",
                "kind": "step",
                "when": "true",
                "value": 'clamp(1.0 * (1.0 - distance_to_affordance("energy_station") / 10.0), 0.0, 1.0)',
            }
        ]
    env, step = session(pack)
    wait = env.action_ids["WAIT"]
    for _ in range(22):
        if env.positions[0, 0].item() >= 9:
            break
        step(torch.tensor([env.action_ids["RIGHT"], wait]))
    x = env.positions[0, 0].item()
    assert 9 <= x <= 10 and env.affordance_layout["energy_station"][0].item() == 0
    reachable = mode == "wrap"
    assert env.get_action_masks()[0, env.action_ids["INTERACT"]].item() == reachable
    result = step(torch.tensor([env.action_ids["INTERACT"] if reachable else wait, wait]))
    assert result.info["successful_interactions"] == ({0: "energy_station"} if reachable else {})
    distance = 10 - x if reachable else x
    assert result.info["reward_components"]["shaping"][0].item() == pytest.approx(1 - distance / 10, abs=1e-6)


def test_periodic_endpoints_alias_but_a_nearby_item_can_be_visible_beyond_reach():
    spec = continuous(boundary="wrap", radius=1e-8, delta=1e-8)
    spec["arena"]["bounds"] = [[-0.1, 0.2]]
    space = substrate(spec)
    high = torch.tensor([0.2])
    low = torch.tensor([-0.1])
    nearby = low + 3e-8
    points = torch.stack([low, nearby])
    distances = space.compute_distance(points, high)
    assert distances[0].item() == 0
    assert distances[1].item() == pytest.approx((nearby - low).item(), abs=1e-12)
    assert space.visible(points, high[None], vision_range=0.1).tolist() == [[True], [True]]
    assert space.is_on_position(points, high).tolist() == [True, False]


def grid_nd(sizes, mode="clamp"):
    return {
        "type": "gridnd",
        "gridnd": {"rank": len(sizes), "distance_metric": "manhattan", "topology": "hypercube"},
        "arena": {
            "structure_disclosure": "whole_region",
            "max_structure_regions": 0,
            "blocked": [],
            "axes": [{"size": size, "boundary": mode} for size in sizes],
        },
    }


def add_depth(spec, depth):
    spec["grid"]["topology"] = "cubic"
    axes = spec["arena"]["axes"]
    axes.append({"size": depth, "boundary": axes[0]["boundary"]})


def cubic():
    spec = grid()
    add_depth(spec, 3)
    return spec


@pytest.mark.parametrize(
    ("spec", "dim", "axis", "lo", "hi", "negative", "positive"),
    [
        (grid(), 2, 0, 0, 4, "LEFT", "RIGHT"),
        (cubic(), 3, 2, 0, 2, "UP_Z", "DOWN_Z"),
        (grid_nd([3, 2, 5, 4]), 4, 3, 0, 3, "DIM3_NEG", "DIM3_POS"),
        (continuous(1), 1, 0, -1.25, 1.75, "LEFT", "RIGHT"),
        (continuous(2), 2, 0, -1.25, 1.75, "MOVE_4_2", "MOVE_0_2"),
        (continuous(3), 3, 2, -1.25, 1.75, "UP_Z", "DOWN_Z"),
        (continuous(8), 8, 7, -1.25, 1.75, "DIM7_NEG", "DIM7_POS"),
    ],
    ids=["square", "cubic", "gridnd", "line", "plane", "volume", "continuousnd"],
)
def test_clamp_wall_legality_in_each_lane(tmp_path, spec, dim, axis, lo, hi, negative, positive):
    if "continuous" in spec:
        spec["arena"]["bounds"][axis] = [lo, hi]
    env, step = session(pack_at(tmp_path, spec, dim))
    neg, pos, wait = (env.action_ids[name] for name in (negative, positive, "WAIT"))
    for _ in range(7):
        actor, peer = env.positions[:, axis].tolist()
        if (actor, peer) == (lo, hi):
            break
        step(torch.tensor([neg if actor > lo else wait, pos if peer < hi else wait]))
    assert env.positions[:, axis].tolist() == [lo, hi]
    assert env.get_action_masks()[:, [neg, pos, wait]].tolist() == [[False, True, True], [True, False, True]]
    if dim == 2 and "continuous" in spec:
        # Cardinal directions are exactly tangent. Diagonals toward the wall are blocked.
        ids = [env.action_ids[f"MOVE_{i}_2"] for i in (2, 6, 1, 3)]
        assert env.get_action_masks()[:, ids].tolist() == [[True, True, True, False], [True, True, False, True]]
    meters = env.vfs_registry.agent_state().clone()
    with pytest.raises(ValueError, match="legal in the actual predecessor"):
        step(torch.tensor([neg, pos]))
    assert torch.equal(env.vfs_registry.agent_state(), meters)


@pytest.mark.parametrize("mode", ["clamp", "sticky"])
def test_gridnd_rejects_level_with_only_singleton_axis_moves(tmp_path, mode):
    pack = pack_at(tmp_path, grid_nd([2, 3, 4, 1], mode), 4)
    with edit(pack / f"levels/{LEVEL}/level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["DIM3_NEG", "DIM3_POS"]}
    with pytest.raises(CompilationError, match="NO_LEGAL_ACTION"):
        UniverseCompiler().compile(pack, use_cache=False)


@pytest.mark.parametrize("mode", ["clamp", "wrap", "bounce"])
@pytest.mark.parametrize("family", ["gridnd", "continuousnd"])
def test_boundary_mode_controls_outward_action(family, mode):
    spec = grid_nd([3, 4, 2, 5], mode) if family == "gridnd" else continuous(4, boundary=mode)
    space = substrate(spec)
    high = 4 if family == "gridnd" else 10
    positions = torch.tensor([[1, 1, 1, 0], [1, 1, 1, high]], dtype=space.position_dtype)
    moves = torch.tensor([[0, 0, 0, -1], [0, 0, 0, 1]], dtype=space.position_dtype)
    masks = torch.ones(2, 2, dtype=torch.bool)
    space.mask_blocked_moves(masks, positions, moves)
    assert masks.tolist() == [[mode != "clamp", True], [True, mode != "clamp"]]
    displaced = (space.apply_movement(positions, moves) != positions).any(dim=1)
    assert displaced.tolist() == [mode != "clamp"] * 2


def test_continuous_clamp_distinguishes_wall_from_nearest_interior_position():
    spec = continuous(1, delta=0.1, radius=0.1)
    spec["arena"]["bounds"] = [[-0.1, 0.2]]
    space = substrate(spec)
    walls = torch.tensor([[-0.1], [0.2]])
    interior = walls.nextafter(torch.zeros_like(walls))
    moves = torch.tensor([[-1.0], [1.0]])
    positions = torch.cat((interior, walls))
    masks = torch.ones(4, 2, dtype=torch.bool)
    space.mask_blocked_moves(masks, positions, moves)
    assert masks.tolist() == [[True, True], [True, True], [False, True], [True, False]]
    assert torch.equal(space.apply_movement(interior, moves), walls)


@pytest.mark.parametrize(
    ("spec", "dim", "negative", "positive"),
    [
        (grid(), 2, "LEFT", "RIGHT"),
        (cubic(), 3, "LEFT", "RIGHT"),
        (grid_nd([4, 2, 5, 3]), 4, "DIM0_NEG", "DIM0_POS"),
        (continuous(1), 1, "LEFT", "RIGHT"),
        (continuous(2), 2, "MOVE_4_2", "MOVE_0_2"),
        (continuous(3), 3, "LEFT", "RIGHT"),
        (continuous(8), 8, "DIM0_NEG", "DIM0_POS"),
    ],
    ids=["square", "cubic", "gridnd", "line", "plane", "volume", "continuousnd"],
)
def test_sticky_mask_and_execution_in_each_lane(tmp_path, spec, dim, negative, positive):
    if "continuous" in spec:
        low, high, stride = -1.25, 1.75, 0.5
        spec["arena"]["bounds"][0] = [low, high]
        spec["arena"]["boundary"] = "sticky"
    else:
        axes = spec["arena"]["axes"]
        low, high, stride = 0, axes[0]["size"] - 1, 1
        for axis in axes:
            axis["boundary"] = "sticky"
    env, step = session(pack_at(tmp_path, spec, dim))
    neg, pos, wait = (env.action_ids[name] for name in (negative, positive, "WAIT"))
    for _ in range(math.ceil((high - low) / stride) + 1):
        coords = env.positions[:, 0].tolist()
        expected = [[x - stride >= low, x + stride <= high, True] for x in coords]
        assert env.get_action_masks()[:, [neg, pos, wait]].tolist() == expected
        if not expected[0][0] and not expected[1][1]:
            break
        step(torch.tensor([neg if expected[0][0] else wait, pos if expected[1][1] else wait]))
    assert expected == [[False, True, True], [True, False, True]]
    before = env.positions.clone()
    step(torch.tensor([pos, neg]))
    assert (env.positions[:, 0] - before[:, 0]).tolist() == pytest.approx([stride, -stride], abs=1e-6)
    step(torch.tensor([neg, pos]))
    meters = env.vfs_registry.agent_state().clone()
    with pytest.raises(ValueError, match="legal in the actual predecessor"):
        step(torch.tensor([neg, pos]))
    assert torch.equal(env.vfs_registry.agent_state(), meters)


@pytest.mark.parametrize("mode", ["sticky", "clamp"])
def test_singleton_axis_diagonals_follow_boundary_contract(tmp_path, mode):
    spec = grid(boundary=mode, width=1)
    spec["grid"]["diagonals"] = True
    pack = pack_at(tmp_path, spec)
    with edit(pack / f"levels/{LEVEL}/level.yaml") as doc:
        doc["level"]["enabled_actions"] = {"custom": ["UP_LEFT", "DOWN_LEFT"]}
    if mode == "clamp":
        with pytest.raises(CompilationError, match="NO_LEGAL_ACTION"):
            session(pack)
        return
    env, step = session(pack)
    up, down = (env.action_ids[name] for name in ("UP_LEFT", "DOWN_LEFT"))
    y = env.positions[:, 1].clone()
    mask = env.get_action_masks()
    assert torch.equal(mask[:, up], y > 0)
    assert torch.equal(mask[:, down], y < 4)
    assert not mask[:, env.action_ids["WAIT"]].any()
    step(torch.where(y > 0, up, down))
    assert env.positions[:, 0].tolist() == [0, 0]
    assert torch.equal(env.positions[:, 1], torch.where(y > 0, y - 1, y + 1))


@pytest.mark.parametrize("dim", [2, 4])
def test_sticky_projects_each_component_and_uses_the_stored_position(dim):
    space = substrate(continuous(dim, delta=0.5, boundary="sticky"))
    # Opposite faces, a corner, just inside the corner, and exactly one step from it.
    positions = torch.tensor([[0, 4], [10, 4], [0, 10], [0.25, 9.75], [0.5, 9.5]], dtype=torch.float32)
    moves = torch.tensor([[-1, 1], [-1, 0], [0, 1], [0, 0]], dtype=torch.float32)
    positions = torch.nn.functional.pad(positions, (0, dim - 2))
    moves = torch.nn.functional.pad(moves, (0, dim - 2))
    masks = torch.ones(5, 4, dtype=torch.bool)
    space.mask_blocked_moves(masks, positions, moves)
    assert masks.tolist() == [
        [True, False, True, True],
        [True, True, True, True],
        [False, False, False, True],
        [False, False, False, True],
        [True, True, True, True],
    ]
    expected_xy = [[0, 4.5], [9.5, 4.5], [0, 10], [0.25, 9.75], [0, 10]]
    assert space.apply_movement(positions, moves[0].expand_as(positions))[:, :2].tolist() == expected_xy


def test_sticky_plane_uses_compiled_magnitude_at_the_same_position(tmp_path):
    env, _ = session(pack_at(tmp_path, continuous(2, delta=2, radius=2, boundary="sticky")))
    # Both lanes are close enough to a wall to block the full eastward step.
    # Only the first lane has room for the half step, which lands exactly on the wall.
    positions = torch.tensor([[9.0, 4.0], [9.25, 4.0]])
    moves = torch.tensor([env.action_space.get_action_by_name(name).delta for name in ("MOVE_0_1", "MOVE_0_2")])
    masks = torch.ones(2, 2, dtype=torch.bool)
    env.substrate.mask_blocked_moves(masks, positions, moves)
    assert masks.tolist() == [[True, False], [False, False]]
    assert env.substrate.apply_movement(positions, moves[:1].expand_as(positions)).tolist() == [[10, 4], [9.25, 4]]


@pytest.mark.parametrize("rank", [2, 3, 4, 8])
def test_bounce_grid_spends_the_entire_signed_delta(rank):
    sizes = [4, 1, 5, 3, 2, 6, 3, 4][:rank]
    if rank <= 3:
        spec = grid("bounce", sizes[0])
        spec["arena"]["axes"][1]["size"] = sizes[1]
        if rank == 3:
            add_depth(spec, sizes[2])
    else:
        spec = grid_nd(sizes, "bounce")
    space = substrate(spec)
    start = [n - 1 for n in sizes]
    deltas = [[v] * rank for v in (0, 1, -1, 17, -17, 2**63 - 1, -(2**63))]
    expected = []
    for row in deltas:
        result = []
        for x, dx, n in zip(start, row, sizes, strict=True):
            edge = n - 1
            phase = (x + dx) % (2 * edge) if edge else 0
            result.append(min(phase, 2 * edge - phase))
        expected.append(result)
    origins = torch.tensor([start] * len(deltas))
    assert space.apply_movement(origins, torch.tensor(deltas)).tolist() == expected


@pytest.mark.parametrize("rank", [1, 2, 3, 8])
@pytest.mark.parametrize(
    ("bounds", "stride", "origins", "signs", "expected"),
    [
        ((0, 2**80), 0.25, [0, 0.125, 2], [-1, -1, 0], [0.25, 0.125, 2]),
        ((-(2**80), 10), 0.5, [3, 10, 4], [1, 1, 0], [3.5, 9.5, 4]),
        ((0, 10), 2**80, [1, 1, 7], [1, -1, 0], [3, 5, 7]),
    ],
)
def test_continuous_bounce_preserves_small_offsets(rank, bounds, stride, origins, signs, expected):
    spec = continuous(rank, delta=stride, boundary="bounce")
    spec["arena"]["bounds"] = [bounds] * rank
    space = substrate(spec)
    positions = torch.tensor(origins, dtype=torch.float32)[:, None].repeat(1, rank)
    moves = torch.tensor(signs, dtype=torch.float32)[:, None].repeat(1, rank)
    assert torch.equal(space.apply_movement(positions, moves), torch.tensor(expected)[:, None].expand_as(positions))


@pytest.mark.parametrize("family", ["square", "cubic", "gridnd", "line", "plane", "volume", "continuousnd"])
def test_bounce_actions_are_legal_and_reflect_in_the_compiled_episode(tmp_path, family):
    if family in {"square", "cubic", "gridnd"}:
        rank = {"square": 2, "cubic": 3, "gridnd": 4}[family]
        spec = grid("bounce", width=1) if rank < 4 else grid_nd([1, 3, 4, 2], "bounce")
        if rank == 3:
            add_depth(spec, 2)
        axis, high, stride = 0, 0, 1
        negative, positive = ("DIM0_NEG", "DIM0_POS") if rank == 4 else ("LEFT", "RIGHT")
    else:
        rank = {"line": 1, "plane": 2, "volume": 3, "continuousnd": 8}[family]
        stride, high = 11.0, 4.0
        spec = continuous(rank, delta=stride, span=high, boundary="bounce")
        axis = rank - 1
        negative, positive = {1: ("LEFT", "RIGHT"), 2: ("MOVE_6_2", "MOVE_2_2"), 3: ("UP_Z", "DOWN_Z"), 8: ("DIM7_NEG", "DIM7_POS")}[rank]
    env, step = session(pack_at(tmp_path, spec, rank))
    ids = [env.action_ids[negative], env.action_ids[positive]]
    for _ in range(2):
        before = env.positions.clone()
        assert env.get_action_masks()[:, ids].all()
        expected = before.clone()
        for lane, delta in enumerate((-stride, stride)):
            x = before[lane, axis].item() + delta
            # Walk the overshoots back across each wall independently of the runtime fold.
            if high:
                while x < 0 or x > high:
                    x = -x if x < 0 else 2 * high - x
                expected[lane, axis] = x
        step(torch.tensor(ids))
        assert torch.equal(env.positions, expected)


@pytest.mark.parametrize("rank", [2, 3, 4])
def test_bounce_episode_turns_back_from_both_grid_walls(tmp_path, rank):
    spec = grid("bounce", width=3) if rank <= 3 else grid_nd([3, 2, 4, 2], "bounce")
    if rank == 3:
        add_depth(spec, 2)
    env, step = session(pack_at(tmp_path, spec, rank))
    names = ("LEFT", "RIGHT") if rank <= 3 else ("DIM0_NEG", "DIM0_POS")
    neg, pos = (env.action_ids[name] for name in names)
    wait = env.action_ids["WAIT"]
    for _ in range(2):
        x, y = env.positions[:, 0].tolist()
        step(torch.tensor([neg if x > 0 else wait, pos if y < 2 else wait]))
    assert env.positions[:, 0].tolist() == [0, 2]
    assert env.get_action_masks()[:, [neg, pos]].all()
    step(torch.tensor([neg, pos]))
    assert env.positions[:, 0].tolist() == [1, 1]


@pytest.mark.parametrize("rank", [2, 3, 4, 8])
def test_wrap_grid_reduces_each_axis_before_integer_addition(rank):
    sizes = [5, 1, 7, 3, 2, 9, 6, 4][:rank]
    if rank <= 3:
        spec = grid("wrap", width=sizes[0])
        spec["arena"]["axes"][1]["size"] = sizes[1]
        if rank == 3:
            add_depth(spec, sizes[2])
    else:
        spec = grid_nd(sizes, "wrap")
    space = substrate(spec)
    origins = [[n - 1 for n in sizes], [0] * rank, [n // 2 for n in sizes]]
    moves = [[2**63 - 1] * rank, [-(2**63)] * rank, [3 * n + (-1) ** i for i, n in enumerate(sizes)]]
    # A caller can supply a position before boundary normalization, including on a zero step.
    origins.extend([[2 * n for n in sizes], [-(2**63)] * rank, [2**63 - 1] * rank])
    moves.extend([[0] * rank, [-1] * rank, [1] * rank])
    expected = [[(x + dx) % n for x, dx, n in zip(row, move, sizes, strict=True)] for row, move in zip(origins, moves, strict=True)]
    assert space.apply_movement(torch.tensor(origins), torch.tensor(moves)).tolist() == expected


@pytest.mark.parametrize("rank", [1, 2, 3, 8])
@pytest.mark.parametrize(
    ("bounds", "stride", "origins", "signs", "expected"),
    [
        ((0, 10), 2**80, [1, 1, 7], [1, -1, 0], [7, 5, 7]),
        ((-(2**80), 10), 0.5, [3, 8, 4], [1, -1, 0], [3.5, 7.5, 4]),
        ((-(2**80), 0), 0.5, [-(2**80), 0, -0.5], [-1, -1, 1], [-0.5, -0.5, -(2**80)]),
        ((-(2**80), 10), 2**70, [-(2**70)], [1], [0]),
        ((0, 2**80), 2**56 + 16, [2**80 - 2**56], [1], [16]),
        ((-0.1, 0.2), 1e-4, [-0.1, 0.2, 0.2], [0, 0, 1], [-0.1, -0.1, -0.0999]),
    ],
    ids=["many-laps", "wide-interior", "wide-seam", "opposite-sign-sum", "small-overshoot", "decimal-seam"],
)
def test_continuous_wrap_preserves_position_and_seam_residual(rank, bounds, stride, origins, signs, expected):
    spec = continuous(rank, delta=stride, radius=min(0.1, stride), boundary="wrap")
    spec["arena"]["bounds"] = [bounds] * rank
    space = substrate(spec)
    positions = torch.tensor(origins, dtype=torch.float32)[:, None].repeat(1, rank)
    moves = torch.tensor(signs, dtype=torch.float32)[:, None].repeat(1, rank)
    actual = space.apply_movement(positions, moves)
    assert torch.equal(actual, torch.tensor(expected, dtype=torch.float32)[:, None].expand_as(positions))


@pytest.mark.parametrize("rank", [2, 3, 4])
def test_wrap_grid_policy_crosses_both_seams(tmp_path, rank):
    spec = grid("wrap", width=3) if rank < 4 else grid_nd([3, 1, 4, 2], "wrap")
    if rank == 3:
        add_depth(spec, 2)
    if rank < 4:
        spec["arena"]["axes"][1]["size"] = 1
    env, step = session(pack_at(tmp_path, spec, rank))
    neg, pos, singleton = (env.action_ids[name] for name in (("LEFT", "RIGHT", "UP") if rank < 4 else ("DIM0_NEG", "DIM0_POS", "DIM1_NEG")))
    for _ in range(3):
        before = env.positions.clone()
        assert env.get_action_masks()[:, [neg, pos, singleton]].all()
        result = step(torch.tensor([neg, pos]))
        assert not result.dones.any()
        expected = before.clone()
        expected[:, 0] = (expected[:, 0] + torch.tensor([-1, 1])) % 3
        assert torch.equal(env.positions, expected)
    before = env.positions.clone()
    step(torch.full((2,), singleton))
    assert torch.equal(env.positions, before)


@pytest.mark.parametrize("rank", [1, 2, 3, 8])
@pytest.mark.parametrize("stride", [8.0, 11.0])
def test_wrap_continuous_policy_accepts_multiple_signed_laps(tmp_path, rank, stride):
    spec = continuous(rank, delta=stride, span=4, boundary="wrap")
    axis = rank - 1
    spec["arena"]["bounds"][axis] = [-1, 3]
    env, step = session(pack_at(tmp_path, spec, rank))
    names = {1: ("LEFT", "RIGHT"), 2: ("MOVE_6_2", "MOVE_2_2"), 3: ("UP_Z", "DOWN_Z"), 8: ("DIM7_NEG", "DIM7_POS")}[rank]
    ids = [env.action_ids[name] for name in names]
    expected = env.positions.clone()
    for lane, delta in enumerate((-stride, stride)):
        x = expected[lane, axis].item() + delta
        while x < -1:
            x += 4
        while x >= 3:
            x -= 4
        expected[lane, axis] = x
    assert env.get_action_masks()[:, ids].all()
    step(torch.tensor(ids))
    assert torch.equal(env.positions, expected)


def test_wrap_plane_preserves_compiled_diagonal_fraction_across_many_laps(tmp_path):
    stride = 2**60 + 256
    spec = continuous(2, delta=stride, span=8, boundary="wrap")
    spec["arena"]["bounds"][1] = [-2, 2]
    env, step = session(pack_at(tmp_path, spec))
    names = ["MOVE_1_1", "MOVE_5_2"]
    actions = [env.action_space.get_action_by_name(name) for name in names]
    expected = env.positions.clone()
    for lane, action in enumerate(actions):
        for axis, (low, high) in enumerate(spec["arena"]["bounds"]):
            x = Fraction(env.positions[lane, axis].item())
            direction = Fraction(torch.tensor(action.delta[axis], dtype=torch.float32).item())
            expected[lane, axis] = float(low + (x - low + direction * stride) % (high - low))
        assert env.get_action_masks()[lane, action.id]
    step(torch.tensor([action.id for action in actions]))
    assert torch.equal(env.positions, expected)
