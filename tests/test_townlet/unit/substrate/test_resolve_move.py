"""Strata resolves any requested vector and reports the move it made."""

import itertools
import pickle
import random
from fractions import Fraction

import pytest
import torch

from townlet.config.arena_config import GridArena
from townlet.substrate import AspatialSubstrate, MoveRequestError
from townlet.substrate.continuous import Continuous1DSubstrate, Continuous2DSubstrate, Continuous3DSubstrate
from townlet.substrate.continuousnd import ContinuousNDSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate
from townlet.universe.validation.grid_routes import isolated_boxes

MODES = ("clamp", "wrap", "bounce", "sticky")


def _grid(sizes, boundaries, *, diagonals=False, blocked=()):
    shared = {"boundaries": tuple(boundaries), "distance_metric": "manhattan", "blocked": tuple(blocked)}
    if len(sizes) == 2:
        return Grid2DSubstrate(*sizes, topology="square", enable_diagonals=diagonals, **shared)
    if len(sizes) == 3:
        return Grid3DSubstrate(*sizes, topology="cubic", enable_diagonals=diagonals, **shared)
    assert not diagonals
    return GridNDSubstrate(list(sizes), topology="hypercube", **shared)


def _line(boundary, *, low=0.0, high=10.0, stride=1.0):
    return Continuous1DSubstrate(low, high, boundary, stride, min(stride, high - low), "euclidean")


def _space(rank, boundary, stride):
    bounds = [(0.0, 10.0), (-3.0, 4.0), (0.1, 5.3), (-1.0, 1.0)][:rank]
    shared = {"boundary": boundary, "movement_delta": stride, "interaction_radius": 0.5, "distance_metric": "euclidean"}
    if rank == 1:
        return Continuous1DSubstrate(*bounds[0], **shared)
    if rank == 2:
        return Continuous2DSubstrate(*bounds[0], *bounds[1], action_discretization=None, **shared)
    if rank == 3:
        return Continuous3DSubstrate(*bounds[0], *bounds[1], *bounds[2], **shared)
    return ContinuousNDSubstrate(bounds, **shared)


def _resolve(space, position, move):
    """One row through the batched call, as plain lists."""
    positions = torch.tensor([position], dtype=space.position_dtype)
    after, travelled = space.resolve_move(positions, torch.tensor([move], dtype=torch.float32))
    assert after.dtype == positions.dtype and travelled.dtype == torch.float32
    return after[0].tolist(), travelled[0].tolist()


def _same_bits(a, b):
    return a.dtype == b.dtype == torch.float32 and torch.equal(a.view(torch.int32), b.view(torch.int32))


def _random_grid(rng, *, wall_share=0.3, longest=5):
    rank = rng.choice((2, 2, 3, 4))
    sizes = tuple(rng.randint(1, longest if rank < 4 else 3) for _ in range(rank))
    cells = list(itertools.product(*(range(size) for size in sizes)))
    blocked = tuple(cell for cell in cells if rng.random() < wall_share)
    boundaries = tuple(rng.choice(MODES) for _ in sizes)
    diagonals = rank < 4 and rng.random() < 0.5
    free = [cell for cell in cells if cell not in set(blocked)]
    return _grid(sizes, boundaries, diagonals=diagonals, blocked=blocked), free


# --- one standard move --------------------------------------------------------


@pytest.mark.parametrize("walls", [0.0, 0.3])
def test_every_offered_grid_move_lands_where_apply_movement_does(walls):
    checked = 0
    for seed in range(200):
        space, free = _random_grid(random.Random(seed), wall_share=walls)
        deltas = [action.delta or [0] * space.position_dim for action in space.get_default_actions()]
        if not free:
            continue
        rows = list(itertools.product(free, deltas))
        positions = torch.tensor([cell for cell, _ in rows])
        moves = torch.tensor([delta for _, delta in rows], dtype=torch.float32)
        after, travelled = space.resolve_move(positions, moves)
        assert torch.equal(after, space.apply_movement(positions, moves.long()))
        still = (after == positions).all(-1)
        assert _same_bits(travelled[~still & (after - positions == moves).all(-1)], moves[~still & (after - positions == moves).all(-1)])
        checked += len(rows)
    assert checked > 10_000


@pytest.mark.parametrize("rank", [1, 2, 3, 4])
@pytest.mark.parametrize("boundary", MODES)
@pytest.mark.parametrize("stride", [0.1, 0.5, 1e-4, 2.0**56 + 16])
def test_every_continuous_step_is_bitwise_apply_movement(rank, boundary, stride):
    space = _space(rank, boundary, stride)
    generator = torch.Generator().manual_seed(rank)
    positions = space.initialize_positions(4000, torch.device("cpu"), generator=generator)
    low, high = torch.tensor(space.bounds, dtype=torch.float64).unbind(1)
    positions[:200], positions[200:400] = low, high
    moves = torch.randn((4000, rank), generator=generator) * torch.tensor([1.0, 30.0, 1e6, 1e30]).repeat(1000)[:, None]
    moves[::7] = 0.0
    after, travelled = space.resolve_move(positions, moves)
    assert torch.equal(after, space.apply_movement(positions, moves))
    offsets = positions + moves.double() * stride
    free = ((offsets >= low) & (offsets <= high)) | (boundary == "wrap")
    assert _same_bits(travelled[free], moves[free])
    assert (travelled.abs() <= moves.abs()).all()


def test_a_long_continuous_wrap_keeps_its_last_partial_lap():
    space = _line("wrap", high=2.0**80, stride=2.0**56 + 16)
    after, travelled = _resolve(space, [2.0**80 - 2.0**56], [1.0])
    assert after == [16.0] and travelled == [1.0]


def test_zero_move_stores_the_upper_end_of_a_wrapped_axis_as_the_lower_end():
    space = _line("wrap", low=-2.0, high=6.0)
    after, travelled = _resolve(space, [6.0], [0.0])
    assert after == [-2.0] and travelled == [0.0]
    for boundary in ("clamp", "bounce", "sticky"):
        assert _resolve(_line(boundary, low=-2.0, high=6.0), [6.0], [0.0]) == ([6.0], [0.0])


def test_aspatial_has_nothing_to_resolve():
    positions, moves = torch.zeros((3, 0), dtype=torch.long), torch.zeros((3, 0))
    after, travelled = AspatialSubstrate().resolve_move(positions, moves)
    assert after.shape == travelled.shape == (3, 0)


@pytest.mark.parametrize("space", [_grid((4, 4), ("clamp",) * 2, blocked=[(1, 1)]), _space(2, "clamp", 1.0)])
def test_an_empty_batch_resolves_to_itself(space):
    after, travelled = space.resolve_move(torch.zeros((0, 2), dtype=space.position_dtype), torch.zeros((0, 2)))
    assert after.shape == travelled.shape == (0, 2)


@pytest.mark.parametrize("space", [_grid((4, 4), ("clamp",) * 2), _space(2, "clamp", 1.0)])
def test_moves_must_be_float32_and_match_the_rows(space):
    positions = torch.ones((2, 2), dtype=space.position_dtype)
    with pytest.raises(ValueError, match="float32"):
        space.resolve_move(positions, torch.ones((2, 2), dtype=torch.float64))
    with pytest.raises(ValueError, match="one move per position"):
        space.resolve_move(positions, torch.ones((1, 2)))


# --- walls on a longer path ---------------------------------------------------

ROW_2 = [(x, 2) for x in range(3)]
ROW_4 = [(x, 4) for x in range(3)]


@pytest.mark.parametrize(
    ("space", "start", "move", "after", "travelled"),
    [
        (_grid((3, 8), ("clamp",) * 2, blocked=ROW_2), [1, 1], [0, 3], [1, 1], [0, 0]),
        (_grid((3, 8), ("clamp",) * 2, blocked=ROW_4), [1, 1], [0, 5], [1, 3], [0, 2]),
        # Both neighbours of the shared corner are walls.
        (_grid((2, 2), ("clamp",) * 2, blocked=[(1, 0), (0, 1)]), [0, 0], [1, 1], [0, 0], [0, 0]),
        (_grid((2, 2), ("clamp",) * 2, blocked=[(1, 0), (0, 1)], diagonals=True), [0, 0], [1, 1], [1, 1], [1, 1]),
        (_grid((8, 1), ("wrap", "clamp"), blocked=[(1, 0)]), [6, 0], [5, 0], [0, 0], [2, 0]),
        (_grid((8, 1), ("wrap", "clamp"), blocked=[(5, 0)]), [1, 0], [-5, 0], [6, 0], [-3, 0]),
        # Sticky drops the axis that would cross. The other axis still moves.
        (_grid((5, 5), ("sticky", "clamp"), blocked=[(4, 4)]), [3, 0], [2, 3], [3, 3], [0, 3]),
        (_grid((5, 5), ("sticky", "clamp"), blocked=[(4, 4)]), [2, 0], [2, 0], [4, 0], [2, 0]),
        # Out to the edge and back, then into the wall behind the start.
        (_grid((6, 1), ("bounce", "clamp"), blocked=[(1, 0)]), [3, 0], [9, 0], [2, 0], [-1, 0]),
        (_grid((6, 1), ("bounce", "clamp"), blocked=[(0, 0)]), [3, 0], [4, 0], [3, 0], [0, 0]),
        # Clamp first: the shortened vector is what gets walked.
        (_grid((4, 4), ("clamp",) * 2, blocked=[(2, 1)]), [2, 0], [9, 0], [3, 0], [1, 0]),
        # An axis blocked by the wall also ends the travel of the other axis.
        (_grid((6, 6), ("clamp",) * 2, blocked=[(2, 1)]), [0, 0], [4, 2], [1, 1], [1, 1]),
    ],
    ids=[
        "thin-wall", "gap", "corner", "diagonal-corner", "wrap-seam", "wrap-seam-back", "sticky-drops", "sticky-keeps",
        "bounce-into-wall", "bounce-turns", "clamp-first", "whole-move-stops",
    ],
)  # fmt: skip
def test_a_long_move_stops_in_the_last_free_cell(space, start, move, after, travelled):
    assert _resolve(space, start, move) == (after, travelled)


def _fold(coordinate, size, mode):
    if mode == "wrap":
        return coordinate % size
    if mode == "bounce":
        phase = coordinate % max(2 * (size - 1), 1)
        return min(phase, 2 * (size - 1) - phase)
    return coordinate


def _walk_by_hand(space, start, move):
    """The documented path in exact arithmetic, one cell at a time with no shortcut."""
    axes = list(zip(start, move, space.sizes, space.boundaries, strict=True))
    steps = []
    for at, step, size, mode in axes:
        end = min(max(at + step, 0), size - 1) - at
        steps.append(end if mode == "clamp" else step if mode != "sticky" or end == step else 0)
    counts = [0] * len(steps)
    # Each moment is a cell boundary the straight line crosses. Lower axes go first in a tie.
    if space.enable_diagonals:
        major = max(abs(steps[0]), abs(steps[1]))
        moments = [(Fraction(2 * j + 1, 2 * major), 0, j + 1) for j in range(major)]
    else:
        major = 0
        moments = [(Fraction(2 * j + 1, 2 * abs(steps[a])), a, j + 1) for a in (0, 1) for j in range(abs(steps[a]))]
    moments += [(Fraction(2 * j + 1, 2 * abs(steps[a])), a, j + 1) for a in range(2, len(steps)) for j in range(abs(steps[a]))]
    cell, walls = tuple(start), set(space._blocked)
    for _, axis, count in sorted(moments):
        ahead = list(counts)
        if major and axis == 0:
            for a in (0, 1):
                ideal = Fraction(count * abs(steps[a]), major)
                whole = int(ideal)
                ahead[a] = whole + (ideal - whole > Fraction(1, 2) or (ideal - whole == Fraction(1, 2) and a == 0))
        else:
            ahead[axis] = count
        signed = [n if step > 0 else -n for n, step in zip(ahead, steps, strict=True)]
        target = tuple(_fold(at + n, size, mode) for (at, _, size, mode), n in zip(axes, signed, strict=True))
        if target in walls:
            break
        cell, counts = target, ahead
    signed = [n if step > 0 else -n for n, step in zip(counts, steps, strict=True)]
    travelled = [end - at if mode == "bounce" else n for (at, _, _, mode), end, n in zip(axes, cell, signed, strict=True)]
    return list(cell), travelled


def _shortening_limit(space):
    """Moves up to this many steps are always walked exactly."""
    turn = sum(2 * max(size - 1, 1) if mode == "bounce" else size for size, mode in zip(space.sizes, space.boundaries, strict=True))
    return turn * (2 * turn + 1)


def test_random_paths_match_an_exact_walk():
    checked = stopped = 0
    for seed in range(250):
        rng = random.Random(seed)
        space, free = _random_grid(rng, wall_share=rng.choice((0.1, 0.2, 0.4)))
        if not free:
            continue
        reach = rng.choice((2, 6, 25))
        rows = [(rng.choice(free), [rng.randint(-reach, reach) for _ in space.sizes]) for _ in range(40)]
        rows = [(cell, move) for cell, move in rows if sum(map(abs, move)) <= _shortening_limit(space)]
        # A common factor makes the path retrace itself.
        rows += [(cell, [step * 12 for step in move]) for cell, move in rows if sum(map(abs, move)) * 12 <= _shortening_limit(space)]
        after, travelled = space.resolve_move(torch.tensor([r[0] for r in rows]), torch.tensor([r[1] for r in rows], dtype=torch.float32))
        for i, (cell, move) in enumerate(rows):
            expected = _walk_by_hand(space, cell, move)
            assert (after[i].tolist(), travelled[i].tolist()) == expected, (seed, cell, move)
            stopped += expected[1] != move
        checked += len(rows)
    assert checked > 8000 and stopped > 3000


@pytest.mark.parametrize("longest", [2, 12, 3000])
def test_no_path_crosses_between_regions_arena_validation_calls_disconnected(longest):
    checked = separated = 0
    for seed in range(400):
        rng = random.Random(seed)
        space, free = _random_grid(rng, wall_share=rng.choice((0.3, 0.5)))
        if not free:
            continue
        start = rng.choice(free)
        arena = GridArena.model_validate(
            {
                "axes": [{"size": size, "boundary": mode} for size, mode in zip(space.sizes, space.boundaries, strict=True)],
                "zones": {},
                "blocked": space._blocked,
                "structure_disclosure": "whole_region",
                "max_structure_regions": 200,
                "placement": {"resample": "never", "affordances": {}},
                "spawn": {"type": "fixed", "at": list(start)},
            }
        )
        isolated = isolated_boxes(arena, space.enable_diagonals)
        if isolated is None:
            continue
        separated += 1
        moves = torch.tensor([[rng.randint(-longest, longest) for _ in space.sizes] for _ in range(60)], dtype=torch.float32)
        after, _ = space.resolve_move(torch.tensor(start).expand(60, -1), moves)
        assert not space._targets_blocked(after).any()
        for low, high in isolated[1]:
            inside = (after >= torch.tensor(low)) & (after <= torch.tensor(high))
            assert not inside.all(-1).any(), (seed, start, low, high)
        checked += 60
    assert separated > 100 and checked > 6000


def test_rows_resolve_alone_whatever_the_rest_of_the_batch_asks():
    rng = random.Random(4)
    space = _grid((5, 4, 3), ("wrap", "bounce", "clamp"), diagonals=True, blocked=[(2, 2, 1), (0, 3, 0), (4, 1, 2)])
    rows = [(rng.choice(space.free_cells()), [rng.randint(-n, n) for _ in range(3)]) for n in (0, 1, 3, 40, 10**6) for _ in range(12)]
    positions = torch.tensor([cell for cell, _ in rows])
    moves = torch.tensor([move for _, move in rows], dtype=torch.float32)
    after, travelled = space.resolve_move(positions, moves)
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1))
    shuffled = space.resolve_move(positions[order], moves[order])
    assert torch.equal(shuffled[0], after[order]) and _same_bits(shuffled[1], travelled[order])
    for i in range(len(rows)):
        alone = space.resolve_move(positions[i : i + 1], moves[i : i + 1])
        assert torch.equal(alone[0][0], after[i]) and _same_bits(alone[1][0], travelled[i])


# --- what counts as travelled -------------------------------------------------


@pytest.mark.parametrize("walls", [(), ((4, 2),)])
@pytest.mark.parametrize(
    ("mode", "start", "step", "after", "travelled"),
    [
        ("wrap", 2, 5, 2, 5),
        ("wrap", 2, -13, 4, -13),
        ("clamp", 3, 4, 4, 1),
        ("sticky", 3, 4, 3, 0),
        ("bounce", 1, 3, 4, 3),
        ("bounce", 3, 4, 1, -2),
        ("bounce", 3, 8, 3, 0),
    ],
)
def test_travelled_counts_laps_and_nets_out_a_bounce(walls, mode, start, step, after, travelled):
    space = _grid((5, 3), (mode, "clamp"), blocked=walls)
    assert _resolve(space, [start, 0], [step, 0]) == ([after, 0], [travelled, 0])


def test_a_move_around_a_one_cell_ring_still_counts():
    assert _resolve(_grid((1, 3), ("wrap", "clamp"), blocked=[(0, 2)]), [0, 0], [7, 1]) == ([0, 1], [7, 1])


@pytest.mark.parametrize("blocked", [(), ((0, 0),)])
def test_an_unstopped_row_keeps_the_sign_of_zero(blocked):
    space = _grid((5, 5), ("clamp", "bounce"), blocked=blocked)
    moves = torch.tensor([[-0.0, 2.0], [-0.0, -0.0], [1.0, -0.0]])
    _, travelled = space.resolve_move(torch.tensor([[2, 2], [2, 2], [2, 2]]), moves)
    assert _same_bits(travelled, moves)
    _, travelled = _space(2, "clamp", 0.5).resolve_move(torch.ones((3, 2), dtype=torch.float64), moves)
    assert _same_bits(travelled, moves)


@pytest.mark.parametrize(
    ("boundary", "move", "after", "travelled"),
    [
        ("clamp", 3.0, 10.0, 2.0),
        ("clamp", 2.0, 10.0, 2.0),
        ("clamp", -40.0, 0.0, -18.0),
        ("sticky", 3.0, 9.0, 0.0),
        ("sticky", 1.5, 9.75, 1.5),
        ("bounce", 5.0, 8.5, -1.0),
        ("bounce", 2.0, 10.0, 2.0),
        ("bounce", 40.0, 9.0, 0.0),
        ("wrap", 5.0, 1.5, 5.0),
        ("wrap", 20.0, 9.0, 20.0),
    ],
)
def test_continuous_travel_is_measured_in_standard_moves(boundary, move, after, travelled):
    assert _resolve(_line(boundary, stride=0.5), [9.0], [move]) == ([after], [travelled])


# --- requests a substrate cannot honour ---------------------------------------

BAD_CELLS = [0.7, -1.5, float("nan"), float("inf"), float("-inf"), 2.0**24, -(2.0**24), 3e38]


@pytest.mark.parametrize("blocked", [(), ((0, 0),)])
@pytest.mark.parametrize("value", BAD_CELLS)
def test_a_grid_refuses_what_is_not_a_whole_number_of_cells(blocked, value):
    space = _grid((5, 5), ("wrap", "clamp"), blocked=blocked)
    moves = torch.tensor([[1.0, 0.0], [0.0, value], [0.0, 1.0], [value, 1.0]])
    positions = torch.full((4, 2), 2)
    with pytest.raises(MoveRequestError, match="whole number of cells") as caught:
        space.resolve_move(positions, moves)
    error = caught.value
    assert error.rows == (1, 3) and repr(error.values) == repr(((0.0, moves[1, 1].item()), (moves[1, 1].item(), 1.0)))
    assert torch.equal(positions, torch.full((4, 2), 2))
    copy = pickle.loads(pickle.dumps(error))
    assert (copy.rows, copy.reason, str(copy)) == (error.rows, error.reason, str(error))


@pytest.mark.parametrize("value", [2.0**24 - 1, 1 - 2.0**24])
@pytest.mark.parametrize("blocked", [(), ((0, 0),)])
def test_the_longest_exact_move_is_accepted(blocked, value):
    # 2**24 + 1 rounds to 2**24, so only shorter counts can be trusted as the author's own.
    space = _grid((5, 5), ("wrap", "clamp"), blocked=blocked)
    assert _resolve(space, [2, 2], [value, 0.0]) == ([int(2 + value) % 5, 2], [value, 0.0])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("boundary", MODES)
def test_continuous_space_refuses_a_vector_that_is_not_finite(boundary, value):
    with pytest.raises(MoveRequestError, match="finite") as caught:
        _space(2, boundary, 0.5).resolve_move(torch.ones((3, 2), dtype=torch.float64), torch.tensor([[0.7, 0], [0, 1], [0, value]]))
    assert caught.value.rows == (2,)


# --- bounded work -------------------------------------------------------------


@pytest.fixture
def wall_checks(monkeypatch):
    calls = []
    original = Grid2DSubstrate._targets_blocked
    monkeypatch.setattr(Grid2DSubstrate, "_targets_blocked", lambda self, targets: calls.append(len(targets)) or original(self, targets))
    return calls


@pytest.mark.parametrize("mode", ["wrap", "bounce"])
@pytest.mark.parametrize("diagonals", [False, True])
@pytest.mark.parametrize(
    "move",
    [
        (10**6, 0), (0, -(10**6)), (2**23, 2**23), (2**23, 2**22), (10**6, 3), (10**6 + 1, 10**6), (999_983, -1_000_003),
        (2**24 - 1, 2**24 - 3), (2**23, 0),
    ],
)  # fmt: skip
def test_a_huge_move_costs_the_arena_and_not_the_vector(wall_checks, mode, diagonals, move):
    space = _grid((7, 5), (mode, mode), diagonals=diagonals, blocked=[(6, 4)])
    plain = _grid((7, 5), (mode, mode), diagonals=diagonals)
    starts = torch.tensor(space.free_cells())
    moves = torch.tensor([move], dtype=torch.float32).expand(len(starts), -1)
    after, travelled = space.resolve_move(starts, moves)
    assert len(wall_checks) <= _shortening_limit(space) <= 820
    open_after, open_travelled = plain.resolve_move(starts, moves)
    arrived = (after == open_after).all(-1) & (travelled == open_travelled).all(-1)
    assert not space._targets_blocked(after).any()
    if 0 in move:
        # A straight move completes in full everywhere but in the wall's own row or column.
        still = move.index(0)
        clear = starts[:, still] != (6, 4)[still]
        assert arrived[clear].all() and travelled[clear].equal(moves[clear] if mode == "wrap" else open_travelled[clear])
        assert (travelled[~clear] != moves[~clear]).any(-1).all()


def test_doubling_a_huge_move_adds_no_wall_checks(wall_checks):
    space = _grid((8, 8), ("wrap", "wrap"), blocked=[(3, 3)])
    counts = []
    for laps in (10**3, 10**4, 10**5, 10**6):
        wall_checks.clear()
        assert _resolve(space, [0, 0], [8 * laps + 1, 0]) == ([1, 0], [8 * laps + 1, 0])
        counts.append(len(wall_checks))
    assert counts == [8] * 4


def test_a_huge_slanted_move_still_sweeps_every_row_it_crosses():
    """Dropping laps must not let a nearly flat move slip past a wall in a row it goes round thousands of times."""
    space = _grid((8, 6), ("wrap", "clamp"), blocked=[(5, 2)])
    for x in range(8):
        assert _resolve(space, [x, 0], [10**6, 3])[0][1] in (1, 2)
        assert _resolve(space, [x, 3], [10**6, 2]) == ([x, 5], [10**6, 2])


def test_only_longer_moves_on_walled_grids_walk(wall_checks):
    _resolve(_grid((9, 9), ("clamp",) * 2), [0, 0], [8, 8])
    assert not wall_checks
    walled = _grid((9, 9), ("clamp",) * 2, blocked=[(0, 8)], diagonals=True)
    for move, checks in (([1, 0], 1), ([1, 1], 1), ([0, 0], 1), ([5, 3], 5), ([100, 3], 8)):
        wall_checks.clear()
        _resolve(walled, [0, 0], move)
        assert len(wall_checks) == checks, move


# --- grids beyond an int64 index ----------------------------------------------


def test_a_grid_too_large_to_index_walks_without_overflow():
    edge = 2**62
    sizes = (edge, edge, 9, edge)
    walls = [(edge - 1, 0, 4, edge - 1), (edge - 5, 0, 4, 7), (3, 0, 4, 7)]
    space = _grid(sizes, ("wrap", "bounce", "clamp", "clamp"), blocked=walls)
    assert _resolve(space, [edge - 9, 0, 4, 7], [40, 0, 0, 0]) == ([edge - 6, 0, 4, 7], [3, 0, 0, 0])
    assert _resolve(space, [edge - 4, 0, 4, 7], [40, 0, 0, 0]) == ([2, 0, 4, 7], [6, 0, 0, 0])
    assert _resolve(space, [edge - 1, 0, 0, edge - 1], [0, 0, 8, 0]) == ([edge - 1, 0, 3, edge - 1], [0, 0, 3, 0])
    assert _resolve(space, [9, 3, 0, edge - 3], [0, -5, 0, 100]) == ([9, 2, 0, edge - 1], [0, -1, 0, 2])


@pytest.mark.parametrize("blocked", [(), ((0, 0),)])
@pytest.mark.parametrize(("mode", "travelled"), [("clamp", 3), ("sticky", 0)])
def test_a_long_move_at_the_end_of_the_largest_axis_does_not_overflow(blocked, mode, travelled):
    size = 2**63 - 1
    space = _grid((size, 2), (mode, "clamp"), blocked=blocked)
    after, moved = _resolve(space, [size - 4, 1], [2**24 - 1, 0])
    assert after == [size - 4 + travelled, 1] and moved == [travelled, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_takes_every_path_the_cpu_takes():
    checked = 0
    for seed in range(120):
        rng = random.Random(seed)
        space, free = _random_grid(rng, wall_share=rng.choice((0.0, 0.1, 0.3)))
        if not free:
            continue
        reach = rng.choice((1, 6, 25, 100_000))
        positions = torch.tensor([rng.choice(free) for _ in range(64)])
        moves = torch.tensor([[float(rng.randint(-reach, reach)) for _ in space.sizes] for _ in range(64)])
        on_cpu = space.resolve_move(positions, moves)
        on_cuda = space.resolve_move(positions.cuda(), moves.cuda())
        assert all(torch.equal(a, b.cpu()) for a, b in zip(on_cpu, on_cuda, strict=True)), seed
        checked += len(moves)
    assert checked > 6000
