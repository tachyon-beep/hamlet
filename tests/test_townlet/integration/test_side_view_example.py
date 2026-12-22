"""A pack that falls, glides and lands through its own declarations, and what editing them changes."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiler import UniverseCompiler

EXAMPLE = Path(__file__).parents[3] / "examples" / "side_view"
FLOOR = 7

GRID = """    type: grid
    grid: {topology: square, distance_metric: manhattan, diagonals: false}
"""
CONTINUOUS = """    type: continuous
    continuous:
      dimensions: 2
      movement_delta: 0.5
      interaction_radius: 1.0
      distance_metric: euclidean
      action_discretization: {num_directions: 8, num_magnitudes: 3}
"""
GRID_ARENA = """  axes: [{size: 10, boundary: clamp}, {size: 8, boundary: clamp}]
  blocked: []
  structure_disclosure: whole_region
  max_structure_regions: 0
"""
SMOOTH = '"move + vector(0.0, fall_speed * tick_seconds / stride)"'


def _copy(target: Path, *edits: tuple[str, str, str]) -> Path:
    """Copy the example and make each (file, old, new) edit, which must match once."""
    pack = target / "pack"
    shutil.copytree(EXAMPLE, pack, ignore=shutil.ignore_patterns(".compiled"))
    for name, old, new in edits:
        path = pack / name
        text = path.read_text()
        assert text.count(old) == 1, f"{name}: {old!r}"
        path.write_text(text.replace(old, new))
    return pack


def _play(pack: Path, action: str, ticks: int, *reads: str) -> list[dict[str, list[float]]]:
    """Take one action every tick in one world and read its position and the named variables after each."""
    env, act = start_named_action_episode(UniverseCompiler().compile(pack, write_cache=False), level="L0", worlds=("w0",))
    seen = []
    for _ in range(ticks):
        act(action)
        state = {name: env.vfs_registry.get(name, reader="engine")[0].tolist() for name in reads}
        seen.append({"position": env.positions[0].tolist(), **state})
    return seen


def _rows(steps: list[dict[str, list[float]]]) -> list[float]:
    return [step["position"][1] for step in steps]


def _fall(ticks: int, *, sideways: float = 0.0, lift: float = 0.5, drag: float = 0.005, top_speed: float | None = None) -> list[int]:
    """The rows worked out by hand: gravity 4 m/s², half a second to a tick, cells of a metre, the rest carried over."""
    f = np.float32
    speed, carry, row, rows = f(0), f(0), 0, []
    for _ in range(ticks):
        speed = f(speed + f(4) * f(0.5))
        speed = f(speed - f(lift) * f(sideways) * f(sideways) * f(0.5))
        speed = f(speed - f(drag) * speed * abs(speed) * f(0.5)) if top_speed is None else min(speed, f(top_speed))
        total = f(speed * f(0.5) + carry)
        cells = np.round(total)
        carry = f(total - cells)
        landed = row + int(cells) > FLOOR
        row = min(row + int(cells), FLOOR)
        if landed:
            speed, carry = f(0), f(0)
        rows.append(row)
    return rows


def test_a_waiting_agent_falls_faster_each_tick_and_lands(tmp_path):
    steps = _play(_copy(tmp_path), "WAIT", 5, "fall_speed", "carry")

    assert _rows(steps) == [1, 3, 6, 7, 7] == _fall(5)
    assert [step["position"][0] for step in steps] == [2] * 5
    speeds = [step["fall_speed"] for step in steps]
    assert 0 < speeds[0] < speeds[1] < speeds[2]
    assert speeds[3:] == [0.0, 0.0]
    assert steps[3]["carry"] == [0.0, 0.0]


def test_moving_sideways_glides_and_the_recorder_keeps_the_asked_move(tmp_path):
    steps = _play(_copy(tmp_path), "RIGHT", 5, "asked_move")

    assert _rows(steps) == [0, 1, 3, 5, 7] == _fall(5, sideways=2.0)
    assert [step["position"][0] for step in steps] == [3, 4, 5, 6, 7]
    assert [step["asked_move"] for step in steps] == [[1.0, 0.0]] * 5


def test_a_glide_to_the_right_reaches_the_nest(tmp_path):
    env, act = start_named_action_episode(UniverseCompiler().compile(_copy(tmp_path), write_cache=False), level="L0", worlds=("w0",))
    for _ in range(6):
        act("RIGHT")
    assert env.positions[0].tolist() == [8, 7]
    assert not env.dones.any()
    act("INTERACT")
    assert env.dones.all()


def test_an_author_replaces_drag_with_a_formula_of_their_own(tmp_path):
    pack = _copy(tmp_path, ("physics.yaml", "speed - strength * speed * abs(speed) * seconds", "min(speed, 4.0)"))

    assert _rows(_play(pack, "WAIT", 4)) == [1, 3, 5, 7] == _fall(4, top_speed=4.0)


def test_an_author_removes_lift(tmp_path):
    step = '        - {let: lifted, value: "with_lift(falling, sideways, lift, tick_seconds)"}\n'
    pack = _copy(tmp_path, ("physics.yaml", step, ""), ("physics.yaml", "with_drag(lifted,", "with_drag(falling,"))

    steps = _play(pack, "RIGHT", 4)
    assert _rows(steps) == [1, 3, 6, 7] == _fall(4, sideways=2.0, lift=0.0)
    assert [step["position"][0] for step in steps] == [3, 4, 5, 6]


def test_a_falling_formula_also_warms_a_room(tmp_path):
    """`pulled` is a plain formula, so a rule can use it for something that never moves."""
    member = """        - id: warmth
          type: scalar
          lifetime: episode
          expression: null
          initial_value: 10.0
          bounds: [0.0, 100.0]
          readable_by: [engine]
          writable_by: [engine]
          exposed_to: []
"""
    nest = "    - {name: Nest,"
    pack = _copy(tmp_path, ("groups.yaml", nest, member + nest))
    (pack / "rules.yaml").write_text("""rules:
  version: "1.0"
  rules:
    - id: heating
      priority: null
      phase: tick
      condition: null
      writes:
        - {variable_id: warmth, expression: "pulled(warmth, 3.0, tick_seconds)", composition: overwrite,
           condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}
""")

    steps = _play(pack, "WAIT", 3, "warmth")
    assert [step["warmth"] for step in steps] == [11.5, 13.0, 14.5]
    assert _rows(steps) == [1, 3, 6]


def test_the_same_functions_fall_smoothly_in_continuous_space(tmp_path):
    """Half a metre to a standard move: the functions convert with `stride` and nothing else changes."""
    pack = _copy(
        tmp_path,
        ("world.yaml", GRID, CONTINUOUS),
        ("levels/L0/level.yaml", GRID_ARENA, "  bounds: [[0.0, 10.0], [0.0, 8.0]]\n  boundary: clamp\n"),
        ("levels/L0/level.yaml", "[LEFT, RIGHT, INTERACT, WAIT]", "[WAIT]"),
        # Smooth space needs no rounding.
        ("physics.yaml", '"whole_cells(move + vector(0.0, fall_speed * tick_seconds / stride))"', SMOOTH),
        ("physics.yaml", "writes: [asked_move, fall_speed, carry]", "writes: [asked_move, fall_speed]"),
    )

    steps = _play(pack, "WAIT", 5, "fall_speed")
    speed, metres, expected = 0.0, 0.0, []
    for _ in range(5):
        speed += 4.0 * 0.5
        speed -= 0.005 * speed * abs(speed) * 0.5
        metres += speed * 0.5
        expected.append(metres)
        if metres > 8.0:
            expected[-1] = metres = 8.0
            speed = 0.0
    assert _rows(steps) == pytest.approx(expected, abs=1e-5)
    assert expected[-1] == 8.0 and steps[-1]["fall_speed"] == 0.0
