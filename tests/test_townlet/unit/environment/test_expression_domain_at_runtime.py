"""A value outside its domain raises only in a live world, and a composed write is checked.

* A done world is frozen; an expression variable over its frozen state may land outside its
  domain (``1.0 / delta(energy)`` once energy stops moving). Only a live world's marked
  value raises, so a done world never stops the batch (S1); a done world's marked row keeps
  its current value, so it is never stored or published.
* A write that composes into current state (``additive_delta``, ``multiplicative_modifier``,
  ``min``, ``max``) computes outside the checked expression. Its result on a written row
  follows the operator rule: a non-finite float is outside the domain, raised at the writing
  rule or action, never stored for a later reader to be blamed.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import include_end_lane_action
from townlet.universe.compiler import UniverseCompiler
from townlet.world.expression.domain import ExpressionDomainError

COLOCATED = Path(__file__).resolve().parents[4] / "configs" / "test" / "meters_fixtures" / "colocated_gate"
LEVEL = "L0"
BIG = 3.0e38  # float32 max is about 3.4e38: two of them overflow


def _edit(path: Path, change: Callable[[Any], None]) -> None:
    document = yaml.safe_load(path.read_text())
    change(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _pack(tmp_path: Path, *declarations: dict[str, Any], rules: tuple[dict[str, Any], ...] = ()) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(COLOCATED, pack, ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, declarations)
    if rules:
        append_rules(pack, list(rules))
    return pack


def _variable(variable_id: str, scope: str, *, initial: float = 0.0, expression: str | None = None) -> dict[str, Any]:
    declaration: dict[str, Any] = {
        "id": variable_id,
        "scope": scope,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": initial,
    }
    if expression is not None:
        declaration["expression"] = expression
    return declaration


def _write(variable_id: str, expression: str, composition: str) -> dict[str, Any]:
    return {
        "variable_id": variable_id,
        "expression": expression,
        "composition": composition,
        "condition": None,
        "clamp": None,
        "phase": None,
        "priority": None,
        "telemetry_label": None,
    }


def _rule(rule_id: str, write: dict[str, Any], *, condition: str | None = None) -> dict[str, Any]:
    return {"id": rule_id, "priority": None, "phase": "after_effects", "condition": condition, "writes": [write]}


def _start(pack: Path, worlds: tuple[str, ...]):
    universe = UniverseCompiler().compile(pack, use_cache=False)
    return start_vector_action_episode(universe, level=LEVEL, worlds=worlds)


def _values(env, name: str) -> list[float]:
    return env.vfs_registry.get(name, reader="engine").tolist()


def _plant_during_step(env, step, monkeypatch: pytest.MonkeyPatch, name: str, value: float) -> None:
    """Step once, writing `value` into `name` as an engine write at the step's expression
    evaluation (after its rules): the next step's rules read it as current state."""
    evaluate = env._evaluate_vfs_profiles

    def write_then_evaluate() -> None:
        env.vfs_registry.set_engine_value(name, torch.full((env.num_agents,), value))
        evaluate()

    with monkeypatch.context() as patch:
        patch.setattr(env, "_evaluate_vfs_profiles", write_then_evaluate)
        step(torch.tensor([env.action_ids["WAIT"]] * env.num_agents))
    assert _values(env, name) == [value] * env.num_agents


# --- a done world's expression variable ---------------------------------------------------


def _end_world_0(env, step) -> None:
    """Step once with WAIT, then end world 0's lane; world 1 stays live."""
    wait, end = env.action_ids["WAIT"], env.action_ids["END_LANE"]
    step(torch.tensor([wait, wait]))
    step(torch.tensor([end, wait]))
    assert env.dones.tolist() == [True, False]


def test_a_done_worlds_marked_agent_expression_does_not_stop_the_batch(tmp_path: Path) -> None:
    """World 0 is done and its energy frozen, so `1.0 / delta(energy)` divides by zero
    there; world 1 is live and fine. The step succeeds, world 1's value is the live one, and
    world 0's marked row keeps its current value, so the exposed value it publishes stays
    finite."""
    inv_rate = _variable("inv_rate", "agent", expression="where(tick == 0, 1.0, 1.0 / delta(energy))")
    inv_rate.update(
        readable_by=["engine", "agent"],
        semantic_type="custom",
        exposed_to=["agent"],
        normalization={"kind": "minmax", "min": -100.0, "max": 100.0, "clip": True},
    )
    pack = _pack(tmp_path, inv_rate)
    include_end_lane_action(pack, LEVEL)
    env, step = _start(pack, ("ends", "lives"))
    _end_world_0(env, step)
    frozen = _values(env, "inv_rate")[0]
    assert math.isfinite(frozen)
    wait = env.action_ids["WAIT"]
    for _ in range(2):
        result = step(torch.tensor([wait, wait]))
        assert result.dones.tolist() == [True, False]
        assert bool(torch.isfinite(result.observations).all())
        done_value, live_value = _values(env, "inv_rate")
        assert done_value == frozen
        assert math.isfinite(live_value) and live_value < 0.0  # energy falls in the live world


def test_a_finished_worlds_invalid_index_does_not_stop_another_world(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        {**_variable("cells", "agent"), "type": "vec2i", "initial_value": [4, 5]},
        {**_variable("cursor", "agent"), "type": "int", "initial_value": 2},
        _variable("chosen", "agent", expression="if tick == 0 or delta(energy) != 0.0 then 1 else gather(cells, cursor)"),
    )
    include_end_lane_action(pack, LEVEL)
    env, step = _start(pack, ("ends", "lives"))
    _end_world_0(env, step)
    result = step(torch.full((2,), env.action_ids["WAIT"]))
    assert result.dones.tolist() == [True, False]
    assert _values(env, "chosen") == [1.0, 1.0]


def test_a_done_worlds_marked_global_expression_does_not_stop_the_batch(tmp_path: Path) -> None:
    """A global is per world (S1). A rule counts each live world's steps; a done world's count
    freezes, so `1.0 / delta(steps_taken)` divides by zero only there."""
    pack = _pack(
        tmp_path,
        _variable("steps_taken", "global"),
        _variable("per_step", "global", expression="where(tick == 0, 1.0, 1.0 / delta(steps_taken))"),
        rules=(_rule("tally", _write("steps_taken", "1.0", "additive_delta")),),
    )
    include_end_lane_action(pack, LEVEL)
    env, step = _start(pack, ("ends", "lives"))
    _end_world_0(env, step)
    wait = env.action_ids["WAIT"]
    for _ in range(2):
        step(torch.tensor([wait, wait]))
        assert _values(env, "per_step")[1] == 1.0


def test_a_live_worlds_marked_expression_still_raises_naming_the_profile(tmp_path: Path) -> None:
    pack = _pack(tmp_path, _variable("bad", "agent", expression="where(tick == 0, 1.0, 1.0 / (energy - energy))"))
    env, step = _start(pack, ("a", "b"))
    wait = env.action_ids["WAIT"]
    with pytest.raises(ExpressionDomainError, match=r"profile bad .*worlds \(0, 1\)"):
        step(torch.tensor([wait, wait]))


# --- composed writes ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("composition", "initial", "value"),
    [
        ("additive_delta", BIG, f"{BIG}"),
        ("additive_delta", -BIG, f"{-BIG}"),
        ("multiplicative_modifier", BIG, "10.0"),
    ],
)
def test_a_rule_whose_composition_overflows_raises_at_the_rule(tmp_path: Path, composition: str, initial: float, value: str) -> None:
    """Finite current state and a finite expression whose composition is not finite: the
    writing rule raises, naming itself, and nothing is stored."""
    pack = _pack(
        tmp_path,
        _variable("x", "agent", initial=initial),
        _variable("y", "agent"),
        rules=(_rule("grow", _write("x", value, composition)), _rule("read", _write("y", "max(x, 0.0)", "overwrite"))),
    )
    env, step = _start(pack, ("w0",))
    with pytest.raises(ExpressionDomainError, match=rf"rule grow {composition} write to x .*worlds \(0,\)"):
        step(torch.tensor([env.action_ids["WAIT"]]))
    assert _values(env, "x") == pytest.approx([initial])


@pytest.mark.parametrize(("composition", "planted"), [("min", -math.inf), ("max", math.inf)])
def test_a_selecting_composition_that_keeps_a_non_finite_current_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, composition: str, planted: float
) -> None:
    """`min` and `max` of finite operands are finite, so only a non-finite current value
    (planted here by an engine write) can make their result non-finite; it is refused at
    the write like any operator's non-finite result."""
    pack = _pack(tmp_path, _variable("x", "agent"), rules=(_rule("pick", _write("x", "0.0", composition)),))
    env, step = _start(pack, ("w0",))
    _plant_during_step(env, step, monkeypatch, "x", planted)
    with pytest.raises(ExpressionDomainError, match=rf"rule pick {composition} write to x .*worlds \(0,\)"):
        step(torch.tensor([env.action_ids["WAIT"]]))


@pytest.mark.parametrize("composition", ["overwrite", "priority_write"])
def test_a_storing_composition_writes_its_checked_expression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, composition: str) -> None:
    """These store the expression itself, which is checked at its own site: it replaces a
    non-finite current value, and its own overflow raises at the rule's expression."""
    pack = _pack(tmp_path, _variable("x", "agent"), rules=(_rule("store", _write("x", "2.0", composition)),))
    env, step = _start(pack, ("w0",))
    _plant_during_step(env, step, monkeypatch, "x", math.inf)
    step(torch.tensor([env.action_ids["WAIT"]]))
    assert _values(env, "x") == [2.0]

    pack = _pack(tmp_path / "overflow", _variable("x", "agent", initial=BIG), rules=(_rule("store", _write("x", "x * 10.0", composition)),))
    env, step = _start(pack, ("w0",))
    with pytest.raises(ExpressionDomainError, match=r"rule store expression .*worlds \(0,\)"):
        step(torch.tensor([env.action_ids["WAIT"]]))


def test_an_unwritten_rows_overflow_is_not_checked(tmp_path: Path) -> None:
    """Only the rows a write commits count: a rule whose condition is false composes an
    infinity it never stores, and nothing raises."""
    pack = _pack(
        tmp_path,
        _variable("x", "agent", initial=BIG),
        rules=(_rule("grow", _write("x", f"{BIG}", "additive_delta"), condition="energy > 2.0"),),
    )
    env, step = _start(pack, ("w0", "w1"))
    step(torch.tensor([env.action_ids["WAIT"]] * 2))
    assert _values(env, "x") == pytest.approx([BIG, BIG])


def test_an_action_write_whose_composition_overflows_raises_at_the_action(tmp_path: Path) -> None:
    pack = _pack(tmp_path, _variable("x", "agent", initial=BIG))

    def add_grow(doc: dict[str, Any]) -> None:
        doc["actions"]["custom_actions"].append(
            {
                "name": "GROW",
                "when": "true",
                "description": "Add to x",
                "writes": [
                    {
                        "variable_id": "x",
                        "expression": f"{BIG}",
                        "condition": None,
                        "composition": "additive_delta",
                        "phase": "after_interactions",
                        "priority": 0,
                        "clamp": None,
                        "telemetry_label": "grow",
                    }
                ],
                "source_affordance": None,
                "commands": [],
            }
        )

    _edit(pack / "actions.yaml", add_grow)
    _edit(pack / "levels" / LEVEL / "level.yaml", lambda doc: doc["level"]["enabled_actions"]["custom"].append("GROW"))
    env, step = _start(pack, ("w0", "w1"))
    grow, wait = env.action_ids["GROW"], env.action_ids["WAIT"]
    with pytest.raises(ExpressionDomainError, match=r"action GROW grow additive_delta write to x .*worlds \(1,\)"):
        step(torch.tensor([wait, grow]))
    assert _values(env, "x") == pytest.approx([BIG, BIG])


# --- composed writes into integer storage ------------------------------------------------

INT64_MAX = 2**63 - 1


def _int_vector(variable_id: str, initial: list[int]) -> dict[str, Any]:
    declaration = _variable(variable_id, "agent")
    declaration.update(type="vec2i", initial_value=initial)
    return declaration


def _plant_rows_during_step(env, step, name: str, value: torch.Tensor) -> None:
    """``_plant_during_step`` with a value per world: the next step's rules read ``value``."""
    evaluate = env._evaluate_vfs_profiles

    def write_then_evaluate() -> None:
        env.vfs_registry.set_engine_value(name, value)
        evaluate()

    env._evaluate_vfs_profiles = write_then_evaluate
    try:
        step(torch.tensor([env.action_ids["WAIT"]] * env.num_agents))
    finally:
        env._evaluate_vfs_profiles = evaluate
    assert _values(env, name) == value.tolist()


#: (composition, expression, a current row whose composition leaves int64)
INT_COMPOSITIONS = [("additive_delta", "1", [INT64_MAX, 3]), ("multiplicative_modifier", "2", [2**62, 3])]


@pytest.mark.parametrize(("composition", "expression", "overflowing"), INT_COMPOSITIONS)
def test_an_int_composition_beyond_int64_raises_in_a_live_world_and_a_done_world_keeps_its_value(
    tmp_path: Path, composition: str, expression: str, overflowing: list[int]
) -> None:
    """Integer storage never wraps: a composed result past int64 on a committed row raises at
    the rule, before any clamp, and nothing is stored. World 0 is done, so its row is not
    written: its overflowing current value is kept and never raises."""
    pack = _pack(tmp_path, _int_vector("n", [0, 0]), rules=(_rule("grow", _write("n", expression, composition)),))
    include_end_lane_action(pack, LEVEL)
    env, step = _start(pack, ("ends", "lives"))
    _end_world_0(env, step)
    wait = env.action_ids["WAIT"]

    _plant_rows_during_step(env, step, "n", torch.tensor([overflowing, [5, 7]]))
    step(torch.tensor([wait, wait]))
    composed = [5 + 1, 7 + 1] if composition == "additive_delta" else [5 * 2, 7 * 2]
    assert _values(env, "n") == [overflowing, composed]

    _plant_rows_during_step(env, step, "n", torch.tensor([[1, 3], overflowing]))
    with pytest.raises(ExpressionDomainError, match=rf"rule grow {composition} write to n .*worlds \(1,\)"):
        step(torch.tensor([wait, wait]))
    assert _values(env, "n") == [[1, 3], overflowing]


@pytest.mark.parametrize(
    ("composition", "expression", "initial", "composed"),
    [
        ("additive_delta", "1", [INT64_MAX - 1, -5], [INT64_MAX, -4]),
        ("additive_delta", "-1", [-INT64_MAX, 0], [-INT64_MAX - 1, -1]),
        ("multiplicative_modifier", "2", [2**61, -(2**62)], [2**62, -(2**63)]),
    ],
)
def test_an_int_composition_inside_int64_is_exact(
    tmp_path: Path, composition: str, expression: str, initial: list[int], composed: list[int]
) -> None:
    pack = _pack(tmp_path, _int_vector("n", initial), rules=(_rule("grow", _write("n", expression, composition)),))
    env, step = _start(pack, ("w0",))
    step(torch.tensor([env.action_ids["WAIT"]]))
    assert _values(env, "n") == [composed]


@pytest.mark.parametrize(
    ("variable_type", "initial", "expression", "composition", "written"),
    [
        ("vec2i", [10, 20], "1", "additive_delta", [11, 21]),
        ("vec2i", [10, 20], "3", "multiplicative_modifier", [30, 60]),
        ("vec2f", [10.0, 20.0], "0.5", "additive_delta", [10.5, 20.5]),
        ("vec2i", [10, 20], "5", "overwrite", [5, 5]),
    ],
)
def test_a_vector_rule_writes_exactly_the_worlds_its_condition_selects(
    tmp_path: Path, variable_type: str, initial: list[float], expression: str, composition: str, written: list[float]
) -> None:
    """A rule's condition is per world: over three worlds with the condition true in worlds 0
    and 2 only, each selected world's every element is composed and world 1 is untouched,
    element for element (the write mask follows the world axis, never the element axis)."""
    vector = _variable("n", "agent")
    vector.update(type=variable_type, initial_value=initial)
    pack = _pack(
        tmp_path, vector, _variable("flag", "agent"), rules=(_rule("grow", _write("n", expression, composition), condition="flag > 0.5"),)
    )
    env, step = _start(pack, ("w0", "w1", "w2"))
    _plant_rows_during_step(env, step, "flag", torch.tensor([1.0, 0.0, 1.0]))
    assert _values(env, "n") == [initial] * 3
    step(torch.tensor([env.action_ids["WAIT"]] * 3))
    assert _values(env, "n") == [written, initial, written]
