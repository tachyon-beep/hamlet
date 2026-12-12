"""Null-policy survival floors on ``configs/default_curriculum`` L1.

The project's only prior learning evidence (M4) reported greedy survival of 99 ticks,
which is exactly what a WAIT-only policy achieves on this pack. These floors turn that
comparison into a regression test: any future "learning result" on L1 must beat the
WAIT-only line to be called one, and the scripted sleeper marks the next rung.

The WAIT-only figure is not hard-coded. It is forward-integrated in pure Python from the
compiled level's declarations (its ``tick`` and ``after_tick`` rules, the variables' bounds
and initial values, and its terminals) and then checked against the engine. On the shipped pack this
is 99: energy alone would reach its lethal bound on tick 100, but the declared
satiation -> energy cascade starts biting once satiation drops below its threshold and
takes the last 0.01 one tick early.
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import action_cost, tick_drain
from townlet.config.affordances_v2_config import AffordanceParamConfig
from townlet.config.arena_config import grid_axis_sizes
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "default_curriculum"
LEVEL = "L1_full_observability"
NUM_LANES = 4
DEVICE = torch.device("cpu")


@pytest.fixture(scope="module")
def universe() -> CompiledUniverse:
    return UniverseCompiler().compile(CONFIG_DIR, primary_level=LEVEL)


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
_IDLE_PHASES = ("tick", "after_tick")


def _evaluate(text: str, values: Mapping[str, float]) -> Any:
    """The arithmetic and comparison subset of an authored expression, over named scalars."""

    def walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            return _COMPARE[type(node.ops[0])](walk(node.left), walk(node.comparators[0]))
        raise AssertionError(f"idle prediction cannot evaluate {ast.dump(node)} in {text!r}")

    return walk(ast.parse(text, mode="eval"))


def predict_idle_survival(level: Any) -> tuple[int, str]:
    """Forward-integrate the level's declared dynamics for an agent that never acts.

    Mirrors the engine's per-tick order using only declarations: each idle phase (``tick``,
    then ``after_tick``) reads the values at its start, sums its rules' additive writes and
    commits them clamped to the variables' bounds; then the terminals are checked in authored
    order. Returns the tick on which the first terminal fires and that terminal's variable.
    The engine counts that tick as a survived step, so this is the ``step_counts`` value a
    WAIT-only lane reports.
    """
    variables = {v.id: v for v in level.vfs_variables if v.scope == "agent" and v.type == "scalar" and not v.computed}
    values = {name: float(v.default) for name, v in variables.items()}
    rules = level.rules.rules if level.rules is not None else ()
    terminals = level.family_values["terminals"].terminals.conditions
    assert terminals, "level declares no terminal; an idle agent would never die"
    for tick in range(1, 1_000_000):
        for phase in _IDLE_PHASES:
            start = dict(values)
            deltas = dict.fromkeys(values, 0.0)
            for rule in rules:
                if rule.phase != phase or (rule.condition is not None and not _evaluate(rule.condition, start)):
                    continue
                for write in rule.writes:
                    assert write.composition == "additive_delta" and write.condition is None, write
                    deltas[write.variable_id] += _evaluate(write.expression, start)
            for name, delta in deltas.items():
                low, high = variables[name].bounds if variables[name].bounds is not None else (-float("inf"), float("inf"))
                values[name] = min(max(values[name] + delta, low), high)
        for terminal in terminals:
            if _evaluate(terminal.when, values):
                (name,) = {node.id for node in ast.walk(ast.parse(terminal.when, mode="eval")) if isinstance(node, ast.Name)}
                return tick, name
    raise AssertionError("idle agent did not reach a terminal within a million ticks")


def restoring_affordance(affordances: Sequence[AffordanceParamConfig], meter_name: str) -> str:
    """The one affordance whose ``on_start`` interactions raise the lethal meter by a literal
    (``meter + c``). Prices lower it too, so a write alone does not make a restorer."""
    raise_by_literal = re.compile(rf"{re.escape(meter_name)} \+ [0-9.]+")
    candidates = [
        affordance.name
        for affordance in affordances
        if any(
            command.modify == meter_name and command.value is not None and raise_by_literal.fullmatch(str(command.value))
            for command in affordance.interactions["on_start"]
        )
    ]
    assert len(candidates) == 1, f"expected exactly one affordance raising {meter_name!r} on start, found {candidates}"
    return candidates[0]


def make_env(universe: CompiledUniverse):
    torch.manual_seed(0)
    return start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"baseline-{i}" for i in range(NUM_LANES)))


def run_episode(env: VectorizedHamletEnv, step, choose, max_steps: int) -> list[int]:
    """Step ``env`` with ``choose(env) -> actions`` until every lane is done; return per-lane survival."""
    for _ in range(max_steps):
        dones = step(choose(env)).dones
        if bool(dones.all()):
            break
    assert bool(env.dones.all()), "episode did not terminate on every lane"
    return env.step_counts.tolist()


def wait_policy(env: VectorizedHamletEnv) -> torch.Tensor:
    wait_id = env.action_space.get_action_by_name("WAIT").id
    return torch.full((env.num_agents,), wait_id, dtype=torch.long, device=env.device)


def random_policy(env: VectorizedHamletEnv) -> torch.Tensor:
    """Uniform over the legal action mask; finished lanes WAIT."""
    wait_id = env.action_space.get_action_by_name("WAIT").id
    mask = env.get_action_masks().float()
    mask[env.dones] = 0.0
    mask[env.dones, wait_id] = 1.0
    return torch.multinomial(mask, 1).squeeze(1)


def make_sleeper_policy(env: VectorizedHamletEnv, meter_name: str, affordance_name: str, threshold: float):
    """Walk to the nearest restoring affordance and INTERACT once the lethal meter is low."""
    wait_id = env.action_space.get_action_by_name("WAIT").id
    interact_id = env.action_space.get_action_by_name("INTERACT").id
    moves = [
        (action.id, torch.tensor(action.delta, dtype=torch.long))
        for action in env.action_space.actions
        if action.type == "movement" and action.delta is not None
    ]
    meter_idx = env.vfs_registry.agent_state_columns[meter_name]

    def choose(env: VectorizedHamletEnv) -> torch.Tensor:
        actions = torch.full((env.num_agents,), wait_id, dtype=torch.long, device=env.device)
        targets = env.affordance_layout[affordance_name].to(torch.long)
        positions = env.positions.to(torch.long)
        level = env.vfs_registry.agent_state()[:, meter_idx]
        for lane in range(env.num_agents):
            if bool(env.dones[lane]) or float(level[lane]) >= threshold:
                continue
            target = targets[lane]
            nearest = target - positions[lane]
            if int(nearest.abs().sum()) == 0:
                actions[lane] = interact_id
                continue
            for action_id, delta in moves:
                if (nearest - delta).abs().sum() < nearest.abs().sum():
                    actions[lane] = action_id
                    break
        return actions

    return choose


def test_idle_survival_is_derived_from_declared_dynamics(universe: CompiledUniverse) -> None:
    """WAIT-only lanes die on exactly the tick the declared passive dynamics predict."""
    level = universe.get_level(LEVEL)
    predicted, lethal_meter = predict_idle_survival(level)
    env, step = make_env(universe)
    survival = run_episode(env, step, wait_policy, level.curriculum.curriculum.episode.time_limit)
    print(f"idle: predicted={predicted} via {lethal_meter}, observed={survival}")
    assert survival == [predicted] * NUM_LANES
    # Shipped pack: 99 (energy, with the satiation -> energy cascade taking the last tick).
    assert float(env.vfs_registry.agent_state()[0, env.vfs_registry.agent_state_columns[lethal_meter]]) <= next(
        v.bounds[0] for v in level.vfs_variables if v.id == lethal_meter
    )


def test_uniform_random_dies_before_idle(universe: CompiledUniverse) -> None:
    """Acting at random costs movement energy and dies strictly before standing still."""
    level = universe.get_level(LEVEL)
    predicted, _ = predict_idle_survival(level)
    env, step = make_env(universe)
    survival = run_episode(env, step, random_policy, level.curriculum.curriculum.episode.time_limit)
    print(f"random: observed={survival} idle={predicted}")
    assert max(survival) < predicted


def test_scripted_sleeper_outlives_idle(universe: CompiledUniverse) -> None:
    """A scripted walk-to-the-restorer policy beats the idle floor on every lane.

    This is the simplest skill the pack rewards; a trained policy that does not beat the
    idle line has not learned it.
    """
    level = universe.get_level(LEVEL)
    predicted, lethal_meter = predict_idle_survival(level)
    restorer = restoring_affordance(level.affordances.affordances, lethal_meter)
    env, step = make_env(universe)
    # Start walking while there is still enough of the lethal meter to cross the whole
    # substrate (one move plus one passive tick per cell) and press INTERACT once.
    initial = next(float(v.default) for v in level.vfs_variables if v.id == lethal_meter)
    passive = tick_drain(level, lethal_meter)
    axes = grid_axis_sizes(level.arena)
    assert axes is not None, "the sleeper's walking budget is derived from a grid arena"
    span = sum(size - 1 for size in axes)
    move, interact = action_cost(level, lethal_meter, "move_cost"), action_cost(level, lethal_meter, "interact_cost")
    threshold = span * (passive + move) + interact + passive
    assert threshold < initial, "the sleeper would need to walk before the episode starts"
    sleeper = make_sleeper_policy(env, lethal_meter, restorer, threshold)
    survival = run_episode(env, step, sleeper, level.curriculum.curriculum.episode.time_limit)
    print(f"sleeper via {restorer} at {lethal_meter} < {threshold:.3f}: observed={survival} idle={predicted}")
    assert min(survival) > predicted
