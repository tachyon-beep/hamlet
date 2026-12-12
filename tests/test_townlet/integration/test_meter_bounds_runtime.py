"""Declared meter bounds constrain runtime values and scale range-based observations.

Passive depletion runs after interaction within a step, so an interaction
ceiling of 0.5 followed by a passive decrement of 0.01 reads back as 0.49.
"""

from __future__ import annotations

import dataclasses
import inspect
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import authored_rules_path
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from tests.test_townlet.helpers.meter_variables import edit_meter_variable, meter_roster
from townlet.agent.token_input import TokenInputAssembler
from townlet.environment.action_executor import ActionExecutor
from townlet.environment.affordance_engine import AffordanceEngine
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiler import UniverseCompiler
from townlet.world.expression.ast_nodes import BinaryOp, Constant, OperatorType, Variable

SOURCE_PACK = Path("configs/default_curriculum")
L1 = "L1_full_observability"


def _pack(tmp_path: Path, level: str, **meters: dict[str, Any]) -> Path:
    """Copy the shipped pack into tmp_path, editing, per keyword, a meter's variable
    declaration (its initial value and bounds).

    Every `.compiled` artifact is removed: cache validity keys on config hash +
    provenance, and provenance is the package source digest (`_compute_package_source_digest`,
    SHA-256 over every townlet `.py`), which a pack edit does not move, so a stale artifact
    would be judged valid and report the OLD hash (§0.2 correction 10).
    """
    dest = tmp_path / "pack"
    shutil.copytree(SOURCE_PACK, dest)
    for compiled in dest.rglob(".compiled"):
        shutil.rmtree(compiled, ignore_errors=True)
    for artifact in dest.rglob("*.msgpack"):
        artifact.unlink()

    for name, fields in meters.items():
        edit_meter_variable(dest, name, **fields)
    return dest


def _bounded(initial: float, high: float) -> dict[str, Any]:
    """A meter declaration's initial value and bounds [0, high], with the observation range that matches them."""
    return {"initial_value": initial, "bounds": [0.0, high], "normalization": {"kind": "minmax", "clip": True, "min": 0.0, "max": high}}


def _env(pack: Path, level: str):
    universe = UniverseCompiler().compile(pack, primary_level=level, use_cache=False)
    return start_vector_action_episode(universe, level=level, worlds=("meter-world",))


def _variables_read(node: Any) -> set[str]:
    """Every variable name a compiled expression reads."""
    if isinstance(node, Variable):
        return {node.name}
    if dataclasses.is_dataclass(node):
        return set().union(*(_variables_read(getattr(node, field.name)) for field in dataclasses.fields(node)))
    if isinstance(node, (tuple, list)):
        return set().union(*(_variables_read(item) for item in node))
    return set()


def _assert_no_lethal_ceiling(universe: Any, level: str, meter: str) -> None:
    """No authored terminal ends the episode at ``meter``'s ceiling: a lethal bound is an authored
    terminal, and every terminal predicate that reads the meter is a floor (``<meter> <= c``)."""
    readers = [entry for entry in universe.get_level(level).terminal_program.entries if meter in _variables_read(entry.predicate)]
    assert readers
    for entry in readers:
        predicate = entry.predicate
        assert isinstance(predicate, BinaryOp) and predicate.op in (OperatorType.LTE, OperatorType.LT), entry.id
        assert isinstance(predicate.left, Variable) and predicate.left.name == meter, entry.id
        assert isinstance(predicate.right, Constant), entry.id


def _action(env: VectorizedHamletEnv, name: str) -> int:
    return next(idx for idx, label in env.get_action_label_names().items() if label == name)


def _expanded_meter_row(env: VectorizedHamletEnv, observation: torch.Tensor, meter_name: str) -> torch.Tensor:
    """A meter's expanded observation row: the agent-scope ``variable_element`` row bound to it."""
    schema = env.token_spec.get_type("variable_element")
    layout = env.token_spec.compact_layout().get_type("variable_element")
    assert schema is not None and layout is not None
    binding = next(binding for binding in schema.slot_bindings if binding.filler_ref == meter_name)
    dynamic_rows = observation[:, layout.start : layout.end].view(observation.shape[0], schema.capacity, layout.compact_row_width)
    return TokenInputAssembler(env.token_spec).expand_type("variable_element", dynamic_rows)[0, binding.slot_index]


def _fixed_meter_feature(env: VectorizedHamletEnv, row: torch.Tensor, feature: str) -> float:
    schema = env.token_spec.get_type("variable_element")
    assert schema is not None
    return row[1 + schema.payload_features.index(feature)].item()


# --------------------------------------------------------------------------------------
# The bounds half
# --------------------------------------------------------------------------------------


def test_authored_bounds_max_ceilings_the_meter(tmp_path: Path) -> None:
    """A declared ceiling below 1.0 is enforced. Red before this unit: 0.990000."""

    # The initial value must stay inside the declared bounds or the declaration is refused.
    env, step = _env(_pack(tmp_path, L1, energy=_bounded(0.4, 0.5)), L1)
    # No terminal fires at the ceiling: terminals evaluate AFTER passive depletion, so a lethal
    # ceiling would kill the agent on the RED leg (energy 0.99 >= 0.5) and mask the assertion.
    _assert_no_lethal_ceiling(env.universe, L1, "energy")
    energy_idx = env.vfs_registry.agent_state_columns["energy"]

    walk_to_affordances(env, step, ("SLEEP",))
    step(torch.tensor([_action(env, "INTERACT")]))

    # The interaction clamps to 0.5. The same step then depletes another 0.01.
    assert env.vfs_registry.agent_state()[0, energy_idx].item() == pytest.approx(0.49, abs=1e-6)


def test_authored_bounds_max_above_one_survives_the_passive_depletion_tick(tmp_path: Path) -> None:
    """A ceiling ABOVE 1.0 is honoured — invisible to an unwired (0.0, 1.0) clamp.

    Red before this unit: 0.990000 / 0.980000 / 0.970000.
    """

    env, step = _env(_pack(tmp_path, L1, energy=_bounded(1.0, 2.0)), L1)
    _assert_no_lethal_ceiling(env.universe, L1, "energy")
    energy_idx = env.vfs_registry.agent_state_columns["energy"]

    walk_to_affordances(env, step, ("SLEEP",))
    step(torch.tensor([_action(env, "INTERACT")]))
    after_interact = env.vfs_registry.agent_state()[0, energy_idx].item()

    # SLEEP restores energy; with the ceiling raised the value must be free to exceed 1.0.
    assert after_interact > 1.0, f"ceiling of 2.0 not honoured: energy is {after_interact}"

    wait = _action(env, "WAIT")
    step(torch.tensor([wait]))
    step(torch.tensor([wait]))
    assert env.vfs_registry.agent_state()[0, energy_idx].item() == pytest.approx(after_interact - 0.02, abs=1e-6)


def test_threshold_cascade_respects_authored_bounds_max(tmp_path: Path) -> None:
    """A cascade rule holds its target to the bounds it authors, not to a hardcoded 1.0.

    This is the sole regression guard for that change: no cascade in any of the 25
    shipped packs targets a non-unit meter, so the B1+B2 transition_graph_hash equals
    the B1-only hash on every real pack (§0.2 correction 4). Only a synthetic
    non-unit ceiling discriminates the two.
    """

    meters = {"energy": _bounded(1.8, 2.0), "satiation": {"initial_value": 0.1}}
    pack = _pack(tmp_path, L1, **meters)
    # No cascade write carries a clamp: the after_tick commit holds energy to its declared bounds.
    rules = yaml.safe_load(authored_rules_path(pack).read_text())
    after_tick = [rule for rule in rules["rules"]["rules"] if rule["phase"] == "after_tick"]
    cascades = [write for rule in after_tick for write in rule["writes"] if write["variable_id"] == "energy"]
    assert cascades and all(write["clamp"] is None for write in cascades)
    env, step = _env(pack, L1)
    _assert_no_lethal_ceiling(env.universe, L1, "energy")
    energy_idx = env.vfs_registry.agent_state_columns["energy"]

    # Fire the declared satiation->energy cascade (threshold 0.3, strength 0.006) with
    # energy already above the old hardcoded 1.0 ceiling.
    step(torch.tensor([_action(env, "WAIT")]))

    # 1.8 - 0.01 passive - 0.004 cascade. Measured: unpatched 1.000000, B1-only 1.000000.
    assert env.vfs_registry.agent_state()[0, energy_idx].item() == pytest.approx(1.78584, abs=1e-5)


def test_shipped_economy_is_solvent(tmp_path: Path) -> None:
    """Stock L1, no YAML edit: money survives, and the declared economy is affordable.

    Red before this unit: money reads 1.000000 after one tick, and six of seven money
    affordances are permanently unaffordable.
    """
    env, step = _env(_pack(tmp_path, L1), L1)
    money_idx = env.vfs_registry.agent_state_columns["money"]

    walk_to_affordances(env, step, ("WORK",))
    step(torch.tensor([_action(env, "INTERACT")]))
    earned = env.vfs_registry.agent_state()[0, money_idx].item()
    assert earned == pytest.approx(22.5)
    step(torch.tensor([_action(env, "WAIT")]))
    assert env.vfs_registry.agent_state()[0, money_idx].item() == pytest.approx(earned)
    move = next(action.id for action in env.action_space.actions if action.type == "movement" and env.get_action_masks()[0, action.id])
    step(torch.tensor([move]))
    assert env.vfs_registry.agent_state()[0, money_idx].item() == pytest.approx(earned)

    # A price is its affordance's ``requires``: each one holds at $22.50.
    resolving = torch.ones(env.num_agents, dtype=torch.bool, device=env.device)
    for affordance, cost in (("EAT", 5.0), ("SHOWER", 1.0), ("LAUNDRY", 2.0), ("COOK", 3.0), ("ENTERTAINMENT", 5.0), ("DOCTOR", 20.0)):
        affordable = env._affordance_requirement_mask(affordance, resolving)
        assert bool(affordable[0].item()), f"{affordance} (${cost}) unaffordable at $22.50"


def test_no_hardcoded_meter_bounds_remain() -> None:
    """Check each meter write site for hardcoded bounds, even if runtime tests pass."""
    for func in (
        AffordanceEngine.apply_instant_interaction,
        AffordanceEngine.apply_vtc_multi_tick_effects,
        ActionExecutor._execute_actions,
    ):
        source = inspect.getsource(func)
        assert "0.0, 1.0" not in source, f"{func.__qualname__} still hardcodes a meter bound"


# --------------------------------------------------------------------------------------
# Observation normalization
# --------------------------------------------------------------------------------------


def test_range_type_changes_the_live_meter_token_value_and_identity(tmp_path: Path) -> None:
    """The declared meter type controls its emitted value and compiled token identity."""

    def money(kind: str) -> dict[str, Any]:
        return {"initial_value": 1000.0, "normalization": {"kind": kind, "clip": True, "min": 0.0, "max": 999999.0}}

    linear_pack = _pack(tmp_path / "linear", L1, money=money("minmax"))
    log_pack = _pack(tmp_path / "log", L1, money=money("log_scaled"))
    linear, _ = _env(linear_pack, L1)
    logarithmic, _ = _env(log_pack, L1)

    linear_observation = linear._get_observations()
    log_observation = logarithmic._get_observations()
    linear_row = _expanded_meter_row(linear, linear_observation, "money")
    log_row = _expanded_meter_row(logarithmic, log_observation, "money")
    linear_value = _fixed_meter_feature(linear, linear_row, "value_0")
    log_value = _fixed_meter_feature(logarithmic, log_row, "value_0")

    assert linear_value == pytest.approx(1000.0 / 999999.0)
    assert log_value == pytest.approx(torch.log1p(torch.tensor(1000.0)).item() / torch.log1p(torch.tensor(999999.0)).item())
    assert log_value != pytest.approx(linear_value)
    assert linear.level.layout_hash == logarithmic.level.layout_hash
    assert linear.level.observation_schema_hash != logarithmic.level.observation_schema_hash
    assert linear.level.vfs_hash != logarithmic.level.vfs_hash
    linear_affordances = linear.token_spec.get_type("affordance")
    log_affordances = logarithmic.token_spec.get_type("affordance")
    assert linear_affordances is not None and log_affordances is not None
    # An affordance's token carries no meter signature (interaction, duration and position only),
    # so a meter's normalization leaves every affordance row unchanged.
    assert linear_affordances.slot_context_payloads == log_affordances.slot_context_payloads
    assert _fixed_meter_feature(linear, linear_row, "norm_kind_minmax") == 1.0
    assert _fixed_meter_feature(linear, linear_row, "norm_kind_log_scaled") == 0.0
    assert _fixed_meter_feature(logarithmic, log_row, "norm_kind_minmax") == 0.0
    assert _fixed_meter_feature(logarithmic, log_row, "norm_kind_log_scaled") == 1.0


# --------------------------------------------------------------------------------------
# The clamp_and_validate phase (hamlet-f46e2b381a — the architecture half)
# --------------------------------------------------------------------------------------


def test_clamp_and_validate_carries_compiled_bounds_rules(tmp_path: Path) -> None:
    """The declared-but-empty phase is real: one bounds rule per declared meter.

    Red before this unit: `clamp_and_validate` appeared exactly once in the codebase, as
    a string in DEFAULT_TRANSITION_PHASES, with no rule family ever assigned to it.
    """
    universe = UniverseCompiler().compile(_pack(tmp_path, L1), primary_level=L1, use_cache=False)
    level = universe.get_level(L1)
    schedule = level.transition_schedule

    bounds_rules = {rule.variable_id: rule for rule in schedule.bounds_clamp_program.rules}
    declared = {variable.id: tuple(variable.bounds) for variable in level.vfs_variables if variable.id in meter_roster(level)}

    # Same source of truth: every declared meter gets a bounds rule with its declared bounds.
    assert set(bounds_rules) == set(declared)
    for name, rule in bounds_rules.items():
        assert rule.phase == "clamp_and_validate"
        assert rule.clamp == declared[name]

    # The bound that made this a P1: money's declared ceiling, not a hardcoded 1.0.
    assert bounds_rules["money"].clamp == (0.0, 999999.0)


def test_meter_pushed_out_of_bounds_after_cascades_is_clamped_before_terminal_reads(tmp_path: Path) -> None:
    """Closes the live hole: the effect-manager tick runs AFTER passive depletion and
    cascades, and its `bar.*` writes are raw — nothing between it and terminal
    conditions, rewards, or the observation enforced declared bounds. The
    clamp_and_validate phase runs exactly in that slot (see the step loop's
    `phases_after("after_tick")`).

    Red before this unit: the meter stays at 5.0 through the phase range.
    """
    env, _ = _env(_pack(tmp_path, L1), L1)
    energy_idx = env.vfs_registry.agent_state_columns["energy"]

    # Simulate a post-cascade write (e.g. a ticking effect's `modify: energy`).
    env.vfs_registry.agent_state()[0, energy_idx] = 5.0

    env._run_vtc_transition_phases(
        env.vtc_transition_runner.phases_after("after_tick"),
        active_mask=torch.logical_not(env.dones),
    )

    assert env.vfs_registry.agent_state()[0, energy_idx].item() == pytest.approx(1.0)
