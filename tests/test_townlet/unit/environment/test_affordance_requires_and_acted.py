"""An affordance's ``requires``, and ``acted()`` / ``interacted()`` / ``completed()`` in rules.

``requires`` is checked as an interaction resolves, over the state at that moment; where it
is false the interaction does not happen at that affordance and the next co-located one
resolves. It never masks INTERACT. ``acted("NAME")`` is true in a world whose chosen action
was NAME, that was live on entry, and where NAME was legal at entry.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import (
    start_named_action_episode,
    start_vector_action_episode,
    walk_to_affordances,
    walk_to_positions,
)
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from tests.test_townlet.regressions.fixtures.episode_lanes import include_end_lane_action
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
COLOCATED = CONFIGS / "test" / "meters_fixtures" / "colocated_gate"
LEVEL = "L0"
YIELD = CONFIGS / "test" / "affordance_yield"
YIELD_LEVEL = "L0_global"


def _edit(path: Path, change: Callable[[Any], None]) -> None:
    document = yaml.safe_load(path.read_text())
    change(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _copy(tmp_path: Path, source: Path, name: str) -> Path:
    pack = tmp_path / name
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    return pack


def _affordance(pack: Path, name: str, change: Callable[[dict[str, Any]], None], level: str = LEVEL) -> None:
    path = pack / "levels" / level / "affordances.yaml"
    if not path.exists():
        path = pack / "affordances.yaml"
    _edit(path, lambda doc: change(next(a for a in doc["affordances"]["affordances"] if a["name"] == name)))


def _declare(pack: Path, *declarations: dict[str, Any]) -> None:
    append_members(pack, declarations)


def _variable(variable_id: str, scope: str, initial: Any = 0.0) -> dict[str, Any]:
    return {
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


def _rule(rule_id: str, phase: str, variable_id: str, expression: str) -> dict[str, Any]:
    return {
        "id": rule_id,
        "priority": None,
        "phase": phase,
        "condition": None,
        "writes": [
            {
                "variable_id": variable_id,
                "expression": expression,
                "composition": "overwrite",
                "condition": None,
                "clamp": None,
                "phase": None,
                "priority": None,
                "telemetry_label": None,
            }
        ],
    }


def _rules(pack: Path, *rules: dict[str, Any]) -> None:
    append_rules(pack, list(rules))


def _compile(pack: Path):
    return UniverseCompiler().compile(pack, use_cache=False)


def _resolved(env) -> list[str]:
    by_slot = {slot: name for name, slot in env.affordance_slots.items()}
    return [by_slot.get(int(slot), "none") for slot in env._action_executor.interacted_slot.tolist()]


def _interact_once(pack: Path, worlds: int = 2):
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=tuple(f"w{i}" for i in range(worlds)))
    masks = env.get_action_masks()
    step("INTERACT")
    return env, masks


# --- requires ------------------------------------------------------------------------------


def _premium_requires(pack: Path, requires: str) -> None:
    def change(affordance: dict[str, Any]) -> None:
        # Drop PREMIUM's price (its leading money command) so only ``requires`` decides.
        price = {"modify": "money", "value": "money - 0.75"}
        assert affordance["interactions"]["on_start"][0] == price
        affordance["interactions"]["on_start"] = affordance["interactions"]["on_start"][1:]
        affordance["requires"] = requires

    _affordance(pack, "PREMIUM", change)


def test_a_true_requirement_resolves_the_first_affordance(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "free")
    _premium_requires(pack, "money >= 0.25")
    env, _ = _interact_once(pack)
    assert _resolved(env) == ["PREMIUM", "PREMIUM"]


@pytest.mark.parametrize("first,second,expected", [("true", "true", "PREMIUM"), ("false", "true", "BASIC"), ("false", "false", None)])
def test_record_identifies_the_actual_offer(tmp_path: Path, first: str, second: str, expected: str | None) -> None:
    from townlet.environment.interaction import interaction_record

    pack = _copy(tmp_path, COLOCATED, "record")
    _premium_requires(pack, first)
    _affordance(pack, "BASIC", lambda a: a.update(requires=second))
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=("a", "b"))
    result = step("INTERACT")
    facts = result.info["interaction"]
    assert facts["entry_tick"] == 0
    assert facts["world_ids"] == ("a", "b")
    assert facts["attempted_action"].tolist() == [env.action_ids["INTERACT"]] * 2
    for lane in (0, 1):
        assert interaction_record(facts, lane) == {
            "resolved": expected,
            "completed": expected is not None,
            "elapsed_ticks": int(expected is not None),
            "interrupted": None,
        }
        assert result.info["successful_interactions"].get(lane) == expected


def test_a_failing_requirement_lets_the_next_colocated_affordance_resolve(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "fallthrough")
    _premium_requires(pack, "money >= 0.75")
    env, _ = _interact_once(pack)
    assert _resolved(env) == ["BASIC", "BASIC"]


def test_a_failing_requirement_with_no_fallback_leaves_the_slot_unset(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "nowhere")
    _premium_requires(pack, "money >= 0.75")
    _affordance(pack, "BASIC", lambda a: a.update(requires="money >= 0.75"))
    env, masks = _interact_once(pack)
    assert _resolved(env) == ["none", "none"]
    assert env._action_executor.completed_slot.tolist() == [-1, -1]
    # Nothing paid out: BASIC's money and energy commands did not run.
    money = env.vfs_registry.agent_state_columns["money"]
    assert env.vfs_registry.agent_state()[:, money].tolist() == [0.5, 0.5]


def test_a_requirement_does_not_mask_interact(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "unmasked")
    _premium_requires(pack, "false")
    _affordance(pack, "BASIC", lambda a: a.update(requires="false"))
    env, masks = _interact_once(pack)
    assert masks[:, env.action_ids["INTERACT"]].tolist() == [True, True]
    assert _resolved(env) == ["none", "none"]


def test_a_requirement_reads_the_state_after_interacts_base_cost(tmp_path: Path) -> None:
    """Money 0.8125 on entry, INTERACT's cost rule takes 0.125: the requirement reads 0.6875."""
    pack = _copy(tmp_path, COLOCATED, "base_cost")
    _premium_requires(pack, "money >= 0.75")
    cost = _rule("interact_cost", "after_movement", "money", "-0.125")
    cost["condition"] = 'acted("INTERACT")'
    cost["writes"][0]["composition"] = "additive_delta"
    _rules(pack, cost)
    edit_meter_variable(pack, "money", initial_value=0.8125)
    env, _ = _interact_once(pack)
    assert _resolved(env) == ["BASIC", "BASIC"]


def test_a_requirement_reads_what_an_earlier_rule_wrote_this_step(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "after_rule")
    _premium_requires(pack, "money >= 0.75")
    _rules(pack, _rule("top_up", "after_movement", "money", "money + 0.5"))
    env, _ = _interact_once(pack)
    assert _resolved(env) == ["PREMIUM", "PREMIUM"]


@pytest.mark.parametrize(("threshold", "resolves"), [(0.1, True), (0.3, False)])
def test_a_requirement_reads_its_own_affordance_row(tmp_path: Path, threshold: float, resolves: bool) -> None:
    """SLEEP's own yield is 0.2; WORK's 0.4 and DOCTOR's 0.6 would pass 0.3."""
    pack = _copy(tmp_path, YIELD, f"own_row_{threshold}")
    _affordance(pack, "SLEEP", lambda a: a.update(requires=f"yield_amount > {threshold}"), level=YIELD_LEVEL)
    env, step = start_vector_action_episode(_compile(pack), level=YIELD_LEVEL, worlds=("w0",))
    walk_to_affordances(env, step, ("SLEEP",))
    step(torch.tensor([env.action_ids["INTERACT"]]))
    assert _resolved(env) == (["SLEEP"] if resolves else ["none"])


# --- acted() and the interaction functions in rules -----------------------------------------


def _acted_pack(tmp_path: Path) -> Path:
    """WAIT always legal; PROBE legal only with money >= 1 (never, from 0.5); END_LANE ends."""
    pack = _copy(tmp_path, COLOCATED, "acted")
    probe = {
        "name": "PROBE",
        "when": "money >= 1.0",
        "description": "Legal only when rich",
        "source_affordance": None,
        "writes": [],
        "commands": [],
    }
    _edit(pack / "actions.yaml", lambda doc: doc["actions"]["custom_actions"].append(probe))
    _edit(pack / "levels" / LEVEL / "level.yaml", lambda doc: doc["level"]["enabled_actions"]["custom"].append("PROBE"))
    include_end_lane_action(pack, LEVEL)
    _declare(
        pack,
        _variable("waited", "agent"),
        _variable("probed", "agent"),
        _variable("used_basic", "agent"),
    )
    _rules(
        pack,
        _rule("count_wait", "after_effects", "waited", 'waited + where(acted("WAIT"), 1.0, 0.0)'),
        _rule("count_probe", "after_effects", "probed", 'probed + where(acted("PROBE"), 1.0, 0.0)'),
        _rule("count_basic", "after_effects", "used_basic", 'used_basic + where(interacted("BASIC") and completed("BASIC"), 1.0, 0.0)'),
    )
    return pack


@pytest.fixture(scope="module")
def acted_universe(tmp_path_factory: pytest.TempPathFactory):
    return _compile(_acted_pack(tmp_path_factory.mktemp("acted")))


def _step_named(env, step, names: tuple[str, ...], *, unchecked: bool = False):
    """Step the named actions. ``unchecked`` admits an action illegal at entry, as a vector
    step from a policy that ignores the mask would: the manual session's own legality
    check is the step's first mask build, and only that build is made permissive."""
    actions = torch.tensor([env.action_ids[name] for name in names])
    if not unchecked:
        return step(actions)
    real = env._build_action_masks
    calls = {"first": True}

    def build():
        if calls["first"]:
            calls["first"] = False
            return torch.ones_like(real())
        return real()

    env._build_action_masks = build
    try:
        return step(actions)
    finally:
        del env._build_action_masks


def test_acted_truth_table(acted_universe) -> None:
    env, step = start_vector_action_episode(acted_universe, level=LEVEL, worlds=("chose_wait", "chose_probe", "chose_interact", "ends"))
    masks = env.get_action_masks()
    assert not bool(masks[1, env.action_ids["PROBE"]])  # illegal at entry
    first = _step_named(env, step, ("WAIT", "PROBE", "INTERACT", "END_LANE"), unchecked=True)
    acted = env._action_executor.acted_action.tolist()
    ids = env.action_ids
    # Chosen and legal: true. Chosen but illegal at entry: false. Not chosen: false.
    assert acted == [ids["WAIT"], -1, ids["INTERACT"], ids["END_LANE"]]
    assert first.dones.tolist() == [False, False, False, True]
    assert env.vfs_registry.get("waited", reader="engine").tolist() == [1.0, 0.0, 0.0, 0.0]
    assert env.vfs_registry.get("probed", reader="engine").tolist() == [0.0, 0.0, 0.0, 0.0]
    assert env.vfs_registry.get("used_basic", reader="engine").tolist() == [0.0, 0.0, 1.0, 0.0]

    # A world done on entry does not act, whatever it chooses.
    _step_named(env, step, ("WAIT", "WAIT", "WAIT", "WAIT"))
    assert env._action_executor.acted_action.tolist() == [ids["WAIT"]] * 3 + [-1]
    assert env.vfs_registry.get("waited", reader="engine").tolist() == [2.0, 1.0, 1.0, 0.0]


def test_a_level_whose_rules_never_call_acted_builds_no_entry_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = _copy(tmp_path, COLOCATED, "no_acted")
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=("w0",))
    monkeypatch.setattr(env, "_build_action_masks", lambda: pytest.fail("an entry mask was built for acted()"))
    assert env._acted_on_entry(torch.tensor([env.action_ids["WAIT"]])).tolist() == [-1]


@pytest.mark.parametrize("world0", ["WAIT", "PROBE", "INTERACT", "END_LANE"])
def test_world0s_action_leaves_every_other_world_bitwise_identical(acted_universe, world0: str) -> None:
    def run(first: str) -> list[dict[str, torch.Tensor]]:
        env, step = start_vector_action_episode(acted_universe, level=LEVEL, worlds=("w0", "w1", "w2"))
        trace = []
        for names, unchecked in (((first, "INTERACT", "WAIT"), True), (("INTERACT", "WAIT", "INTERACT"), False)):
            result = _step_named(env, step, names, unchecked=unchecked)
            trace.append(
                {
                    "obs": result.observations.clone(),
                    "rewards": result.rewards.clone(),
                    "meters": env.vfs_registry.agent_state().clone(),
                    "acted": env._action_executor.acted_action.clone(),
                    **{name: env.vfs_registry.get(name, reader="engine").clone() for name in env.vfs_registry.variables},
                }
            )
        return trace

    quiet, active = run("WAIT"), run(world0)
    for step_index, (a, b) in enumerate(zip(quiet, active, strict=True)):
        for key in a:
            assert torch.equal(a[key][1:], b[key][1:]), f"step {step_index}: {key} moved in worlds 1..2"


def test_acted_on_an_unknown_action_refuses_naming_the_actions(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "unknown_action")
    _declare(pack, _variable("action_count", "agent"))
    _rules(pack, _rule("action_count", "after_effects", "action_count", 'action_count + where(acted("SLEEP"), 1.0, 0.0)'))
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    message = str(caught.value)
    assert "acted('SLEEP')" in message and "no action 'SLEEP'" in message and "WAIT" in message and "INTERACT" in message


def test_acted_on_a_declared_but_disabled_action_compiles_and_reads_false(tmp_path: Path) -> None:
    """The pack declares NAP but the level does not enable it, so no world can act with it there."""
    pack = _copy(tmp_path, COLOCATED, "disabled_action")
    nap = {"name": "NAP", "when": "true", "description": "Declared, never enabled", "source_affordance": None, "writes": [], "commands": []}
    _edit(pack / "actions.yaml", lambda doc: doc["actions"]["custom_actions"].append(nap))
    _declare(pack, _variable("napped", "agent"), _variable("waited", "agent"))
    _rules(
        pack,
        _rule("count_nap", "after_effects", "napped", 'napped + where(acted("NAP"), 1.0, 0.0)'),
        _rule("count_wait", "after_effects", "waited", 'waited + where(acted("WAIT"), 1.0, 0.0)'),
    )
    universe = _compile(pack)
    assert "NAP" not in universe.get_level(LEVEL).settings.enabled_actions.custom
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("a", "b"))
    _step_named(env, step, ("WAIT", "WAIT"))
    assert env.vfs_registry.get("napped", reader="engine").tolist() == [0.0, 0.0]
    assert env.vfs_registry.get("waited", reader="engine").tolist() == [1.0, 1.0]


def test_acted_outside_a_rule_refuses(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "acted_in_requires")
    _premium_requires(pack, 'acted("WAIT")')
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    assert "acted" in str(caught.value) and "this step's actions" in str(caught.value)


def test_acted_is_false_for_an_interact_illegal_at_entry(tmp_path: Path) -> None:
    """INTERACT where no co-located affordance is available at entry: the engine step still
    sees the chosen INTERACT and resolves nothing, but the world did not act with it."""
    pack = _copy(tmp_path, COLOCATED, "closed")
    for name in ("PREMIUM", "BASIC"):
        _affordance(pack, name, lambda a: a.update(available_when="money >= 1.0"))
    _declare(pack, _variable("interacts", "agent"))
    _rules(pack, _rule("action_count", "after_effects", "interacts", 'interacts + where(acted("INTERACT"), 1.0, 0.0)'))
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("closed", "waits"))
    assert env.get_action_masks()[:, env.action_ids["INTERACT"]].tolist() == [False, False]
    _step_named(env, step, ("INTERACT", "WAIT"), unchecked=True)
    assert env._action_executor.acted_action.tolist() == [-1, env.action_ids["WAIT"]]
    assert _resolved(env) == ["none", "none"]
    assert env.vfs_registry.get("interacts", reader="engine").tolist() == [0.0, 0.0]


def test_interaction_functions_refuse_on_an_affordance_scope_rule_target(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "rows")
    _declare(pack, _variable("rows", "affordance", {"PREMIUM": 0.0, "BASIC": 0.0}))
    _rules(pack, _rule("rows", "after_effects", "rows", 'where(interacted("BASIC"), 1.0, 0.0)'))
    # Refused by the call's requirement (this step's interactions reach only a per-world rule frame),
    # before the value's shape is checked, so a reduction over it cannot slip past.
    with pytest.raises(
        CompilationError,
        match=r"calls interacted\(\), which reads this step's interactions, but its target 'rows' has declared scope 'affordance'",
    ):
        _compile(pack)


MULTI_TICK = CONFIGS / "test" / "meters_fixtures" / "modulated_multitick"


@pytest.mark.parametrize(("requires", "resolves"), [("money >= 0.5", True), ("money >= 2.0", False)])
def test_a_requirement_gates_a_multi_tick_interaction(tmp_path: Path, requires: str, resolves: bool) -> None:
    pack = _copy(tmp_path, MULTI_TICK, "multi_tick")
    _affordance(pack, "REST", lambda a: a.update(requires=requires))
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("w0",))
    walk_to_affordances(env, step, ("REST",))
    step(torch.tensor([env.action_ids["INTERACT"]]))
    assert _resolved(env) == (["REST"] if resolves else ["none"])
    assert bool(env.interaction_progress[0] > 0) is resolves


WITNESS = CONFIGS / "static_epistemic_access"
WITNESS_LEVEL = "L0_simple"


def test_a_move_the_boundary_blocks(tmp_path: Path) -> None:
    """A world in the top-left corner chooses UP, into the clamped boundary.

    UP is masked there, so it is illegal at entry: ``acted("UP")`` and ``acted_movement()``
    are false, an illegal action writes nothing, and the pack's move-cost rule does not
    charge it. The world does not move and pays only the passive drain.
    """
    pack = _copy(tmp_path, WITNESS, "blocked")
    _declare(pack, _variable("went_up", "agent"))
    _rules(pack, _rule("went_up", "after_movement", "went_up", 'where(acted("UP"), 1.0, 0.0)'))
    env, step = start_vector_action_episode(_compile(pack), level=WITNESS_LEVEL, worlds=("blocked", "waits"))
    walk_to_positions(env, step, torch.zeros_like(env.positions))
    assert not bool(env.get_action_masks()[0, env.action_ids["UP"]])
    energy = env.vfs_registry.agent_state_columns["energy"]
    before, start = env.vfs_registry.agent_state()[:, energy].clone(), env.positions.clone()
    _step_named(env, step, ("UP", "WAIT"), unchecked=True)
    assert torch.equal(env.positions, start)
    assert env._action_executor.acted_action.tolist() == [-1, env.action_ids["WAIT"]]
    assert env.vfs_registry.get("went_up", reader="engine").tolist() == [0.0, 0.0]
    rate = torch.tensor(0.01, dtype=before.dtype)  # the declared move cost and passive rate alike
    assert torch.equal(env.vfs_registry.agent_state()[1, energy], before[1] - rate)  # waiting: passive only
    assert torch.equal(env.vfs_registry.agent_state()[0, energy], before[0] - rate)  # illegal UP: passive only, no move cost


# --- what a rule may do with acted() and the interaction functions --------------------------


def _compile_refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    return str(caught.value)


def test_acted_is_per_row_so_a_vector_target_refuses(tmp_path: Path) -> None:
    """acted() names no variable but differs per world: spreading it over a vector's elements is refused."""
    pack = _copy(tmp_path, COLOCATED, "vector")
    _declare(pack, {**_variable("v", "agent"), "type": "vec2f", "initial_value": [0.0, 0.0]})
    _rules(pack, _rule("spread", "after_effects", "v", 'where(acted("WAIT"), 1.0, 0.0)'))
    message = _compile_refusal(pack)
    assert "[VTC-WRITE-TYPE]" in message and "rules.yaml:" in message
    assert "it calls acted(), which differs per row" in message and "vec2f 'v'" in message


def test_acted_choosing_a_constant_row_into_a_reference_refuses_located(tmp_path: Path) -> None:
    """Not folded at compile (which would call acted() with no step to read): refused, located."""
    pack = _copy(tmp_path, COLOCATED, "reference")
    _declare(pack, {**_variable("who", "agent"), "type": "agent_ref", "initial_value": -1})
    _rules(pack, _rule("pick", "after_effects", "who", 'where(acted("WAIT"), 0, -1)'))
    message = _compile_refusal(pack)
    assert "[VTC-WRITE-TYPE]" in message and "rules.yaml:" in message
    assert "agent_ref 'who', which is not provably an entity of the writing world" in message


def test_acted_choosing_the_acting_agent_or_null_into_a_reference_runs(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "own_reference")
    _declare(pack, {**_variable("who", "agent"), "type": "agent_ref", "initial_value": -1})
    _rules(pack, _rule("pick", "after_effects", "who", 'where(acted("WAIT"), agent_id, -1)'))
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("waits", "interacts"))
    _step_named(env, step, ("WAIT", "INTERACT"))
    assert env.vfs_registry.get("who", reader="engine").tolist() == [0, -1]


@pytest.mark.parametrize("phase", ["before_movement", "after_movement"])
@pytest.mark.parametrize("where", ["expression", "condition"])
@pytest.mark.parametrize("function", ["interacted", "completed", "interrupted", "interaction_progress"])
def test_an_interaction_read_before_interactions_resolve_refuses(tmp_path: Path, phase: str, where: str, function: str) -> None:
    pack = _copy(tmp_path, COLOCATED, "early")
    _declare(pack, _variable("action_count", "agent"))
    predicate = f'{function}("BASIC")'
    if function == "interaction_progress":
        predicate += " > 0.0"
    rule = _rule("early", phase, "action_count", f"action_count + where({predicate}, 1.0, 0.0)")
    if where == "condition":
        rule = {**_rule("early", phase, "action_count", "action_count + 1.0"), "condition": predicate}
    _rules(pack, rule)
    message = _compile_refusal(pack)
    assert "rules.yaml:" in message
    assert f"calls {function}() at phase '{phase}', before this step's interactions resolve" in message
    assert "Schedule it at 'resolve_affordance_access_and_occupancy' or later." in message


def test_an_interaction_read_at_the_first_phase_after_interactions_resolve_sees_them(tmp_path: Path) -> None:
    pack = _copy(tmp_path, COLOCATED, "first")
    _declare(pack, _variable("first", "agent"), _variable("last", "agent"))
    expression = 'where(interacted("BASIC") or interacted("PREMIUM"), 1.0, 0.0)'
    _rules(
        pack,
        _rule("first", "resolve_affordance_access_and_occupancy", "first", f"first + {expression}"),
        _rule("last", "after_effects", "last", f"last + {expression}"),
    )
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("w0",))
    for _ in range(3):
        _step_named(env, step, ("INTERACT",))
    assert env.vfs_registry.get("first", reader="engine").tolist() == [3.0]
    assert env.vfs_registry.get("last", reader="engine").tolist() == [3.0]


def test_acted_on_an_action_the_level_does_not_enable_compiles_and_reads_false(tmp_path: Path) -> None:
    """A pack rule serves every level; at a level that does not enable the action, acted() on it
    compiles and is false: the action is masked, never legal at entry, even when chosen."""
    pack = _copy(tmp_path, COLOCATED, "disabled")
    probe = {
        "name": "PROBE",
        "when": "true",
        "description": "Declared, not enabled",
        "source_affordance": None,
        "writes": [],
        "commands": [],
    }
    _edit(pack / "actions.yaml", lambda doc: doc["actions"]["custom_actions"].append(probe))
    _declare(pack, _variable("action_count", "agent"))
    _rules(pack, _rule("action_count", "after_effects", "action_count", 'action_count + where(acted("PROBE"), 1.0, 0.0)'))
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("chooses_probe", "waits"))
    assert not bool(env.get_action_masks()[0, env.action_ids["PROBE"]])
    _step_named(env, step, ("PROBE", "WAIT"), unchecked=True)
    assert env._action_executor.acted_action.tolist() == [-1, env.action_ids["WAIT"]]
    assert env.vfs_registry.get("action_count", reader="engine").tolist() == [0.0, 0.0]
