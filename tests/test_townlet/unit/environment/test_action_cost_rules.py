"""Costs of acting are rules, a price is a ``requires`` and a command, a scaling is a ``let``.

The fixture charges every move 0.015625 energy and every INTERACT 0.0625 (``after_movement``
rules on ``acted_movement()`` and ``acted("INTERACT")``), and drains 0.0078125 a tick: binary
fractions, so each expected value below is exact.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances, walk_to_positions
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from townlet.universe.compiler import UniverseCompiler

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
FIXTURE = CONFIGS / "test" / "meters_fixtures" / "interact_cost_when"
ASPATIAL = CONFIGS / "test" / "meters_fixtures" / "colocated_gate"
LEVEL = "L0"
MOVE, INTERACT, TICK = 0.015625, 0.0625, 0.0078125


def _copy(tmp_path: Path, source: Path = FIXTURE, name: str = "pack") -> Path:
    pack = tmp_path / name
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    return pack


def _edit(path: Path, change) -> None:
    document = yaml.safe_load(path.read_text())
    change(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _affordance(pack: Path, name: str, **fields: Any) -> None:
    _edit(
        pack / "levels" / LEVEL / "affordances.yaml",
        lambda doc: next(a for a in doc["affordances"]["affordances"] if a["name"] == name).update(fields),
    )


def _start(pack: Path, worlds: tuple[str, ...], level: str = LEVEL):
    universe = UniverseCompiler().compile(pack, use_cache=False)
    return start_vector_action_episode(universe, level=level, worlds=worlds)


def _actions(env, *names: str) -> torch.Tensor:
    return torch.tensor([env.action_ids[name] for name in names])


def _meter(env, name: str) -> torch.Tensor:
    return env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns[name]].clone()


def _settle(env, step) -> None:
    """One WAIT, so the episode's opening state is accepted before a test sets its own."""
    step(torch.full((env.num_agents,), env.action_ids["WAIT"]))


def _resolved(env) -> list[str]:
    by_slot = {slot: name for name, slot in env.affordance_slots.items()}
    return [by_slot.get(int(slot), "none") for slot in env._action_executor.interacted_slot.tolist()]


def test_acted_movement_charges_a_diagonal_once_diagonals_are_enabled(tmp_path: Path) -> None:
    pack = _copy(tmp_path)
    _edit(pack / "stratum.yaml", lambda doc: doc["stratum"]["substrate"]["grid"].update(diagonals=True))
    env, step = _start(pack, ("diagonal", "waits"))
    walk_to_positions(env, step, torch.ones_like(env.positions))
    before = _meter(env, "energy")
    step(_actions(env, "DOWN_RIGHT", "WAIT"))
    assert env.positions[0].tolist() != [1, 1]
    after = _meter(env, "energy")
    assert torch.equal(after[0], before[0] - MOVE - TICK)
    assert torch.equal(after[1], before[1] - TICK)


def test_a_legal_move_that_changes_nothing_still_pays(tmp_path: Path) -> None:
    """On a one-cell wrapping axis LEFT is legal and returns to the same cell: the world acted
    with a movement action, so the move cost is charged although its position is unchanged."""
    pack = _copy(tmp_path)

    def one_cell_x(doc):
        arena = doc["arena"]
        arena["axes"][0] = {"size": 1, "boundary": "wrap"}
        arena["placement"]["affordances"]["INVEST"]["at"] = [0, 1]

    _edit(pack / "levels" / LEVEL / "arena.yaml", one_cell_x)
    env, step = _start(pack, ("loops", "waits"))
    assert bool(env.get_action_masks()[0, env.action_ids["LEFT"]])
    before, start = _meter(env, "energy"), env.positions.clone()
    step(_actions(env, "LEFT", "WAIT"))
    assert torch.equal(env.positions, start)
    after = _meter(env, "energy")
    assert torch.equal(after[0], before[0] - MOVE - TICK)
    assert torch.equal(after[1], before[1] - TICK)


def test_acted_movement_is_false_on_a_substrate_with_no_movement(tmp_path: Path) -> None:
    pack = _copy(tmp_path, ASPATIAL)
    variable = {
        "id": "moves",
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "semantic_type": "custom",
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": 0.0,
    }
    _edit(pack / "variables.yaml", lambda doc: doc["variables"]["declarations"].append(variable))
    write = {
        "variable_id": "moves",
        "expression": "1.0",
        "composition": "additive_delta",
        "condition": None,
        "clamp": None,
        "phase": None,
        "priority": None,
        "telemetry_label": None,
    }
    append_rules(
        pack, [{"id": "count_moves", "priority": None, "phase": "after_movement", "condition": "acted_movement()", "writes": [write]}]
    )
    env, step = _start(pack, ("waits", "interacts"))
    step(_actions(env, "WAIT", "INTERACT"))
    assert env.vfs_registry.get("moves", reader="engine").tolist() == [0.0, 0.0]


def test_an_unaffordable_attempt_stays_legal_and_fails(tmp_path: Path) -> None:
    """INVEST requires gold >= 1.0; with none, INTERACT there is legal, pays INTERACT's cost and resolves nothing."""
    pack = _copy(tmp_path)
    edit_meter_variable(pack, "gold", initial_value=0.0)
    env, step = _start(pack, ("broke",))
    walk_to_affordances(env, step, ("INVEST",))
    assert bool(env.get_action_masks()[0, env.action_ids["INTERACT"]])
    energy = _meter(env, "energy")
    step(_actions(env, "INTERACT"))
    assert _resolved(env) == ["none"]
    assert _meter(env, "gold").tolist() == [0.0]
    assert torch.equal(_meter(env, "energy"), energy - INTERACT - TICK)


def test_a_price_is_paid_before_the_benefit_is_written(tmp_path: Path) -> None:
    """INVEST pays 1 gold, then multiplies what is left by 1.5: from 2 gold, 1.5 (not 2.0)."""
    pack = _copy(tmp_path)
    edit_meter_variable(pack, "gold", initial_value=2.0)
    env, step = _start(pack, ("investor",))
    walk_to_affordances(env, step, ("INVEST",))
    step(_actions(env, "INTERACT"))
    assert _resolved(env) == ["INVEST"]
    assert _meter(env, "gold").tolist() == [1.5]


def test_a_scaled_write_is_clamped_after_scaling(tmp_path: Path) -> None:
    """eff = 0.5 and +0.3 scaled from energy e > 0.85: e + 0.15 > 1, clamped to 1.0. Scaling an
    already clamped write would give e + (1.0 - e) * 0.5 < 1.0. INTERACT is free here, so e is
    the value the command reads."""
    pack = _copy(tmp_path)
    _edit(
        pack / "levels" / LEVEL / "rules.yaml",
        lambda doc: doc["rules"].update(rules=[r for r in doc["rules"]["rules"] if r["id"] != "interact_cost"]),
    )
    commands = [{"let": "eff", "value": "0.5"}, {"modify": "energy", "value": "energy + ((energy + 0.3) - energy) * eff"}]
    _affordance(pack, "NAP", interactions={"on_start": commands, "per_tick": [], "on_completion": []})
    edit_meter_variable(pack, "energy", initial_value=1.0)
    env, step = _start(pack, ("napper",))
    walk_to_affordances(env, step, ("NAP",))
    _settle(env, step)
    energy = _meter(env, "energy")
    assert bool((energy > 0.85).all()) and bool((energy < 1.0).all()), energy
    step(_actions(env, "INTERACT"))
    assert _resolved(env) == ["NAP"]
    assert torch.equal(_meter(env, "energy"), torch.tensor([1.0 - TICK]))


def _mine_after_walk(tmp_path: Path, name: str, threshold: str | None) -> tuple[list[str], torch.Tensor]:
    """Walk one world to MINE and INTERACT; ``threshold`` replaces MINE's ``requires`` bound.
    Returns what resolved and the energy read on arrival (before INTERACT's cost)."""
    pack = _copy(tmp_path, name=name)
    _affordance(pack, "MINE", available_when="true", **({} if threshold is None else {"requires": f"energy >= {threshold}"}))
    env, step = _start(pack, ("miner",))
    walk_to_affordances(env, step, ("MINE",))
    _settle(env, step)
    energy = _meter(env, "energy")
    step(_actions(env, "INTERACT"))
    return _resolved(env), energy


def test_a_requirement_reads_the_state_after_the_interact_cost(tmp_path: Path) -> None:
    """MINE's requirement is checked at resolution, after INTERACT's cost: a bound the arrival
    energy e meets but e - INTERACT does not refuses; a bound e - INTERACT meets resolves."""
    _, arrival = _mine_after_walk(tmp_path, "probe", None)
    e = float(arrival[0])
    resolved, _ = _mine_after_walk(tmp_path, "pays", repr(e - INTERACT))
    assert resolved == ["MINE"]
    short = e - INTERACT + 2.0**-7
    assert short <= e
    resolved, again = _mine_after_walk(tmp_path, "short", repr(short))
    assert float(again[0]) == e
    assert resolved == ["none"]


FLAGSHIP = CONFIGS / "default_curriculum"


def test_work_pays_its_wage_scaled_by_the_mood_multiplier(tmp_path: Path) -> None:
    """With mood under 0.4, WORK's ``let`` multiplier is 0.7 + 0.3 * (mood / 0.4); the wage is
    22.5 of it. The multiplier reads mood before WORK's own 0.1 mood cost lands."""
    pack = _copy(tmp_path, FLAGSHIP)
    edit_meter_variable(pack, "mood", initial_value=0.2)
    edit_meter_variable(pack, "energy", initial_value=1.0)
    env, step = _start(pack, ("worker",), level="L1_full_observability")
    walk_to_affordances(env, step, ("WORK",))
    _settle(env, step)
    money, mood, energy = _meter(env, "money"), _meter(env, "mood"), _meter(env, "energy") - 0.05
    assert bool((mood < 0.4).all()) and bool((energy >= 0.3).all()), (mood, energy)
    step(_actions(env, "INTERACT"))
    assert _resolved(env) == ["WORK"]
    eff = torch.where(mood < 0.4, 0.7 + 0.3 * (mood / 0.4), torch.ones_like(mood))
    assert bool((eff < 1.0).all())
    assert torch.equal(_meter(env, "money"), money + 22.5 * eff)


def test_a_tired_worker_pays_the_full_cost_and_earns_the_scaled_wage(tmp_path: Path) -> None:
    """The multiplier scales WORK's benefit, never its cost. Every rule that writes energy or mood
    is removed, so mood is exactly 0.2 when WORK resolves: the multiplier is 0.85 (WORK requires
    energy >= 0.3, so its energy factor is 1). The wage is 22.5 * 0.85; the costs stay 0.3
    energy and 0.1 mood."""
    pack = _copy(tmp_path, FLAGSHIP)
    _edit(
        pack / "rules.yaml",
        lambda doc: doc["rules"].update(
            rules=[r for r in doc["rules"]["rules"] if not {w["variable_id"] for w in r["writes"]} & {"energy", "mood"}]
        ),
    )
    edit_meter_variable(pack, "mood", initial_value=0.2)
    edit_meter_variable(pack, "energy", initial_value=1.0)
    env, step = _start(pack, ("worker",), level="L1_full_observability")
    walk_to_affordances(env, step, ("WORK",))
    money, mood, energy = _meter(env, "money"), _meter(env, "mood"), _meter(env, "energy")
    assert mood.tolist() == [torch.tensor(0.2).item()] and energy.tolist() == [1.0]
    step(_actions(env, "INTERACT"))
    assert _resolved(env) == ["WORK"]
    eff = 0.7 + 0.3 * (mood / 0.4)
    assert torch.allclose(eff, torch.tensor([0.85]))
    assert torch.equal(_meter(env, "money"), money + 22.5 * eff)
    assert torch.equal(_meter(env, "energy"), energy - 0.3)
    assert torch.equal(_meter(env, "mood"), mood - 0.1)


def test_an_illegal_action_writes_nothing_when_a_caller_ignores_the_mask(tmp_path: Path) -> None:
    """The contract: illegal actions are masked and their writes never run. A caller that
    ignores the mask submits a masked move, an INTERACT off any affordance and a BUY it cannot
    afford; none pays a cost, runs an effect or counts as acted. The WAIT world is the control."""
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.environment.viewer_world import ViewerWorld

    pack = _copy(tmp_path)
    edit_meter_variable(pack, "gold", initial_value=0.0)
    counter = {**_counter_variable("acts")}
    _edit(pack / "variables.yaml", lambda doc: doc["variables"]["declarations"].append(counter))
    count = 'acts + where(acted_movement() or acted("INTERACT") or acted("BUY"), 1.0, 0.0)'
    write = {
        "variable_id": "acts",
        "expression": count,
        "composition": "overwrite",
        "condition": None,
        "clamp": None,
        "phase": None,
        "priority": None,
        "telemetry_label": None,
    }
    append_rules(pack, [{"id": "count_acts", "priority": None, "phase": "after_effects", "condition": None, "writes": [write]}])
    universe = UniverseCompiler().compile(pack, use_cache=False)
    ids = ("moves", "interacts", "buys", "waits")
    env = ViewerWorld.from_universe(
        universe,
        level_name=LEVEL,
        num_agents=len(ids),
        device="cpu",
        world_roster=WorldRosterDeclaration(ids),
        training_seed=7,
        lane_world_ids=ids,
    )
    env.begin_viewer_episode()
    env.positions[:] = torch.tensor([[0, 0], [1, 1], [1, 1], [1, 1]], dtype=env.positions.dtype)
    masks = env.get_action_masks()
    masked_move = next(a.id for a in env.action_space.actions if a.type == "movement" and not bool(masks[0, a.id]))
    chosen = torch.tensor([masked_move, env.action_ids["INTERACT"], env.action_ids["BUY"], env.action_ids["WAIT"]])
    assert masks.gather(1, chosen[:, None]).flatten().tolist() == [False, False, False, True]
    before, start = env.vfs_registry.agent_state().clone(), env.positions.clone()

    env._advance_physics(chosen, ~env.dones, env._physical_reward)

    assert env._action_executor.acted_action.tolist() == [-1, -1, -1, env.action_ids["WAIT"]]
    assert env._action_executor.interacted_slot.tolist() == [-1, -1, -1, -1]
    assert torch.equal(env.positions, start)
    assert env.vfs_registry.get("acts", reader="engine").tolist() == [0.0, 0.0, 0.0, 0.0]
    after = env.vfs_registry.agent_state()
    energy, gold = env.vfs_registry.agent_state_columns["energy"], env.vfs_registry.agent_state_columns["gold"]
    assert torch.equal(after[:, energy], before[:, energy] - TICK)  # the tick drain only, in every world
    assert torch.equal(after[:, gold], before[:, gold])


def _counter_variable(variable_id: str) -> dict[str, Any]:
    return {
        "id": variable_id,
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "semantic_type": "custom",
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": 0.0,
    }
