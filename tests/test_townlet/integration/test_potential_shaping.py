"""Authored potential-based shaping (``kind: potential``): telescoping, gamma binding, entry and successor.

A potential term pays ``gamma * Phi(s') - Phi(s)`` on every transition of a world live on entry,
with ``Phi(s') := 0`` on the transition any terminal ends, a lethal one included, and the
real ``Phi(s')`` on a time-limit truncation, which the learner bootstraps through. ``gamma`` is the
level learner's ``learner.algorithm.gamma``; the drive never names it. Phi(s) is evaluated at
step entry over the committed state and Phi(s') at the reward point, so nothing is stored.

- Telescoping: ``configs/test/drive_recipes`` level ``L1_potential`` (Phi = -distance to EAT) in
  a copy whose episodes end at an authored terminal away from EAT, at a lethal terminal, or at
  the time limit.
- Gamma: the same drive under two learners.
- Entry equals successor and truncation storage: a copy of ``configs/test/terminal_goal`` whose
  Phi reads the registry variable ``progress``, run through the real population loop.
"""

from __future__ import annotations

import random
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from tests.test_townlet.regressions.fixtures.episode_lanes import start_pack_parent, step_named_actions
from townlet.environment.reward_ledger import NonFiniteRewardError
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.rewards import RewardRuntime

RECIPES = Path("configs/test/drive_recipes")
RECIPE_LEVEL = "L1_potential"
GOAL = Path("configs/test/terminal_goal")
GOAL_LEVEL = "L0_goal"


def _edit(path: Path, change: Callable[[dict], None]) -> None:
    body = yaml.safe_load(path.read_text())
    change(body)
    path.write_text(yaml.safe_dump(body, sort_keys=False))


def _copy(source: Path, root: Path) -> Path:
    return shutil.copytree(source, root / source.name, ignore=shutil.ignore_patterns(".compiled"))


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


# -- telescoping ---------------------------------------------------------------------------


def _phi_eat(env) -> torch.Tensor:
    """Phi = -distance to EAT over the env's current state, read independently (manhattan)."""
    return -(env.positions - env.affordance_layout["EAT"]).abs().sum(dim=1).to(torch.float32)


def _recipe_pack(root: Path, ending: str) -> CompiledUniverse:
    pack = _copy(RECIPES, root)
    level = pack / "levels" / RECIPE_LEVEL
    if ending == "lethal":
        # Energy 0.1 depleting 0.02 a tick under its rule; the lethal terminal, authored first with
        # its 0.0 term as a pack writes a lethal bound, ends the world.
        _edit(
            level / "terminals.yaml",
            lambda t: (
                t["terminals"]["conditions"].insert(0, {"id": "energy_lethal_min", "when": "energy <= 0.0"}),
                t["terminals"]["stops"].insert(0, "energy_lethal_min"),
            ),
        )
        _edit(
            level / "drive.yaml",
            lambda d: d["drive"]["extrinsic"].append(
                {
                    "weight": "1.0",
                    "id": "energy_lethal_min_pay",
                    "kind": "terminal",
                    "terminal": "energy_lethal_min",
                    "when": "true",
                    "value": "0.0",
                }
            ),
        )
        edit_meter_variable(pack, "energy", initial_value=0.1)
    return _compile(pack)


def _wander(env, rng: random.Random) -> list[str]:
    """A legal move or WAIT per world; never INTERACT, so `rich` cannot fire."""
    masks = env.get_action_masks()
    names = []
    for world in range(env.num_agents):
        legal = [
            action.name
            for action in env.action_space.actions
            if (action.type == "movement" or action.name == "WAIT") and bool(masks[world, action.id])
        ]
        names.append(rng.choice(legal))
    return names


def _earn(env) -> list[str]:
    """Walk onto WORK, then work: `rich` fires with the world four cells from EAT."""
    moves = {tuple(action.delta): action.name for action in env.action_space.actions if action.type == "movement"}
    names = []
    for world in range(env.num_agents):
        offset = env.affordance_layout["WORK"][world] - env.positions[world]
        dx, dy = offset.sign().tolist()
        names.append("INTERACT" if not (dx or dy) else moves[(dx, 0)] if dx else moves[(0, dy)])
    return names


@pytest.mark.parametrize("ending", ["terminated", "lethal", "truncated"])
def test_shaping_return_telescopes(tmp_path, ending):
    """Per world, sum_t gamma^t S_t over the shaping ledger = gamma^T Phi(s_T) [truncated] - Phi(s_0).

    The authored terminal fires on WORK and the lethal one wherever the world wanders, both with
    Phi(s_T) != 0, so paying the real Phi(s') at an ending, or nothing on a lethal step, moves the
    sum. A truncated episode is cut by the caller at the level's time limit and keeps Phi(s_T)."""
    universe = _recipe_pack(tmp_path, ending)
    level = universe.get_level(RECIPE_LEVEL)
    gamma = level.learner.algorithm.gamma
    horizon = level.settings.episode.time_limit
    lethal_ids = {"energy_lethal_min"}
    terminal_ids = [entry["id"] for entry in level.terminal_program.to_plain()["conditions"]]
    env, step = start_vector_action_episode(universe, level=RECIPE_LEVEL, worlds=("a", "b", "c"))
    rng = random.Random(7)
    phi_start = _phi_eat(env).double()
    discounted = torch.zeros(env.num_agents, dtype=torch.float64)
    transitions = torch.zeros(env.num_agents, dtype=torch.long)
    ended_by: list[str | None] = [None] * env.num_agents
    phi_end = torch.zeros(env.num_agents, dtype=torch.float64)
    for _ in range(horizon):
        if bool(env.dones.all()):
            break
        active = ~env.dones.clone()
        names = _earn(env) if ending == "terminated" else _wander(env, rng)
        result = step(torch.tensor([env.action_ids[name] for name in names]))
        shaping = result.info["reward_components"]["shaping"]
        assert shaping.dtype == torch.float64
        discount = torch.tensor(gamma, dtype=torch.float64) ** transitions.double()
        discounted += torch.where(active, discount * shaping, torch.zeros_like(shaping))
        transitions += active.long()
        phi_end = torch.where(active, _phi_eat(env).double(), phi_end)
        for world in torch.nonzero(active & (result.info["terminal"] >= 0)).flatten().tolist():
            ended_by[world] = terminal_ids[int(result.info["terminal"][world])]
    if ending == "truncated":
        assert ended_by == [None] * env.num_agents and (transitions == horizon).all()
        assert (phi_end != 0.0).all(), "a truncation at EAT would leave the bootstrap term untested"
        truncated = torch.ones(env.num_agents, dtype=torch.float64)
    else:
        expected_ids = lethal_ids if ending == "lethal" else {"rich"}
        assert all(name in expected_ids for name in ended_by), ended_by
        assert (transitions < horizon).all()
        truncated = torch.zeros(env.num_agents, dtype=torch.float64)
    assert (phi_start != 0.0).all()
    expected = (torch.tensor(gamma, dtype=torch.float64) ** transitions.double()) * phi_end * truncated - phi_start
    for world in range(env.num_agents):
        assert discounted[world].item() == pytest.approx(expected[world].item(), rel=1e-5), (ending, world, ended_by[world])


# -- gamma is bound, not literal -----------------------------------------------------------


def test_shaping_follows_the_level_learner_gamma(tmp_path):
    """The same drive under learners discounting by 0.9 and 0.5: each pays gamma * Phi(s') - Phi(s)
    with its own gamma, so the two differ by exactly (0.9 - 0.5) * Phi(s') on every live step."""
    universes = {}
    for gamma in (0.9, 0.5):
        pack = _copy(RECIPES, tmp_path / str(gamma))
        _edit(pack / "levels" / RECIPE_LEVEL / "learner.yaml", lambda learner, g=gamma: learner["learner"]["algorithm"].update(gamma=g))
        universes[gamma] = _compile(pack)
    runs = {}
    for gamma, universe in universes.items():
        env, step = start_vector_action_episode(universe, level=RECIPE_LEVEL, worlds=("a", "b"))
        rng = random.Random(11)
        trace = []
        for _ in range(12):
            entry = _phi_eat(env)
            result = step(torch.tensor([env.action_ids[name] for name in _wander(env, rng)]))
            assert (result.info["terminal"] < 0).all()
            trace.append((entry, _phi_eat(env), result.info["reward_components"]["shaping"]))
        runs[gamma] = trace
    moved = 0
    for (entry_a, successor_a, paid_a), (entry_b, successor_b, paid_b) in zip(runs[0.9], runs[0.5], strict=True):
        assert torch.equal(entry_a, entry_b) and torch.equal(successor_a, successor_b)  # the same trajectory
        assert torch.equal(paid_a, (0.9 * successor_a - entry_a).double())
        assert torch.equal(paid_b, (0.5 * successor_b - entry_b).double())
        assert torch.allclose(paid_a - paid_b, (0.4 * successor_a).double(), rtol=0.0, atol=1e-6)
        moved += int((successor_a != 0.0).sum())
    assert moved > 0
    for gamma, universe in universes.items():
        program = universe.get_level(RECIPE_LEVEL).reward_program
        assert program.gamma == gamma and program.to_plain()["gamma"] == gamma


# -- the real population loop --------------------------------------------------------------
# terminal_goal with Phi = fuel + 0.5 * progress (``progress`` is a registry variable that
# ADVANCE raises; fuel depletes 1 a tick from 4). The episode is three ticks; the lethal terminal
# ``fuel_lethal_min`` ends a world at fuel 0 and EMPTY drains it, so a world can end at the goal
# (ADVANCE x3), at the lethal bound (EMPTY) or at the time limit. The drive pays the goal, the
# lethal terminal's 0.0 and Phi, nothing else.

PHI = "fuel + 0.5 * progress"


def _goal_pack(root: Path, phi: str = PHI) -> Path:
    pack = _copy(GOAL, root / "source")
    level = pack / "levels" / GOAL_LEVEL
    _edit(
        level / "drive.yaml",
        lambda drive: drive["drive"].update(
            extrinsic=[term for term in drive["drive"]["extrinsic"] if term.get("terminal") == "goal"]
            + [
                {
                    "weight": "1.0",
                    "id": "fuel_lethal_min_pay",
                    "kind": "terminal",
                    "terminal": "fuel_lethal_min",
                    "when": "true",
                    "value": "0.0",
                }
            ],
            shaping=[{"id": "phi", "kind": "potential", "value": phi}],
        ),
    )
    lethal = {"id": "fuel_lethal_min", "when": "fuel <= 0.0"}
    _edit(
        level / "terminals.yaml",
        lambda terminals: terminals["terminals"].update(
            conditions=[lethal, terminals["terminals"]["conditions"][0]], stops=["fuel_lethal_min", "goal"]
        ),
    )
    _edit(level / "level.yaml", lambda settings: settings["level"]["episode"].update(time_limit=3))
    _edit(level / "level.yaml", lambda settings: settings["level"]["enabled_actions"]["custom"].append("EMPTY"))
    empty = {
        "name": "EMPTY",
        "when": "true",
        "description": "Drain the fuel: the lethal bound ends the world",
        "writes": [
            {
                "variable_id": "fuel",
                "expression": "0.0",
                "condition": None,
                "composition": "overwrite",
                "phase": "after_interactions",
                "priority": 0,
                "clamp": None,
                "telemetry_label": "empty",
            }
        ],
        "source_affordance": None,
        "commands": [],
    }
    _edit(pack / "actions.yaml", lambda actions: actions["actions"]["custom_actions"].append(empty))
    return pack


def _phi_goal(env) -> torch.Tensor:
    """Phi over the env's current state, read independently, with the evaluator's float32 operations."""
    fuel = env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["fuel"]].clone()
    progress = env.vfs_registry.get("progress", reader="engine").clone()
    return fuel + torch.tensor(0.5).reshape(1) * progress


class _PhiSpy:
    """Every evaluation of the potential's value, in order: the entry at ``begin_step``, then the
    successor inside ``apply``. Both go through ``RewardRuntime._evaluate`` with the term's site."""

    def __init__(self, monkeypatch) -> None:
        self.values: list[torch.Tensor] = []
        evaluate = RewardRuntime._evaluate
        spy = self

        def recording(self, context, evaluator, expr, *, site, term, live, draws):
            value = evaluate(self, context, evaluator, expr, site=site, term=term, live=live, draws=draws)
            if site == "drive:phi:value":
                spy.values.append(value.clone())
            return value

        monkeypatch.setattr(RewardRuntime, "_evaluate", recording)

    def take(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(self.values) == 2, len(self.values)
        entry, successor = self.values
        self.values = []
        return entry, successor


# Per episode, each world's actions per tick. Episode 0: world 0 reaches the goal on tick 3,
# world 1 is truncated. Episode 1: world 0 hits the lethal bound on tick 1, world 1 is truncated.
# Episode 2: world 0 is truncated, world 1 hits the lethal bound on tick 2.
EPISODES = [
    [("ADVANCE", "WAIT"), ("ADVANCE", "ADVANCE"), ("ADVANCE", "WAIT")],
    [("EMPTY", "ADVANCE"), ("WAIT", "WAIT"), ("WAIT", "ADVANCE")],
    [("WAIT", "ADVANCE"), ("ADVANCE", "EMPTY"), ("ADVANCE", "WAIT")],
]


def test_entry_potential_equals_the_previous_successor_under_the_population_loop(tmp_path, monkeypatch):
    """Within an episode Phi_entry(t+1) == Phi_successor(t) bitwise per live world: nothing writes
    the state Phi reads between a step's reward point and the next step's entry. Across a reset it
    does not hold, and must not: the next entry is Phi of the reset state."""
    spy = _PhiSpy(monkeypatch)
    parent = start_pack_parent(_goal_pack(tmp_path), tmp_path / "run", GOAL_LEVEL, ("zero", "one"))
    env = parent.env
    gamma = env.level.reward_program.gamma
    assert gamma == env.level.learner.algorithm.gamma
    endings: list[list[str]] = []
    within = boundaries = 0
    previous: tuple[torch.Tensor, torch.Tensor] | None = None  # (successor, active) of the last step
    for episode, schedule in enumerate(EPISODES):
        if episode:
            parent.complete()
            parent.enter(episode)
        reset_phi = _phi_goal(env)
        ended = ["truncated", "truncated"]
        for tick, actions in enumerate(schedule):
            active = ~env.dones.clone()
            state = step_named_actions(parent, actions)
            entry, successor = spy.take()
            if tick == 0:
                # A reset: the entry is Phi of the reset state, not the last successor.
                assert torch.equal(entry, reset_phi)
                if previous is not None:
                    assert (entry != previous[0]).all()
                    boundaries += 1
            else:
                assert previous is not None
                rows = active & previous[1]
                assert rows.any()
                assert torch.equal(entry[rows], previous[0][rows]), (episode, tick)
                within += int(rows.sum())
            winners = state.info["terminal"]
            for world in torch.nonzero(active & (winners >= 0)).flatten().tolist():
                ended[world] = env.level.terminal_program.to_plain()["conditions"][int(winners[world])]["id"]
            paid = state.info["reward_components"]["shaping"]
            expected = torch.where(active, gamma * torch.where(winners >= 0, 0.0, successor) - entry, 0.0)
            assert torch.equal(paid, expected.double())
            previous = (successor, active)
        endings.append(ended)
    assert endings == [["goal", "truncated"], ["fuel_lethal_min", "truncated"], ["truncated", "fuel_lethal_min"]]
    assert boundaries == 2 and within > 0


def test_a_truncated_transition_is_stored_live_with_the_real_successor_potential(tmp_path, monkeypatch):
    """At the time limit the last transition enters replay with done = False and pays
    gamma * Phi(s') - Phi(s) with the real Phi(s'), which the learner's bootstrap continues.
    The goal transition on the same tick is stored done and pays -Phi(s)."""
    spy = _PhiSpy(monkeypatch)
    parent = start_pack_parent(_goal_pack(tmp_path), tmp_path / "run", GOAL_LEVEL, ("zero", "one"))
    env, population = parent.env, parent.population
    gamma = env.level.reward_program.gamma
    for actions in EPISODES[0]:
        step_named_actions(parent, actions)
        entry, successor = spy.take()
    assert torch.equal(successor, _phi_goal(env))
    replay = population.replay_buffer
    parent.complete()  # the runner's cap flush; replay done is unchanged
    assert len(replay) == 6  # three ticks, both worlds live on each
    goal_row, cut_row = 4, 5  # the last tick's pushes, in world order
    assert bool(replay.dones[goal_row]) and not bool(replay.dones[cut_row])
    phi_cut = successor[1]
    assert phi_cut.item() == 1.5  # fuel 1, progress 1: Phi(s_T) is not 0
    assert replay.rewards[cut_row] == gamma * phi_cut - entry[1]
    assert replay.rewards[cut_row] != -entry[1]  # what a terminal would pay
    fuel = env.vfs_registry.agent_state()[0, env.vfs_registry.agent_state_columns["fuel"]]
    assert replay.rewards[goal_row] == (1.0 + 0.25 * fuel) + (-entry[0])


# -- Phi(s') := 0 is never evaluated -------------------------------------------------------
# Phi = log(fuel) is outside its domain exactly where the lethal fuel bound fires: the
# terminal state's Phi is defined as 0, so a world that dies at fuel 0 must not raise.


def test_a_potential_undefined_at_the_terminal_state_pays_minus_its_entry(tmp_path):
    """World 0 drains its fuel and dies (log(0) is undefined there, Phi(s') := 0), world 1 lives:
    the step succeeds, world 0 pays -Phi(s) and world 1 gamma * Phi(s') - Phi(s)."""
    parent = start_pack_parent(_goal_pack(tmp_path, phi="log(fuel)"), tmp_path / "run", GOAL_LEVEL, ("zero", "one"))
    env = parent.env
    gamma = env.level.reward_program.gamma
    fuel = env.vfs_registry.agent_state_columns["fuel"]
    entry = torch.log(env.vfs_registry.agent_state()[:, fuel].clone())
    assert torch.isfinite(entry).all()
    state = step_named_actions(parent, ("EMPTY", "ADVANCE"))
    winners = state.info["terminal"]
    assert int(winners[0]) >= 0 and env.level.terminal_program.to_plain()["conditions"][int(winners[0])]["id"] == "fuel_lethal_min"
    assert int(winners[1]) < 0
    assert env.vfs_registry.agent_state()[0, fuel].item() == 0.0
    successor = torch.log(env.vfs_registry.agent_state()[1, fuel])
    paid = state.info["reward_components"]["shaping"]
    assert torch.equal(paid[0], (-entry[0]).double())
    assert torch.equal(paid[1], (gamma * successor - entry[1]).double())
    # The dead world is inactive on the next entry: its Phi(s) is not evaluated either.
    step_named_actions(parent, ("WAIT", "WAIT"))


def test_a_live_potential_outside_its_domain_still_raises_naming_the_term(tmp_path):
    """Phi = log(fuel - 3.5) is defined at entry (fuel 4) and undefined after one tick of
    depletion (fuel 3). World 0 terminates on that tick and is not read; world 1 is live and raises."""
    parent = start_pack_parent(_goal_pack(tmp_path, phi="log(fuel - 3.5)"), tmp_path / "run", GOAL_LEVEL, ("zero", "one"))
    with pytest.raises(NonFiniteRewardError, match="drive term 'phi' lane 1: drive:phi:value is outside its domain"):
        step_named_actions(parent, ("EMPTY", "WAIT"))


@pytest.mark.parametrize("delivery,warning", [("combined", False), ("clamp(combined, -0.1, 0.1)", True)])
def test_potential_delivery_warning_reaches_compile_cache_and_trainer(tmp_path, capsys, caplog, delivery, warning):
    from townlet.demo.runner import DemoRunner
    from townlet.universe.__main__ import main

    pack = _goal_pack(tmp_path)
    _edit(pack / "levels" / GOAL_LEVEL / "drive.yaml", lambda doc: doc["drive"].update(delivery=delivery))
    for _ in range(2):
        assert main(["compile", str(pack)]) == 0
        output = capsys.readouterr()
        lines = [line for line in (output.out + output.err).splitlines() if "POTENTIAL-DELIVERY" in line]
        assert bool(lines) is warning
        if warning:
            assert "drive.yaml" in lines[0] and GOAL_LEVEL in lines[0] and delivery in lines[0] and "optimal policy" in lines[0]
    caplog.clear()
    with DemoRunner(pack, tmp_path / "train.db", tmp_path / "ckpt", level_name=GOAL_LEVEL, max_episodes=1) as runner:
        runner.run()
    assert ("POTENTIAL-DELIVERY" in caplog.text) is warning
