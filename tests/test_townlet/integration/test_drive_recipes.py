"""Every recipe in ``docs/config-schemas/drive.md`` compiles, runs, and pays exactly when its condition holds.

``configs/test/drive_recipes`` authors each recipe as one term. Two worlds follow fixed plans:
``main`` sleeps (a three-tick interaction), waits, sleeps again, eats across a timing window and
works across a window that wraps past midnight; ``earner`` works until its money ends the episode
on the authored ``rich`` terminal. After every step each term is evaluated alone on the step's own
successor, terminal winners and liveness, and compared with an independent Python reading of the
recipe. The streak, diversity and timing oracles follow the engine tracking the recipes replace
(``vectorized_env.py:1897-1912`` and ``action_executor.py:180-191`` at ``3e3872dd790``): a streak
extends on a successful tick with the same affordance and breaks on any other tick of a live world.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import meter_columns
from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/test/drive_recipes")
LEVEL = "L0_recipes"
WORLDS = ("main", "earner", "sampler")
STEPS = 52
MONEY_MAX = 100.0


@dataclass(frozen=True)
class Tick:
    """One world's view of one transition, read from the environment after the step."""

    k: int  # the transition from instant k to k + 1
    live: bool  # active on entry
    fired: str | None  # the terminal this transition won
    energy: float
    health: float
    money: float
    distance_eat: float
    interacted: str | None
    completed: str | None
    streak: int  # SLEEP streak under the cited tracking semantics
    seen: frozenset[str]
    paid: dict[str, float]  # each term evaluated alone
    extrinsic: float
    shaping: float
    intrinsic_weight: float

    @property
    def stepping(self) -> bool:
        return self.live and self.fired is None


def _money(t: Tick) -> float:
    return t.money / MONEY_MAX


def _always(t: Tick) -> bool:
    return True


def _modifier(t: Tick) -> float:
    return 1.0 if t.energy >= 0.6 else 0.5 if t.energy >= 0.3 else 0.1


# term id -> (condition, value). Step terms pay where the world steps and the condition holds;
# terminal terms pay on the transition `rich` wins, where the condition holds.
STEP: dict[str, tuple[Callable[[Tick], bool], Callable[[Tick], float]]] = {
    "multiplicative": (_always, lambda t: t.energy * t.health),
    "constant_base": (_always, lambda t: 0.5 + 0.25 * (t.energy - 0.5) + 0.1 * _money(t) + 0.2 * (0.5 * _money(t))),
    "additive_unweighted": (_always, lambda t: 0.1 + t.energy + t.health),
    "weighted_sum": (_always, lambda t: 0.1 + 0.3 * t.energy + 0.7 * _money(t)),
    "polynomial": (_always, lambda t: 0.1 + 0.5 * max(t.energy, 0.0) ** 2),
    "threshold_based": (_always, lambda t: 0.1 + (1.0 if t.energy >= 0.5 else 0.0)),
    "aggregation": (_always, lambda t: 0.1 + min(t.energy, t.health, _money(t))),
    "vfs_variable": (_always, lambda t: 0.5 * _money(t)),
    "vfs_variable_bool": (_always, lambda t: 1.0 if t.energy >= 0.5 else 0.0),
    "modified": (_always, lambda t: (0.1 + t.health) * _modifier(t)),
    "approach_eat": (_always, lambda t: min(max(0.5 * (1.0 - t.distance_eat / 4.0), 0.0), 0.5)),
    "completed_sleep": (lambda t: t.completed == "SLEEP", lambda t: 0.3),
    "efficiency": (lambda t: t.energy >= 0.7, lambda t: 0.2),
    "state_achievement": (lambda t: t.energy >= 0.5 and t.health >= 0.5, lambda t: 0.2),
    "vfs_variable_shaping": (_always, lambda t: 0.5 * (0.5 * _money(t))),
    "economic_efficiency": (lambda t: _money(t) >= 0.13, lambda t: 0.1),
    "balance": (lambda t: max(t.energy, t.health) - min(t.energy, t.health) <= 0.1, lambda t: 0.1),
    "crisis_avoidance": (lambda t: t.energy > 0.4, lambda t: 0.05),
    "sleep_streak_bonus": (lambda t: t.streak >= 2, lambda t: 0.25),
    "diversity": (lambda t: len(t.seen) >= 2, lambda t: 0.15),
    # The hour the action was taken in is k: the episode's first instant is tick 0.
    "timing_eat": (lambda t: t.interacted == "EAT" and 20 <= t.k % 24 <= 21, lambda t: 0.2 * 1.5),
    "timing_sleep": (lambda t: t.interacted == "SLEEP" and 8 <= t.k % 24 <= 9, lambda t: 0.2),
    "timing_work": (lambda t: t.interacted == "WORK" and (t.k % 24 >= 23 or t.k % 24 <= 4), lambda t: 0.2 * 2.0),
}
TERMINAL: dict[str, tuple[Callable[[Tick], bool], Callable[[Tick], float]]] = {
    "rich_reward": (_always, lambda t: 1.0 + 0.1 * t.money),
    "rich_and_rested": (lambda t: t.energy >= 0.5, lambda t: 0.5),
}
EXTRINSIC = (*list(STEP)[:10], *TERMINAL)
UNCONDITIONAL = {term_id for term_id, (condition, _) in STEP.items() if condition is _always}

# Each world's plan: ("walk", AFFORDANCE) moves one cell per tick onto it; ("do", ACTION, n)
# takes the action n times; ("until", k) waits until transition k.
PLANS = {
    "main": [
        ("walk", "SLEEP"),
        ("until", 8),
        ("do", "INTERACT", 4),  # streak 1..4; the first three-tick sleep completes
        ("do", "WAIT", 1),  # breaks the streak
        ("do", "INTERACT", 2),  # streak 1, 2
        ("walk", "EAT"),  # moving breaks it
        ("do", "INTERACT", 7),  # k = 17..23: the 20-21 window pays twice
        ("walk", "WORK"),  # k = 24..27
        ("do", "INTERACT", 2),  # k = 28, 29: hours 4 (in the wrapped window) and 5 (out)
        ("until", 46),
        ("do", "INTERACT", 3),  # k = 46, 47, 48: hours 22 (out), 23 and 0 (in)
    ],
    "earner": [("walk", "WORK"), ("do", "INTERACT", 6)],  # money 10 -> 16 ends the episode on `rich`
    # Eats once, then takes one tick of the three-tick SLEEP: its second affordance never completes.
    "sampler": [("walk", "EAT"), ("do", "INTERACT", 1), ("walk", "SLEEP"), ("do", "INTERACT", 1)],
}


def _plan(env, world: int, plan: list[tuple]) -> Iterator[str]:
    moves = {tuple(action.delta): action.name for action in env.action_space.actions if action.type == "movement"}
    k = 0
    for step in plan:
        if step[0] == "walk":
            target = env.affordance_layout[step[1]][world]
            while not torch.equal(env.positions[world], target):
                dx, dy = (target - env.positions[world]).sign().tolist()
                yield moves[(dx, 0)] if dx else moves[(0, dy)]
                k += 1
        elif step[0] == "until":
            assert k <= step[1], f"world {world} reaches transition {step[1]} late, at {k}"
            for _ in range(step[1] - k):
                yield "WAIT"
                k += 1
        else:
            for _ in range(step[2]):
                yield step[1]
                k += 1
    while True:
        yield "WAIT"


@pytest.fixture(scope="module")
def trace() -> dict[str, list[Tick]]:
    universe = UniverseCompiler().compile(PACK, use_cache=False)
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=WORLDS)
    program = env.level.reward_program
    assert {term.id for term in program.terms} == set(STEP) | set(TERMINAL)
    alone = {
        term.id: replace(program, terms=(term,), intrinsic="none", base_weight=None, weight=None).bind(
            worlds=len(WORLDS), device=env.device
        )
        for term in program.terms
    }
    calculator = env._reward_calculator
    executor = env._action_executor
    slots = {slot: name for name, slot in env.affordance_slots.items()}
    terminals = [entry.id for entry in env.level.terminal_program.entries]
    column = meter_columns(env)
    plans = [_plan(env, world, PLANS[name]) for world, name in enumerate(WORLDS)]
    # The cited tracking: the last successful affordance, its streak, and the affordances seen.
    last: list[str | None] = [None] * len(WORLDS)
    streak = [0] * len(WORLDS)
    seen: list[set[str]] = [set() for _ in WORLDS]
    zero = torch.zeros(len(WORLDS), dtype=torch.float32)
    traces: dict[str, list[Tick]] = {name: [] for name in WORLDS}
    for k in range(STEPS):
        names = [next(plan) for plan in plans]
        positions = env.positions.clone()
        result = step(torch.tensor([env.action_ids[name] for name in names]))
        live = calculator._active.clone()
        paid = {}
        for term_id, runtime in alone.items():
            single = runtime.apply(
                calculator._context(runtime.reads, positions=runtime.uses_positions, interactions=True),
                draws=env._vfs_draws,
                winner=env._terminal_winner,
                active=live,
                phi_entry=None,
                intrinsic_raw=zero,
                runtime_intrinsic_scale=zero,
            )
            paid[term_id] = single.delivered
        components = result.info["reward_components"]
        for world, name in enumerate(WORLDS):
            interacted = slots.get(int(executor.interacted_slot[world]))
            completed = slots.get(int(executor.completed_slot[world]))
            if bool(live[world]):
                # The scenario is what the plan says: every INTERACT on an affordance succeeds.
                at = [a for a in env.affordance_slots if torch.equal(positions[world], env.affordance_layout[a][world])]
                assert interacted == (at[0] if names[world] == "INTERACT" and at else None), (k, name)
                if interacted is None:
                    streak[world], last[world] = 0, None
                else:
                    streak[world] = streak[world] + 1 if last[world] == interacted else 1
                    last[world] = interacted
                    seen[world].add(interacted)
            winner = int(env._terminal_winner[world])
            traces[name].append(
                Tick(
                    k=k,
                    live=bool(live[world]),
                    fired=terminals[winner] if winner >= 0 else None,
                    energy=float(env.vfs_registry.agent_state()[world, column["energy"]]),
                    health=float(env.vfs_registry.agent_state()[world, column["health"]]),
                    money=float(env.vfs_registry.agent_state()[world, column["money"]]),
                    distance_eat=float((env.positions[world] - env.affordance_layout["EAT"][world]).abs().sum()),
                    interacted=interacted,
                    completed=completed,
                    streak=streak[world] if last[world] == "SLEEP" else 0,
                    seen=frozenset(seen[world]),
                    paid={term_id: float(value[world]) for term_id, value in paid.items()},
                    extrinsic=float(components["extrinsic"][world]),
                    shaping=float(components["shaping"][world]),
                    intrinsic_weight=float(env.intrinsic_weights[world]),
                )
            )
    return traces


def _ticks(trace: dict[str, list[Tick]]) -> list[Tick]:
    return [tick for ticks in trace.values() for tick in ticks]


@pytest.mark.parametrize("term_id", [*STEP, *TERMINAL])
def test_term_pays_exactly_when_its_condition_holds(trace, term_id):
    condition, value = STEP.get(term_id) or TERMINAL[term_id]
    paying = (lambda t: t.stepping) if term_id in STEP else (lambda t: t.live and t.fired == "rich")
    held = 0
    for tick in _ticks(trace):
        paid = tick.paid[term_id]
        if paying(tick) and condition(tick):
            held += 1
            assert paid == pytest.approx(value(tick), rel=1e-5, abs=1e-6), (term_id, tick.k)
        else:
            assert paid == 0.0, (term_id, tick.k, paid)
    assert held > 0, f"{term_id} never pays in the scenario"


def test_gated_terms_are_exercised_both_ways(trace):
    """Each conditional recipe meets its condition on some live step and misses it on another."""
    stepping = [tick for tick in _ticks(trace) if tick.stepping]
    for term_id, (condition, _) in STEP.items():
        if term_id not in UNCONDITIONAL:
            assert {condition(tick) for tick in stepping} == {True, False}, term_id
    # The value recipes with a threshold inside them cross it too.
    assert {tick.energy >= 0.5 for tick in stepping} == {True, False}
    assert len({_modifier(tick) for tick in stepping}) == 3


def test_streak_extends_on_same_affordance_and_breaks_on_any_other_tick(trace):
    main = trace["main"]
    streaks = [tick.streak for tick in main[8:17]]
    # four SLEEP ticks, a WAIT, two SLEEP ticks, then the moves toward EAT
    assert streaks == [1, 2, 3, 4, 0, 1, 2, 0, 0]
    assert [tick.paid["sleep_streak_bonus"] for tick in main[8:17]] == [0.0, 0.25, 0.25, 0.25, 0.0, 0.0, 0.25, 0.0, 0.0]
    # a multi-tick interaction: every progress tick extends the streak; only the third completes
    assert [tick.completed for tick in main[8:11]] == [None, None, "SLEEP"]


def test_interaction_recipes_count_progress_ticks(trace):
    """Diversity and timing read interacted(): an uncompleted SLEEP progress tick counts."""
    sampler = [tick for tick in trace["sampler"] if tick.interacted == "SLEEP"]
    assert len(sampler) == 1 and sampler[0].completed is None
    assert sampler[0].paid["diversity"] == pytest.approx(0.15)
    assert [tick.paid["diversity"] for tick in trace["sampler"][: sampler[0].k]] == [0.0] * sampler[0].k
    main = trace["main"]
    assert [(tick.interacted, tick.completed) for tick in main[8:10]] == [("SLEEP", None), ("SLEEP", None)]
    assert [tick.paid["timing_sleep"] for tick in main[8:10]] == pytest.approx([0.2, 0.2])


def test_ledgers_are_the_sum_of_their_terms(trace):
    for tick in _ticks(trace):
        extrinsic = sum(tick.paid[term_id] for term_id in EXTRINSIC)
        shaping = sum(tick.paid[term_id] for term_id in tick.paid if term_id not in EXTRINSIC)
        assert tick.extrinsic == pytest.approx(extrinsic, rel=1e-5, abs=1e-5), tick.k
        assert tick.shaping == pytest.approx(shaping, rel=1e-5, abs=1e-5), tick.k


def test_intrinsic_weight_is_the_modifier_recipe(trace):
    weights = set()
    for tick in _ticks(trace):
        if tick.stepping:
            assert tick.intrinsic_weight == pytest.approx(_modifier(tick)), tick.k
            weights.add(_modifier(tick))
    assert weights == {1.0, 0.5, 0.1}


def test_the_terminal_ends_only_the_earner(trace):
    fired = [(name, tick.k) for name, ticks in trace.items() for tick in ticks if tick.fired]
    assert [name for name, _ in fired] == ["earner"]
    k = fired[0][1]
    assert all(not tick.live for tick in trace["earner"][k + 1 :])
    assert all(tick.live and tick.fired is None for tick in trace["main"])


# -- the potential recipe ------------------------------------------------------------------
# ``levels/L1_potential`` authors one potential, Phi = -distance_to_affordance("EAT"), and pays
# the `rich` terminal 1.0. It is its own level so that L0_recipes' ledgers do not move. ``main``
# walks between the affordances and never ends; ``earner`` works until `rich` ends it at WORK,
# four cells from EAT, so Phi(s) there is not 0.

POTENTIAL_LEVEL = "L1_potential"
POTENTIAL_PLANS = {
    "main": [("walk", "SLEEP"), ("walk", "EAT"), ("do", "WAIT", 2), ("walk", "WORK"), ("do", "WAIT", 1), ("walk", "SLEEP")],
    "earner": [("walk", "WORK"), ("do", "INTERACT", 6)],
}


def _phi_eat(env) -> torch.Tensor:
    """Phi over the env's current state, read independently: minus the manhattan distance to EAT."""
    return -(env.positions - env.affordance_layout["EAT"]).abs().sum(dim=1).to(torch.float32)


def test_potential_recipe_pays_gamma_phi_successor_minus_phi_entry():
    universe = UniverseCompiler().compile(PACK, use_cache=False)
    level = universe.get_level(POTENTIAL_LEVEL)
    gamma = level.reward_program.gamma
    assert gamma == level.learner.algorithm.gamma == 0.99
    assert [(term.id, term.kind) for term in level.reward_program.terms] == [("rich_reward", "terminal"), ("toward_eat", "potential")]
    worlds = tuple(POTENTIAL_PLANS)
    env, step = start_vector_action_episode(universe, level=POTENTIAL_LEVEL, worlds=worlds)
    plans = [_plan(env, world, POTENTIAL_PLANS[name]) for world, name in enumerate(worlds)]
    paid_steps = paid_endings = 0
    for k in range(24):
        active = ~env.dones.clone()
        entry = _phi_eat(env)
        result = step(torch.tensor([env.action_ids[next(plan)] for plan in plans]))
        ended = result.info["terminal"] >= 0
        successor = torch.where(ended, torch.zeros_like(entry), _phi_eat(env))
        expected = torch.where(active, gamma * successor - entry, torch.zeros_like(entry))
        shaping = result.info["reward_components"]["shaping"]
        assert torch.equal(shaping, expected.double()), (k, shaping, expected)
        assert result.info["reward_components"]["extrinsic"].tolist() == torch.where(active & ended, 1.0, 0.0).tolist(), k
        paid_steps += int((active & ~ended & (shaping != 0.0)).sum())
        paid_endings += int((active & ended).sum())
        if bool((active & ended).any()):
            # The ending transition pays -Phi(s): the earner stands on WORK, four cells from EAT.
            assert shaping[1].item() == 4.0 and entry[1].item() == -4.0
    assert paid_steps > 0 and paid_endings == 1
    assert not bool(env.dones[0]) and bool(env.dones[1])


def test_rising_edge_pays_once_while_the_underlying_event_persists(tmp_path):
    import shutil

    import yaml

    from tests.test_townlet.helpers.manual_episode import start_named_action_episode

    pack = shutil.copytree(
        Path("openspec/recovery/examples/transaction-alerts"), tmp_path / "stream", ignore=shutil.ignore_patterns(".compiled")
    )
    world = pack / "world.yaml"
    content = yaml.safe_load(world.read_text())
    content["terminals"] = {"conditions": [{"id": "tired", "when": "fatigue > 0.0"}], "stops": []}
    world.write_text(yaml.safe_dump(content, sort_keys=False))
    learning = pack / "learning.yaml"
    declarations = yaml.safe_load(learning.read_text())
    declarations["drive"]["extrinsic"] = [
        {"id": name, "kind": "step", "when": predicate, "eligibility": "live", "weight": "1.0", "value": value}
        for name, predicate, value in (("onset", "rose.tired", "3.0"), ("current", "event.tired", "1.0"))
    ]
    learning.write_text(yaml.safe_dump(declarations, sort_keys=False))
    compiled = UniverseCompiler().compile(pack, write_cache=False)
    _, step = start_named_action_episode(compiled, level="L0", worlds=("reader",))
    trace = [step(action) for action in ("ALERT", "ALERT", "SILENT", "SILENT", "ALERT")]
    assert [row.rewards.item() for row in trace] == [4.0, 1.0, 1.0, 0.0, 4.0]
    assert all(not row.dones.any() for row in trace)
