"""Hand-authored policies for L0_5 and L1. Each reads one observation row and its legal-action mask.

Nothing here touches the simulator. A policy decodes its own meters and the offset to each
affordance from the observation, using the compiled level's static layout (``harness.Static``).
The numbers below are read from ``configs/default_curriculum``: ``rules.yaml`` for what moving,
interacting and each tick cost, ``affordances.yaml`` for what each affordance requires and spends.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from harness import Static

MOVE_ENERGY = 0.02  # rules.yaml move_cost
INTERACT_ENERGY = 0.05  # rules.yaml interact_cost
TICK_ENERGY = 0.01  # rules.yaml energy_drain
CASCADE_ENERGY = 0.007  # upper bound of hunger_tires (0.006) plus low_mood_tires (0.001)
SLACK = 0.005  # float room on a declared requirement

# affordances.yaml: (energy the affordance requires after the INTERACT cost, energy it spends, money it requires)
AFFORDANCES = {
    "SLEEP": (0.0, 0.0, 0.0),
    "EAT": (0.05, 0.05, 5.0),
    "WORK": (0.30, 0.30, 0.0),
    "DOCTOR": (0.10, 0.10, 20.0),
    "COOK": (0.15, 0.15, 3.0),
    "DRINK_WATER": (0.01, 0.01, 0.0),
    "MEDITATE": (0.05, 0.05, 0.0),
    "SHOWER": (0.05, 0.05, 1.0),
    "CLEAN_HOUSE": (0.15, 0.15, 0.0),
    "BRUSH_TEETH": (0.02, 0.02, 0.0),
    "LAUNDRY": (0.10, 0.10, 2.0),
}
WORK_MOOD = 0.1  # affordances.yaml WORK requires mood >= 0.1
MOOD_DRAIN = 0.008  # upper bound per tick: mood_drain (0.004) plus dirt_lowers_mood (0.003), rounded up


def _chebyshev(offset: tuple[int, int]) -> int:
    return max(abs(offset[0]), abs(offset[1]))


class View:
    """One world's observation, decoded with the level's static layout."""

    def __init__(self, static: Static, obs: torch.Tensor) -> None:
        self._static = static
        self._obs = obs.tolist()

    def meter(self, name: str) -> float:
        value = self._obs[self._static.variables[name] + 1]
        return value * self._static.money_scale if name == "money" else value

    def present(self, affordance: str) -> bool:
        return self._obs[self._static.affordances[affordance]] > 0.5

    def offset(self, affordance: str) -> tuple[int, int]:
        """Cells from the agent to the affordance, from the egocentric lanes."""
        start = self._static.affordances[affordance] + 3
        return (
            round(self._obs[start] * self._static.scale[0]),
            round(self._obs[start + 1] * self._static.scale[1]),
        )


class Scripted:
    """Shared movement: one legal step that closes the distance, diagonal first."""

    name = "scripted"

    def __init__(self, static: Static) -> None:
        self.static = static
        self.wait = static.action_names.index("WAIT")
        self.interact = static.action_names.index("INTERACT")
        self.moves = [index for index, delta in enumerate(static.deltas) if delta != (0, 0)]

    def reset(self, worlds: int) -> None:
        self.memory: list[dict[str, bool]] = [{} for _ in range(worlds)]

    def step_toward(self, offset: tuple[int, int], mask: torch.Tensor) -> int:
        best = None
        for action in self.moves:
            if not bool(mask[action]):
                continue
            dx, dy = self.static.deltas[action]
            left = (offset[0] - dx, offset[1] - dy)
            key = (_chebyshev(left), abs(left[0]) + abs(left[1]), action)
            if best is None or key < best[0]:
                best = (key, action)
        return self.wait if best is None else best[1]

    def go(self, view: View, target: str, mask: torch.Tensor, use: bool) -> int:
        offset = view.offset(target)
        if offset != (0, 0):
            return self.step_toward(offset, mask)
        return self.interact if use and bool(mask[self.interact]) else self.wait


class Wait(Scripted):
    name = "wait"

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int:
        return self.wait


@dataclass(frozen=True)
class Needs:
    """Thresholds of the needs policy. ``margin`` is the energy every plan keeps in reserve."""

    margin: float
    health_low: float
    satiation_low: float
    mood_low: float
    hygiene_low: float
    order: str  # "priority": health, then satiation, then mood, then hygiene. "nearest": the closest errand
    idle: str  # "wait": stay put. "bed": walk to the bed and wait there
    needs: tuple[str, ...]  # which needs beyond energy the policy serves
    extended: bool  # also use L1's free affordances (DRINK_WATER, MEDITATE, CLEAN_HOUSE, BRUSH_TEETH) and COOK, SHOWER, LAUNDRY


class NeedsPolicy(Scripted):
    """Go to the affordance that restores a low meter, interact, and sleep before energy runs out.

    Energy comes first: head for the bed when waiting one more step would leave less than the
    reserve on arrival. Any other errand must leave the reserve after the walk there, the
    interaction and the walk back to the bed; otherwise the agent sleeps first.
    """

    def __init__(self, static: Static, name: str, params: Needs) -> None:
        super().__init__(static)
        self.name = name
        self.p = params

    def _affordable(self, view: View, names: tuple[str, ...]) -> list[str]:
        money = view.meter("money")
        return [name for name in names if view.present(name) and money >= AFFORDANCES[name][2]]

    def _nearest(self, view: View, names: list[str]) -> str | None:
        return min(names, key=lambda name: (_chebyshev(view.offset(name)), names.index(name))) if names else None

    def _errands(self, view: View) -> list[str]:
        """One target per low meter, in priority order. WORK stands in when the money is missing."""
        p = self.p
        errands: list[str] = []
        if "health" in p.needs and view.meter("health") < p.health_low:
            errands.append(self._nearest(view, self._affordable(view, ("DOCTOR",))) or "WORK")
        if "satiation" in p.needs and view.meter("satiation") < p.satiation_low:
            options = ("EAT", "COOK", "DRINK_WATER") if p.extended else ("EAT",)
            errands.append(self._nearest(view, self._affordable(view, options)) or "WORK")
        if "mood" in p.needs and view.meter("mood") < p.mood_low:
            options = ("SLEEP", "MEDITATE") if p.extended else ("SLEEP",)
            errands.append(self._nearest(view, self._affordable(view, options)) or "SLEEP")
        if p.extended and "hygiene" in p.needs and view.meter("hygiene") < p.hygiene_low:
            target = self._nearest(view, self._affordable(view, ("SHOWER", "CLEAN_HOUSE", "BRUSH_TEETH", "LAUNDRY")))
            if target is not None:
                errands.append(target)
        return errands

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int:
        view, p = View(self.static, obs), self.p
        energy = view.meter("energy")
        strained = view.meter("satiation") < 0.3 or view.meter("mood") < 0.2
        step = MOVE_ENERGY + TICK_ENERGY + (CASCADE_ENERGY if strained else 0.0)
        bed = view.offset("SLEEP")
        if energy <= step * (_chebyshev(bed) + 1) + p.margin:
            return self.go(view, "SLEEP", mask, use=True)
        errands = self._errands(view)
        if not errands:
            return self.go(view, "SLEEP", mask, use=False) if p.idle == "bed" else self.wait
        target = errands[0] if p.order == "priority" else self._nearest(view, errands)
        assert target is not None
        there = view.offset(target)
        walk = _chebyshev(there)
        if target == "WORK" and view.meter("mood") - MOOD_DRAIN * (walk + 1) < WORK_MOOD + SLACK:
            return self.go(view, "SLEEP", mask, use=True)
        required, spent, _ = AFFORDANCES[target]
        on_arrival = energy - step * walk
        back = _chebyshev((there[0] - bed[0], there[1] - bed[1]))
        after = on_arrival - INTERACT_ENERGY - spent - TICK_ENERGY - step * back
        if on_arrival - INTERACT_ENERGY < required + SLACK or after < p.margin:
            return self.go(view, "SLEEP", mask, use=True)
        return self.go(view, target, mask, use=True)


class BedCamper(Scripted):
    """Walk to the bed and interact on every step: the strategy that reaches the cap on L0_0."""

    name = "bed_camper"

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int:
        return self.go(View(self.static, obs), "SLEEP", mask, use=True)


class SleepOnBed(Scripted):
    """Interact when standing on the bed, otherwise WAIT. Never moves on its own."""

    name = "sleep_on_bed"

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int:
        on_bed = View(self.static, obs).offset("SLEEP") == (0, 0)
        return self.interact if on_bed and bool(mask[self.interact]) else self.wait


class Probe(Scripted):
    """Single departures from WAIT, to place where a useful choice has to happen.

    ``one_move``: one step towards the bed at the start, then WAIT.
    ``walk_to_bed``: walk to the bed at the start, then WAIT; never interact.
    ``sleep_on_arrival``: walk to the bed at the start, interact once on arrival, then WAIT.
    ``one_timed_sleep``: walk to the bed at the start, WAIT there, interact once when energy
    first falls to ``low`` or below, then WAIT.
    """

    def __init__(self, static: Static, kind: str, low: float) -> None:
        super().__init__(static)
        self.name = f"probe_{kind}"
        self.kind = kind
        self.low = low

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int:
        view, memory = View(self.static, obs), self.memory[lane]
        if memory.get("done"):
            return self.wait
        offset = view.offset("SLEEP")
        if offset != (0, 0):
            if self.kind == "one_move":
                memory["done"] = True
            return self.step_toward(offset, mask)
        if self.kind in ("one_move", "walk_to_bed"):
            memory["done"] = True
            return self.wait
        if self.kind == "sleep_on_arrival" or view.meter("energy") <= self.low:
            memory["done"] = True
            return self.interact if bool(mask[self.interact]) else self.wait
        return self.wait


PRIMARY = "priority"
_BASE = Needs(
    margin=0.10,
    health_low=0.5,
    satiation_low=0.4,
    mood_low=0.3,
    hygiene_low=0.4,
    order="priority",
    idle="wait",
    needs=("health", "satiation", "mood"),
    extended=False,
)


def _with(**changes: object) -> Needs:
    return Needs(**{**_BASE.__dict__, **changes})  # type: ignore[arg-type]


VARIANTS: dict[str, Needs] = {
    "priority": _BASE,
    "priority_home": _with(idle="bed"),
    "nearest": _with(order="nearest"),
    "priority_low": _with(health_low=0.3, satiation_low=0.2, mood_low=0.15),
    "priority_high": _with(health_low=0.7, satiation_low=0.6, mood_low=0.5),
    "sleep_only": _with(needs=()),
    "priority_extended": _with(extended=True, needs=("health", "satiation", "mood", "hygiene")),
}
PROBES = ("one_move", "walk_to_bed", "sleep_on_arrival", "one_timed_sleep")
L1_ONLY = ("priority_extended",)


# Added after the held-out run: stand-ins for the study's trained policies under the declared
# evaluation noise. ``eps:<base>:<epsilon>`` wraps a base policy in the evaluator's sampler.
EMULATIONS = ("eps:wait:0.01", "eps:sleep_on_bed:0.01")


def names(level: str) -> list[str]:
    """Every policy the default run covers on a level, baselines first."""
    variants = [name for name in VARIANTS if level.startswith("L1") or name not in L1_ONLY]
    return ["wait", "random", *variants, "bed_camper", *(f"probe_{kind}" for kind in PROBES), *EMULATIONS]


def build(name: str, static: Static) -> Scripted:
    if name == "wait":
        return Wait(static)
    if name == "sleep_on_bed":
        return SleepOnBed(static)
    if name == "bed_camper":
        return BedCamper(static)
    if name.startswith("probe_"):
        return Probe(static, name.removeprefix("probe_"), low=0.13)
    return NeedsPolicy(static, name, VARIANTS[name])
