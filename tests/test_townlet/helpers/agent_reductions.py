"""Fixture pack R for the agent reductions, and its world-0 differential harness.

Pack R (built into a directory by ``build``): a 5x5 grid with two deployed affordances; agent
variables ``energy`` (bounded float), ``flag`` (bool) and ``ended`` (bool, the lane's terminal,
so ``energy`` never freezes at a floor), changed by the agent's actions. The int argument is the
expression ``where(flag, 1, 0)``.

Each of the six reductions is used at three sites, over a float or bool argument and (the numeric
four) over the int argument:

- (i) a global expression variable ``g_<f>`` / ``gi_<f>`` (``lifetime: episode``, unexposed);
- (ii) a global-target rule writing ``r_<f>`` / ``ri_<f>``;
- (iii) an affordance-target rule writing ``a_<f>`` / ``ai_<f>`` (a bool wrapped in ``where(…, 1.0, 0.0)``).

Each rule has a twin: an agent-target rule in the same phase, with the same (null) condition and the
same initial value, writing the bare argument (``t_<f>``, ``ti_<f>``; ``ta_<f>`` for the wrapped bool).
Three admitted forms (``h_*``) sit beside agent expression twins (``th_*``). Every reduction output is
a sink: nothing that changes an action, a legality mask or ``energy``/``flag``/``ended`` reads it.

``run`` plays a fixed script (worlds 1..N-1 identical in both runs, world 0 different) and records,
after reset and after every step, every registry variable, the observations, rewards and dones.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import yaml

from tests.test_townlet.helpers.group_declarations import group, group_document, write_roster
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.determinism import seed_all

BASE = Path(__file__).resolve().parents[3] / "configs" / "test" / "items_smoke"
LEVEL = "L0_r"
N = 4
STEPS = 45
INT_ARG = "where(flag, 1, 0)"
RULE_PHASE = "after_effects"

#: function -> its float or bool argument
FUNCTIONS: dict[str, str] = {"sum": "energy", "min": "energy", "max": "energy", "mean": "energy", "any": "flag", "all": "flag"}
NUMERIC = ("sum", "min", "max", "mean")
BOOL = ("any", "all")
#: the admitted forms of test 32: global expression -> its agent expression twin
ADMITTED: dict[str, tuple[str, str]] = {
    "dev": ("max_over(energy - mean_over(energy, where: true, empty: 0.0), where: true, empty: 0.0)", "energy - energy"),
    "dist": ('min_over(distance_to_affordance("station"), where: true, empty: 0.0)', 'distance_to_affordance("station")'),
    "lag": ("sum_over(lag(energy, 1), where: true, empty: 0.0)", "lag(energy, 1)"),
}


def call(fn: str, argument: str) -> str:
    empty = "false" if fn == "any" else "true" if fn == "all" else "0" if argument == INT_ARG and fn != "mean" else "0.0"
    return f"{fn}_over({argument}, where: true, empty: {empty})"


def sites() -> dict[str, dict[str, str]]:
    """Every reduction site's variable, by function: ``{f: {"global": .., "rule": .., "affordance": ..}}``,
    with the int-argument sites as ``i<f>`` for the numeric four."""
    out = {fn: {"global": f"g_{fn}", "rule": f"r_{fn}", "affordance": f"a_{fn}"} for fn in FUNCTIONS}
    out.update({f"i{fn}": {"global": f"gi_{fn}", "rule": f"ri_{fn}", "affordance": f"ai_{fn}"} for fn in NUMERIC})
    return out


def var(var_id: str, scope: str, vtype: str, initial: Any, *, bounds: Any = None, expression: str | None = None) -> dict:
    return {
        "id": var_id,
        "scope": scope,
        "type": vtype,
        "lifetime": "episode",
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "initial_value": initial,
        "bounds": bounds,
        "expression": expression,
    }


def _write(variable: str, expression: str, composition: str, label: str) -> dict:
    return {
        "variable_id": variable,
        "expression": expression,
        "condition": None,
        "composition": composition,
        "phase": "after_interactions",
        "priority": 0,
        "clamp": None,
        "telemetry_label": label,
    }


ACTIONS = {
    "WAIT": [],
    "CHARGE": [_write("energy", "0.1", "additive_delta", "charge")],
    "DRAIN": [_write("energy", "-0.1", "additive_delta", "drain")],
    "SET_FLAG": [_write("flag", "true", "overwrite", "set_flag")],
    "CLEAR_FLAG": [_write("flag", "false", "overwrite", "clear_flag")],
    "END": [_write("ended", "true", "overwrite", "end")],
}
#: With the reduction sites, CHARGE also writes a sink that reads a reducing global (test 29: an action
#: write, an inlining consumer, reads the stored value and never receives the reduction).
READS_REDUCING_GLOBAL = _write("w_seen", "0.1 + g_min * 0.0", "overwrite", "seen")


def _actions(*, reductions: bool) -> dict[str, list[dict]]:
    if not reductions:
        return ACTIONS
    return {**ACTIONS, "CHARGE": [*ACTIONS["CHARGE"], READS_REDUCING_GLOBAL]}


def rule(rule_id: str, target: str, expression: str) -> dict:
    return {
        "id": rule_id,
        "priority": None,
        "phase": RULE_PHASE,
        "condition": None,
        "writes": [
            {
                "variable_id": target,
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


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def edit(path: Path, change: Callable[[dict], None]) -> None:
    payload = yaml.safe_load(path.read_text())
    change(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _declarations(*, reductions: bool) -> list[dict]:
    out = [
        var("energy", "agent", "scalar", 0.5, bounds=[0.0, 1.0]),
        var("flag", "agent", "bool", False),
        var("ended", "agent", "bool", False),
    ]
    for fn, arg in FUNCTIONS.items():
        boolean = arg == "flag"
        out.append(var(f"t_{fn}", "agent", "bool" if boolean else "scalar", False if boolean else 0.0))
        if boolean:
            out.append(var(f"ta_{fn}", "agent", "scalar", 0.0))
    out.extend(var(f"ti_{fn}", "agent", "scalar", 0.0) for fn in NUMERIC)
    if not reductions:
        return out
    out.append(var("w_seen", "agent", "scalar", 0.0))
    for fn, arg in FUNCTIONS.items():
        boolean = arg == "flag"
        vtype, initial = ("bool", False) if boolean else ("scalar", 0.0)
        out.append(var(f"g_{fn}", "global", vtype, initial, expression=call(fn, arg)))
        out.append(var(f"r_{fn}", "global", vtype, initial))
        out.append(var(f"a_{fn}", "affordance", "scalar", {"station": 0.0, "kiosk": 0.0}))
    for fn in NUMERIC:
        out.append(var(f"gi_{fn}", "global", "scalar", 0.0, expression=call(fn, INT_ARG)))
        out.append(var(f"ri_{fn}", "global", "scalar", 0.0))
        out.append(var(f"ai_{fn}", "affordance", "scalar", {"station": 0.0, "kiosk": 0.0}))
    for name, (reduction, twin) in ADMITTED.items():
        out.append(var(f"h_{name}", "global", "scalar", 0.0, expression=reduction))
        out.append(var(f"th_{name}", "agent", "scalar", 0.0, expression=twin))
    return out


def _rules(*, reductions: bool) -> list[dict]:
    out = []
    for fn, arg in FUNCTIONS.items():
        out.append(rule(f"twin_{fn}", f"t_{fn}", arg))
        if arg == "flag":
            out.append(rule(f"twin_affordance_{fn}", f"ta_{fn}", f"where({arg}, 1.0, 0.0)"))
    # The int twin writes where(flag, 1, 0) into float32 storage: the int64 value cast once to float32,
    # which over a world's one agent is §4's int mean (int64 sum, one cast, divided by one).
    out.extend(rule(f"twin_int_{fn}", f"ti_{fn}", INT_ARG) for fn in NUMERIC)
    if not reductions:
        return out
    for fn, arg in FUNCTIONS.items():
        out.append(rule(f"global_{fn}", f"r_{fn}", call(fn, arg)))
        value = call(fn, arg) if arg != "flag" else f"where({call(fn, arg)}, 1.0, 0.0)"
        out.append(rule(f"affordance_{fn}", f"a_{fn}", value))
    for fn in NUMERIC:
        out.append(rule(f"global_int_{fn}", f"ri_{fn}", call(fn, INT_ARG)))
        out.append(rule(f"affordance_int_{fn}", f"ai_{fn}", call(fn, INT_ARG)))
    return out


def build(dest: Path, *, worlds: int = N, reductions: bool = True) -> Path:
    """Write pack R into ``dest`` (replaced if present). ``reductions=False`` is the reduction-free skeleton."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for name in ("brain.yaml", "experiment.yaml", "evaluation.yaml", "stratum.yaml", "functions.yaml", "movement.yaml"):
        shutil.copy(BASE / name, dest / name)
    level_base = BASE / "levels" / "L0_smoke"
    level = dest / "levels" / LEVEL
    level.mkdir(parents=True)
    for name in ("learner.yaml", "evaluation.yaml"):
        shutil.copy(level_base / name, level / name)
    groups = group_document([group("agent", "agent", []), group("station", "affordance", []), group("kiosk", "affordance", [])])
    dump(dest / "groups.yaml", groups)
    world = write_roster(dest, _declarations(reductions=reductions), retain_meters=False)
    dump(dest / "variables.yaml", {"variables": {"version": "1.0", "traits": {}, "declarations": world}})
    dump(
        dest / "actions.yaml",
        {
            "actions": {
                "version": "1.0",
                "custom_actions": [
                    {
                        "name": name,
                        "when": "true",
                        "description": f"Pack R action {name}",
                        "writes": writes,
                        "source_affordance": None,
                        "commands": [],
                    }
                    for name, writes in _actions(reductions=reductions).items()
                ],
                "labels": {"preset": "gaming"},
            }
        },
    )
    dump(
        dest / "affordances.yaml",
        {
            "affordances": {
                "version": "1.0",
                "traits": {},
                "affordances": [
                    {
                        "name": name,
                        "interaction_type": "instant",
                        "available_when": "true",
                        "requires": "true",
                        "interactions": {"on_start": [], "per_tick": [], "on_completion": []},
                    }
                    for name in ("station", "kiosk")
                ],
            }
        },
    )
    dump(dest / "rules.yaml", {"rules": {"version": "1.0", "rules": _rules(reductions=reductions)}})
    dump(
        level / "arena.yaml",
        {
            "arena": {
                "structure_disclosure": "whole_region",
                "max_structure_regions": 0,
                "blocked": [],
                "axes": [{"size": 5, "boundary": "clamp"}, {"size": 5, "boundary": "clamp"}],
                "zones": {},
                "placement": {
                    "resample": "every_episode",
                    "affordances": {"station": {"type": "fixed", "at": [1, 1]}, "kiosk": {"type": "fixed", "at": [3, 3]}},
                },
                "spawn": {"type": "random", "zone": None, "avoid_affordances": False},
            }
        },
    )
    dump(
        level / "level.yaml",
        {
            "level": {
                "active_vision": "global",
                "vision_range": None,
                "active_temporal": False,
                "day_length": None,
                "episode": {"time_limit": 200},
                "progress_measure": None,
                "enabled_affordances": ["station", "kiosk"],
                "enabled_actions": {"custom": list(ACTIONS)},
            }
        },
    )
    dump(level / "terminals.yaml", {"terminals": {"stops": ["ended_lane"], "conditions": [{"id": "ended_lane", "when": "ended"}]}})
    dump(
        level / "drive.yaml",
        {
            "drive": {
                "id": "reward",
                "novelty": "continuing",
                "delivery": "combined",
                "extrinsic": [
                    {"weight": "1.0", "eligibility": "continuing", "id": "alive", "kind": "step", "when": "true", "value": "0.01 * energy"},
                    {"weight": "1.0", "id": "ended_pay", "kind": "terminal", "terminal": "ended_lane", "when": "true", "value": "0.0"},
                ],
                "shaping": [],
            }
        },
    )
    dump(
        level / "run.yaml",
        {
            "run": {
                "identity": {"seed": 42, "worlds": worlds, "episodes": 10},
                "envelope": {"checkpoint_interval": 1000, "recording": None, "output_subdir": LEVEL},
            }
        },
    )
    return dest


def add_items(pack: Path, *, when: str) -> None:
    """A periodic item whose spawn predicate is ``when``: duration 1, period 1, one per spawn."""

    def attach(document: dict) -> None:
        member = var("charge", "item", "scalar", 0.0)
        del member["scope"]
        document["groups"]["groups"].append(group("token", "item", [member], capacity=21, identity="interchangeable"))

    edit(pack / "groups.yaml", attach)
    dump(
        pack / "items.yaml",
        {
            "items": {
                "version": "1.0",
                "item_types": [
                    {
                        "id": "token",
                        "description": "Spawn-predicate observable",
                        "duration": 1,
                        "cooldown": None,
                        "programs": {},
                        "name": "Token",
                        "icon": "T",
                    }
                ],
                "max_items_in_world": 20,
                "arena_capacity": 21,
                "projection": None,
                "actions": [],
            }
        },
    )
    dump(
        pack / "levels" / LEVEL / "items.yaml",
        {
            "items_appearance": {
                "version": "1.0",
                "items": [
                    {
                        "item_type": "token",
                        "spawn_count": 1,
                        "placement": {"mode": "random"},
                        "when": when,
                        "max_total": None,
                        "schedule": {"type": "periodic", "period": 1},
                    }
                ],
            }
        },
    )


# --- the world-0 differential harness ---------------------------------------------------


#: From this step every live world walks its energy to 0.6 and then alternates DRAIN / CHARGE, so its
#: energy crosses SWING_THRESHOLD at every step after the walk (test 30 needs the predicate to flip).
SWING_FROM = 33
SWING_THRESHOLD = 0.55


def _swing(tenths: int, k: int) -> str:
    """World energy at ``tenths``/10 when the swing starts: walk to 0.6, then DRAIN, CHARGE, ..."""
    walk = abs(tenths - 6)
    i = k - SWING_FROM
    if i < walk:
        return "CHARGE" if tenths < 6 else "DRAIN"
    return "DRAIN" if (i - walk) % 2 == 0 else "CHARGE"


def script(run: str, k: int) -> list[str]:
    """Action names for worlds 0..3 at step k; worlds 1..3 are identical in both runs.

    Run A: world 0 charges to the strict maximum of the batch and sets its flag first. Run B: it
    drains to the strict minimum and never sets its flag. Worlds 1..3 set their flags at step 10;
    world 3 ends its lane at step 20. MOVE / MOVE_R are the first legal movement in a fixed order.
    From SWING_FROM, worlds 0..2 swing their energy across SWING_THRESHOLD (see ``_swing``)."""
    if k >= SWING_FROM:
        return [_swing(8 if run == "A" else 2, k), _swing(6, k), _swing(4, k), "WAIT"]
    w1 = "CHARGE" if k == 0 else "SET_FLAG" if k == 10 else "MOVE" if 30 <= k < 33 else "WAIT"
    w2 = "DRAIN" if k == 0 else "SET_FLAG" if k == 10 else "MOVE_R" if 30 <= k < 33 else "WAIT"
    w3 = "SET_FLAG" if k == 10 else "END" if k == 20 else "WAIT"
    if run == "A":
        w0 = "CHARGE" if k < 3 else "SET_FLAG" if k == 3 else "MOVE" if 25 <= k < 28 else "WAIT"
    else:
        w0 = "DRAIN" if k < 3 else "MOVE_R" if 25 <= k < 28 else "WAIT"
    return [w0, w1, w2, w3]


def snapshot(env: Any, obs: torch.Tensor, rewards: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    reg = env.vfs_registry
    out = {
        f"var:{name}": reg.get(name, reader="engine").detach().clone().cpu() for name, d in reg.variables.items() if d.scope.value != "item"
    }
    out["obs"] = obs.detach().clone().cpu()
    if rewards is not None:
        out["rewards"] = rewards.detach().clone().cpu()
    out["dones"] = env.dones.detach().clone().cpu()
    return out


class Observer:
    """Hooks around each step: ``before(env, k)`` and ``after(env, k, result)``."""

    def before(self, env: Any, k: int) -> None:
        return None

    def after(self, env: Any, k: int, result: Any) -> None:
        return None


def run(
    universe: Any, which: str, device: str | torch.device = "cpu", *, observer: Observer | None = None, steps: int = STEPS
) -> list[dict]:
    """One scripted run of ``universe``'s level ``LEVEL``; the trace has ``steps + 1`` instants (reset first)."""
    seed_all(7)
    env = create_world_environment(universe, level=LEVEL, worlds=tuple(f"w{i}" for i in range(N)), device=device)
    obs, step = start_manual_episode(env, training_seed=7)
    trace = [snapshot(env, obs)]
    for k in range(steps):
        names = script(which, k)
        masks = env.get_action_masks()

        def pick(w: int, name: str) -> int:
            if bool(env.dones[w]):
                return int(env.action_ids["WAIT"])
            if name in ("MOVE", "MOVE_R"):
                order = ["UP", "RIGHT", "DOWN", "LEFT"]
                order = order if name == "MOVE" else order[::-1]
                return next(int(env.action_ids[m]) for m in order if bool(masks[w, env.action_ids[m]]))
            return int(env.action_ids[name])

        actions = torch.tensor([pick(w, n) for w, n in enumerate(names)], dtype=torch.long, device=env.device)
        if observer is not None:
            observer.before(env, k)
        result = step(actions)
        trace.append(snapshot(env, result.observations, result.rewards))
        if observer is not None:
            observer.after(env, k, result)
    return trace


def _bits(value: torch.Tensor) -> torch.Tensor:
    if value.dtype == torch.float32:
        return value.view(torch.int32)
    if value.dtype == torch.float64:
        return value.view(torch.int64)
    return value


def differing(a: list[dict], b: list[dict]) -> list[tuple[int, str, int]]:
    """Every ``(instant, name, world)`` of worlds 1..N-1 whose value differs between two traces, bitwise."""
    found = []
    for k, (x, y) in enumerate(zip(a, b, strict=True)):
        assert x.keys() == y.keys()
        for name in x:
            for w in range(1, N):
                if not torch.equal(_bits(x[name][w]), _bits(y[name][w])):
                    found.append((k, name, w))
    return found


#: test 35's leak_f: f's reduction over the batch axis
LEAKS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "sum": lambda v: v.sum(dim=0),
    "min": lambda v: v.amin(dim=0),
    "max": lambda v: v.amax(dim=0),
    "mean": lambda v: v.to(torch.float32).mean(dim=0),
    "any": lambda v: v.any(dim=0),
    "all": lambda v: v.all(dim=0),
}


def leak_steps(a: list[dict], b: list[dict], *, key: Callable[[str], str]) -> dict[str, list[int]]:
    """For each function f, the instants at which ``leak_f`` of the recorded values ``key(f)`` differs between runs."""
    out = {}
    for fn, leak in LEAKS.items():
        if key(fn) not in a[0]:
            continue
        out[fn] = [k for k in range(len(a)) if not torch.equal(_bits(leak(a[k][key(fn)])), _bits(leak(b[k][key(fn)])))]
    return out
