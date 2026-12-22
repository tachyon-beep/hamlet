"""The core maths functions compile in every read context, and run the same from the same seed.

One expression calls all twelve (``exp``, ``log``, ``sqrt``, ``sin``, ``cos``, ``floor``,
``ceil``, ``round``, ``sign``, ``lerp``, ``step``, ``xor``). It is placed in one read context at a
time of a scratch copy of ``configs/test/legality_trade``: a transition rule, an action write, an
expression variable (agent and global), a drive term, a terminal, an action legality predicate
and an affordance command. Each placement compiles; the same placement with one function
misspelt refuses, so the site is type-checked, not skipped. With every placement at once, two
runs from the same seed give the same trace bit for bit.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.determinism import seed_all
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

PACK = Path("configs/test/legality_trade")
LEVEL = "L0_trade"

CALLS = (
    "exp(-0.05) + log({v} + 1.0) + sqrt(abs({v})) + sin({v}) + cos({v}) + floor({v}) + ceil({v}) + round({v}) "
    "+ sign({v}) + lerp(0.0, 1.0, clamp01({v} / 10.0)) + step(1.0, {v}) + where(xor({v} > 1.0, false), 1.0, 0.0)"
)
NUMBER = CALLS.format(v="gold")
#: Never true while gold stays far below a billion, so the terminal never ends an episode.
PREDICATE = f"xor(gold > 1000000000.0, false) or ({NUMBER}) > 1000000000.0"


def _variable(var_id: str, scope: str, expression: str | None) -> dict:
    declaration = {
        "id": var_id,
        "scope": scope,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": 0.0,
    }
    if expression is not None:
        declaration["expression"] = expression
    return declaration


def _edit(path: Path, edit: Callable[[dict], None]) -> None:
    payload = yaml.safe_load(path.read_text())
    edit(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _declare(pack: Path, *declarations: dict) -> None:
    for declaration in declarations:
        row = declaration.copy()
        scope = row.pop("scope")
        if scope == "global":
            _edit(pack / "variables.yaml", lambda p, member=row: p["variables"]["declarations"].append(member))
        else:
            assert scope == "agent"
            _edit(pack / "groups.yaml", lambda p, member=row: agent_members(p).append(member))


def _rule(pack: Path, number: str) -> None:
    _declare(pack, _variable("scratch", "agent", None))
    write = {
        "variable_id": "scratch",
        "expression": number,
        "composition": "overwrite",
        "condition": None,
        "clamp": None,
        "phase": None,
        "priority": None,
        "telemetry_label": None,
    }
    rule = {"id": "maths", "priority": None, "phase": "after_effects", "condition": None, "writes": [write]}
    append_rules(pack, [rule])


def _action_write(pack: Path, number: str) -> None:
    def edit(payload: dict) -> None:
        (buy,) = (action for action in payload["actions"]["custom_actions"] if action["name"] == "BUY")
        (gold,) = (write for write in buy["writes"] if write["variable_id"] == "gold")
        gold["expression"] = f"gold - price + 0.0 * ({number})"

    _edit(pack / "actions.yaml", edit)


def _expression_variable(pack: Path, number: str) -> None:
    _declare(pack, _variable("maths_agent", "agent", number), _variable("maths_global", "global", number.replace("gold", "price")))


def _drive_term(pack: Path, number: str) -> None:
    _edit(pack / "levels" / LEVEL / "drive.yaml", lambda p: p["drive"]["extrinsic"][0].update(value=f"-0.01 + 0.0 * ({number})"))


def _terminal(pack: Path, number: str) -> None:
    predicate = PREDICATE.replace(NUMBER, number)
    (pack / "levels" / LEVEL / "terminals.yaml").write_text(
        yaml.safe_dump({"terminals": {"stops": ["fortune"], "conditions": [{"id": "fortune", "when": predicate}]}}, sort_keys=False)
    )
    term = {"weight": "1.0", "id": "fortune_reward", "kind": "terminal", "terminal": "fortune", "when": "true", "value": "1.0"}
    _edit(pack / "levels" / LEVEL / "drive.yaml", lambda p: p["drive"]["extrinsic"].append(term))


def _legality(pack: Path, number: str) -> None:
    def edit(payload: dict) -> None:
        (buy,) = (action for action in payload["actions"]["custom_actions"] if action["name"] == "BUY")
        buy["when"] = f"gold >= price and ({number}) > -1000000000.0"

    _edit(pack / "actions.yaml", edit)


def _command(pack: Path, number: str) -> None:
    def edit(payload: dict) -> None:
        (shop,) = payload["affordances"]["affordances"]
        (start,) = shop["interactions"]["on_start"]
        start["value"] = f"fuel + 2.0 + 0.0 * ({number})"

    _edit(pack / "levels" / LEVEL / "affordances.yaml", edit)


CONTEXTS: dict[str, Callable[[Path, str], None]] = {
    "rule": _rule,
    "action write": _action_write,
    "expression variable": _expression_variable,
    "drive term": _drive_term,
    "terminal": _terminal,
    "legality": _legality,
    "command": _command,
}


def _pack(root: Path, contexts: list[str], number: str = NUMBER) -> Path:
    pack = root / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    for context in contexts:
        CONTEXTS[context](pack, number)
    return pack


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


@pytest.mark.parametrize("context", sorted(CONTEXTS))
def test_every_maths_function_compiles_in_the_read_context(tmp_path: Path, context: str) -> None:
    _compile(_pack(tmp_path, [context]))


@pytest.mark.parametrize("context", sorted(CONTEXTS))
def test_the_read_context_type_checks_the_call(tmp_path: Path, context: str) -> None:
    with pytest.raises(CompilationError, match="expo"):
        _compile(_pack(tmp_path, [context], NUMBER.replace("exp(", "expo(")))


def _trace(universe: CompiledUniverse, seed: int, steps: int = 24) -> str:
    seed_all(seed)
    ids = tuple(f"maths-{lane}" for lane in range(3))
    env = VectorizedHamletEnv.from_universe(
        universe,
        level_name=LEVEL,
        num_agents=len(ids),
        device=torch.device("cpu"),
        world_roster=WorldRosterDeclaration(ids),
        lane_world_ids=ids,
        training_seed=seed,
    )
    obs, step = start_manual_episode(env, training_seed=seed)
    digest = hashlib.sha256(obs.numpy().tobytes())
    actions = torch.Generator().manual_seed(seed)
    bought = 0
    for _ in range(steps):
        legal = env.get_action_masks()
        bought += int(legal[:, env.action_ids["BUY"]].sum())
        result = step(torch.multinomial(legal.float(), 1, generator=actions).squeeze(1))
        for value in (result.observations, result.rewards, result.dones):
            digest.update(value.numpy().tobytes())
        for name in ("gold", "scratch", "maths_agent", "maths_global"):
            digest.update(env.vfs_registry.get(name, reader="engine").numpy().tobytes())
    assert bought > 0
    return digest.hexdigest()


def test_the_same_seed_gives_the_same_trace(tmp_path: Path) -> None:
    pack = _pack(tmp_path, sorted(CONTEXTS))

    def rich(payload: dict) -> None:
        (gold,) = (d for d in agent_members(payload) if d["id"] == "gold")
        gold["initial_value"] = 50.0  # so BUY, and its write, runs in the trace

    _edit(pack / "groups.yaml", rich)
    universe = _compile(pack)
    first = _trace(universe, seed=11)
    assert _trace(universe, seed=11) == first
    assert _trace(universe, seed=12) != first
