"""Hooks that restart each other in one tick are refused when nothing can stop them."""

from pathlib import Path
from unittest.mock import patch

import pytest

from tests.test_townlet.helpers.relay_pack import agent_effect, edit_yaml, relay_pack, spawn
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

VALIDATOR = "townlet.universe.compilers.expressions.validate_spawn_cycles"


def _interrupt(effect_id: str) -> dict:
    return {"interrupt_effect": effect_id, "target": "self", "which": "all", "if_absent": "ignore"}


def _soon(*commands: dict) -> dict:
    return {"delay": "0", "do": list(commands)}


def _guarded(*commands: dict) -> dict:
    return {"if": "links < 3", "then": list(commands), "else": []}


def _pack(tmp_path: Path, effects: list[dict]) -> Path:
    pack = relay_pack(tmp_path / "pack", links=0, max_cascade_depth=10)
    edit_yaml(pack / "effects.yaml", lambda document: document["effects"].update(effect_definitions=effects))
    edit_yaml(pack / "actions.yaml", lambda document: document["actions"]["custom_actions"][-2].update(commands=[]))
    return pack


#: The effects, the members in order, and the hook and command of every edge.
CYCLES = {
    "merge reapplies itself at delay zero from its interrupt hook": (
        [agent_effect("echo", "merge", on_interrupt=[_soon(spawn("echo"))])],
        "`echo` -> `echo`",
        ["[0].on_interrupt[0].do[0].spawn_effect"],
    ),
    "a replacement's removal hook spawns the effect that replaces it": (
        [
            agent_effect("first", "replace", on_interrupt=[spawn("second")]),
            agent_effect("second", "stack", on_spawn=[spawn("first")]),
        ],
        "`first` -> `second` -> `first`",
        ["[0].on_interrupt[0].spawn_effect", "[1].on_spawn[0].spawn_effect"],
    ),
    "an effect interrupts itself and its removal hook spawns it again": (
        [agent_effect("phoenix", "stack", on_spawn=[_interrupt("phoenix")], on_interrupt=[spawn("phoenix")])],
        "`phoenix` -> `phoenix` -> `phoenix`",
        ["[0].on_spawn[0].interrupt_effect", "[0].on_interrupt[0].spawn_effect"],
    ),
    "renewal does not break a cycle through removal": (
        [agent_effect("phoenix", "renew", on_spawn=[_interrupt("phoenix")], on_interrupt=[spawn("phoenix")])],
        "`phoenix` -> `phoenix` -> `phoenix`",
        ["[0].on_spawn[0].interrupt_effect", "[0].on_interrupt[0].spawn_effect"],
    ),
    "a removal hook two effects apart": (
        [
            agent_effect("lamp", "stack", on_spawn=[spawn("switch")]),
            agent_effect("switch", "stack", on_spawn=[spawn("marker"), _interrupt("marker")]),
            agent_effect("marker", "stack", on_interrupt=[spawn("lamp")]),
        ],
        "`lamp` -> `switch` -> `marker` -> `lamp`",
        ["[0].on_spawn[0].spawn_effect", "[1].on_spawn[1].interrupt_effect", "[2].on_interrupt[0].spawn_effect"],
    ),
}

#: The same shapes with something that can stop them, which the runtime limit governs instead.
OPEN = {
    "a guarded merge": [agent_effect("echo", "merge", on_interrupt=[_guarded(_soon(spawn("echo")))])],
    "a guarded removal hook": [
        agent_effect("phoenix", "stack", on_spawn=[_interrupt("phoenix")], on_interrupt=[_guarded(spawn("phoenix"))]),
    ],
    "a guarded interruption": [
        agent_effect("phoenix", "stack", on_spawn=[_guarded(_interrupt("phoenix"))], on_interrupt=[spawn("phoenix")]),
    ],
    "a positive delay": [agent_effect("echo", "merge", on_interrupt=[{"delay": "1", "do": [spawn("echo")]}])],
    "an ending instance cannot delay": [
        agent_effect("phoenix", "stack", on_spawn=[_interrupt("phoenix")], on_interrupt=[_soon(spawn("phoenix"))]),
    ],
    "an interruption that may find nothing": [
        agent_effect("lamp", "stack", on_spawn=[_interrupt("marker")]),
        agent_effect("marker", "stack", on_interrupt=[spawn("lamp")]),
    ],
}


@pytest.mark.parametrize("name", CYCLES)
def test_an_unconditional_cycle_is_refused_with_every_hook_on_it_at_compile_and_at_load(tmp_path: Path, name: str) -> None:
    effects, members, sites = CYCLES[name]
    pack = _pack(tmp_path, effects)
    artifact = tmp_path / "artifact.msgpack"
    with patch(VALIDATOR):
        UniverseCompiler().compile(pack, write_cache=False).save_to_cache(artifact)
        CompiledUniverse.load_from_cache(artifact)
    for refuse in (lambda: UniverseCompiler().compile(pack, use_cache=False), lambda: CompiledUniverse.load_from_cache(artifact)):
        with pytest.raises((CompilationError, ValueError)) as caught:  # loading reports the same refusal as an invalid artifact
            refuse()
        message = str(caught.value)
        assert "[EFFECT-SPAWN-CYCLE]" in message and f"effects {members} form" in message
        path = ", ".join(f"effects:effect_definitions{site}" for site in sites)
        assert f"cycle through {path}. Use" in message
        assert f"{pack}/effects.yaml:" in message


@pytest.mark.parametrize("name", OPEN)
def test_a_cycle_that_can_stop_compiles_and_loads(tmp_path: Path, name: str) -> None:
    artifact = tmp_path / "artifact.msgpack"
    UniverseCompiler().compile(_pack(tmp_path, OPEN[name]), write_cache=False).save_to_cache(artifact)
    CompiledUniverse.load_from_cache(artifact)
