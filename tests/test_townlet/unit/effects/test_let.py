"""``{let: name, value: expr}`` binds a command-list local.

The value is evaluated once, where the command stands; the commands after it in the same list,
and the lists nested in them, read the name bare; the binding ends with its list. A read where the
name is not bound, a second binding, a name a variable or the engine already has, and a ``let``
no command can read are refused at compile, located at the command.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from tests.test_townlet.helpers.execution_limits import STARTING_LIMITS
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from townlet.config.effects_config import CommandConfig
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.world.expression.parser import ExpressionParser

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"


def _write_yaml(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _pack(tmp_path: Path, *, sleep_on_start: list[dict] | None = None, effect: dict | None = None) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    if sleep_on_start is not None:
        path = pack / "levels" / LEVEL / "affordances.yaml"
        payload = yaml.safe_load(path.read_text())
        sleep = next(a for a in payload["affordances"]["affordances"] if a["name"] == "SLEEP")
        sleep["interactions"]["on_start"] = sleep_on_start
        _write_yaml(path, payload)
    if effect is not None:
        hooks = {"on_spawn": [], "on_tick": [], "on_despawn": [], "on_interrupt": [], **effect}
        _write_yaml(
            pack / "effects.yaml",
            {
                "effects": {
                    "execution_limits": STARTING_LIMITS,
                    "version": "1.0",
                    "max_active_effects": {"global": 1, "agent": 1, "item": 1, "affordance": 1},
                    "traits": {},
                    "effect_definitions": [
                        {
                            "id": "probe",
                            "scope": "agent",
                            "duration": 3,
                            "reapply_policy": "renew",
                            "subject_disclosure": None,
                            "observable": False,
                            **hooks,
                        }
                    ],
                }
            },
        )
    return pack


def _compile(pack: Path, **kwargs):
    return UniverseCompiler().compile(pack, use_cache=False, **kwargs)


def _sleep(tmp_path: Path, on_start: list[dict], *, worlds: int = 2):
    universe = _compile(_pack(tmp_path, sleep_on_start=on_start))
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"w{i}" for i in range(worlds)))
    walk_to_affordances(env, step, ("SLEEP",) * worlds)
    return env, step


def _public_state(env) -> list[float]:
    return env.vfs_registry.get("public_state", reader="engine").tolist()


def _refusal(tmp_path: Path, **pack) -> str:
    with pytest.raises(CompilationError) as caught:
        _compile(_pack(tmp_path, **pack))
    return str(caught.value)


def _at(tmp_path: Path, file: str, line: str, occurrence: int = 0) -> str:
    """``file:N``, where line N of the copied pack's ``file`` is ``line`` (stripped of a list dash)."""
    path = tmp_path / "pack" / file
    numbers = [n for n, text in enumerate(path.read_text().splitlines(), 1) if text.strip().removeprefix("- ") == line]
    return f"{file}:{numbers[occurrence]}"


SLEEP = "levels/L0_simple/affordances.yaml"


# -- runtime ----------------------------------------------------------------------------


def test_a_let_is_evaluated_once_where_it_stands(tmp_path: Path) -> None:
    """``before`` holds public_state as it was before the first write; re-reading it after the write
    would give 2.0 and then 6.0."""
    env, step = _sleep(
        tmp_path,
        [
            {"let": "before", "value": "public_state"},
            {"modify": "public_state", "value": "public_state + 1.0"},
            {"modify": "public_state", "value": "public_state + before"},
        ],
    )
    interact, wait = env.action_ids["INTERACT"], env.action_ids["WAIT"]
    step(torch.tensor([interact, wait]))
    assert _public_state(env) == [1.0, 0.0]
    step(torch.tensor([interact, interact]))
    assert _public_state(env) == [3.0, 1.0]


def test_nested_lists_read_the_enclosing_binding(tmp_path: Path) -> None:
    env, step = _sleep(
        tmp_path,
        [
            {"let": "bonus", "value": "0.5"},
            {
                "if": "bonus > 0.25",
                "then": [
                    {"let": "twice", "value": "bonus * 2.0"},
                    {"modify": "public_state", "value": "public_state + twice + bonus"},
                ],
                "else": [],
            },
            {"parallel": [{"modify": "public_state", "value": "public_state + bonus"}]},
            {
                "switch": "bonus",
                "cases": [{"when": "0.5", "do": [{"modify": "public_state", "value": "public_state + bonus"}]}],
                "default": [],
            },
        ],
        worlds=1,
    )
    step(torch.tensor([env.action_ids["INTERACT"]]))
    assert _public_state(env) == [2.5]


def test_a_meter_write_through_a_let_equals_the_literal_write(tmp_path: Path) -> None:
    """Compiling this also derives the affordance's meter identity through the let."""
    energies = []
    for index, on_start in enumerate(
        (
            [{"let": "cost", "value": "0.25"}, {"modify": "energy", "value": "energy - cost"}],
            [{"modify": "energy", "value": "energy - 0.25"}],
        )
    ):
        env, step = _sleep(tmp_path / str(index), on_start, worlds=1)
        step(torch.tensor([env.action_ids["INTERACT"]]))
        energies.append(env.vfs_registry.get("energy", reader="engine"))
    assert torch.equal(energies[0], energies[1])


def test_the_executor_leaves_no_binding_behind_even_when_a_command_fails() -> None:
    parser = ExpressionParser()
    executor = CommandExecutor()
    context = ExecutionContext(vfs_registry=None, self_index=0, target_index=0)
    let = CommandNode(type=CommandType.LET, path="x", value_ast=parser.parse("1.0"))
    with pytest.raises(AssertionError, match="MODIFY command must have path"):
        executor.execute_commands([let, CommandNode(type=CommandType.MODIFY)], context)
    assert executor._scopes == []


# -- compile-time refusals --------------------------------------------------------------


def test_a_read_before_the_let_is_refused_at_the_read(tmp_path: Path) -> None:
    message = _refusal(tmp_path, sleep_on_start=[{"modify": "public_state", "value": "public_state + x"}, {"let": "x", "value": "1.0"}])
    assert f"{_at(tmp_path, SLEEP, 'value: public_state + x')} - " in message
    assert f"reads 'x', which the let at {tmp_path / 'pack' / _at(tmp_path, SLEEP, 'let: x')} binds, but not here" in message


def test_a_binding_ends_with_its_list(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path,
        sleep_on_start=[
            {"if": "true", "then": [{"let": "x", "value": "1.0"}], "else": [{"modify": "public_state", "value": "x"}]},
            {"modify": "public_state", "value": "public_state + x"},
        ],
    )
    assert message.count("reads 'x'") == 2
    assert f"{_at(tmp_path, SLEEP, 'value: x')} - " in message
    assert f"{_at(tmp_path, SLEEP, 'value: public_state + x')} - " in message


def test_a_hook_does_not_see_another_hooks_binding(tmp_path: Path) -> None:
    with pytest.raises(CompilationError, match="on_tick"):
        _compile(
            _pack(
                tmp_path,
                effect={"on_spawn": [{"let": "x", "value": "1.0"}], "on_tick": [{"modify": "public_state", "value": "x"}]},
            )
        )


def test_a_delayed_block_does_not_see_the_binding(tmp_path: Path) -> None:
    message = _refusal(
        tmp_path,
        effect={
            "on_spawn": [
                {"let": "x", "value": "1.0"},
                {"delay": "1", "do": [{"modify": "public_state", "value": "public_state + x"}]},
            ]
        },
    )
    assert message.count("reads 'x'") == 1 and f"{_at(tmp_path, 'effects.yaml', 'value: public_state + x')} - " in message


@pytest.mark.parametrize(
    "commands",
    [
        [{"let": "x", "value": "1.0"}, {"let": "x", "value": "2.0"}],
        [{"let": "x", "value": "1.0"}, {"if": "true", "then": [{"let": "x", "value": "2.0"}], "else": []}],
    ],
)
def test_a_name_is_bound_once(tmp_path: Path, commands: list[dict]) -> None:
    message = _refusal(tmp_path, sleep_on_start=commands)
    first, second = (_at(tmp_path, SLEEP, "let: x", n) for n in (0, 1))
    assert f"{second} - " in message and f"is already bound by the let at {tmp_path / 'pack' / first}" in message


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("energy", "the name of a declared variable"),
        ("tick", "a name the engine binds"),
        ("intensity", "a name the engine binds"),
        ("self", "a name the engine binds"),
        ("count", "a name the engine binds"),
        ("occupied", "a name the engine binds"),
    ],
)
def test_a_let_takes_a_name_of_its_own(tmp_path: Path, name: str, reason: str) -> None:
    message = _refusal(tmp_path, sleep_on_start=[{"let": name, "value": "1.0"}])
    assert f"let '{name}' is {reason}" in message and f"{_at(tmp_path, SLEEP, f'let: {name}')} - " in message


def test_a_let_can_use_a_name_that_no_collection_or_variable_declares(tmp_path: Path) -> None:
    _compile(_pack(tmp_path, sleep_on_start=[{"let": "bag", "value": "1.0"}, {"modify": "energy", "value": "bag"}]))


def test_a_let_binds_a_number_or_a_bool(tmp_path: Path) -> None:
    message = _refusal(tmp_path, sleep_on_start=[{"let": "s", "value": "'abc'"}])
    assert "let 's' binds a str; a let binds a number or a bool" in message
    value_line = yaml.safe_dump({"value": "'abc'"}).strip()
    assert f"{_at(tmp_path, SLEEP, value_line)} - " in message


@pytest.mark.parametrize("name", ["and", "two words", "1st"])
def test_a_let_name_is_an_expression_identifier(name: str) -> None:
    with pytest.raises(ValidationError, match="not a name an expression can read"):
        CommandConfig.model_validate({"let": name, "value": "1.0"})


def test_a_let_alone_in_a_parallel_branch_is_refused(tmp_path: Path) -> None:
    message = _refusal(tmp_path, sleep_on_start=[{"parallel": [{"let": "x", "value": "1.0"}]}])
    assert "is a parallel branch of its own" in message and f"{_at(tmp_path, SLEEP, 'let: x')} - " in message


# -- artifact ---------------------------------------------------------------------------


def test_a_let_survives_the_compiled_cache(tmp_path: Path) -> None:
    pack = _pack(tmp_path, sleep_on_start=[{"let": "x", "value": "0.25"}, {"modify": "public_state", "value": "public_state + x"}])
    UniverseCompiler().compile(pack, use_cache=False, write_cache=True)
    loaded = UniverseCompiler().compile(pack, use_cache=True)
    env, step = start_vector_action_episode(loaded, level=LEVEL, worlds=("w0",))
    walk_to_affordances(env, step, ("SLEEP",))
    step(torch.tensor([env.action_ids["INTERACT"]]))
    assert _public_state(env) == [0.25]
