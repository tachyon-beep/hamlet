"""``sample`` refuses what its distribution cannot use, at compile where it is written and at run time in a live world."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.command_pack import CommandRun, compile_pack, effect, member, modify, write_command_pack
from tests.test_townlet.helpers.meter_registry import meter_registry
from tests.test_townlet.utils.builders import command_streams
from townlet.config.effects_config import CommandConfig
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.parser import CommandParser
from townlet.effects.schema import CommandNode
from townlet.effects.streams import CommandStreams
from townlet.universe.errors import CompilationError
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.type_checker import TypeCheckError

MEMBERS = [member("x"), member("p"), member("q", 1.0), member("flag", False, type="bool"), member("small", 0.5, bounds=[0.0, 1.0])]
VALID: dict[str, dict[str, Any]] = {
    "uniform": {"min": 0.0, "max": 1.0},
    "normal": {"mean": 0.0, "std": 1.0},
    "lognormal": {"mean": 0.0, "std": 1.0},
    "exponential": {"rate": 1.0},
    "bernoulli": {"p": 0.5},
    "categorical": {"probs": [0.5, 0.5]},
}


def _sample(distribution: str, params: dict[str, Any], store_in: str = "x") -> dict[str, Any]:
    return {"sample": distribution, "params": params, "store_in": store_in}


def _refused_lines(pack: Path) -> list[tuple[str, str]]:
    """Each refusal's authored line and message."""
    with pytest.raises(CompilationError) as caught:
        compile_pack(pack)
    found = []
    for issue in caught.value.issues:
        match = re.fullmatch(r"(.+):(\d+)", str(issue.location))
        assert match is not None, issue
        found.append((Path(match[1]).read_text().splitlines()[int(match[2]) - 1].strip(), issue.message))
    return found


# --- Refused at compile ------------------------------------------------------------------------


@pytest.mark.parametrize("distribution", list(VALID))
def test_a_name_the_distribution_does_not_read_is_refused_where_it_is_written(tmp_path: Path, distribution: str) -> None:
    pack = write_command_pack(tmp_path, {"DRAW": [_sample(distribution, {**VALID[distribution], "scale": 3})]}, members=MEMBERS)
    [(line, message)] = _refused_lines(pack)
    assert line == "scale: 3"
    assert "'scale'" in message
    for name in VALID[distribution]:
        assert name in message.split("reads", 1)[1]


def test_bounds_on_a_normal_draw_suggest_a_clamp(tmp_path: Path) -> None:
    pack = write_command_pack(tmp_path, {"DRAW": [_sample("normal", {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0})]}, members=MEMBERS)
    refusals = _refused_lines(pack)
    assert [line for line, _ in refusals] == ["min: -1.0", "max: 1.0"]
    for _, message in refusals:
        assert "'normal' reads mean and std" in message
        assert "clamp(x, " in message


@pytest.mark.parametrize("distribution", list(VALID))
def test_a_missing_name_is_refused_at_the_parameters(tmp_path: Path, distribution: str) -> None:
    missing = list(VALID[distribution])[-1]
    params = {name: value for name, value in VALID[distribution].items() if name != missing}
    pack = write_command_pack(tmp_path, {"DRAW": [_sample(distribution, params)]}, members=MEMBERS)
    [(line, message)] = _refused_lines(pack)
    assert line.startswith("params:") or line in {f"{name}: {value}" for name, value in params.items()}
    assert missing in message


IMPOSSIBLE = [
    ("uniform", {"min": 5.0, "max": 2.0}, "min: 5.0"),
    ("normal", {"mean": 0.0, "std": -1.0}, "std: -1.0"),
    ("lognormal", {"mean": 0.0, "std": "-0.5"}, "std: '-0.5'"),
    ("exponential", {"rate": 0}, "rate: 0"),
    ("exponential", {"rate": -1}, "rate: -1"),
    ("exponential", {"rate": 1e-50}, "rate: 1.0e-50"),
    ("bernoulli", {"p": 3}, "p: 3"),
    ("bernoulli", {"p": -0.1}, "p: -0.1"),
    ("categorical", {"probs": [0.5, -0.5]}, "- -0.5"),
    ("categorical", {"probs": [0.0, 0]}, "probs:"),
    ("categorical", {"probs": []}, "probs: []"),
    ("categorical", {"probs": 0.5}, "probs: 0.5"),
]


@pytest.mark.parametrize(("distribution", "params", "expected"), IMPOSSIBLE)
def test_an_impossible_literal_is_refused_at_its_parameter(
    tmp_path: Path, distribution: str, params: dict[str, Any], expected: str
) -> None:
    pack = write_command_pack(tmp_path, {"DRAW": [_sample(distribution, params)]}, members=MEMBERS)
    [(line, message)] = _refused_lines(pack)
    # The parent of a block list resolves to the key or to its first entry.
    assert line == expected or (expected == "probs:" and line == "- 0.0")
    assert distribution in message


@pytest.mark.parametrize("nest", ["second", "then", "switch"])
@pytest.mark.parametrize("params", [{"rate": 0}, {"rate": 1, "scale": 0}], ids=["value", "name"])
def test_a_nested_draw_in_an_effect_hook_is_refused_in_place(tmp_path: Path, nest: str, params: dict[str, Any]) -> None:
    draw = _sample("exponential", params)
    commands = {
        "second": [modify("x", "0.0"), draw],
        "then": [{"if": "true", "then": [modify("x", "0.0"), draw], "else": []}],
        "switch": [{"switch": "1", "cases": [{"when": "1", "do": [draw]}], "default": []}],
    }[nest]
    pack = write_command_pack(tmp_path, {}, members=MEMBERS, effects=[effect("drawn", on_spawn=commands)])
    [(line, _)] = _refused_lines(pack)
    assert line == ("rate: 0" if "scale" not in params else "scale: 0")


def test_a_literal_beside_a_calculated_parameter_is_still_checked(tmp_path: Path) -> None:
    pack = write_command_pack(tmp_path, {"DRAW": [_sample("normal", {"mean": "p", "std": -1})]}, members=MEMBERS)
    [(line, _)] = _refused_lines(pack)
    assert line == "std: -1"


@pytest.mark.parametrize(
    ("distribution", "params", "target"),
    [
        ("uniform", {"min": 3.0, "max": 3.0}, "x"),
        ("uniform", {"min": -3, "max": "-1"}, "x"),
        ("normal", {"mean": 5, "std": 0}, "x"),
        ("exponential", {"rate": 1e-12}, "x"),
        ("bernoulli", {"p": 0}, "flag"),
        ("bernoulli", {"p": 1}, "flag"),
        ("categorical", {"probs": [0, 3]}, "x"),
        ("uniform", {"min": "p", "max": "q"}, "x"),
        ("categorical", {"probs": ["p", 0.0]}, "x"),
    ],
)
def test_a_valid_or_calculated_parameter_compiles(tmp_path: Path, distribution: str, params: dict[str, Any], target: str) -> None:
    compile_pack(write_command_pack(tmp_path, {"DRAW": [_sample(distribution, params, target)]}, members=MEMBERS))


@pytest.mark.parametrize(
    ("distribution", "target", "stores"),
    [("uniform", "flag", "float"), ("bernoulli", "whole", "bool or float"), ("categorical", "flag", "int or float")],
)
def test_a_target_of_another_type_is_refused(distribution: str, target: str, stores: str) -> None:
    node = CommandParser().parse_command(CommandConfig(**_sample(distribution, VALID[distribution], target)))
    with pytest.raises(TypeCheckError, match=rf"{distribution}.* stores {stores}"):
        command_compiler({"flag": "bool", "whole": "int"}).compile_command(node)


# --- Refused while the pack runs ---------------------------------------------------------------


def _compiled(distribution: str, params: dict[str, Any], target: str = "x") -> CommandNode:
    node = CommandParser().parse_command(CommandConfig(**_sample(distribution, params, target)))
    return command_compiler({"x": "float", "p": "float", "q": "float", "small": "float"}).compile_command(node)


CALCULATED = [
    ("uniform", {"min": "p", "max": "q"}, 5.0, "min is 5"),
    ("normal", {"mean": 0.0, "std": "p"}, -1.0, "std is -1"),
    ("lognormal", {"mean": 0.0, "std": "p"}, -1.0, "std is -1"),
    ("exponential", {"rate": "p"}, 0.0, "rate is 0"),
    ("exponential", {"rate": "p"}, -2.0, "rate is -2"),
    ("bernoulli", {"p": "p"}, 1.5, "p is 1.5"),
    ("bernoulli", {"p": "p"}, -0.5, "p is -0.5"),
    ("categorical", {"probs": ["q", "p"]}, -0.5, "probs[1] is -0.5"),
    ("categorical", {"probs": ["p", 0.0]}, 0.0, "probs"),
]
OVERFLOWS = [
    ("lognormal", {"mean": 100.0, "std": 0.0}, "inf"),
    ("lognormal", {"mean": "p + 100.0", "std": 0.0}, "inf"),
    ("normal", {"mean": 3.4e38, "std": 3.4e38}, "inf"),
    ("exponential", {"rate": 1e-44}, "inf"),
]


def _world(
    p: float, *, streams: CommandStreams, live: tuple[bool, bool] = (True, True)
) -> tuple[ExecutionContext, dict[str, torch.Tensor]]:
    """Two worlds. The second holds ``p`` and the first holds a value every distribution can use."""
    registry, bars = meter_registry(
        {
            "x": torch.tensor([7.0, 7.0]),
            "p": torch.tensor([0.5, p]),
            "q": torch.tensor([1.0, 1.0]),
            "small": torch.tensor([0.25, 0.25]),
        },
        bounds={"x": (-1e38, 1e38), "p": (-10.0, 10.0), "q": (-10.0, 10.0), "small": (0.0, 1.0)},
    )
    return ExecutionContext(vfs_registry=registry, streams=streams, write_mask=torch.tensor(live), current_tick=9), bars


@pytest.mark.parametrize("extra_draw", [False, True], ids=["read", "drawn"])
@pytest.mark.parametrize(("distribution", "params", "p", "reason"), CALCULATED)
def test_a_calculated_parameter_outside_its_domain_stops_a_live_world(
    distribution: str, params: dict[str, Any], p: float, reason: str, extra_draw: bool
) -> None:
    if extra_draw:  # The parameter's own draw is withdrawn too.
        params = {
            name: [f"{text} + 0.0 * uniform()" for text in value] if isinstance(value, list) else f"{value} + 0.0 * uniform()"
            for name, value in params.items()
        }
    command = _compiled(distribution, params)
    streams = command_streams(2)
    context, bars = _world(p, streams=streams)
    CommandExecutor().execute(command, context.copy(target_index=0))
    stored = bars["x"].clone()
    cursors = {world: cursor.copy() for world, cursor in streams.cursors.items()}
    with pytest.raises(ExpressionDomainError) as caught:
        CommandExecutor().execute(command, context.copy(target_index=1))
    assert caught.value.worlds == (1,)
    message = str(caught.value)
    for part in (f"sample {distribution} into x", "world 1", "tick 9", reason):
        assert part in message
    assert torch.equal(bars["x"], stored) and bars["x"][1] == 7.0
    assert streams.cursors[0] == cursors[0]
    assert 1 not in streams.cursors or not streams.cursors[1].counts


@pytest.mark.parametrize("target", ["x", "small"])
@pytest.mark.parametrize(("distribution", "params", "drawn"), OVERFLOWS)
def test_a_draw_that_is_not_finite_is_never_stored(distribution: str, params: dict[str, Any], drawn: str, target: str) -> None:
    command = _compiled(distribution, params, target)
    for seed in range(40):  # A normal draw this wide overflows on most draws, in either direction.
        generator = torch.Generator().manual_seed(seed)
        before = generator.get_state()
        context, bars = _world(0.0, streams=command_streams(2))
        context.rng = generator
        stored = bars[target].clone()
        try:
            CommandExecutor().execute(command, context.copy(target_index=1))
        except ExpressionDomainError as error:
            assert f"sample {distribution} into {target}" in str(error)
            assert "world 1 tick 9" in str(error) and drawn in str(error)
            assert torch.equal(bars[target], stored)
            assert torch.equal(generator.get_state(), before)
            return
    pytest.fail("no draw overflowed")


@pytest.mark.parametrize(
    ("distribution", "params", "p"),
    [*((distribution, params, p) for distribution, params, p, _ in CALCULATED), ("lognormal", {"mean": 100.0, "std": 0.0}, 0.0)],
)
def test_a_world_that_is_not_live_never_raises(distribution: str, params: dict[str, Any], p: float) -> None:
    context, bars = _world(p, streams=command_streams(2), live=(True, False))
    CommandExecutor().execute(_compiled(distribution, params), context.copy(target_index=1))
    assert bars["x"].tolist() == [7.0, 7.0]


def test_a_small_rate_is_used_as_written() -> None:
    drawn = []
    for rate in (1.0, 1e-10):
        context, bars = _world(0.0, streams=command_streams(2))
        context.rng = torch.Generator().manual_seed(3)
        CommandExecutor().execute(_compiled("exponential", {"rate": rate}), context.copy(target_index=1))
        drawn.append(bars["x"][1].item())
    assert drawn[1] == pytest.approx(drawn[0] * 1e10, rel=1e-5)


def test_a_wide_uniform_range_stays_inside_its_bounds() -> None:
    unbounded = VariableDef(
        computed=False,
        id="x",
        scope="agent",
        type="scalar",
        lifetime="episode",
        default=0.0,
        readable_by=["engine"],
        writable_by=["engine"],
        bounds=None,
    )
    registry = VariableRegistry([unbounded], 64, torch.device("cpu"))
    command = _compiled("uniform", {"min": -3.4e38, "max": 3.4e38})
    context = ExecutionContext(vfs_registry=registry, rng=torch.Generator().manual_seed(3))
    for world in range(64):
        CommandExecutor().execute(command, context.copy(target_index=world))
    drawn = registry.get("x", reader="engine")
    assert drawn.isfinite().all() and drawn.min() < -1e38 and drawn.max() > 1e38


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("distribution", list(VALID))
def test_a_valid_command_keeps_its_draws(distribution: str, seed: int) -> None:
    """The formula, the number of draws and their order, written out."""
    reference = torch.Generator().manual_seed(seed)

    def rand() -> torch.Tensor:
        return torch.rand((), generator=reference)

    params, expected = {
        "uniform": ({"min": "2.0 + uniform()", "max": "4.0 + uniform()"}, lambda: (low := 2 + rand(), high := 4 + rand(), rand())),
        "normal": ({"mean": 3, "std": 2.0}, lambda: 3 + 2 * torch.randn((), generator=reference)),
        "lognormal": ({"mean": 0.5, "std": 2.0}, lambda: torch.exp(0.5 + 2 * torch.randn((), generator=reference))),
        "exponential": ({"rate": 4.0}, lambda: -torch.log(rand()) / 4),
        "bernoulli": ({"p": 0.4}, lambda: (rand() < 0.4).float()),
        "categorical": (
            {"probs": [1, 2.0, 5]},
            lambda: torch.multinomial(torch.tensor([0.125, 0.25, 0.625]), 1, replacement=True, generator=reference)[0].float(),
        ),
    }[distribution]
    value = expected()
    if distribution == "uniform":
        low, high, draw = value
        value = low + draw * (high - low)
    generator = torch.Generator().manual_seed(seed)
    context, bars = _world(0.0, streams=command_streams(2))
    context.rng = generator
    CommandExecutor().execute(_compiled(distribution, params), context.copy(target_index=1))
    assert bars["x"][1].item() == pytest.approx(value.item(), rel=1e-6)
    assert torch.equal(generator.get_state(), reference.get_state())


@pytest.mark.parametrize("where", ["action", "effect"])
@pytest.mark.parametrize("read", ["p", "level"])
def test_a_rate_lowered_during_play_stops_the_step_at_the_command(tmp_path: Path, where: str, read: str) -> None:
    """``level`` is an expression variable, whose formula is compiled into the command that reads it."""
    draw = _sample("exponential", {"rate": read})
    members = [*MEMBERS, {**member("level"), "expression": "p"}]
    members[1] = member("p", 1.0)
    actions = {"LOWER": [modify("p", "p - 1.0")], "DRAW": [draw]}
    effects = []
    if where == "effect":
        actions["DRAW"] = [{"spawn_effect": "drawn", "target": "target", "intensity": 1.0}]
        effects = [effect("drawn", policy="stack", on_spawn=[draw])]
    universe = compile_pack(write_command_pack(tmp_path, actions, members=members, effects=effects))
    run = CommandRun(universe, 2).step("DRAW", "DRAW").step("WAIT", "LOWER")
    before = run.read("x")
    with pytest.raises(ExpressionDomainError) as caught:
        run.step("WAIT", "DRAW")
    message = str(caught.value)
    source = "actions.yaml" if where == "action" else "effects.yaml"
    for part in ("sample exponential into x", "world 1 tick", "rate is 0", f"{source}:", "params.rate"):
        assert part in message
    if where == "effect":
        assert "effect 'drawn'" in message
    assert run.read("x") == before
