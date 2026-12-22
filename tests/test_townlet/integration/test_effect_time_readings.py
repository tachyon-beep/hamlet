"""An effect's hooks read its elapsed and remaining ticks as exact integers.

Each case compiles a pack whose hooks do the reading. A test may set a live effect's counter to
reach a long life, but the comparison or the copy it checks always runs in the authored hook.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.command_pack import (
    LEVEL,
    CommandRun,
    compile_pack,
    effect,
    interrupt,
    member,
    modify,
    spawn,
    write_command_pack,
)
from townlet.effects.manager import ActiveEffect
from townlet.training import checkpoint_utils
from townlet.universe import compiled as compiled_module
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.errors import CompilationError
from townlet.vfs import schema_hashes
from townlet.world.expression import references
from townlet.world.expression.domain import ExpressionDomainError

FLOAT32_EXACT = 1 << 24
"""16,777,216. The next integer is the first that float32 cannot hold."""
INT64_MAX = (1 << 63) - 1
COUNTERS = ("elapsed_ticks", "duration_remaining")


def _count(name: str) -> dict[str, Any]:
    return member(name, 0, type="int")


def _flag(name: str) -> dict[str, Any]:
    return member(name, False, type="bool")


def _pack(root: Path, members: Sequence[dict[str, Any]], timer: dict[str, Any]) -> Path:
    """``timer`` on the acting agent, started, renewed or replaced by APPLY and interrupted by STOP."""
    return write_command_pack(root, {"APPLY": [spawn("timer")], "STOP": [interrupt("timer")]}, members=members, effects=[timer])


def _timer(run: CommandRun, world: int) -> ActiveEffect:
    (found,) = (active for active in run.env.effect_manager.effects_in_world(world) if active.effect_id == "timer")
    return found


def _loaded(universe: CompiledUniverse) -> CompiledUniverse:
    return CompiledUniverse.from_dict(universe.to_dict())


@pytest.mark.parametrize("rows", [(FLOAT32_EXACT, FLOAT32_EXACT + 1), (FLOAT32_EXACT + 1, FLOAT32_EXACT)])
@pytest.mark.parametrize("counter", COUNTERS)
def test_a_hook_tells_adjacent_long_counts_apart(tmp_path: Path, counter: str, rows: tuple[int, int]) -> None:
    hook = [modify("same", f"{counter} == {FLOAT32_EXACT}"), modify("over", f"{counter} > {FLOAT32_EXACT}")]
    fresh = compile_pack(_pack(tmp_path, [_flag("same"), _flag("over")], effect("timer", on_tick=hook)))
    for universe in (fresh, _loaded(fresh)):
        run = CommandRun(universe, 2).step("APPLY", "APPLY")
        for world, ticks in enumerate(rows):
            setattr(_timer(run, world), counter, ticks)
        assert run.step("WAIT", "WAIT").read("same", "over") == [(ticks == FLOAT32_EXACT, ticks > FLOAT32_EXACT) for ticks in rows]


READ_BOTH = [modify("elapsed", "elapsed_ticks"), modify("left", "duration_remaining")]


def test_a_renewal_keeps_the_exact_elapsed_count_through_a_single_expiry(tmp_path: Path) -> None:
    """World 1 renews a long-lived effect. World 0 runs a short one beside it and reads its own counts."""
    finished = [*READ_BOTH, modify("finals", "finals + 1")]
    timer = {**effect("timer", duration=3, on_tick=READ_BOTH), "on_despawn": finished}
    fresh = compile_pack(_pack(tmp_path, [_count("elapsed"), _count("left"), _count("finals")], timer))
    long = FLOAT32_EXACT + 1
    for universe in (fresh, _loaded(fresh)):
        run = CommandRun(universe, 2).step("WAIT", "APPLY")
        _timer(run, 1).elapsed_ticks = long
        seen = [run.step(*names).read("elapsed", "left", "finals") for names in (("APPLY", "APPLY"), *[("WAIT", "WAIT")] * 3)]
        # The tick hook reads both counts before they move. The last tick also runs the final hook, which reads them after.
        assert [world_1 for _, world_1 in seen] == [(long, 3, 0), (long + 1, 2, 0), (long + 3, 0, 1), (long + 3, 0, 1)]
        assert [world_0 for world_0, _ in seen] == [(0, 3, 0), (1, 2, 0), (3, 0, 1), (3, 0, 1)]


@pytest.mark.parametrize(("policy", "action", "successor"), [("replace", "APPLY", [(0, 5)]), ("renew", "STOP", [])])
def test_an_ending_effect_reads_its_own_exact_counts(tmp_path: Path, policy: str, action: str, successor: list[tuple[int, int]]) -> None:
    """A replacement and an explicit interruption both run the old instance's hook. Only a replacement starts a new count."""
    ending = [modify("ended_at", "elapsed_ticks"), modify("ended_with", "duration_remaining")]
    timer = effect("timer", policy=policy, on_tick=READ_BOTH, on_interrupt=ending)
    members = [_count(name) for name in ("elapsed", "left", "ended_at", "ended_with")]
    run = CommandRun(compile_pack(_pack(tmp_path, members, timer)), 2).step("APPLY", "APPLY")
    old = _timer(run, 1)
    old.elapsed_ticks, old.duration_remaining = FLOAT32_EXACT + 1, FLOAT32_EXACT + 3
    before = run.read("elapsed", "left")[1]
    run.step("WAIT", action)
    assert run.read("ended_at", "ended_with") == [(0, 0), (FLOAT32_EXACT + 1, FLOAT32_EXACT + 3)]
    assert run.read("elapsed", "left")[1] == (successor[0] if successor else before)
    assert [(live.elapsed_ticks, live.duration_remaining) for live in run.env.effect_manager.effects_in_world(1)] == [
        (elapsed + 1, left - 1) for elapsed, left in successor
    ]


def test_counters_compute_as_integers_and_intensity_as_a_float(tmp_path: Path) -> None:
    """The third tick of a nine-tick effect: elapsed 2, remaining 7, intensity 1."""
    hook = [
        {"let": "left", "value": "duration_remaining - 1"},
        modify("whole", "left * 10 + elapsed_ticks % 2"),
        modify("ratio", "duration_remaining / 2"),
        modify("scaled", "intensity * elapsed_ticks"),
        modify("widened", "1.0 * elapsed_ticks"),
        modify("decay", "2.0 ** -elapsed_ticks"),
        modify("mixed", "where(left == 6, max(elapsed_ticks, 0.5), 0.0)"),
        {"switch": "elapsed_ticks", "cases": [{"when": "2", "do": [modify("matched", "true")]}], "default": []},
    ]
    members = [_count("whole"), *(member(name) for name in ("ratio", "scaled", "widened", "decay", "mixed")), _flag("matched")]
    run = CommandRun(compile_pack(_pack(tmp_path, members, effect("timer", duration=9, on_tick=hook))), 1)
    run.step("APPLY").step("WAIT").step("WAIT")
    names = ("whole", "ratio", "scaled", "widened", "decay", "mixed", "matched")
    assert run.read(*names) == [(60, 3.5, 2.0, 2.0, 0.25, 2.0, True)]
    dtypes = [run.env.vfs_registry.get(name, reader="engine").dtype for name in names]
    assert dtypes == [torch.int64, *[torch.float32] * 5, torch.bool]


def test_a_counter_sets_a_delay_whose_body_reads_the_exact_count(tmp_path: Path) -> None:
    hook = [
        {"if": "elapsed_ticks == 0", "then": [{"delay": "duration_remaining - 3", "do": [modify("later", "elapsed_ticks")]}], "else": []}
    ]
    run = CommandRun(compile_pack(_pack(tmp_path, [_count("later")], effect("timer", on_tick=hook))), 2).step("APPLY", "APPLY")
    for world, ticks in enumerate((FLOAT32_EXACT, FLOAT32_EXACT + 1)):
        _timer(run, world).elapsed_ticks = ticks
    assert run.step("WAIT", "WAIT").read("later") == [(0,), (0,)]
    assert run.step("WAIT", "WAIT").read("later") == [(FLOAT32_EXACT + 1,), (FLOAT32_EXACT + 2,)]


@pytest.mark.parametrize(
    ("counter", "value", "allowed", "kept"),
    [
        ("elapsed_ticks", f"elapsed_ticks + {INT64_MAX - 5}", 5, INT64_MAX),
        ("duration_remaining", f"-duration_remaining - {INT64_MAX - 5}", 6, -INT64_MAX - 1),
        ("elapsed_ticks", f"elapsed_ticks * {1 << 60}", 7, 7 << 60),
    ],
)
def test_a_result_beyond_int64_fails_naming_the_effect_the_expression_and_the_world(
    tmp_path: Path, counter: str, value: str, allowed: int, kept: int
) -> None:
    """Both worlds reach the last count that fits. Then only world 1 goes one further."""
    timer = effect("timer", on_tick=[modify("result", value)])
    run = CommandRun(compile_pack(_pack(tmp_path, [_count("result")], timer)), 2).step("APPLY", "APPLY")
    for world in (0, 1):
        setattr(_timer(run, world), counter, allowed)
    assert run.step("WAIT", "WAIT").read("result") == [(kept,), (kept,)]
    for world, ticks in enumerate((allowed, allowed + 1)):
        setattr(_timer(run, world), counter, ticks)
    with pytest.raises(ExpressionDomainError) as failed:
        run.step("WAIT", "WAIT")
    assert failed.value.worlds == (1,)
    message = str(failed.value)
    assert "effect 'timer' modify" in message and repr(value) in message and f"{counter}={allowed + 1}" in message
    assert "effects.yaml:" in message
    assert run.read("result") == [(kept,), (kept,)]


def test_a_timer_at_its_highest_count_cannot_advance_even_if_no_hook_reads_it(tmp_path: Path) -> None:
    """The last countable tick is reached, renewed and then refused before either counter moves."""
    run = CommandRun(compile_pack(_pack(tmp_path, [], effect("timer"))), 2).step("APPLY", "APPLY")
    timer = _timer(run, 1)
    timer.elapsed_ticks = INT64_MAX - 1
    run.step("WAIT", "WAIT")
    assert (timer.elapsed_ticks, timer.duration_remaining) == (INT64_MAX, 3)
    with pytest.raises(OverflowError, match=rf"Effect 'timer' in world 1 cannot advance at tick 2: .*{INT64_MAX} ticks"):
        run.step("WAIT", "APPLY")
    assert (timer.elapsed_ticks, timer.duration_remaining) == (INT64_MAX, 5)


def test_a_hook_can_read_the_highest_count(tmp_path: Path) -> None:
    """A single duration can last this long, so its last hook reads the count without overflowing."""
    timer = {**effect("timer", duration=INT64_MAX, on_tick=READ_BOTH), "on_despawn": READ_BOTH}
    run = CommandRun(compile_pack(_pack(tmp_path, [_count("elapsed"), _count("left")], timer)), 1).step("APPLY")
    assert run.read("elapsed", "left") == [(0, INT64_MAX)]
    live = _timer(run, 0)
    live.elapsed_ticks, live.duration_remaining = INT64_MAX - 1, 1
    assert run.step("WAIT").read("elapsed", "left") == [(INT64_MAX, 0)]
    assert not run.env.effect_manager.effects_in_world(0)


@pytest.mark.parametrize(
    ("command", "refusal"),
    [
        (modify("ratio", "elapsed_ticks"), "Type mismatch for path 'ratio': expected float, got int"),
        (modify("ratio", "if true then duration_remaining else 0.5"), "Got int .true. and float .false."),
        ({"switch": "elapsed_ticks", "cases": [{"when": "2.0", "do": []}], "default": []}, "switch is int, case is float"),
    ],
)
def test_a_refused_mix_of_types_says_how_to_write_it(tmp_path: Path, command: dict[str, Any], refusal: str) -> None:
    with pytest.raises(CompilationError, match=rf"(?s)effects\.yaml:\d+.*'timer'.*{refusal}\. Multiply the int by 1\.0"):
        compile_pack(_pack(tmp_path, [member("ratio")], effect("timer", on_tick=[command])))


def test_a_float_written_to_an_int_gets_no_such_advice(tmp_path: Path) -> None:
    with pytest.raises(CompilationError, match="expected int, got float") as refused:
        compile_pack(_pack(tmp_path, [_count("whole")], effect("timer", on_tick=[modify("whole", "duration_remaining / 2")])))
    assert "Multiply" not in str(refused.value)


@pytest.fixture
def reading_pack(tmp_path: Path) -> Path:
    # Legal under both readings of the counters, so only their meaning separates the artifacts.
    return _pack(tmp_path, [_flag("same")], effect("timer", on_tick=[modify("same", f"elapsed_ticks == {FLOAT32_EXACT}")]))


def _use_float_counters(patch: pytest.MonkeyPatch) -> None:
    for module in (schema_hashes, checkpoint_utils, compiled_module):
        patch.setattr(module, "EXPRESSION_SEMANTICS_VERSION", "consumer-snapshot-v2")
    for name in COUNTERS:
        patch.setitem(references.EFFECT_LOCALS, name, "float")


def test_an_artifact_with_float_counters_is_refused(reading_pack: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The loader proves each hook again, so its agreement with the compiler does not rest on the version alone."""
    with monkeypatch.context() as earlier:
        _use_float_counters(earlier)
        payload = compile_pack(reading_pack).to_dict()
        CompiledUniverse.from_dict(payload)
    with pytest.raises(ValueError, match="effects.yaml.*context disagrees with its checked declaration"):
        CompiledUniverse.from_dict(payload)
    with monkeypatch.context() as earlier:
        _use_float_counters(earlier)
        earlier.setattr(compiled_module, "COMPILED_SCHEMA_VERSION", "1.99")
        payload = compile_pack(reading_pack).to_dict()
    with pytest.raises(ValueError, match="schema mismatch.*consumer-snapshot-v4.*`elapsed_ticks` and `duration_remaining` as exact ints"):
        CompiledUniverse.from_dict(payload)


def test_a_checkpoint_with_float_counters_is_refused(reading_pack: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def stamped(universe: CompiledUniverse) -> dict[str, Any]:
        checkpoint: dict[str, Any] = {"version": checkpoint_utils.CHECKPOINT_FORMAT_VERSION}
        checkpoint_utils.attach_universe_metadata(checkpoint, universe, LEVEL)
        return checkpoint

    with monkeypatch.context() as earlier:
        _use_float_counters(earlier)
        prior = stamped(compile_pack(reading_pack))
    universe = compile_pack(reading_pack)
    current = stamped(universe)
    assert checkpoint_utils.assert_checkpoint_identity(current, universe, LEVEL)
    moved = {key for key, value in current.items() if prior[key] != value}
    assert moved == {"vfs_hash", "expression_semantics", "effects_hash"}
    reason = "'consumer-snapshot-v2' are incompatible.*'consumer-snapshot-v4'.*`elapsed_ticks` and `duration_remaining` as exact ints"
    with pytest.raises(ValueError, match=reason):
        checkpoint_utils.assert_checkpoint_identity(prior, universe, LEVEL)
