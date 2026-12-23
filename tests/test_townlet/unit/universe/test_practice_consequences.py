"""What a change of practice stage does to pay and movement, and which changes can never happen, is said before training."""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

import pytest

from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, compile_pack, copy_counters, edit, line_of
from townlet.curriculum.practice_state import PracticeState
from townlet.demo.runner import DemoRunner
from townlet.universe.__main__ import main
from townlet.universe.advisories import level_advisories
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.practice_reach import MAX_READINGS, StageCounts, stage_counts
from townlet.universe.error_codes import DiagnosticSeverity, ErrorCode
from townlet.universe.errors import CompilationMessage, compilation_advisories
from townlet.universe.inspection import execution_lines, execution_summary

PRACTICE = f"{LEVEL_FILES}/practice.yaml"
DRIVE = f"{LEVEL_FILES}/drive.yaml"
LEARNER = f"{LEVEL_FILES}/learner.yaml"
RUN = f"{LEVEL_FILES}/run.yaml"
TO_FAR = "window_count == 10 and window_sum >= 8.0"
TO_NEAR = "window_count == 10 and window_sum <= 3.0"
DOUBLE_PAY = "where(open_counter == 1, 2.0, 1.0)"
STANDARD_MOVE = '        - {return: "move"}'
CURIOSITY = (
    "strategy: rnd\n    scope: shared\n    base_weight: 0.1\n    weight: '{weight}'\n    initial_weight: 1.0\n"
    "    rnd_config: {{feature_dim: 8, learning_rate: 0.0001, predictor_batch_size: 32}}"
)


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    return copy_counters(tmp_path)


def _weight(pack: Path, weight: str) -> None:
    edit(pack, DRIVE, '    eligibility: continuing\n    weight: "1.0"', f'    eligibility: continuing\n    weight: "{weight}"')


def _shaping(pack: Path, value: str) -> None:
    edit(pack, DRIVE, "shaping: []", f'shaping:\n  - {{id: closeness, kind: potential, value: "{value}"}}')


def _curiosity(pack: Path, weight: str) -> None:
    edit(pack, LEARNER, "strategy: none", CURIOSITY.format(weight=weight))


def _helper(pack: Path, name: str, body: str) -> None:
    """A function of the pack that takes nothing and returns a number."""
    entry = f"    - name: {name}\n      parameters: {{}}\n      returns: scalar\n      writes: []\n"
    entry += f'      body:\n        - {{return: "{body}"}}\n'
    edit(pack, "functions.yaml", "  functions:\n", f"  functions:\n{entry}")


def _readers(compiled: CompiledUniverse) -> set[tuple[tuple[str, ...], str, str]]:
    rows = execution_summary(compiled, LEVEL)["practice"]["readers"]
    return {(tuple(row["via"]), row["reader"], row["location"]) for row in rows}


def _warnings(compiled: CompiledUniverse, code: ErrorCode) -> list[CompilationMessage]:
    return [issue for issue in compilation_advisories(compiled, None) if issue.code == code]


def _outcomes(pack: Path) -> list[CompilationMessage]:
    return _warnings(compile_pack(pack), ErrorCode.PRACTICE_CHANGES_OUTCOME)


def _idle(pack: Path) -> list[CompilationMessage]:
    return _warnings(compile_pack(pack), ErrorCode.PRACTICE_CONDITION_NEVER_HOLDS)


# -- readers -------------------------------------------------------------------------------


def test_a_reward_term_is_listed_with_its_field_and_line(pack: Path) -> None:
    _weight(pack, DOUBLE_PAY)
    compiled = compile_pack(pack)
    row = ((), "drive:extrinsic[0].weight", line_of(pack, DRIVE, DOUBLE_PAY))
    assert row in _readers(compiled)
    assert f"open_counter is read by {row[1]} at {row[2]}" in "\n".join(execution_lines(execution_summary(compiled, LEVEL)))


@pytest.mark.parametrize("field", ["when", "value"])
def test_every_field_of_a_reward_term_is_searched(pack: Path, field: str) -> None:
    old, new = {"when": ("when: 'true'\n    value: '1.0'", "when: 'open_counter == 1'\n    value: '1.0'")}.get(
        field, ("value: '1.0'", "value: '1.0 * open_counter'")
    )
    edit(pack, DRIVE, old, new)
    assert ((), f"drive:extrinsic[1].{field}", line_of(pack, DRIVE, "open_counter")) in _readers(compile_pack(pack))


def test_a_potential_is_listed_through_the_formula_it_reads(pack: Path) -> None:
    _shaping(pack, "0.5 * far_is_open")
    assert (("far_is_open",), "drive:shaping[0].value", line_of(pack, DRIVE, "closeness")) in _readers(compile_pack(pack))


def test_a_reward_is_listed_through_the_function_it_calls(pack: Path) -> None:
    _helper(pack, "pay_rate", "1.0 + far_is_open")
    _weight(pack, "pay_rate()")
    assert (("far_is_open",), "drive:extrinsic[0].weight", line_of(pack, DRIVE, "pay_rate()")) in _readers(compile_pack(pack))


def test_the_curiosity_weight_is_listed(pack: Path) -> None:
    _curiosity(pack, DOUBLE_PAY)
    assert ((), "learner:intrinsic.weight", line_of(pack, LEARNER, DOUBLE_PAY)) in _readers(compile_pack(pack))


def test_a_movement_function_is_listed_at_the_line_that_reads(pack: Path) -> None:
    """The lowered program holds each formula written out. The list still names the formula."""
    reads = '        - {let: speed, value: "1.0 + far_is_open"}\n        - {return: "move * speed"}'
    edit(pack, "functions.yaml", STANDARD_MOVE, reads)
    row = (("far_is_open",), "movement function standard_move", line_of(pack, "functions.yaml", "let: speed"))
    assert row in _readers(compile_pack(pack))


def test_a_movement_function_is_listed_through_its_helper(pack: Path) -> None:
    _helper(pack, "speed", "1.0 + open_counter")
    edit(pack, "functions.yaml", STANDARD_MOVE, '        - {return: "move * speed()"}')
    row = ((), "movement function standard_move", line_of(pack, "functions.yaml", "1.0 + open_counter"))
    assert row in _readers(compile_pack(pack))


def test_a_value_that_movement_drops_is_not_listed(pack: Path) -> None:
    """Nothing uses the local, so the compiled movement never reads the setting."""
    writes = (
        '      writes: [served]\n      body:\n        - {let: unused, value: "1.0 + open_counter"}\n'
        '        - {modify: served, value: "served"}\n'
    )
    edit(pack, "functions.yaml", "      writes: []\n      body:\n", writes)
    assert not [row for row in _readers(compile_pack(pack)) if "movement" in row[1]]


def test_a_measure_that_names_the_setting_is_listed(pack: Path) -> None:
    edit(pack, f"{LEVEL_FILES}/measures.yaml", "source: {terminal: goal, stat: rate}", "source: {variable: far_is_open, stat: final}")
    row = (("far_is_open",), "measures:goal_rate.source.variable", line_of(pack, f"{LEVEL_FILES}/measures.yaml", "far_is_open"))
    assert row in _readers(compile_pack(pack))


def test_a_rules_own_fact_is_not_a_setting_of_the_same_name(pack: Path) -> None:
    """`stage` in a practice rule is the plan's own count, whatever the pack calls its variables."""
    for file in ("variables.yaml", PRACTICE, f"{LEVEL_FILES}/affordances.yaml"):
        path = pack / file
        path.write_text(path.read_text().replace("open_counter", "stage"))
    edit(pack, PRACTICE, TO_FAR, f"stage == 0 and {TO_FAR}")
    readers = {reader for _, reader, _ in _readers(compile_pack(pack))}
    assert "affordances:affordances[0].available_when" in readers
    assert not [reader for reader in readers if reader.startswith("practice:")]


# -- a changed payment ---------------------------------------------------------------------


def test_the_shipped_plan_only_opens_another_counter_and_gets_no_warning(pack: Path) -> None:
    assert _outcomes(pack) == [] and _idle(pack) == []


def test_a_changed_payment_names_the_term_the_path_and_the_mixed_batch(pack: Path) -> None:
    _helper(pack, "pay_rate", "1.0 + far_is_open")
    _weight(pack, "pay_rate()")
    (found,) = _outcomes(pack)
    assert found.severity is DiagnosticSeverity.WARNING
    assert found.location == line_of(pack, DRIVE, "pay_rate()")
    assert found.field_path == f"levels/{LEVEL}/drive:extrinsic[0].weight"
    assert "'elapsed'" in found.message
    assert "open_counter → far_is_open → drive:extrinsic[0].weight" in found.message
    assert "keep their original payments" in found.message
    assert "a sampled batch can mix payments from 'near' and 'far'" in found.message


def test_a_rule_that_separates_the_stages_never_mixes_them(pack: Path) -> None:
    _weight(pack, DOUBLE_PAY)
    edit(pack, PRACTICE, 'eligible: "true"', 'eligible: "collected_stage == active_stage"')
    (found,) = _outcomes(pack)
    assert "keep their original payments" in found.message
    assert "can mix" not in found.message and "never puts both in one batch" in found.message


def test_a_potential_and_the_curiosity_weight_are_payments_too(pack: Path) -> None:
    _shaping(pack, "0.5 * far_is_open")
    _curiosity(pack, DOUBLE_PAY)
    potential, curiosity = _outcomes(pack)
    assert "'closeness'" in potential.message and "original payments" in potential.message
    assert "curiosity weight" in curiosity.message and "original payments" in curiosity.message
    assert curiosity.location == line_of(pack, LEARNER, DOUBLE_PAY)


def test_changed_movement_keeps_the_results_already_in_replay(pack: Path) -> None:
    edit(pack, "functions.yaml", STANDARD_MOVE, f'        - {{return: "move * {DOUBLE_PAY}"}}')
    (found,) = _outcomes(pack)
    assert "movement function 'standard_move'" in found.message
    assert "keep the results of their original moves" in found.message
    assert "a sampled batch can mix results from 'near' and 'far'" in found.message
    assert found.location == line_of(pack, "functions.yaml", DOUBLE_PAY)


def test_a_function_that_reads_a_setting_twice_is_reported_once(pack: Path) -> None:
    reads = '        - {let: speed, value: "1.0 + open_counter"}\n        - {return: "move * speed * where(open_counter == 1, 2.0, 1.0)"}'
    edit(pack, "functions.yaml", STANDARD_MOVE, reads)
    (found,) = _outcomes(pack)
    assert found.location == line_of(pack, "functions.yaml", "let: speed")


@pytest.mark.parametrize(
    "change",
    [
        lambda pack: (_weight(pack, DOUBLE_PAY), edit(pack, PRACTICE, "open_counter: 1}", "open_counter: 0}")),
        lambda pack: (_weight(pack, "0.0"), edit(pack, DRIVE, "value: '(-0.05)'", "value: '1.0 * open_counter'")),
        lambda pack: (_shaping(pack, "far_is_open"), edit(pack, DRIVE, 'delivery: "combined"', 'delivery: "extrinsic"')),
        lambda pack: (_curiosity(pack, DOUBLE_PAY), edit(pack, DRIVE, 'delivery: "combined"', 'delivery: "extrinsic"')),
    ],
    ids=["same value in every stage", "zero weight", "undelivered shaping", "undelivered curiosity"],
)
def test_a_payment_that_cannot_change_gets_no_warning(pack: Path, change) -> None:
    change(pack)
    assert _outcomes(pack) == []


def test_a_function_that_only_a_disabled_action_runs_gets_no_warning(pack: Path) -> None:
    """The level leaves WAIT out. The list still shows the reader."""
    slow = (
        "    - name: slow_move\n      parameters: {move: vector}\n      returns: vector\n      writes: []\n"
        f'      body:\n        - {{return: "move * {DOUBLE_PAY}"}}\n'
    )
    edit(pack, "functions.yaml", "  functions:\n", f"  functions:\n{slow}")
    edit(
        pack,
        "movement.yaml",
        "    - commands: all\n",
        "    - {commands: [WAIT], move: slow_move, after_move: null}\n    - commands: [UP, DOWN, LEFT, RIGHT, INTERACT]\n",
    )
    assert len(_outcomes(pack)) == 1
    edit(pack, f"{LEVEL_FILES}/level.yaml", "custom: [WAIT]", "custom: []")
    compiled = compile_pack(pack)
    assert _warnings(compiled, ErrorCode.PRACTICE_CHANGES_OUTCOME) == []
    assert "movement function slow_move" in {reader for _, reader, _ in _readers(compiled)}


# -- a condition that never holds ----------------------------------------------------------


def test_more_samples_than_the_window_holds_never_come(pack: Path) -> None:
    edit(pack, PRACTICE, "size: 10", "size: 5")
    far, near = _idle(pack)
    assert far.severity is DiagnosticSeverity.WARNING
    assert far.location == line_of(pack, PRACTICE, "from: near") and near.location == line_of(pack, PRACTICE, "from: far")
    assert far.field_path == f"levels/{LEVEL}/practice:transitions[0].when"
    assert "'near' → 'far'" in far.message and "window_count is at most 5, the window size" in far.message


@pytest.mark.parametrize(
    ("size", "rule", "idle"),
    [
        (5, "window_count == 5", False),
        (5, "window_count == 6", True),
        (5, "window_count >= 5 and window_sum >= 100.0", False),
        (5, "window_count >= 6 or window_sum >= 100.0", False),
        (5, "not (window_count <= 5)", True),
        (5, "window_count < 1", True),
        (5, "window_count == 5 and window_count == 4", True),
        (5, "window_sum > 1.0 and window_sum < 0.0", False),
        # Five worlds and 60 episodes. The first stage can be held for all of them.
        (10, "batches_at_stage == 60", False),
        (10, "batches_at_stage == 61", True),
        (10, "samples_at_stage == 300", False),
        (10, "samples_at_stage == 301", True),
        # The counts are checked together: two batches supply at most ten samples.
        (10, "batches_at_stage == 2 and samples_at_stage == 10", False),
        (10, "batches_at_stage == 2 and samples_at_stage == 11", True),
        (10, "samples_at_stage == 4 and window_count == 4", False),
        (10, "samples_at_stage == 4 and window_count == 5", True),
        (10, "batches_at_stage == 1 and window_count == 6 and window_sum > 0.0", True),
        (10, "stage == 1", True),
        (10, "false", True),
        # No value at a count of one, so nothing is proved.
        (10, "1 / (window_count - 1) > 100.0", False),
    ],
)
def test_the_edges_of_the_window_and_the_horizon(pack: Path, size: int, rule: str, idle: bool) -> None:
    edit(pack, PRACTICE, "size: 10", f"size: {size}")
    edit(pack, PRACTICE, TO_FAR, rule)
    edit(pack, PRACTICE, TO_NEAR, "true")
    assert len(_idle(pack)) == idle


def test_a_later_stage_has_the_episodes_that_are_left(pack: Path) -> None:
    edit(pack, PRACTICE, TO_FAR, "true")
    edit(pack, PRACTICE, TO_NEAR, "batches_at_stage == 59")
    assert _idle(pack) == []
    edit(pack, PRACTICE, "batches_at_stage == 59", "batches_at_stage == 60")
    (found,) = _idle(pack)
    assert "'far' → 'near'" in found.message and "batches_at_stage is at most 59" in found.message


def test_a_stage_that_the_run_is_too_short_to_reach(pack: Path) -> None:
    edit(pack, PRACTICE, TO_FAR, "true")
    edit(pack, PRACTICE, TO_NEAR, "true")
    edit(pack, RUN, "episodes: 60", "episodes: 1")
    (found,) = _idle(pack)
    assert "'far' → 'near'" in found.message and "1 episode" in found.message


def test_a_kept_window_holds_samples_from_before_the_change(pack: Path) -> None:
    rule = "batches_at_stage == 1 and window_count == 10"
    edit(pack, PRACTICE, TO_FAR, "window_count == 10")
    edit(pack, PRACTICE, TO_NEAR, rule)
    (found,) = _idle(pack)
    assert "'far' → 'near'" in found.message
    edit(pack, PRACTICE, "on_change: clear", "on_change: keep")
    assert _idle(pack) == []


def test_a_table_too_large_to_check_proves_nothing(pack: Path) -> None:
    """Each count alone could still be checked. Only the pair is too large."""
    edit(pack, RUN, "episodes: 60", f"episodes: {MAX_READINGS}")
    edit(pack, PRACTICE, TO_FAR, "samples_at_stage == batches_at_stage * 6")
    assert _idle(pack) == []
    edit(pack, PRACTICE, "samples_at_stage == batches_at_stage * 6", f"samples_at_stage > 5 and batches_at_stage > {MAX_READINGS}")
    assert len(_idle(pack)) == 1


@pytest.mark.parametrize("on_change", ["clear", "keep"])
@pytest.mark.parametrize("size", [1, 3, 5])
def test_the_table_holds_every_count_that_real_play_can_produce(pack: Path, on_change: str, size: int) -> None:
    """Every order of samples and changes over three batches of two worlds, moved on by the state that training uses."""
    episodes, worlds = 3, 2
    names = ("window_count", "batches_at_stage", "samples_at_stage")
    edit(pack, PRACTICE, "window: {size: 10, on_change: clear}", f"window: {{size: {size}, on_change: {on_change}}}")
    seen: dict[int, set[tuple[int, ...]]] = {0: set(), 1: set()}
    first, second = TO_FAR, TO_NEAR
    for leave_near, leave_far in itertools.product(range(1, episodes + 1), repeat=2):
        edit(pack, PRACTICE, first, f"batches_at_stage == {leave_near}")
        edit(pack, PRACTICE, f'to: near, order: 1, when: "{second}', f'to: near, order: 1, when: "batches_at_stage >= {leave_far}')
        first, second = f"batches_at_stage == {leave_near}", f"batches_at_stage >= {leave_far}"
        program = compile_pack(pack).get_level(LEVEL).practice_program
        assert program is not None
        for added in itertools.product(range(worlds + 1), repeat=episodes):
            state = PracticeState.initial(program)
            for batch, count in enumerate(added):
                samples = [1.0] * count + [None] * (worlds - count)
                state, decision = state.accept(program, batch_episode=batch, samples=samples)
                if count:
                    seen[decision.stage].add((decision.window_count, decision.batches_at_stage, decision.samples_at_stage))
    for stage, readings in seen.items():
        counts = stage_counts(program, stage, worlds=worlds, episodes=episodes)
        assert counts is not None and readings
        for width in (1, 2, 3):
            for chosen in itertools.combinations(range(3), width):
                table = counts.table(frozenset(names[index] for index in chosen))
                assert table is not None
                rows = set(zip(*(table[names[index]].tolist() for index in chosen), strict=True))
                played = {tuple(reading[index] for index in chosen) for reading in readings}
                assert played <= rows
                if stage == 0 and on_change == "clear":
                    assert played == rows  # Nothing that cannot happen, so the check misses no simple fault.


def test_counts_as_large_as_a_run_may_declare_do_not_overflow() -> None:
    counts = StageCounts(stage=0, batches=2**63 - 1, samples=(2**63 - 1) ** 2, window=4, window_size=4, worlds=2**63 - 1, carried=False)
    table = counts.table(frozenset({"window_count"}))
    assert table is not None and table["window_count"].tolist() == [1, 2, 3, 4]
    assert counts.table(frozenset({"batches_at_stage"})) is None


# -- where the warnings appear -------------------------------------------------------------


def test_fresh_and_cached_compiles_inspection_and_preflight_agree(pack: Path, tmp_path: Path, caplog, capsys) -> None:
    _weight(pack, DOUBLE_PAY)
    edit(pack, "functions.yaml", STANDARD_MOVE, f'        - {{return: "move * {DOUBLE_PAY}"}}')
    edit(pack, PRACTICE, "size: 10", "size: 5")
    codes = {ErrorCode.PRACTICE_CHANGES_OUTCOME, ErrorCode.PRACTICE_CONDITION_NEVER_HOLDS}

    def found(compiled: CompiledUniverse) -> list[CompilationMessage]:
        return [issue for issue in compilation_advisories(compiled, None) if issue.code in codes]

    fresh = UniverseCompiler().compile(pack)
    assert (pack / ".compiled").is_dir()
    cached = UniverseCompiler().compile(pack)
    expected = found(fresh)
    assert len(expected) == 4 and found(cached) == expected
    assert found(CompiledUniverse.from_dict(fresh.to_dict())) == expected
    assert main(["inspect", str(pack), "--level", LEVEL]) == 0
    printed = capsys.readouterr().out
    assert all(issue.message in printed for issue in expected)
    caplog.set_level(logging.WARNING, logger="townlet.demo.runner")
    with DemoRunner(pack, tmp_path / "metrics.db", tmp_path / "models", level_name=LEVEL) as runner:
        caplog.clear()
        runner._report_preflight()
    assert all(issue.message in caplog.text for issue in expected)


@pytest.mark.parametrize(("episodes", "idle"), [(60, True), (61, False), (0, False)])
def test_preflight_judges_the_episodes_this_launch_will_play(pack: Path, tmp_path: Path, caplog, episodes: int, idle: bool) -> None:
    edit(pack, PRACTICE, TO_FAR, "batches_at_stage == 61")
    caplog.set_level(logging.WARNING, logger="townlet.demo.runner")
    with DemoRunner(pack, tmp_path / "metrics.db", tmp_path / "models", level_name=LEVEL, max_episodes=episodes) as runner:
        caplog.clear()
        runner._report_preflight()
    assert ("PRACTICE_CONDITION_NEVER_HOLDS" in caplog.text) is idle


def test_the_warnings_change_no_identity(pack: Path) -> None:
    """Asking for them leaves the artifact as it was."""
    _weight(pack, DOUBLE_PAY)
    compiled = compile_pack(pack)
    before = compiled.to_dict()
    assert list(level_advisories(compiled, compiled.get_level(LEVEL), compiled.source_map, episodes=60))
    assert compiled.to_dict() == before


@pytest.mark.parametrize("code", ["PRACTICE_CHANGES_OUTCOME", "PRACTICE_CONDITION_NEVER_HOLDS"])
def test_each_warning_links_to_its_help(code: str) -> None:
    link = ErrorCode(code).help_ref
    assert link is not None
    page, _, anchor = link.partition("#")
    text = (Path(__file__).resolve().parents[4] / page).read_text()
    heading = next(line for line in text.splitlines() if line.startswith("#") and line.lstrip("# ").lower().replace(" ", "-") == anchor)
    assert f"`{code}`" in text.split(heading, 1)[1].split("\n## ", 1)[0]
