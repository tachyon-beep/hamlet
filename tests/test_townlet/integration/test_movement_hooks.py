"""A declared function decides every agent's move, and another can react to where the agent ended up."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from shutil import copytree, ignore_patterns
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.command_pack import (
    LEVEL,
    CommandRun,
    compile_pack,
    edit_yaml,
    member,
    modify,
    shorten_run,
    write_command_pack,
)
from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_vector_action_episode
from tests.test_townlet.helpers.movement import STANDARD_MOVE
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.demo.trial_inputs import input_sites
from townlet.substrate.base import MoveRequestError
from townlet.training.checkpoint_utils import load_checkpoint_publication
from townlet.universe.authoring import compile_result
from townlet.universe.behavior_check import check
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationMessage, compilation_advisories
from townlet.universe.inspection import execution_lines, execution_summary, possible_writers
from townlet.vfs.functions import FunctionProgram
from townlet.world.expression.domain import ExpressionDomainError

ROOT = Path(__file__).resolve().parents[3]
AFTER = {"asked": "vector", "decided": "vector", "travelled": "vector"}


def move(name: str, result: str, *body: dict, writes: Sequence[str] = ()) -> dict[str, Any]:
    return {"name": name, "parameters": {"move": "vector"}, "returns": "vector", "writes": [*writes], "body": [*body, {"return": result}]}


def after(name: str, *body: dict, writes: Sequence[str]) -> dict[str, Any]:
    return {"name": name, "parameters": AFTER, "returns": None, "writes": [*writes], "body": [*body]}


def attach(pack: Path, *functions: dict[str, Any], rows: Sequence[tuple[Any, str, str | None]]) -> Path:
    """Declare ``functions`` beside the standard one and attach each ``(commands, move, after_move)`` row."""
    body = {"functions": {"version": "1.0", "functions": [STANDARD_MOVE, *functions]}}
    (pack / "functions.yaml").write_text(yaml.safe_dump(body, sort_keys=False))
    attachments = [{"commands": commands, "move": name, "after_move": then} for commands, name, then in rows]
    (pack / "movement.yaml").write_text(yaml.safe_dump({"movement": {"version": "1.0", "attachments": attachments}}, sort_keys=False))
    return pack


def spawn_at(pack: Path, *cell: int) -> None:
    edit_yaml(pack / f"levels/{LEVEL}/arena.yaml", lambda d: d["arena"].update(spawn={"type": "fixed", "at": [*cell]}))


def rule(name: str, phase: str, target: str, value: str) -> dict[str, Any]:
    write = {"variable_id": target, "expression": value, "composition": "overwrite"}
    write.update(condition=None, clamp=None, phase=None, priority=None, telemetry_label=None)
    return {"id": name, "priority": None, "phase": phase, "condition": None, "writes": [write]}


@pytest.fixture
def pack(tmp_path):
    return write_command_pack(tmp_path, {})


def test_each_stage_of_a_tick_reads_what_the_stages_before_it_committed(tmp_path):
    seen = [member(f"at_{stage}") for stage in ("move", "after", "list", "rule")]
    pack = write_command_pack(
        tmp_path,
        {"NOTE": [modify("at_list", "level"), modify("level", "level + 0.5")]},
        members=[member("level", bounds=[0.0, 10.0]), *seen],
    )
    append_rules(
        pack,
        [rule("open", "before_movement", "level", "4.0"), rule("close", "after_movement", "at_rule", "level")],
        pack / f"levels/{LEVEL}/rules.yaml",
    )
    attach(
        pack,
        move("lift", "move", modify("at_move", "level"), modify("level", "level + 100.0"), writes=["at_move", "level"]),
        after("settle", modify("at_after", "level"), modify("level", "level - 3.0"), writes=["at_after", "level"]),
        rows=[("all", "lift", "settle")],
    )
    run = CommandRun(compile_pack(pack), 2).step("NOTE", "NOTE")
    # The move function's 104 is held to 10 when it commits, not when the after-move function has run too.
    assert run.read("at_move", "at_after", "at_list", "at_rule", "level") == [(4.0, 10.0, 7.0, 7.5, 7.5)] * 2


def test_position_functions_read_the_start_then_the_landing_place(tmp_path):
    pack = write_command_pack(tmp_path, {}, members=[member("before"), member("landed"), member("gone")])
    spawn_at(pack, 1, 2)  # The station is at (1, 1).
    attach(
        pack,
        move("push", "move + vector(0.0, 1.0)", modify("before", 'distance_to_affordance("energy_station")'), writes=["before"]),
        after(
            "look",
            modify("landed", 'distance_to_affordance("energy_station")'),
            modify("gone", "gather(travelled, 1) + 10.0 * gather(asked, 1)"),
            writes=["landed", "gone"],
        ),
        rows=[("all", "push", "look")],
    )
    run = CommandRun(compile_pack(pack), 2).step("DOWN", "WAIT")
    assert run.env.positions.tolist() == [[1, 4], [1, 3]]
    assert run.read("before", "landed", "gone") == [(1.0, 3.0, 12.0), (1.0, 2.0, 1.0)]


def test_a_function_can_ask_which_action_was_taken(pack):
    (pack / f"levels/{LEVEL}/rules.yaml").unlink()  # No rule asks for the action either.
    spawn_at(pack, 1, 1)  # INTERACT is legal at the station.
    attach(pack, move("skid", 'where(acted("WAIT"), vector(1.0, 0.0), move)'), rows=[("all", "skid", None)])
    run = CommandRun(compile_pack(pack), 3).step("WAIT", "INTERACT", "UP")
    assert run.env.positions.tolist() == [[2, 1], [1, 1], [1, 0]]


def test_two_levels_of_one_pack_fall_at_different_rates(tmp_path):
    pack = copytree(ROOT / "configs/default_curriculum", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    moon, planet = "L1_full_observability", "L2_partial_observability"
    attach(pack, move("drift", "move + vector(0.0, 1.0)"), move("fall", "move + vector(0.0, 2.0)"), rows=[("all", "fall", None)])
    own = {"movement": {"version": "1.0", "attachments": [{"commands": "all", "move": "drift", "after_move": None}]}}
    (pack / f"levels/{moon}/movement.yaml").write_text(yaml.safe_dump(own))
    edit_yaml(pack / "arena.yaml", lambda d: d["arena"].update(spawn={"type": "fixed", "at": [0, 0]}))
    compiled = compile_pack(pack)
    rows = {}
    for level in (moon, planet):
        env, step = start_vector_action_episode(compiled, level=level, worlds=("a", "b"))
        for _ in range(2):
            step(torch.full((2,), env.action_ids["WAIT"]))
        rows[level] = env.positions.tolist()
    assert rows == {moon: [[0, 2]] * 2, planet: [[0, 4]] * 2}


def test_different_actions_run_different_functions_on_one_variable(tmp_path):
    pack = write_command_pack(tmp_path, {}, members=[member("made")])
    spawn_at(pack, 2, 2)
    names = [
        action.name for action in compile_pack(pack).get_level(LEVEL).runtime_action_space.actions if action.name not in ("UP", "DOWN")
    ]
    attach(
        pack,
        move("one", "move", modify("made", "made + 1.0"), writes=["made"]),
        move("two", "move * 2.0", modify("made", "made + 2.0"), writes=["made"]),
        rows=[(["UP"], "one", None), (["DOWN"], "two", None), (names, "standard_move", None)],
    )
    run = CommandRun(compile_pack(pack), 3).step("UP", "DOWN", "LEFT")
    assert run.read("made") == [(1.0,), (2.0,), (0.0,)]
    assert run.env.positions.tolist() == [[2, 1], [2, 4], [1, 2]]


@pytest.mark.parametrize("worlds", [1, 64])
def test_work_grows_with_programs_and_not_with_worlds_or_actions(tmp_path, monkeypatch, worlds):
    pack = write_command_pack(tmp_path, {f"EXTRA_{index}": [] for index in range(3)}, members=[member("made")])
    calls: list[int] = []
    run_program = FunctionProgram.run

    def counted(self, context, inputs, mask, *, literals):
        calls.append(len(mask))
        return run_program(self, context, inputs, mask, literals=literals)

    monkeypatch.setattr(FunctionProgram, "run", counted)
    lanes = ["WAIT", "EXTRA_0", "EXTRA_1", "EXTRA_2"]
    names = [lanes[lane % len(lanes)] for lane in range(worlds)]

    def evaluations() -> list[int]:
        run = CommandRun(compile_pack(pack), worlds)
        assert run.env.action_dim == 16
        calls.clear()
        run.step(*names)
        return list(calls)

    assert evaluations() == []  # The standard function hands its input back and nothing runs after.
    tally = modify("made", "made + 1.0")
    attach(pack, move("same", "move * 1.0"), after("tally", tally, writes=["made"]), rows=[("all", "same", "tally")])
    assert evaluations() == [worlds, worlds]
    # Three names, one program. An action that attaches null adds nothing.
    rest = [action.name for action in compile_pack(pack).get_level(LEVEL).runtime_action_space.actions][2:]
    attach(
        pack,
        move("same", "move * 1.0"),
        move("alike", "move * 1.0"),
        after("tally", tally, writes=["made"]),
        rows=[(["UP"], "same", None), (["DOWN"], "alike", "tally"), (rest, "same", None)],
    )
    assert evaluations() == [worlds, worlds]


def _syncs(monkeypatch) -> list[str]:
    seen: list[str] = []
    for name in ("item", "tolist", "__bool__", "__int__", "__float__", "nonzero"):
        original = getattr(torch.Tensor, name)

        def noted(self, *args, _name=name, _original=original, **kwargs):
            # Reading the rows a check already found costs nothing more when there are none.
            if not (_name == "tolist" and seen[-1:] == ["nonzero"]):
                seen.append(_name)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, noted)
    return seen


@pytest.mark.parametrize("hooked", [False, True])
def test_the_host_reads_the_same_few_values_for_any_number_of_worlds(tmp_path, monkeypatch, hooked):
    pack = write_command_pack(tmp_path, {}, members=[member("made")])
    if hooked:
        attach(
            pack,
            move("same", "move * 1.0"),
            after("tally", modify("made", "made + 1.0"), writes=["made"]),
            rows=[("all", "same", "tally")],
        )
    universe = compile_pack(pack)
    counts = []
    for worlds in (1, 64):
        env = CommandRun(universe, worlds).env
        actions = torch.full((worlds,), env.action_ids["UP"])
        with monkeypatch.context() as patch:
            seen = _syncs(patch)
            env._action_executor._travel(env.movement_runner, actions, ~env.dones)
        counts.append(seen)
    assert counts[0] == counts[1]
    assert len(counts[0]) <= (3 if hooked else 1), counts


def test_the_choices_offered_follow_the_action_and_not_the_function(tmp_path, monkeypatch):
    pack = write_command_pack(tmp_path, {}, members=[member("gust", 1.0)])
    spawn_at(pack, 0, 0)
    calm = CommandRun(compile_pack(pack), 2)
    attach(pack, move("blown", "move + vector(gust, gust)", writes=[]), rows=[("all", "blown", None)])
    windy = CommandRun(compile_pack(pack), 2)

    def refuse(*args, **kwargs):
        raise AssertionError("Building a mask ran a move function")

    with monkeypatch.context() as patch:
        patch.setattr(FunctionProgram, "run", refuse)
        masks = windy.env.get_action_masks()
    assert torch.equal(masks, calm.env.get_action_masks())
    assert not masks[0, windy.env.action_ids["UP"]] and masks[0, windy.env.action_ids["DOWN"]]
    assert torch.equal(windy.env._get_observations(), calm.env._get_observations())
    windy.step("WAIT", "RIGHT")
    assert windy.env.positions.tolist() == [[1, 1], [2, 1]]


def test_a_push_is_not_a_chosen_move(tmp_path):
    """The pack charges 0.02 for ``acted_movement()``, which keeps meaning that the agent chose to move."""
    pack = write_command_pack(tmp_path, {})
    spawn_at(pack, 2, 2)
    attach(pack, move("push", "move + vector(1.0, 0.0)"), rows=[("all", "push", None)])
    run = CommandRun(compile_pack(pack), 2).step("WAIT", "DOWN")
    assert run.env.positions.tolist() == [[3, 2], [3, 3]]
    assert [energy for (energy,) in run.read("energy")] == pytest.approx([0.99, 0.97])


def test_a_worker_blown_out_of_reach_loses_the_job(tmp_path):
    windy = {"OPEN_DOOR": [{"modify": "outside", "value": "1.0"}]}
    pack = write_command_pack(tmp_path, windy, members=[member("elapsed"), member("cut"), member("done"), member("outside")])
    spawn_at(pack, 1, 1)
    station = pack / f"levels/{LEVEL}/affordances.yaml"
    edit_yaml(station, lambda d: d["affordances"]["affordances"][0].update(interaction_type="multi_tick", duration_ticks=3))
    append_rules(
        pack,
        [
            rule("made", "before_movement", "elapsed", "elapsed + 1.0"),
            rule("watch", "tick", "cut", 'where(interrupted("energy_station"), elapsed, cut)'),
            rule("finish", "tick", "done", 'where(completed("energy_station"), elapsed, done)'),
        ],
        pack / f"levels/{LEVEL}/rules.yaml",
    )
    # World 1 opens the door, and its gust comes on the third tick of the job.
    gust = "move + where(elapsed == 4.0 and outside > 0.0, vector(2.0, 0.0), vector(0.0, 0.0))"
    attach(pack, move("gusty", gust), rows=[("all", "gusty", None)])
    run = CommandRun(compile_pack(pack), 2).step("WAIT", "OPEN_DOOR")
    for _ in range(3):
        run.step("INTERACT", "INTERACT")
    assert run.env.positions.tolist() == [[1, 1], [3, 1]]
    assert run.read("cut", "done") == [(0.0, 4.0), (4.0, 0.0)]


def _state(env, row: int) -> dict[str, list]:
    values = {name: env.vfs_registry.get(name, reader="engine")[row].tolist() for name in ("fall", "travel", "energy")}
    return {**values, "position": env.positions[row].tolist(), "velocity": env._velocity[row].tolist()}


@pytest.mark.parametrize("split", [False, True])
def test_an_ended_world_and_its_neighbours_leave_each_other_alone(tmp_path, split):
    pack = write_command_pack(tmp_path, {}, members=[member("fall", bounds=[0.0, 100.0]), member("travel"), member("life", 9.0)])
    edit_yaml(
        pack / f"levels/{LEVEL}/terminals.yaml",
        lambda d: (d["terminals"]["stops"].append("fallen"), d["terminals"]["conditions"].append({"id": "fallen", "when": "fall >= 2.0"})),
    )
    edit_yaml(
        pack / f"levels/{LEVEL}/drive.yaml",
        lambda d: d["drive"]["extrinsic"].append(
            {"id": "fallen_pay", "kind": "terminal", "weight": "1.0", "terminal": "fallen", "when": "true", "value": "0.0"}
        ),
    )
    spawn_at(pack, 0, 0)
    # Dividing by what is left of a finished world would be invalid there, so a run for it could not pass unseen.
    rows = [("all", "drop", "tally")]
    if split:
        names = [action.name for action in compile_pack(pack).get_level(LEVEL).runtime_action_space.actions if action.name != "RIGHT"]
        rows = [(["RIGHT"], "slide", "tally"), (names, "drop", "tally")]
    attach(
        pack,
        move("drop", "move + vector(0.0, round(1.0 / (2.0 - fall)))", writes=[]),
        after(
            "tally",
            modify("travel", "travel + gather(travelled, 1)"),
            modify("fall", 'fall + where(acted("WAIT"), 1.0, 0.25)'),
            writes=["travel", "fall"],
        ),
        *([move("slide", "move * 1.0")] if split else []),
        rows=rows,
    )
    universe = compile_pack(pack)

    def play(*lanes: str) -> dict[str, list[dict[str, list]]]:
        env, step = start_vector_action_episode(universe, level=LEVEL, worlds=lanes)
        history = {lane: [] for lane in lanes}
        for _ in range(4):
            step(torch.tensor([env.action_ids["WAIT" if lane == "ends" else "RIGHT"] for lane in lanes]))
            for row, lane in enumerate(lanes):
                history[lane].append(_state(env, row))
        assert env.dones.tolist() == [lane == "ends" for lane in lanes]
        return history

    together, swapped, alone = play("ends", "stays"), play("stays", "ends"), play("stays")
    assert together["ends"][1] == together["ends"][3]
    assert together["ends"] == swapped["ends"]
    assert together["stays"] == swapped["stays"] == alone["stays"]
    assert together["stays"][0] != together["stays"][3]


def test_an_ended_world_keeps_the_spelling_of_its_place(tmp_path):
    """Both ends of a wrapped axis are one place, and a zero move stores the lower one."""
    pack = copytree(ROOT / "configs/test/action_space/continuous1d", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    (level,) = (path.name for path in (pack / "levels").iterdir())
    edit_yaml(pack / f"levels/{level}/arena.yaml", lambda d: d["arena"].update(boundary="wrap"))
    env, _ = start_vector_action_episode(compile_pack(pack), level=level, worlds=("live", "ended"))
    ((low, high),) = env.substrate.bounds
    env.positions.fill_(high)
    env.dones[1] = True
    env._action_executor._travel(env.movement_runner, torch.full((2,), env.action_ids["INTERACT"]), ~env.dones)
    assert env.positions.tolist() == [[low], [high]]


def test_the_direct_path_runs_the_hooks_too(tmp_path):
    pack = write_command_pack(tmp_path, {}, members=[member("made")])
    (pack / f"levels/{LEVEL}/rules.yaml").unlink()
    spawn_at(pack, 2, 2)
    attach(
        pack,
        move("skid", 'where(acted("WAIT"), vector(1.0, 0.0), move)'),
        after("tally", modify("made", "made + gather(travelled, 0) + where(acted_movement(), 10.0, 0.0)"), writes=["made"]),
        rows=[("all", "skid", "tally")],
    )
    env, _ = start_vector_action_episode(compile_pack(pack), level=LEVEL, worlds=("a", "b"))
    env._execute_actions(torch.tensor([env.action_ids["WAIT"], env.action_ids["RIGHT"]]))
    assert env.positions.tolist() == [[3, 2], [3, 2]]
    assert env.vfs_registry.get("made", reader="engine").tolist() == [1.0, 11.0]


@pytest.mark.parametrize(
    ("result", "shown"),
    [("vector(0.5, 0.0)", "(0.5, 0.0)"), ("vector(1.0e30 * 1.0e30, 0.0)", None), ("vector(16777216.0, 0.0)", "16777216.0")],
)
def test_a_move_the_space_cannot_make_names_who_asked(tmp_path, result, shown):
    rush = {"RUSH": [{"modify": "rushing", "value": "1.0"}]}
    pack = write_command_pack(tmp_path, rush, members=[member("made"), member("rushing")])
    spawn_at(pack, 2, 2)
    attach(
        pack,
        move("half", f"where(rushing > 0.0 and made >= 3.0, {result}, move)", modify("made", "made + 1.0"), writes=["made"]),
        rows=[("all", "half", None)],
    )
    env, step = start_vector_action_episode(compile_pack(pack), level=LEVEL, worlds=("a", "b", "c"))
    step(torch.tensor([env.action_ids[name] for name in ("WAIT", "RUSH", "WAIT")]))
    actions = torch.full((3,), env.action_ids["RIGHT"])
    step(actions)
    with pytest.raises((MoveRequestError, ExpressionDomainError)) as caught:
        step(actions)
    # A value outside the language's own domain is refused where the function works it out.
    if shown is None:
        assert "functions.yaml" in str(caught.value) and caught.value.worlds == (1,)
    else:
        assert "function 'half' in world b at tick 2" in str(caught.value) and shown in str(caught.value)
        assert caught.value.rows == (1,)
    # Neither the write nor any move of that tick was stored.
    assert env.vfs_registry.get("made", reader="engine").tolist() == [2.0, 2.0, 2.0]
    assert env.positions.tolist() == [[3, 2]] * 3


def _failing_pack(root: Path, limit: str) -> Path:
    """Two worlds, episodes of eight ticks. A move is refused once an agent has moved ``limit`` times in all."""
    root.mkdir()
    pack = write_command_pack(root, {}, members=[member("taken", lifetime="persistent")])
    shorten_run(pack, worlds=2, time_limit=8)
    recording = {
        "output_dir": "recordings",
        "max_queue_size": 100,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
        "lane": 1,
    }
    edit_yaml(pack / f"levels/{LEVEL}/run.yaml", lambda d: d["run"]["envelope"].update(recording=recording))
    return attach(
        pack,
        move(
            "tire",
            f"where(taken >= {limit}, vector(0.5, 0.0), move)",
            modify("taken", "taken + 1.0"),
            writes=["taken"],
        ),
        rows=[("all", "tire", None)],
    )


def _recorded(runner: DemoRunner) -> list[tuple[int, int]]:
    with DemoDatabase(runner.db_path) as database:
        rows = database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=1)
    assert sorted(path.name for path in runner.recordings_root.rglob("*.lz4")) == sorted(Path(row["file_path"]).name for row in rows)
    return [(row["episode_id"], row["frame_count"]) for row in rows]


def _episodes(runner: DemoRunner) -> list[tuple]:
    with closing(sqlite3.connect(runner.db_path)) as connection:
        return connection.execute(
            "select episode_id, live_transitions, total_reward, completion_reason from episodes order by 1"
        ).fetchall()


def test_nothing_of_a_step_that_failed_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def runner(name: str, limit: str, episodes: int) -> DemoRunner:
        pack = _failing_pack(tmp_path / name, limit)
        return DemoRunner(pack, tmp_path / name / "metrics.db", tmp_path / name / "models", level_name=LEVEL, max_episodes=episodes)

    # The third tick of the second episode asks for half a cell.
    with runner("fails", "11.0", 3) as failed:
        with pytest.raises(MoveRequestError) as caught:
            failed.run()
    with runner("stops", "11.0", 1) as whole:
        whole.run()
    message = "\n".join((str(caught.value), *caught.value.__notes__))
    for part in ("function 'tire' in world ", "at tick 2: (0.5, 0.0)", "tick=2", "episode=2", "batch=1", "transitions=16", "safe save="):
        assert part in message, message
    receipt = failed.result
    assert receipt.status == "failed" and receipt.replay_rows == receipt.lifetime.eligible_transitions == 16
    assert _recorded(failed) == _recorded(whole) == [(0, 8)]
    assert _episodes(failed) == _episodes(whole) != []
    saved = []
    for run in (failed, whole):
        _, payload = load_checkpoint_publication(
            Path(run.result.checkpoint["path"]), source_run_id=run.result.run_id, requested_mode="inference"
        )
        population = payload["population_state"]
        saved.append({name: population[name] for name in ("replay_buffer", "q_network", "optimizer", "clock_ledger")})
    assert_checkpoint_equal(*saved)


def _advice(pack: Path) -> dict[str, str]:
    compiled = compile_pack(pack)
    return {issue.code: issue.message for issue in compilation_advisories(compiled, None)}


def test_travel_advice_says_when_a_function_can_change_a_move(tmp_path, pack):
    level = pack / f"levels/{LEVEL}/level.yaml"
    edit_yaml(level, lambda d: d["level"].update(enabled_actions={"custom": ["UP", "INTERACT", "WAIT"]}))
    plain = _advice(pack)
    assert "can change a move" not in plain[ErrorCode.GRID_TRAVEL]
    attach(pack, move("push", "move + vector(1.0, 0.0)"), rows=[("all", "push", None)])
    assert "Function push can change a move" in _advice(pack)[ErrorCode.GRID_TRAVEL]
    # A recorder that hands the move back changes nothing about travel.
    attach(pack, move("note", "move", modify("money", "money + 1.0"), writes=["money"]), rows=[("all", "note", None)])
    assert _advice(pack)[ErrorCode.GRID_TRAVEL] == plain[ErrorCode.GRID_TRAVEL]


def test_a_continuous_level_is_told_when_a_function_can_carry_an_agent_past_a_target(tmp_path):
    pack = copytree(ROOT / "configs/test/action_space/continuous1d", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    assert ErrorCode.STEP_OVER_TARGET not in _advice(pack)
    attach(pack, move("dash", "move * 5.0"), rows=[("all", "dash", None)])
    assert "Function dash can lengthen a move" in _advice(pack)[ErrorCode.STEP_OVER_TARGET]


def _line_pack(tmp_path: Path, **stratum: Any) -> Path:
    pack = Path(copytree(ROOT / "configs/test/action_space/continuous1d", tmp_path / "pack", ignore=ignore_patterns(".compiled")))
    edit_yaml(pack / "stratum.yaml", lambda d: d["stratum"]["substrate"]["continuous"].update(stratum))
    return pack


def _step_over(pack: Path) -> list[CompilationMessage]:
    result = compile_result(pack, cache="off")
    assert result.universe is not None, result.diagnostics
    return [issue for issue in result.diagnostics if issue.code == ErrorCode.STEP_OVER_TARGET]


def test_a_reach_too_short_for_a_step_is_reported_once_at_the_line_that_sets_it(tmp_path, recwarn):
    pack = _line_pack(tmp_path, movement_delta=1.0, interaction_radius=0.25)
    path = pack / "stratum.yaml"
    line = next(number for number, text in enumerate(path.read_text().splitlines(), start=1) if "interaction_radius" in text)
    (found,) = _step_over(pack)
    assert (found.location, found.field_path) == (f"{path}:{line}", "stratum:substrate.continuous.interaction_radius")
    assert found.message.startswith("[L0] INTERACT reaches 0.25 units and a standard move is 1, so an agent can pass over a target")
    # A function that can lengthen the move joins that report. It does not add a second one.
    attach(pack, move("dash", "move * 5.0"), rows=[("all", "dash", None)])
    (both,) = _step_over(pack)
    assert both.location == found.location and "Function dash can lengthen a move further" in both.message
    assert not [str(warning.message) for warning in recwarn if "interaction_radius" in str(warning.message)]


def test_a_short_reach_is_silent_where_no_target_can_be_passed(tmp_path):
    # Along a line, a reach of half a step leaves no gap between two stops.
    pack = _line_pack(tmp_path, movement_delta=1.0, interaction_radius=0.5)
    assert _step_over(pack) == []
    edit_yaml(pack / "stratum.yaml", lambda d: d["stratum"]["substrate"]["continuous"].update(interaction_radius=0.25))
    level = pack / "levels/L0/level.yaml"
    for actions, count in ((["RIGHT", "WAIT", "INTERACT"], 1), (["WAIT", "INTERACT"], 0), (["RIGHT", "WAIT"], 0)):
        edit_yaml(level, lambda d, names=actions: d["level"].update(enabled_actions={"custom": names}))
        assert len(_step_over(pack)) == count, actions


def test_a_reach_shorter_than_a_step_can_miss_a_target_beside_the_path(tmp_path):
    bins = {"num_directions": 8, "num_magnitudes": 3}
    pack = _line_pack(tmp_path, dimensions=2, movement_delta=1.0, interaction_radius=0.6, action_discretization=bins)

    def plane(document: dict) -> None:
        document["arena"]["bounds"] = [[0.0, 10.0], [0.0, 10.0]]
        document["arena"]["placement"]["affordances"]["Bed"]["at"] = [0, 0]

    edit_yaml(pack / "levels/L0/arena.yaml", plane)
    assert len(_step_over(pack)) == 1
    edit_yaml(pack / "stratum.yaml", lambda d: d["stratum"]["substrate"]["continuous"].update(interaction_radius=1.0))
    assert _step_over(pack) == []


def test_check_reports_the_longest_moves(pack, capsys):
    spawn_at(pack, 2, 0)
    attach(pack, move("fall", "move + vector(0.0, 7.0)"), rows=[("all", "fall", None)])
    universe = compile_pack(pack)
    findings = check(universe, level_name=LEVEL, ticks=2, seed=3)
    assert findings.moves_changed_by == ("fall",)
    # DOWN asks for one more, and the floor is four rows below the start.
    assert findings.longest_decided.vector == (0.0, 8.0) and findings.longest_decided.action == "DOWN"
    assert findings.longest_travelled.length in (4.0, 5.0) and findings.longest_travelled.world_tick == 0
    from townlet.universe.__main__ import main

    assert main(["check", str(pack), "--level", LEVEL, "--ticks", "2", "--seed", "3"]) == 0
    shown = capsys.readouterr().out
    assert "Longest move decided: 8 standard moves, (0, 8), after DOWN at tick 0 (fall can change a move)" in shown
    assert "Longest move travelled:" in shown


def test_inspection_shows_each_action_with_what_it_runs(tmp_path):
    pack = write_command_pack(tmp_path, {}, members=[member("speed"), member("gust", 1.0)])
    helper = {
        "name": "blow",
        "parameters": {"v": "vector"},
        "returns": "vector",
        "writes": [],
        "body": [{"return": "v + vector(gust, speed)"}],
    }
    names = [action.name for action in compile_pack(pack).get_level(LEVEL).runtime_action_space.actions if action.name != "WAIT"]
    attach(
        pack,
        helper,
        move("drift", "blow(move)", modify("speed", "speed + 1.0"), writes=["speed"]),
        after("stop", modify("speed", "0.0"), writes=["speed"]),
        rows=[(["WAIT"], "drift", "stop"), (names, "standard_move", None)],
    )
    universe = compile_pack(pack)
    summary = execution_summary(universe, LEVEL)
    actions = {row["name"]: (row["move"], row["after_move"]) for row in summary["actions"]}
    assert actions.pop("WAIT") == ("drift", "stop")
    assert set(actions.values()) == {("standard_move", None)}
    drift = summary["movement"]["functions"]["drift"]
    assert drift["reads"] == ["gust", "speed"] and drift["writes"] == ["speed"]
    assert list(drift["calls"]) == ["blow"] and drift["calls"]["blow"].startswith(f"{pack / 'functions.yaml'}:")
    assert [step["set"] for step in drift["steps"]] == ["speed", "$1", "return"]
    text = "\n".join(execution_lines(summary))
    assert "WAIT: drift decides the move, stop runs after" in text
    assert "standard_move returns the move it is given and is never run" in text
    writers = {(row["variable"], row["writer"], row["kind"]) for row in possible_writers(universe, LEVEL)}
    assert {("speed", "drift", "function"), ("speed", "stop", "function")} <= writers
    reads = {row["writer"]: row["reads"] for row in possible_writers(universe, LEVEL) if row["kind"] == "function"}
    # `gust` shapes the move and not the speed.
    assert reads == {"drift": ["speed"], "stop": []}


@pytest.mark.parametrize("writer", ["move", "command"])
def test_a_drawn_value_that_something_else_also_writes_is_not_a_fixed_input(tmp_path, writer):
    pack = write_command_pack(tmp_path / "drawn", {"NOTE": []}, members=[member("wind")])
    append_rules(pack, [rule("weather", "tick", "wind", "uniform(0.0, 1.0)")], pack / f"levels/{LEVEL}/rules.yaml")
    universe = compile_pack(pack)
    sites, unverified = input_sites(universe, universe.get_level(LEVEL))
    assert "wind" in [site.name for site in sites] and "wind" not in " ".join(unverified)
    if writer == "move":
        attach(pack, move("still", "move", modify("wind", "0.0"), writes=["wind"]), rows=[("all", "still", None)])
    else:
        pack = write_command_pack(tmp_path / "written", {"NOTE": [modify("wind", "0.0")]}, members=[member("wind")])
        append_rules(pack, [rule("weather", "tick", "wind", "uniform(0.0, 1.0)")], pack / f"levels/{LEVEL}/rules.yaml")
    universe = compile_pack(pack)
    sites, unverified = input_sites(universe, universe.get_level(LEVEL))
    assert "wind" not in [site.name for site in sites] and "wind" in " ".join(unverified)


def test_two_environments_of_one_level_share_no_state(pack):
    attach(pack, move("push", "move + vector(1.0, 0.0)"), rows=[("all", "push", None)])
    universe = compile_pack(pack)
    first, second = (create_world_environment(universe, level=LEVEL, worlds=("a",), device="cpu") for _ in range(2))
    assert first.movement_runner is not second.movement_runner
    assert first.movement_runner.program == second.movement_runner.program
