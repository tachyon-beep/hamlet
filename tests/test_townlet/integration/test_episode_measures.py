"""One authored measurement protocol over training receipts, resumed runs and evaluation."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from shutil import copy, copytree, ignore_patterns

import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util.tensor_util import make_ndarray

from townlet.demo.database import OWNED_BATCH_PREFIX
from townlet.demo.policy_evaluation import EVALUATION_SCHEMA, evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.environment.viewer_world import ViewerWorld
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.load_modes import select_latest_checkpoint

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "docs/config-schemas/examples/terminal_goal/measures.yaml"
LEVEL = "L0_goal"


@pytest.fixture
def pack(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = copytree(ROOT / "configs/test/terminal_goal", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    run = root / "levels" / LEVEL / "run.yaml"
    doc = yaml.safe_load(run.read_text())
    doc["run"]["identity"]["worlds"] = 2
    doc["run"]["envelope"]["checkpoint_interval"] = 1
    run.write_text(yaml.safe_dump(doc))
    variables = root / "variables.yaml"
    doc = yaml.safe_load(variables.read_text())
    doc["variables"]["declarations"].append(
        dict(
            id="elapsed",
            type="scalar",
            lifetime="episode",
            initial_value=0.0,
            expression="tick * 2.0",
            readable_by=["engine"],
            writable_by=["engine"],
            exposed_to=[],
            bounds=None,
        )
    )
    variables.write_text(yaml.safe_dump(doc, sort_keys=False))
    copy(EXAMPLE, root)
    with (root / "measures.yaml").open("a") as target:
        target.write("""  fastest:
    source: {variable: elapsed, stat: final}
    aggregate: {over: worlds, by: min}
    empty: -1.0
    perspective: actor
    select: "true"
    better: lower
  slowest:
    source: {variable: elapsed, stat: final}
    aggregate: {over: worlds, by: max}
    empty: null
    perspective: actor
    select: "true"
    better: lower
  failures:
    source: {terminal: out_of_fuel, stat: rate}
    aggregate: {over: worlds, by: mean}
    empty: null
    perspective: actor
    select: "true"
    better: lower
""")

    # Choose a fixed trajectory. All physical effects, terminal resolution and publication stay real.
    def choose(population, values, state, masks, eligible):
        ids = population.env.action_ids
        return torch.tensor([ids["ADVANCE"], ids["WAIT"]], device=values.device)

    original = ViewerWorld.step_viewer_episode

    def play(env, actions):
        return original(env, actions.new_tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]]))

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", choose)
    monkeypatch.setattr(ViewerWorld, "step_viewer_episode", play)
    return root


def train(pack, *, episodes=1, budget=None, rewind=None):
    with DemoRunner(
        pack,
        pack.parent / "metrics.db",
        pack.parent / "models",
        level_name=LEVEL,
        max_episodes=episodes,
        max_environment_steps=budget,
        rewind_to_sequence=rewind,
    ) as runner:
        runner.run()
    return runner


def receipts(runner):
    with closing(sqlite3.connect(runner.db_path)) as db:
        rows = db.execute("SELECT value FROM system_state WHERE key LIKE ? ORDER BY key", (OWNED_BATCH_PREFIX + "%",))
        return [json.loads(row[0]) for row in rows]


def publication(runner):
    result = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert result is not None
    return result


def test_early_terminal_owns_its_final_expression_and_stored_scalar_in_all_sinks(pack):
    runner = train(pack)
    (batch,) = receipts(runner)
    assert batch["measures_hash"] == runner.level.measures_hash
    assert batch["measure_declarations"] == yaml.safe_load((pack / "measures.yaml").read_text())["measures"]
    assert batch["measures"] == {
        "goal_rate": {"value": 0.5, "samples": 2, "excluded": 0},
        "fuel_left": {"value": 0.5, "samples": 2, "excluded": 0},
        "fastest": {"value": 6.0, "samples": 2, "excluded": 0},
        "slowest": {"value": 8.0, "samples": 2, "excluded": 0},
        "failures": {"value": 0.5, "samples": 2, "excluded": 0},
    }
    first, second = batch["lanes"]
    assert [first["world_id"], second["world_id"]] == ["w0", "w1"]
    assert [first["terminal_id"], second["terminal_id"]] == ["goal", "out_of_fuel"]
    assert first["measures"] == dict(goal_rate=1.0, fuel_left=1.0, fastest=6.0, slowest=6.0, failures=0.0)
    assert second["measures"] == dict(goal_rate=0.0, fuel_left=0.0, fastest=8.0, slowest=8.0, failures=1.0)
    assert runner.population.runtime_registry.get_owned_batch(0) == batch
    events = EventAccumulator(str(runner._event_directory)).Reload()
    (event,) = events.Tensors("Owned/Batch/text_summary")
    assert json.loads(make_ndarray(event.tensor_proto).item()) == batch
    (rate,) = events.Tensors("Measures/goal_rate")
    assert rate.step == 0 and make_ndarray(rate.tensor_proto).item() == 0.5


def test_evaluation_stamps_each_episode_and_applies_the_cap_after_checking_the_winner(pack):
    runner = train(pack)
    ref = publication(runner)
    (batch,) = receipts(runner)
    for cap in (4, 3, 2):
        report = evaluate_policy(config=pack, level=LEVEL, checkpoint=ref.path, episodes=2, overrides={"episode_cap": cap})
        assert report["schema"] == EVALUATION_SCHEMA
        assert report["measures_hash"] == batch["measures_hash"]
        assert report["measure_declarations"] == batch["measure_declarations"]
        assert [entry["episode"] for entry in report["episode_measures"]] == [1, 2]
        for entry in report["episode_measures"]:
            measures = entry["measures"]
            assert measures["goal_rate"] == {"value": 0.5 if cap >= 3 else 0.0, "samples": 2, "excluded": 0}
            assert measures["failures"] == {"value": 0.5 if cap == 4 else 0.0, "samples": 2, "excluded": 0}
            assert measures["slowest"] == {"value": cap * 2.0, "samples": 2, "excluded": 0}
        for world in report["worlds"]:
            assert world["measures"]["goal_rate"] == (world["terminal_id"] == "goal")
            assert world["measures"]["fastest"] == world["live_transitions"] * 2.0
        if cap == 4:
            assert report["episode_measures"][0]["measures"] == batch["measures"]


def test_last_step_terminal_beats_cap_and_both_count_in_training(pack):
    path = pack / "levels" / LEVEL / "level.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["level"]["episode"]["time_limit"] = 3
    path.write_text(yaml.safe_dump(settings))
    (batch,) = receipts(train(pack, budget=6))
    assert [lane["completion_reason"] for lane in batch["lanes"]] == ["authored_terminal", "cap"]
    assert batch["measures"]["goal_rate"] == {"value": 0.5, "samples": 2, "excluded": 0}
    assert batch["measures"]["failures"] == {"value": 0.0, "samples": 2, "excluded": 0}
    assert batch["measures"]["fuel_left"] == {"value": 1.0, "samples": 2, "excluded": 0}


def test_adding_measures_to_an_existing_checkpoint_only_changes_the_measurement_fields(pack):
    path = pack / "measures.yaml"
    declarations = path.read_text()
    path.unlink()
    runner = train(pack)
    (plain,) = receipts(runner)
    assert "measures" not in plain and all("measures" not in lane for lane in plain["lanes"])
    kwargs = dict(config=pack, level=LEVEL, checkpoint=publication(runner).path, episodes=2, overrides={})
    original = evaluate_policy(**kwargs)
    path.write_text(declarations)
    scored = evaluate_policy(**kwargs)
    assert scored.pop("measures_hash") and scored.pop("measure_declarations")
    assert len(scored.pop("episode_measures")) == 2
    for world in scored["worlds"]:
        assert world.pop("measures")
    assert original == scored


@pytest.mark.parametrize("budget", [4, 6])
def test_cuts_have_null_samples_and_never_count_in_rates_or_final_values(pack, budget):
    runner = train(pack, budget=budget)
    (batch,) = receipts(runner)
    finished = budget == 6
    assert [lane["completion_reason"] for lane in batch["lanes"]] == ["authored_terminal" if finished else "budget", "budget"]
    assert set(batch["lanes"][1]["measures"].values()) == {None}
    assert batch["measures"]["goal_rate"] == {"value": 1.0 if finished else None, "samples": int(finished), "excluded": 2 - int(finished)}
    assert batch["measures"]["fastest"] == {"value": 6.0 if finished else -1.0, "samples": int(finished), "excluded": 2 - int(finished)}


def test_missing_declaration_cannot_silently_disable_committed_measurements(pack, monkeypatch):
    complete = DemoRunner._complete_training_episode

    def lose_declaration(runner):
        # Inject the fault into the bound training level. Public reads are detached.
        runner._level.family_values["measures"] = None
        complete(runner)

    monkeypatch.setattr(DemoRunner, "_complete_training_episode", lose_declaration)
    with pytest.raises(ValueError, match="measures_hash"):
        train(pack)


def test_uncommitted_prefix_including_a_terminal_does_not_publish_measures(pack, monkeypatch):
    def refuse(population, events):
        raise RuntimeError("before commitment")

    monkeypatch.setattr(VectorizedPopulation, "commit_episode_outcomes", refuse)
    with DemoRunner(pack, pack.parent / "metrics.db", pack.parent / "models", level_name=LEVEL, max_episodes=1) as runner:
        with pytest.raises(RuntimeError, match="before commitment"):
            runner.run()
    assert receipts(runner) == []


@pytest.mark.parametrize("operation", ["commit_episode_outcomes", "finish_episode_telemetry"])
def test_only_failure_after_the_complete_boundary_preserves_the_episode_and_measures(pack, monkeypatch, operation):
    original = getattr(VectorizedPopulation, operation)

    def fail(population, *args):
        original(population, *args)
        raise RuntimeError("after commitment")

    monkeypatch.setattr(VectorizedPopulation, operation, fail)
    with DemoRunner(pack, pack.parent / "metrics.db", pack.parent / "models", level_name=LEVEL, max_episodes=1) as runner:
        with pytest.raises(RuntimeError, match="after commitment") as error:
            runner.run()
    assert error.value.__cause__ is None
    if operation == "commit_episode_outcomes":
        assert receipts(runner) == []
        return
    (batch,) = receipts(runner)
    assert batch["clocks"]["completed_batch_episodes"] == 1
    assert batch["measures"]["goal_rate"] == {"value": 0.5, "samples": 2, "excluded": 0}


def test_changed_user_declaration_survives_resume_and_rewind_without_relabelling_history(pack):
    first = train(pack)
    ref = publication(first)
    (original,) = receipts(first)
    path = pack / "measures.yaml"
    path.write_text(
        path.read_text()
        .replace("fuel_left:", "least_fuel:")
        .replace(
            "source: {variable: fuel, stat: final}\n    aggregate: {over: worlds, by: mean}",
            "source: {variable: fuel, stat: final}\n    aggregate: {over: worlds, by: min}",
        )
    )
    resumed = train(pack, episodes=2)
    assert resumed.training_run.run_id == first.training_run.run_id
    retained, latest = receipts(resumed)
    assert retained == original
    assert latest["measures_hash"] != retained["measures_hash"]
    assert latest["measures"]["least_fuel"] == {"value": 0.0, "samples": 2, "excluded": 0}
    assert "fuel_left" not in latest["measure_declarations"]
    assert "fuel_left" in retained["measure_declarations"]
    path.write_text("measures: {}\n")
    replayed = train(pack, episodes=2, rewind=ref.sequence)
    retained, replacement = receipts(replayed)
    assert retained == original
    assert replacement["measures"] == replacement["measure_declarations"] == {}
    assert replacement["measures_hash"] == replayed.level.measures_hash
    events = EventAccumulator(str(replayed._event_directory)).Reload()
    assert "Measures/least_fuel" not in events.Tags()["tensors"]
    assert [event.step for event in events.Tensors("Measures/goal_rate")] == [0]


def test_declared_worlds_report_their_own_final_filtered_value(pack, capsys):
    """A filtered-out agent supplies the authored fallback. Its world still counts."""
    from townlet.universe.__main__ import main

    stratum = pack / "stratum.yaml"
    stratum.write_text(stratum.read_text().replace("temporal_support: disabled", "temporal_support: enabled"))
    path = pack / "levels" / LEVEL / "level.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["level"].update(active_temporal=True, day_length=4)
    path.write_text(yaml.safe_dump(settings))
    path = pack / "variables.yaml"
    variables = yaml.safe_load(path.read_text())
    declarations = variables["variables"]["declarations"]
    elapsed = next(var for var in declarations if var["id"] == "elapsed")
    declarations.append(dict(elapsed, id="at_dawn", expression="mean_over(fuel, where: time_in_window(tick, 0, 1), empty: -5.0)"))
    path.write_text(yaml.safe_dump(variables, sort_keys=False))
    path = pack / "measures.yaml"
    measures = yaml.safe_load(path.read_text())
    measures["measures"]["dawn_fuel"] = dict(measures["measures"]["fuel_left"], source={"variable": "at_dawn", "stat": "final"})
    path.write_text(yaml.safe_dump(measures))

    assert main(["compile", str(pack)]) == 0
    capsys.readouterr()
    assert main(["inspect", str(pack), "--level", LEVEL, "--format", "json"]) == 0
    roster = json.loads(capsys.readouterr().out)["world_roster"]
    assert roster["world_ids"] == ["w0", "w1"]
    runner = train(pack)
    (batch,) = receipts(runner)
    assert json.loads((pack.parent / "metrics.db.run.json").read_text())["world_roster"] == roster

    # w0 finishes at tick three and keeps its empty value. Only w1 reaches dawn on tick four.
    expected = [("w0", -5.0), ("w1", 0.0)]
    assert [(row["world_id"], row["measures"]["dawn_fuel"]) for row in batch["lanes"]] == expected
    assert batch["measures"]["dawn_fuel"] == {"value": -2.5, "samples": 2, "excluded": 0}
    report = evaluate_policy(config=pack, level=LEVEL, checkpoint=publication(runner).path, episodes=1, overrides={})
    assert report["run"]["training_world_ids"] == roster["world_ids"]
    assert report["run"]["world_ids"] == ["eval0", "eval1"]
    expected = [("eval0", -5.0), ("eval1", 0.0)]
    assert [(row["world_id"], row["measures"]["dawn_fuel"]) for row in report["worlds"]] == expected
    assert report["episode_measures"][0]["measures"] == batch["measures"]


@pytest.mark.parametrize(
    ("name", "values"), [("goal_rate", [1.0, 0.0]), ("failures", [0.0, 1.0]), ("fastest", [6.0, 8.0]), ("length", [3.0, 4.0])]
)
def test_clock_reads_each_world_at_its_final_transition(pack, name, values):
    settings = pack / "levels" / LEVEL / "level.yaml"
    config = yaml.safe_load(settings.read_text())
    config["level"]["progress_measure"] = name
    settings.write_text(yaml.safe_dump(config))
    with (pack / "measures.yaml").open("a") as target:
        target.write("""  length:
    source: {episode: live_transitions, stat: final}
    aggregate: {over: worlds, by: mean}
    empty: null
    perspective: actor
    select: "true"
    better: lower
""")
    runner = train(pack)
    (batch,) = receipts(runner)
    assert [lane["measures"][name] for lane in batch["lanes"]] == values
    assert batch["measures"]["length"] == {"value": 3.5, "samples": 2, "excluded": 0}
    stages = [runner.curriculum.get_stage_info(i) for i in range(2)]
    assert [stage["measure_value"] for stage in stages] == values
    assert all(stage["measure_name"] == name and stage["episodes_at_stage"] == 1 for stage in stages)


def test_clock_stays_still_without_a_selected_measure(pack):
    runner = train(pack)
    info = runner.curriculum.get_stage_info(0)
    assert "success" not in info and info["terminal_id"] == "goal"
    assert info["measure_name"] is None and info["measure_value"] is None
    assert info["episodes_at_stage"] == 0


@pytest.mark.parametrize("tamper", ["score", "selection"])
def test_progress_cannot_diverge_from_the_committed_measure(pack, monkeypatch, tamper):
    """A different final score or a disappearing selection must stop before scoring."""
    import townlet.demo.runner as runner_module

    settings = pack / "levels" / LEVEL / "level.yaml"
    config = yaml.safe_load(settings.read_text())
    config["level"]["progress_measure"] = "fuel_left"
    settings.write_text(yaml.safe_dump(config))
    read = runner_module.measure_episode

    def changed(level, env, endings):
        if tamper == "score":
            env.measurement_runtime.values["fuel_left"][0] = 9.0
        else:
            level.settings.progress_measure = None
        return read(level, env, endings)

    monkeypatch.setattr(runner_module, "measure_episode", changed)
    with DemoRunner(pack, pack.parent / "metrics.db", pack.parent / "models", level_name=LEVEL, max_episodes=1) as runner:
        with pytest.raises(ValueError, match="progress"):
            runner.run()
    assert receipts(runner) == []
    assert runner.curriculum.get_stage_info(0)["episodes_at_stage"] == 0
    assert select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id) is None


def test_selection_uses_each_worlds_actual_last_tick_and_publishes_the_same_result(pack):
    level = pack / "levels" / LEVEL
    (level / "terminals.yaml").write_text("""terminals:
  conditions:
  - {id: goal, when: "progress >= 10.0"}
  - {id: out_of_fuel, when: "elapsed >= 102.0"}
  stops: [goal, out_of_fuel]
""")
    settings = yaml.safe_load((level / "level.yaml").read_text())
    settings["level"]["episode"]["time_limit"] = 50
    settings["level"]["progress_measure"] = "saver_duration"
    (level / "level.yaml").write_text(yaml.safe_dump(settings))
    with (pack / "measures.yaml").open("a") as target:
        target.write("""  duration:
    source: {episode: live_transitions, stat: final}
    select: "true"
    aggregate: {over: worlds, by: mean}
    perspective: observer
    better: null
    empty: null
  saver_duration:
    source: {expression: "elapsed / 2.0", stat: final}
    select: "selected.goal and rose.goal"
    aggregate: {over: worlds, by: mean}
    perspective: saver
    better: lower
    empty: -1.0
  nobody:
    source: {expression: "1.0 / (progress - progress)", stat: final}
    select: "event.out_of_fuel"
    aggregate: {over: worlds, by: mean}
    perspective: observer
    better: null
    empty: -1.0
""")
    runner = train(pack)
    (batch,) = receipts(runner)
    assert [row["live_transitions"] for row in batch["lanes"]] == [10, 50]
    assert [row["completion_reason"] for row in batch["lanes"]] == ["authored_terminal", "cap"]
    assert batch["measures"]["goal_rate"] == {"samples": 2, "excluded": 0, "value": 0.5}
    assert batch["measures"]["duration"] == {"samples": 2, "excluded": 0, "value": 30.0}
    assert batch["measures"]["saver_duration"] == {"samples": 1, "excluded": 1, "value": 10.0}
    assert batch["measures"]["nobody"] == {"samples": 0, "excluded": 2, "value": -1.0}
    assert [lane["measures"]["saver_duration"] for lane in batch["lanes"]] == [10.0, None]
    assert [runner.curriculum.get_stage_info(i)["episodes_at_stage"] for i in range(2)] == [1, 0]
    assert runner.curriculum.get_stage_info(1)["measure_value"] is None
    report = evaluate_policy(config=pack, level=LEVEL, checkpoint=publication(runner).path, episodes=1, overrides={})
    assert report["episode_measures"][0]["measures"] == batch["measures"]


@pytest.mark.parametrize("pack_name,payment", [("dispatch_a", [1.0, 0.0]), ("dispatch_b", [1.0, 4.0])])
def test_dispatch_reports_the_same_shipment_rate_under_both_payments(pack_name, payment):
    from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
    from townlet.measures import WorldEnding, measure_episode
    from townlet.universe.compiler import UniverseCompiler

    universe = UniverseCompiler().compile(Path("configs/reference") / pack_name, write_cache=False)
    worlds = ("dock_a", "dock_b")
    env, step = start_vector_action_episode(universe, level="L0", worlds=worlds)
    transition = step(torch.tensor([env.action_ids["SHIP"], env.action_ids["SORT"]]))
    assert transition.rewards.tolist() == payment
    assert transition.dones.tolist() == [True, True]
    stops = [env.terminal_for_lane(index) for index in range(2)]
    assert stops == ["shipped", "missed_pickup"]
    readings = measure_episode(
        env.level, env, [WorldEnding(world, "authored_terminal", stop, 1) for world, stop in zip(worlds, stops, strict=True)]
    )
    assert readings.aggregates() == {"dispatch_rate": {"samples": 2, "excluded": 0, "value": 0.5}}
    assert [readings.for_lane(i)["measures"]["dispatch_rate"] for i in range(2)] == [1.0, 0.0]
