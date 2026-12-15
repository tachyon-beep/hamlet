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

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import OWNED_BATCH_PREFIX
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.environment.viewer_world import ViewerWorld
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.load_modes import select_latest_checkpoint

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "docs/config-schemas/examples/terminal_goal/measures.yaml"
LEVEL = "L0_goal"
ROSTER = WorldRosterDeclaration(("first", "second"))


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
            scope="global",
            lifetime="episode",
            semantic_type="custom",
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
    better: lower
  slowest:
    source: {variable: elapsed, stat: final}
    aggregate: {over: worlds, by: max}
    empty: null
    better: lower
  failures:
    source: {outcome: failure, stat: rate}
    aggregate: {over: worlds, by: mean}
    empty: null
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
        world_roster=ROSTER,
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
        "goal_rate": {"value": 0.5, "samples": 2},
        "fuel_left": {"value": 0.5, "samples": 2},
        "fastest": {"value": 6.0, "samples": 2},
        "slowest": {"value": 8.0, "samples": 2},
        "failures": {"value": 0.5, "samples": 2},
    }
    first, second = batch["lanes"]
    assert [first["world_id"], second["world_id"]] == list(ROSTER.world_ids)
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
        assert report["schema"] == "policy-evaluation-v9"
        assert report["measures_hash"] == batch["measures_hash"]
        assert report["measure_declarations"] == batch["measure_declarations"]
        assert [entry["episode"] for entry in report["episode_measures"]] == [1, 2]
        for entry in report["episode_measures"]:
            measures = entry["measures"]
            assert measures["goal_rate"] == {"value": 0.5 if cap >= 3 else 0.0, "samples": 2}
            assert measures["failures"] == {"value": 0.5 if cap == 4 else 0.0, "samples": 2}
            assert measures["slowest"] == {"value": cap * 2.0, "samples": 2}
        for world in report["worlds"]:
            assert world["measures"]["goal_rate"] == world["success"]
            assert world["measures"]["fastest"] == world["survival_steps"] * 2.0
        if cap == 4:
            assert report["episode_measures"][0]["measures"] == batch["measures"]


def test_last_step_terminal_beats_cap_and_both_count_in_training(pack):
    path = pack / "levels" / LEVEL / "level.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["level"]["episode"]["time_limit"] = 3
    path.write_text(yaml.safe_dump(settings))
    (batch,) = receipts(train(pack, budget=6))
    assert [lane["completion_reason"] for lane in batch["lanes"]] == ["authored_terminal", "cap"]
    assert batch["measures"]["goal_rate"] == {"value": 0.5, "samples": 2}
    assert batch["measures"]["failures"] == {"value": 0.0, "samples": 2}
    assert batch["measures"]["fuel_left"] == {"value": 1.0, "samples": 2}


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
    assert batch["measures"]["goal_rate"] == {"value": 1.0 if finished else None, "samples": int(finished)}
    assert batch["measures"]["fastest"] == {"value": 6.0 if finished else -1.0, "samples": int(finished)}


def test_missing_declaration_cannot_silently_disable_committed_measurements(pack, monkeypatch):
    complete = DemoRunner._complete_training_episode

    def lose_declaration(runner):
        runner.level.family_values["measures"] = None
        complete(runner)

    monkeypatch.setattr(DemoRunner, "_complete_training_episode", lose_declaration)
    with pytest.raises(ValueError, match="measures_hash"):
        train(pack)


def test_uncommitted_prefix_including_a_terminal_does_not_publish_measures(pack, monkeypatch):
    def refuse(population, events):
        raise RuntimeError("before commitment")

    monkeypatch.setattr(VectorizedPopulation, "commit_episode_outcomes", refuse)
    with DemoRunner(
        pack, pack.parent / "metrics.db", pack.parent / "models", level_name=LEVEL, world_roster=ROSTER, max_episodes=1
    ) as runner:
        with pytest.raises(RuntimeError, match="before commitment"):
            runner.run()
    (batch,) = receipts(runner)
    assert batch["clocks"]["completed_batch_episodes"] == 0
    assert batch["lanes"][0]["terminal_id"] == "goal"
    assert "measures" not in batch and all("measures" not in lane for lane in batch["lanes"])


@pytest.mark.parametrize("operation", ["commit_episode_outcomes", "finish_episode_telemetry"])
def test_failure_after_commit_preserves_the_episode_and_measures(pack, monkeypatch, operation):
    original = getattr(VectorizedPopulation, operation)

    def fail(population, *args):
        original(population, *args)
        raise RuntimeError("after commitment")

    monkeypatch.setattr(VectorizedPopulation, operation, fail)
    with DemoRunner(
        pack, pack.parent / "metrics.db", pack.parent / "models", level_name=LEVEL, world_roster=ROSTER, max_episodes=1
    ) as runner:
        with pytest.raises(RuntimeError, match="after commitment") as error:
            runner.run()
    assert error.value.__cause__ is None
    (batch,) = receipts(runner)
    assert batch["clocks"]["completed_batch_episodes"] == 1
    assert batch["measures"]["goal_rate"] == {"value": 0.5, "samples": 2}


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
    assert latest["measures"]["least_fuel"] == {"value": 0.0, "samples": 2}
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
