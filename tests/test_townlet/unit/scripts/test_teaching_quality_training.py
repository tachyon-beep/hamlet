"""#213 reports require every committed lane, evaluation and independent seed."""

import csv
import io
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.learning_check import run as study
from scripts.teaching_quality_213 import train_eval, train_experiment, train_report, training_behaviour
from townlet.demo.evaluation_view import policy_randomness


@pytest.fixture
def costs():
    return SimpleNamespace(
        initial_energy=1.0,
        step_drain=0.01,
        move_cost=0.02,
        interact_cost=0.05,
        sleep_gain=0.8,
        max_last_step_loss=0.067,
        energy_terminal="energy_lethal_min",
    )


def test_sleep_can_start_below_the_interaction_cost(costs):
    # 33 moves leave .01. INTERACT floors energy at 0 before SLEEP adds .8 and the tick drains .01.
    bound = training_behaviour.sleep_energy_bound(
        steps=34,
        waits=0,
        interactions=1,
        sleeps=1,
        final_energy=0.79,
        died_of_energy=False,
        costs=costs,
    )
    assert 0.01 <= bound < 0.3
    with pytest.raises(SystemExit, match="above"):
        training_behaviour.sleep_energy_bound(
            steps=34,
            waits=0,
            interactions=1,
            sleeps=1,
            final_energy=1.0,
            died_of_energy=False,
            costs=costs,
        )


def lane(episode, ended="cap"):
    return {
        "batch_episode": episode,
        "lane": 0,
        "steps": 1000,
        "sleeps": 1,
        "sleep_energy_at_most": 0.29,
        "terminal": False,
        "ended": ended,
        "epsilon": 1.0,
        "run_transitions": 2000,
        "transitions_before": episode * 1000,
    }


def recorded(episode):
    return {"batch_episode": episode, "steps": 1000, "sleeps": 1, "sleep_energies": [0.28], "on_bed": 2, "greedy": {}}


def test_cap_completes_a_world_while_the_budget_cut_still_counts_towards_whole_run_k():
    rows = [lane(0), {**lane(1, "health"), "terminal": True, "steps": 100}, {**lane(2, "budget"), "steps": 1}]
    for row, before in zip(rows, [0, 1000, 1100], strict=True):
        row.update(transitions_before=before, run_transitions=1101)
    recordings = [{**recorded(row["batch_episode"]), "steps": row["steps"]} for row in rows]
    result = training_behaviour.summarise(rows, recordings, 2, [0.3, 0.2], 99, "health")
    all_worlds = result["all_worlds"][-1]
    assert all_worlds["world_episodes"] == all_worlds["longer_than_wait"] == all_worlds["sleeps"] == 2
    assert all_worlds["cut_short"] == all_worlds["ended_on_health"] == 1
    assert all_worlds["mean_steps"] == 550
    assert result["recorded_world"][-1]["episodes_with_sleep_below_0.3"] == 3


@pytest.mark.parametrize("ids", [(0,), (1,), (0, 1, 1), (0, 1, 2), (0, 0)])
def test_recorded_lane_must_cover_exactly_the_committed_episodes(ids):
    with pytest.raises(SystemExit, match="recording"):
        training_behaviour.check_bound([lane(0), lane(1)], [recorded(i) for i in ids], 0, [0.3, 0.2])


def test_bound_checks_even_the_last_partial_episode_and_rejects_other_lanes():
    rows = [lane(0), lane(1, ended="budget")]
    recordings = [recorded(0), recorded(1)]
    with pytest.raises(SystemExit, match="recording"):
        training_behaviour.check_bound(rows, recordings, 1, [0.3, 0.2])
    recordings[-1]["sleep_energies"] = [0.31]
    assert training_behaviour.check_bound(rows, recordings, 0, [0.3, 0.2])["bound_below_true_energy"] == 1


def test_stale_outputs_without_experiment_identity_are_not_reused(tmp_path, monkeypatch):
    (tmp_path / "control" / "seed42").mkdir(parents=True)
    for name in train_experiment.THREADS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(sys, "argv", ["run", "--design", "smoke", "--out", str(tmp_path), "--jobs", "1", "--gpus", ""])
    monkeypatch.setattr(train_experiment, "pipeline", lambda *args: pytest.fail("must not start a worker"))
    with pytest.raises(SystemExit, match="experiment.json"):
        train_experiment.main()


@pytest.fixture
def complete_long_report(monkeypatch):
    # Use the two actual collectors on matching 2-world assessments. The prefix has one episode.
    from scripts.learning_check import evidence

    monkeypatch.setattr(evidence, "worker_execution", lambda: {"device": "cpu", "versions": {"python": "test"}})

    def report(episodes):
        observer = train_eval.Observer("energy", "SLEEP")
        worlds = []
        measures = []
        for episode in range(1, episodes + 1):
            measures.append({"episode": episode, "measures": {"episode_length": {"value": 3, "samples": 2, "excluded": 0}}})
            for world in ("eval0", "eval1"):
                key = {"episode": episode, "world_id": world}
                for before, interaction in [(0.125, "SLEEP"), (0.865, "SLEEP"), (0.99, None)]:
                    observer.record(**key, legal=True, before=before, interaction=interaction)
                worlds.append(
                    {
                        **key,
                        "world_episode_seq": episode,
                        "live_transitions": 3,
                        "measures": {"episode_length": 3},
                        "action_counts": {"INTERACT": 2, "WAIT": 1},
                        "completion_reason": "authored_terminal",
                        "events": [
                            {
                                "world_id": world,
                                "world_episode_seq": episode,
                                "actor": 0,
                                "decision_tick": 2,
                                "tick": 3,
                                "matched": ["health_lethal_min"],
                                "terminal_id": "health_lethal_min",
                            }
                        ],
                        "terminal_id": "health_lethal_min",
                        "metric_reward": 0.0,
                        "reward_components": {"extrinsic": 0.0},
                        "total_reward": 0.0,
                    }
                )
        data = {
            "run": {"source_run_id": "run42", "world_ids": ["eval0", "eval1"], "world_identity": "worlds"},
            "seeds": {"training": 42, "evaluation": 1042},
            "randomness": policy_randomness("greedy_eval", simulation_seed=1042, policy_seed=1042),
            "reward_metric": "extrinsic",
            "episode_cap": 1000,
            "reward_identity": "rewards",
            "view_identity": "view1",
            "curiosity": {},
            "epsilon": 0.01,
            "comparison_contract": {"practice": None},
            "overrides": {},
            "policy": {
                "checkpoint": {"sha256": "sha42", "training_epsilon": 0.15, "next_episode": 1},
                "mode": "greedy_eval",
                "baseline": None,
                "candidate": None,
            },
            "measure_declarations": {"episode_length": study.DECLARATION},
            "episode_measures": measures,
            "episodes": episodes,
            "worlds": worlds,
            "behaviour": observer.capture.result(worlds),
            "summary": {
                "samples": len(worlds),
                "mean_live_transitions": 3,
                "mean_metric_reward": 0.0,
                "mean_total_reward": 0.0,
            },
        }
        data["evaluation_identity"] = train_report.evaluation_identity(data)
        if episodes > 1:
            data.update(observed=observer.result(worlds), wall_seconds=1.25)
        return data

    return report(1), report(2)


@pytest.mark.parametrize(
    "change", ["seed", "checkpoint", "run", "policy", "override", "missing", "duplicate", "action", "energy", "timing", "prefix"]
)
def test_long_reports_refuse_wrong_source_incomplete_cohorts_and_inconsistent_observations(tmp_path, complete_long_report, change):
    short, report = complete_long_report
    if change == "seed":
        report["seeds"]["training"] = 43
    elif change == "checkpoint":
        report["policy"]["checkpoint"]["sha256"] = "sha43"
    elif change == "run":
        report["run"]["source_run_id"] = "other"
    elif change == "policy":
        report["policy"]["mode"] = "constant"
    elif change == "override":
        report["overrides"] = {"epsilon": 0.0}
    elif change == "missing":
        report["worlds"].pop()
        report["observed"].pop()
    elif change == "duplicate":
        report["worlds"][-1] = report["worlds"][-2]
        report["observed"][-1] = report["observed"][-2]
    elif change == "action":
        report["worlds"][-1]["action_counts"]["WAIT"] = 2
    elif change == "energy":
        report["observed"][-1]["energy_at_sleep"] = [0.9]
    elif change == "timing":
        report["wall_seconds"] = -1
    else:
        short["worlds"][0]["terminal_id"] = "changed"
    target = tmp_path / "eval_long_declared.json"
    target.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        train_report.load_long(target, "declared", 2, short, {"declared": "view1", "greedy": "view2"})


def test_greedy_resume_reads_embedded_time_and_exports_every_action_and_energy(tmp_path, complete_long_report):
    short, report = complete_long_report
    report.update(epsilon=0.0, overrides={"epsilon": 0.0}, view_identity="view2")
    report["evaluation_identity"] = train_report.evaluation_identity(report)
    target = tmp_path / "eval_long_greedy.json"
    target.write_text(json.dumps(report))
    rows, elapsed, execution = train_report.load_long(target, "greedy", 2, short, {"declared": "view1", "greedy": "view2"})
    with pytest.raises(ValueError):
        train_report.load_long(target, "greedy", 2, short, {"declared": "view1", "greedy": "wrong"})
    assert len(rows) == 4 and elapsed == 1.25 and execution["device"] == "cpu"
    run = {"seed": 42, "arm": "control", "rows": {tag: rows for tag in train_experiment.LONG_EVALS}}
    table = list(csv.DictReader(io.StringIO(train_report.heldout_csv([run, {**run, "arm": "treatment"}]))))
    assert len(table) == 24
    assert json.loads(table[0]["action_counts"]) == {"INTERACT": 2, "WAIT": 1}
    assert json.loads(table[0]["energy_at_sleep"]) == [0.125, 0.865]


@pytest.mark.parametrize(
    "medians,k,expected",
    [
        ([100, 101, 102], 19, "A"),
        ([99, 99, 99], 20, "B"),
        ([99, 99, 99], 19, "C"),
        ([99, 100, 99], 20, "mixed"),
    ],
)
def test_decision_rule_requires_cpu_including_evaluations(medians, k, expected):
    seeds = (42, 43, 44)
    checks = dict.fromkeys(seeds, {"close_enough": True})
    runs = {}
    for arm in ("control", "treatment"):
        runs[arm] = {}
        for i, seed in enumerate(seeds):
            greedy = {"median_steps": medians[i] if arm == "treatment" else 99}
            runs[arm][seed] = {
                "K": k if i == 0 else 20,
                "device": "cpu",
                "evaluation_devices": {"long_greedy": "cpu"},
                "cohorts": {"fresh": {"greedy": greedy, "declared": deepcopy(greedy)}},
            }
    assert train_report.verdict(runs, checks, True, "declared")["verdict"].startswith(expected + ":")
    assert train_report.verdict(runs, checks, True, "smoke")["verdict"].startswith("none:")
    assert train_report.verdict(runs, checks, False, "declared")["verdict"].startswith("none:")
    runs["treatment"][44]["evaluation_devices"]["long_greedy"] = "cuda"
    assert train_report.verdict(runs, checks, True, "declared")["verdict"].startswith("none:")
