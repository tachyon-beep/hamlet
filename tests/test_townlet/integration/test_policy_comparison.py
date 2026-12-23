"""Each side of a comparison plays a save's latest learner, its candidate or a declared baseline, and the report says which."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from scripts import compare_runs
from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, copy_counters
from tests.test_townlet.helpers.transactions import transaction_pack
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.exploration.action_selection import SELECTION_DRAW_DOMAIN

BASELINES = {
    "random": {"kind": "uniform_legal"},
    "quiet": {"kind": "constant", "action": "SILENT"},
    "silent": {"kind": "constant", "action": "SILENT"},
    "loud": {"kind": "constant", "action": "ALERT"},
}


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _train(pack: Path, root: Path, level: str, episodes: int | None = None) -> SimpleNamespace:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        with DemoRunner(pack, root / "run.db", root / "models", level_name=level, max_episodes=episodes) as runner:
            runner.run()
    return SimpleNamespace(pack=pack, level=level, path=Path(runner.result.checkpoint["path"]))


def _counters(root: Path, *, replace: str, episodes: int, seed: int = 42) -> SimpleNamespace:
    """Ten worlds, half of all evaluated decisions explored. ``replace`` decides which batch's model is kept."""
    pack = copy_counters(root)

    def change(name: str, edit: Any) -> None:
        edit_yaml(pack / LEVEL_FILES / f"{name}.yaml", lambda doc: edit(doc[name]))

    change("run", lambda run: run["identity"].update(worlds=10, episodes=60, seed=seed))
    change("evaluation", lambda evaluation: evaluation.update(epsilon=0.5))
    change("candidate", lambda rule: rule.update(replace=replace))
    return _train(pack, root, LEVEL, episodes)


def _transactions(root: Path, *, information: str | None = None, seed: int = 42, **evaluation: Any) -> SimpleNamespace:
    pack = transaction_pack(root / "pack", information=information)

    def settings(doc: dict[str, Any]) -> None:
        doc["evaluation"].update(baselines=BASELINES, **evaluation)

    edit_yaml(pack / "learning.yaml", settings)
    edit_yaml(pack / "levels/L0/level.yaml", lambda doc: doc["run"]["identity"].update(seed=seed))
    return _train(pack, root, "L0")


@pytest.fixture(scope="module")
def early(tmp_path_factory):
    """A save whose candidate is the first model scored and whose learner trained on."""
    return _counters(tmp_path_factory.mktemp("early"), replace="false", episodes=6)


@pytest.fixture(scope="module")
def alerts(tmp_path_factory):
    return _transactions(tmp_path_factory.mktemp("alerts"))


def _arguments(a, a_policy, b, b_policy, *more):
    sides = [text for side, run in (("--a", a), ("--b", b)) for text in (side, str(run.pack), run.level, str(run.path))]
    measure = ["--measure", "goal_rate", "--practice-stage", "near"] if a.level == LEVEL else ["--measure", "fatigue_end"]
    return [*sides, "--a-policy", a_policy, "--b-policy", b_policy, *measure, "--episodes", "2", *more]


def _compare(capsys, *arguments):
    capsys.readouterr()
    assert compare_runs.main(_arguments(*arguments)) == 0
    return json.loads(capsys.readouterr().out)


def _refused(capsys, arguments):
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        compare_runs.main(arguments)
    printed = capsys.readouterr()
    assert error.value.code == 2 and not printed.out
    return printed.err


def _played(report, side):
    """Everything one side did in every episode, whatever part of its inputs the other side also met."""
    rows = []
    for row in report["worlds"]:
        own = {name: value for name, value in row[side].items() if name != "unmatched_inputs"}
        where = (row["episode"], row["world_id"], row["world_episode_seq"])
        rows.append((where, own, row["input_digests"] + row[side]["unmatched_inputs"]))
    return rows


def _direct(run, **choice):
    stage = "near" if run.level == LEVEL else None
    return evaluate_policy(config=run.pack, level=run.level, checkpoint=run.path, episodes=2, overrides={}, practice_stage=stage, **choice)


def test_a_learner_meets_its_own_candidate_and_the_report_says_what_stands_behind_each(early, capsys):
    report = _compare(capsys, early, "latest", early, "candidate")
    assert report["schema"] == "run-comparison-v6" and report["paired"] and report["mismatches"] == []
    learner, candidate = report["runs"]["a"], report["runs"]["b"]
    assert (learner["played"], candidate["played"]) == ("latest", "candidate")
    assert learner["policy"]["checkpoint"]["sha256"] == candidate["policy"]["checkpoint"]["sha256"]
    assert learner["policy"]["parameter_digest"] != candidate["policy"]["parameter_digest"]
    # The candidate's work ends at the batch that earned its score. The learner's is the whole save's.
    chosen = candidate["policy"]["candidate"]
    assert chosen["evidence"] == "in_sample" and learner["policy"]["candidate"] is None
    assert candidate["work"] == {"batch_episodes": chosen["batch_episode"] + 1, "optimizer_updates": chosen["optimizer_updates"]}
    assert learner["work"]["batch_episodes"] == 6 and learner["work"]["optimizer_updates"] > candidate["work"]["optimizer_updates"]
    assert candidate["trained_policies"] == int(chosen["optimizer_updates"] > 0) and learner["trained_policies"] == 1
    assert report["same_source_run"] and report["distinct_trained_runs"] == 1
    assert "one training run" in report["history_note"]
    # Two networks choose alike, so how they choose stays among the common inputs.
    assert report["selection_note"] is None and report["protocol"]["policy_mode"] == "greedy_eval" and report["protocol"]["epsilon"] == 0.5
    scores = [
        [episode["measures"]["goal_rate"]["value"] for episode in _direct(early, **choice)["episode_measures"]]
        for choice in ({}, {"candidate": True})
    ]
    differences = [a - b for a, b in zip(*scores, strict=True)]
    assert [episode["a_minus_b"] for episode in report["episodes"]] == differences
    assert report["mean_a_minus_b"] == sum(differences) / 2


@pytest.mark.parametrize("fixed", ["latest", "candidate", "baseline:random"])
def test_changing_the_policy_on_one_side_leaves_the_other_sides_episodes_alone(early, capsys, fixed):
    """Half of the learners' decisions explore, and the random baseline draws every one."""
    given = {"latest": {}, "candidate": {"candidate": True}, "baseline:random": {"baseline": "random"}}[fixed]
    alone = _direct(early, **given)
    expected = None
    for other in {"latest", "candidate", "baseline:random"} - {fixed}:
        for side, order in (("a", (fixed, other)), ("b", (other, fixed))):
            report = _compare(capsys, early, order[0], early, order[1])
            assert report["paired"] and report["runs"][side]["played"] == fixed
            played = _played(report, side)
            assert expected in (None, played)
            expected = played
    assert [(row["action_counts"], row["events"], row["total_reward"], row["input_digests"]) for row in alone["worlds"]] == [
        (own["action_counts"], own["events"], own["total_reward"], inputs) for _, own, inputs in expected
    ]


def test_random_inputs_reach_a_learner_unchanged_whatever_it_is_compared_with(alerts, capsys):
    reports = [_compare(capsys, alerts, f"baseline:{name}", alerts, "latest") for name in ("random", "quiet", "loud")]
    first = _played(reports[0], "b")
    assert all(len(inputs) == 32 for _, _, inputs in first)
    assert all(_played(report, "b") == first for report in reports)
    assert all(report["paired"] and report["paired_input_events"] == 128 for report in reports)


@pytest.mark.parametrize(("name", "kind", "domain"), [("random", "uniform_legal", SELECTION_DRAW_DOMAIN), ("quiet", "constant", None)])
def test_a_learner_pairs_with_each_kind_of_baseline(alerts, capsys, name, kind, domain):
    report = _compare(capsys, alerts, "latest", alerts, f"baseline:{name}")
    assert report["paired"] and report["mismatches"] == [] and report["mean_a_minus_b"] is not None
    learner, baseline = report["runs"]["a"], report["runs"]["b"]
    assert baseline["played"] == f"baseline:{name}" and baseline["policy"]["baseline"] == {"name": name, **BASELINES[name]}
    # The save is only a reference for a baseline. Its training stands behind the learner alone.
    assert learner["work"]["optimizer_updates"] > 0 and learner["trained_policies"] == 1 and learner["zero_updates"] is False
    assert baseline["work"] is None and baseline["training"] is None
    assert baseline["trained_policies"] == 0 and baseline["zero_updates"] is None
    assert not report["same_source_run"] and report["history_note"] is None and report["distinct_trained_runs"] == 1
    undropped = {"dropout_domain": None, "dropout_seed": None}
    assert learner["selection"] == {"policy_mode": "greedy_eval", "epsilon": 0.0, "selection_domain": SELECTION_DRAW_DOMAIN, **undropped}
    assert baseline["selection"] == {"policy_mode": kind, "epsilon": None, "selection_domain": domain, **undropped}
    assert "choose actions in different ways" in report["selection_note"]
    protocol = report["protocol"]
    assert not {"policy_mode", "epsilon"} & protocol.keys()
    assert protocol["randomness"].keys() == {"simulation_seed", "command_domain"}
    assert learner["protocol"] == baseline["protocol"] == protocol


def test_a_baseline_meets_another_rule_and_never_its_own(alerts, capsys):
    report = _compare(capsys, alerts, "baseline:loud", alerts, "baseline:quiet")
    assert report["paired"] and report["distinct_trained_runs"] == 0
    assert [row["a"]["action_counts"] for row in report["worlds"]] == [{"ALERT": 32}] * 4
    assert report["selection_note"] is None
    # Two names for one rule are one policy.
    for other in ("quiet", "silent"):
        message = _refused(capsys, _arguments(alerts, "baseline:quiet", alerts, f"baseline:{other}"))
        assert "Runs a and b play the same policy" in message


def test_the_held_out_problem_must_still_match_when_a_side_is_a_baseline(alerts, tmp_path, capsys):
    other = _transactions(tmp_path, seed=53)
    edit_yaml(other.pack / "learning.yaml", lambda doc: doc["evaluation"].update(seed=78))
    report = _compare(capsys, alerts, "latest", other, "baseline:random")
    assert not report["paired"] and report["mean_a_minus_b"] is None
    assert {"evaluation_seed", "randomness"} <= set(report["mismatches"])
    assert not {"policy_mode", "epsilon"} & set(report["mismatches"])


def test_two_learners_that_choose_in_different_ways_do_not_pair(alerts, tmp_path, capsys):
    other = _transactions(tmp_path, seed=53, policy_mode="mc_dropout")
    report = _compare(capsys, alerts, "latest", other, "latest")
    assert not report["paired"] and report["mean_a_minus_b"] is None
    assert {"policy_mode", "randomness"} <= set(report["mismatches"])
    assert [run["selection"]["policy_mode"] for run in report["runs"].values()] == ["greedy_eval", "mc_dropout"]


def test_a_copied_save_is_the_same_learner(alerts, tmp_path, capsys):
    copied = copytree(alerts.path.parent, tmp_path / "models" / alerts.path.parent.name)
    copy = SimpleNamespace(pack=alerts.pack, level=alerts.level, path=copied / alerts.path.name)
    message = _refused(capsys, _arguments(alerts, "latest", copy, "latest"))
    assert "Runs a and b play the same policy" in message
    assert str(alerts.path) in message and str(copy.path) in message


def test_a_candidate_that_is_also_the_latest_learner_is_one_policy(tmp_path, capsys):
    newest = _counters(tmp_path, replace="true", episodes=2)
    message = _refused(capsys, _arguments(newest, "latest", newest, "candidate"))
    assert "Runs a and b play the same policy" in message
    assert "Run a plays latest" in message and "Run b plays candidate" in message


def test_equal_parameters_from_two_runs_are_one_policy_until_the_network_differs(tmp_path, capsys):
    runs = []
    for side, activation in (("a", "relu"), ("b", "relu"), ("c", "tanh")):
        pack = transaction_pack(tmp_path / side / "pack")

        def change(doc, side=side, activation=activation):
            doc["brain"]["encoder"].update(activation=activation)
            if side == "b":
                doc["drive"]["extrinsic"][0].update(value="2.0 * handled_amount")

        edit_yaml(pack / "learning.yaml", change)
        runs.append(_train(pack, tmp_path / side, "L0", 0))
    first, rewarded, bent = runs
    digests = {_direct(run)["policy"]["parameter_digest"] for run in runs}
    assert len(digests) == 1
    assert "Runs a and b play the same policy" in _refused(capsys, _arguments(first, "latest", rewarded, "latest"))
    # The same weights through another activation function are another policy.
    assert _compare(capsys, first, "latest", bent, "latest")["paired"]


def test_a_save_without_a_candidate_is_named_and_never_replaced_by_its_learner(early, alerts, tmp_path, capsys):
    fresh = _train(early.pack, tmp_path, LEVEL, 0)
    message = _refused(capsys, _arguments(early, "latest", fresh, "candidate"))
    assert "Run b" in message and str(fresh.path) in message and "holds no candidate" in message
    message = _refused(capsys, _arguments(alerts, "candidate", alerts, "baseline:random"))
    assert "Run a" in message and str(alerts.path) in message and "declares no candidate" in message


def test_each_side_must_name_its_policy(alerts, capsys):
    complete = _arguments(alerts, "latest", alerts, "baseline:random")
    for option in ("--a-policy", "--b-policy"):
        at = complete.index(option)
        assert option in _refused(capsys, complete[:at] + complete[at + 2 :])
    for wrong in ("newest", "baseline", "baseline:", "candidate:near"):
        assert "latest, candidate or baseline:NAME" in _refused(capsys, _arguments(alerts, wrong, alerts, "latest"))
    message = _refused(capsys, _arguments(alerts, "latest", alerts, "baseline:lucky"))
    assert "Run b" in message and "Unknown evaluation baseline 'lucky'" in message and "quiet" in message


def test_an_information_comparison_needs_two_policies_of_one_kind_that_read(tmp_path, capsys):
    amount, flag = (_transactions(tmp_path / shown, information=shown) for shown in ("amount", "flag"))
    treatment = ("--treatment", "information")
    assert _compare(capsys, amount, "latest", flag, "latest", *treatment)["paired"]
    report = _compare(capsys, amount, "latest", flag, "baseline:random", *treatment)
    assert not report["paired"] and report["mean_a_minus_b"] is None
    assert report["mismatches"] == ["run b plays a baseline, which reads nothing that the packs publish"]


def test_an_information_comparison_of_candidates_needs_equal_work(tmp_path, capsys):
    runs = {}
    for name, shown, replace in (("amount", "amount", "false"), ("flag", "flag", "false"), ("late", "flag", "true")):
        pack = transaction_pack(tmp_path / name / "pack", information=shown)
        rule = {"measure": "fatigue_end", "every": 1, "compare_within": "run", "min_samples": 1, "replace": replace}
        (pack / "candidate.yaml").write_text(yaml.safe_dump({"candidate": rule}))
        runs[name] = _train(pack, tmp_path / name, "L0")
    treatment = ("--treatment", "information")
    assert _compare(capsys, runs["amount"], "candidate", runs["flag"], "candidate", *treatment)["paired"]
    mixed = _compare(capsys, runs["amount"], "candidate", runs["flag"], "latest", *treatment)
    assert mixed["mismatches"] == ["run a plays candidate and run b plays latest"]
    late = _compare(capsys, runs["amount"], "candidate", runs["late"], "candidate", *treatment)
    assert late["mismatches"] == ["policy.candidate.batch_episode", "policy.candidate.rule_hash"]
