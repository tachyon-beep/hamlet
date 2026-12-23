"""Compare actual published runs on the experiment's held-out worlds."""

import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path
from shutil import copy, copytree, ignore_patterns

import pytest
import torch
import yaml

from scripts.compare_runs import _compare, main
from tests.test_townlet.helpers.command_pack import LEVEL, member, write_command_pack
from tests.test_townlet.helpers.movement import add_standard_movement
from tests.test_townlet.helpers.transactions import transaction_pack
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.training.load_modes import select_latest_checkpoint
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / "configs/reference"
GOAL = "L0_goal"


@pytest.fixture(autouse=True)
def cpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def publish(pack, level, directory):
    directory.mkdir(exist_ok=True)
    with DemoRunner(pack, directory / "run.db", directory / "models", level_name=level) as runner:
        runner.run()
        ref = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert ref is not None
    return ref


def edit(path, *keys, value):
    data = yaml.safe_load(path.read_text())
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def snapshot(directory, seed):
    pack = copytree(ROOT / "configs/test/terminal_goal", directory / "pack", ignore=ignore_patterns(".compiled"))
    copy(ROOT / "docs/config-schemas/examples/terminal_goal/measures.yaml", pack)
    level = pack / "levels" / GOAL
    edit(level / "run.yaml", "run", "identity", "seed", value=seed)
    edit(level / "level.yaml", "level", "episode", "time_limit", value=2)
    return pack


def arguments(a, b, level, ref_a, ref_b, measure):
    sides = ["--a", str(a), level, str(ref_a.path), "--b", str(b), level, str(ref_b.path), "--a-policy", "latest", "--b-policy", "latest"]
    return [*sides, "--measure", measure, "--episodes", "2"]


def publications(*refs):
    return {file: hashlib.sha256(file.read_bytes()).hexdigest() for ref in refs for file in (ref.path, ref.path.with_suffix(".pt.sha256"))}


def compare(*inputs):
    args = arguments(*inputs)
    result = subprocess.run([sys.executable, str(ROOT / "scripts/compare_runs.py"), *args], text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_two_training_seeds_of_one_pack_pair_worlds_and_score_the_declared_measure(tmp_path):
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 53)
    # Editing another reporting measure does not change the requested score.
    edit(b / "measures.yaml", "measures", "goal_rate", "better", value="lower")
    ref_a, ref_b = publish(a, GOAL, a.parent), publish(b, GOAL, b.parent)
    before = publications(ref_a, ref_b)
    report = compare(a, b, GOAL, ref_a, ref_b, "fuel_left")
    assert report["measure"]["name"] == "fuel_left"
    assert report["measure"]["declaration"]["better"] == "higher"
    assert report["measure"]["declaration"]["source"] == {"variable": "fuel", "stat": "final"}
    assert report["measure"]["unit"] == "authored variable scale"
    assert report["distinct_trained_runs"] == 2
    assert report["protocol"]["world_ids"] == ["eval0", "eval1"]
    assert report["protocol"]["evaluation_seed"] == 1042
    assert report["protocol"]["episode_cap"] == 2
    assert set(report["family_differences"]) == {"run_hash"}
    assert report["mean_a_minus_b"] == 0.0
    assert [(row["episode"], row["world_id"], row["world_episode_seq"]) for row in report["worlds"]] == [
        (ep, name, ep) for ep in (1, 2) for name in ("eval0", "eval1")
    ]
    for side, seed, pack, ref in (("a", 42, a, ref_a), ("b", 53, b, ref_b)):
        run = report["runs"][side]
        assert run["source_run_id"] == ref.run_id
        assert run["config_root"] == str(pack) and run["level"] == GOAL
        assert run["training_seed"] == seed and run["training_world_ids"] == ["w0"]
        assert run["policy"]["checkpoint"]["sha256"] == before[ref.path]
        assert run["policy"]["checkpoint"]["path"] == str(ref.path)
        assert run["summary"] == {"eligible_episodes": 2, "samples": 4, "excluded": 0, "mean": 2.0, "min": 2.0, "max": 2.0}
        assert run["training"]["seed"] == seed and run["evaluation_seed"] == 1042
        assert run["training"]["lifetime"]["optimizer_updates"] > 0
        assert run["evaluation_repeats"] == 2 and run["trained_policies"] == 1
        for row in report["worlds"]:
            assert row[side]["completion_reason"] == "cap"
            assert row[side]["terminal_id"] is None
            assert row[side]["value"] == 2.0
        assert [row[side] for row in report["episodes"]] == [{"value": 2.0, "samples": 2, "excluded": 0}] * 2
    assert publications(ref_a, ref_b) == before


def test_one_checkpoint_for_both_sides_is_refused_whatever_seed_each_pack_declares(tmp_path, capsys, caplog):
    """#89: evaluation follows the checkpoint's seed, so the declared seed no longer tells two runs apart.

    A pack that differs only in its declared seed reads the checkpoint on the checkpoint's seed and says
    so. The comparison then refuses one checkpoint given twice and names the run and seed it measured.
    Mutants: without the same-checkpoint check this is a zero-difference report; a refusal that took the
    seed from the pack would name 53.
    """
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 53)
    ref_a = publish(a, GOAL, a.parent)
    before = publications(ref_a)
    capsys.readouterr()
    caplog.set_level(logging.WARNING, logger="townlet.training.checkpoint_utils")
    with pytest.raises(SystemExit) as error:
        main(arguments(a, b, GOAL, ref_a, ref_a, "fuel_left"))
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert [record.getMessage() for record in caplog.records if record.getMessage().startswith("Run seed")] == [
        f"Run seed 42, from the checkpoint; the pack declares 53. Level '{GOAL}' is read on the checkpoint's seed."
    ]
    assert not captured.out and "Runs a and b play the same policy" in captured.err
    assert f"run {ref_a.run_id}, training seed 42" in captured.err
    assert publications(ref_a) == before


def test_training_changes_can_pair_but_a_wrong_checkpoint_is_attributed_to_its_input(tmp_path, capsys):
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 53)
    # The declared horizon stays in run_hash and still gates; the declared seed no longer does (#89).
    edit(b / "levels" / GOAL / "run.yaml", "run", "identity", "episodes", value=6)
    ref_a = publish(a, GOAL, a.parent)
    before = publications(ref_a)
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        main(arguments(a, b, GOAL, ref_a, ref_a, "fuel_left"))
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "Run b" in captured.err and "run_hash" in captured.err
    assert publications(ref_a) == before


def test_compare_preserves_lower_is_better_minimum_duration_across_different_brains(tmp_path, capsys):
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 42)
    for pack in (a, b):
        level = pack / "levels" / GOAL
        edit(level / "level.yaml", "level", "episode", "time_limit", value=4)
        edit(level / "terminals.yaml", "terminals", "conditions", 0, "when", value="progress >= 1.0")
        edit(level / "evaluation.yaml", "evaluation", "epsilon", value=1.0)
        edit(pack / "evaluation.yaml", "evaluation_worlds", "world_ids", value=[f"test-{i}" for i in range(16)])
        duration = {
            "source": {"episode": "live_transitions", "stat": "final"},
            "aggregate": {"over": "worlds", "by": "min"},
            "empty": -1.0,
            "better": "lower",
            "perspective": "actor",
            "select": "true",
        }
        edit(pack / "measures.yaml", "measures", "fastest", value=duration)
    edit(b / "brain.yaml", "brain", "encoder", "hidden", value=[8])
    ref_a, ref_b = publish(a, GOAL, a.parent), publish(b, GOAL, b.parent)
    capsys.readouterr()
    assert main(arguments(a, b, GOAL, ref_a, ref_b, "fastest")) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["family_differences"]) == {"brain_hash"}
    assert report["measure"]["unit"] == "live_transitions" and report["measure"]["declaration"]["better"] == "lower"
    for episode in report["episodes"]:
        assert episode["eligible"] is True
        durations = [row["a"]["live_transitions"] for row in report["worlds"] if row["episode"] == episode["episode"]]
        assert min(durations) < max(durations)
        assert episode["a"] == episode["b"] == {"value": min(durations), "samples": 16, "excluded": 0}


@pytest.mark.parametrize(
    ("path", "keys", "value", "problem"),
    [
        ("measures.yaml", ("measures",), {}, "fuel_left"),
        ("measures.yaml", ("measures", "fuel_left", "better"), "lower", "fuel_left"),
        ("measures.yaml", ("measures", "fuel_left", "aggregate", "by"), "max", "fuel_left"),
        ("evaluation.yaml", ("evaluation_worlds", "world_ids"), ["eval1", "eval0"], "world_ids"),
        ("levels/L0_goal/evaluation.yaml", ("evaluation", "seed"), 78, "evaluation_seed"),
        ("levels/L0_goal/evaluation.yaml", ("evaluation", "epsilon"), 0.8, "epsilon"),
        ("levels/L0_goal/level.yaml", ("level", "episode", "time_limit"), 3, "episode_cap"),
        ("levels/L0_goal/terminals.yaml", ("terminals", "conditions", 0, "when"), "progress >= 1.0", "terminals_hash"),
    ],
)
def test_mismatched_inputs_preserve_separate_scores(tmp_path, capsys, path, keys, value, problem):
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 53)
    edit(b / path, *keys, value=value)
    ref_a, ref_b = publish(a, GOAL, a.parent), publish(b, GOAL, b.parent)
    capsys.readouterr()
    assert main(arguments(a, b, GOAL, ref_a, ref_b, "fuel_left")) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["paired"] and problem in " ".join(report["mismatches"])
    assert not report["episodes"] and report["mean_a_minus_b"] is None
    assert report["runs"]["a"]["summary"]["samples"] == 4
    assert (report["runs"]["b"]["summary"] is None) == (value == {})


@pytest.mark.parametrize("treatment", ["reward", "information"])
def test_a_changed_execution_limit_is_named_with_both_values(tmp_path, capsys, treatment):
    a, b = (transaction_pack(tmp_path / side / "pack", episodes=1) for side in ("a", "b"))
    edit(b / "world.yaml", "effects", "execution_limits", "max_delay_ticks", value=500)
    # Another seed gives each side its own parameters. Equal ones would be one policy.
    edit(b / "levels/L0/level.yaml", "run", "identity", "seed", value=53)
    ref_a, ref_b = publish(a, "L0", a.parent), publish(b, "L0", b.parent)
    capsys.readouterr()
    assert main([*arguments(a, b, "L0", ref_a, ref_b, "fatigue_end"), "--treatment", treatment]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["paired"] and "effects_hash" in report["family_differences"]
    assert [reason for reason in report["mismatches"] if "limit" in reason] == ["execution_limits.max_delay_ticks"]
    assert [report["runs"][side]["protocol"]["execution_limits.max_delay_ticks"] for side in ("a", "b")] == [1_000, 500]


def test_zyjkl_reaches_ten_in_ten_pushes_in_every_held_out_world(tmp_path):
    pack = REFERENCE / "zyjkl"
    ref = publish(pack, "L0", tmp_path)
    report = evaluate_policy(config=pack, level="L0", checkpoint=ref.path, episodes=2, overrides={})
    assert report["run"]["training_world_ids"] == ["w0"]
    assert len(report["worlds"]) == 4
    for world in report["worlds"]:
        assert world["action_counts"] == {"PUSH": 10}
        assert world["terminal_id"] == "reached_ten"
        assert world["measures"] == {"reached": 1.0, "ticks": 10.0}


def test_dispatch_reward_and_activity_reward_compared_by_dispatch_rate(tmp_path):
    a, b = REFERENCE / "dispatch_a", REFERENCE / "dispatch_b"
    ref_a, ref_b = publish(a, "L0", tmp_path / "a"), publish(b, "L0", tmp_path / "b")
    report = compare(a, b, "L0", ref_a, ref_b, "dispatch_rate")
    assert set(report["family_differences"]) == {"drive_hash"}
    assert report["runs"]["a"]["reward_identity"] != report["runs"]["b"]["reward_identity"]
    assert report["measure"]["unit"] == "fraction" and report["measure"]["declaration"]["better"] == "higher"
    assert report["mean_a_minus_b"] == 1.0
    assert len(report["worlds"]) == 4
    for row in report["worlds"]:
        assert row["a"]["action_counts"] == {"SHIP": 1} and row["a"]["value"] == 1.0
        assert row["a"]["terminal_id"] == "shipped"
        assert row["b"]["action_counts"] == {"SORT": 1} and row["b"]["value"] == 0.0
        assert row["b"]["terminal_id"] == "missed_pickup"


def _initial_policy(pack, root, *, episodes=1, level="L0"):
    with DemoRunner(pack, root / "run.db", root / "models", level_name=level, max_episodes=0) as runner:
        runner.run()
    return evaluate_policy(config=pack, level=level, checkpoint=Path(runner.result.checkpoint["path"]), episodes=episodes, overrides={})


def test_periodic_and_final_publications_of_one_learner_cannot_count_as_two(tmp_path):
    pack = transaction_pack(tmp_path / "pack", information="amount")
    last = publish(pack, "L0", tmp_path / "train")
    saves = sorted(last.path.parent.glob("*.pt"))
    early, periodic, final = (
        evaluate_policy(config=pack, level="L0", checkpoint=path, episodes=1, overrides={}) for path in (saves[0], saves[-2], saves[-1])
    )
    assert periodic["policy"]["checkpoint"]["sha256"] != final["policy"]["checkpoint"]["sha256"]
    with pytest.raises(ValueError, match="Runs a and b play the same policy"):
        _compare(periodic, final, "fatigue_end", "reward")
    history = _compare(early, final, "fatigue_end", "reward")
    assert history["distinct_trained_runs"] == 1
    assert history["same_source_run"]


def test_information_comparison_retains_earlier_imposed_cuts_after_resume(tmp_path):
    def evaluate(information, first_budget, root):
        pack = transaction_pack(root / "pack", information=information)
        train = root / "train"
        for budget in (first_budget, 32):
            with DemoRunner(pack, train / "run.db", train / "models", level_name="L0", max_environment_steps=budget) as runner:
                runner.run()
            assert runner.result.stop_reason == "budget_cut"
        ref = publish(pack, "L0", train)
        return evaluate_policy(config=pack, level="L0", checkpoint=ref.path, episodes=1, overrides={})

    left = evaluate("amount", 1, tmp_path / "a")
    right = evaluate("flag", 31, tmp_path / "b")
    assert left["training"]["budget_cuts"] == right["training"]["budget_cuts"] == 2
    assert left["training"]["lifetime"] == right["training"]["lifetime"]
    result = _compare(left, right, "fatigue_end", "information")
    assert not result["paired"] and result["mismatches"] == ["training.budget_cut_digest"]
    matched = evaluate("flag", 1, tmp_path / "control")
    assert _compare(left, matched, "fatigue_end", "information")["paired"]


def test_information_comparison_checks_actual_episode_frontier_and_prior_budget_cuts(tmp_path):
    a = transaction_pack(tmp_path / "pack-a", information="amount")
    b = transaction_pack(tmp_path / "pack-b", information="flag")
    for pack in (a, b):
        edit(pack / "learning.yaml", "measures", "fatigue_end", "source", value={"expression": "2.0 * fatigue", "stat": "final"})
    ref_a = publish(a, "L0", tmp_path / "a")
    ref_b = publish(b, "L0", tmp_path / "b")
    left = evaluate_policy(config=a, level="L0", checkpoint=min(ref_a.path.parent.glob("*.pt")), episodes=1, overrides={})
    right = evaluate_policy(config=b, level="L0", checkpoint=ref_b.path, episodes=1, overrides={})
    result = _compare(left, right, "fatigue_end", "information")
    assert not result["paired"] and "training.lifetime.completed_batch_episodes" in result["mismatches"]
    assert result["mean_a_minus_b"] is None and result["paired_input_events"] == 0
    assert [side["training"]["lifetime"]["completed_batch_episodes"] for side in result["runs"].values()] == [1, 3]
    assert all(side["summary"]["samples"] == 2 for side in result["runs"].values())

    cut = tmp_path / "cut"
    with DemoRunner(a, cut / "run.db", cut / "models", level_name="L0", max_environment_steps=17) as first:
        first.run()
    resumed = publish(a, "L0", cut)
    after_cut = evaluate_policy(config=a, level="L0", checkpoint=resumed.path, episodes=1, overrides={})
    result = _compare(after_cut, right, "fatigue_end", "information")
    assert not result["paired"] and result["mismatches"] == ["training.budget_cuts"]

    # Early authored stops can change the numbers of decisions and updates
    # without changing the common episode horizon or the evaluation inputs.
    full = evaluate_policy(config=a, level="L0", checkpoint=ref_a.path, episodes=1, overrides={})
    full["training"]["lifetime"].update(eligible_transitions=90, vector_ticks=90, optimizer_updates=22)
    paired = _compare(full, right, "fatigue_end", "information")
    assert paired["paired"] and paired["paired_input_events"] == 64
    assert paired["measure"]["unit"] == "authored expression scale"


def test_information_comparison_checks_distinct_contracts_and_all_64_ordered_inputs(tmp_path, capsys):
    a = transaction_pack(tmp_path / "pack-a", information="amount")
    b = transaction_pack(tmp_path / "pack-b", information="flag")
    for pack in (a, b):
        edit(pack / "levels/L0/level.yaml", "run", "identity", "episodes", value=18)
        edit(pack / "learning.yaml", "learner", "replay", value={"type": "uniform", "capacity": 10000, "batch_size": 64, "min_size": 500})
    ref_a, ref_b = publish(a, "L0", tmp_path / "run-a"), publish(b, "L0", tmp_path / "run-b")
    with pytest.raises(ValueError):
        evaluate_policy(config=b, level="L0", checkpoint=ref_a.path, episodes=1, overrides={})
    capsys.readouterr()
    args = arguments(a, b, "L0", ref_a, ref_b, "fatigue_end")
    args[-1] = "1"
    assert main([*args, "--treatment", "information"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["schema"] == "run-comparison-v6" and result["treatment"] == "information"
    assert result["paired"] and result["mismatches"] == [] and result["paired_input_events"] == 64
    assert all(side["training"]["lifetime"]["optimizer_updates"] == 20 for side in result["runs"].values())
    assert result["runs"]["a"]["world_identity"] != result["runs"]["b"]["world_identity"]
    assert result["runs"]["a"]["publication"] != result["runs"]["b"]["publication"]
    assert set(result["publication_changes"]) == {"agent.amount", "agent.flag"}
    assert all(side["policy"]["parameter_digest"] for side in result["runs"].values())
    assert [row["world_id"] for row in result["worlds"]] == ["eval0", "eval1"]
    assert all(len(row["input_digests"]) == 32 for row in result["worlds"])
    assert result["paired_world_episodes"] == 2 and result["direction"] == "a - b"


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ("right", "writable_by"),
        ("rule", "rules_hash"),
        ("stop", "terminals_hash"),
        ("draw", "amount"),
        ("cap", "episode_cap"),
        ("score", "fatigue_end"),
        ("encoding", "normalization"),
        ("vision", "vision"),
    ],
)
def test_information_pair_requires_every_other_setting_to_match(tmp_path, change, problem):
    a = transaction_pack(tmp_path / "pack-a", information="amount")
    b = transaction_pack(tmp_path / "pack-b", information="flag")
    if change == "right":
        for pack in (a, b):
            world = pack / "world.yaml"
            data = yaml.safe_load(world.read_text())
            members = data["groups"]["groups"][0]["members"]
            members.append(dict(members[-1], id="reserve", writable_by=["engine"] if pack == a else []))
            world.write_text(yaml.safe_dump(data, sort_keys=False))
    elif change == "rule":
        edit(b / "world.yaml", "rules", "rules", 0, "writes", 0, "expression", value="amount / 2.0")
    elif change == "stop":
        edit(b / "world.yaml", "terminals", value={"stops": ["high"], "conditions": [{"id": "high", "when": "amount > 85.0"}]})
    elif change == "draw":
        edit(b / "world.yaml", "rules", "rules", 0, "writes", 1, "expression", value="uniform(10.0, 100.0)")
    elif change == "cap":
        edit(b / "levels/L0/level.yaml", "level", "episode", "time_limit", value=24)
    elif change == "score":
        edit(b / "learning.yaml", "measures", "fatigue_end", "better", value="higher")
    elif change == "vision":
        source = ROOT / "configs/test/token_transfer_a"
        for pack, radius in ((a, 0.25), (b, 0.75)):
            stratum = yaml.safe_load((source / "stratum.yaml").read_text())["stratum"]
            arena = yaml.safe_load((source / "levels/L0_transfer/arena.yaml").read_text())["arena"]
            arena["placement"]["affordances"] = {}
            edit(pack / "world.yaml", "stratum", value=stratum)
            add_standard_movement(pack)
            settings = pack / "levels/L0/level.yaml"
            edit(settings, "arena", value=arena)
            edit(settings, "level", "active_vision", value="partial")
            edit(settings, "level", "vision_range", value=radius)
    elif change == "encoding":
        edit(b / "world.yaml", "groups", "groups", 0, "members", 2, "normalization", "max", value=2.0)
    left, right = _initial_policy(a, tmp_path / "a"), _initial_policy(b, tmp_path / "b")
    result = _compare(left, right, "fatigue_end", "information")
    assert not result["paired"] and problem in " ".join(result["mismatches"])
    assert result["mean_a_minus_b"] is None and result["paired_input_events"] == 0
    assert all(side["summary"]["samples"] == 2 for side in result["runs"].values())
    assert all(side["zero_updates"] for side in result["runs"].values())


def test_ineligible_samples_and_missing_inputs_never_gain_a_paired_estimate(tmp_path):
    a = transaction_pack(tmp_path / "pack-a", information="amount")
    b = transaction_pack(tmp_path / "pack-b", information="flag")
    for pack in (a, b):
        edit(pack / "learning.yaml", "measures", "fatigue_end", "select", value="false")
        edit(pack / "learning.yaml", "measures", "fatigue_end", "empty", value=-1.0)
    left, right = _initial_policy(a, tmp_path / "a", episodes=2), _initial_policy(b, tmp_path / "b", episodes=2)
    report = _compare(left, right, "fatigue_end", "information")
    assert report["mean_a_minus_b"] is None and report["paired_world_episodes"] == 0
    assert report["paired_input_events"] == 128
    for side in report["runs"].values():
        assert side["summary"]["samples"] == 0 and side["summary"]["excluded"] == 4 and side["summary"]["mean"] is None
        assert side["zero_updates"] and side["trained_policies"] == 0 and side["evaluation_repeats"] == 2
    assert all(row["a_minus_b"] is None for row in report["worlds"])
    right["worlds"][-1]["input_digests"].pop()
    shorter = _compare(left, right, "fatigue_end", "information")
    assert not shorter["paired"] and "input" in " ".join(shorter["mismatches"])
    # A matching prefix on both sides is still missing the last world.
    for report in (left, right):
        report["worlds"].pop()
    prefix = _compare(left, right, "fatigue_end", "information")
    assert not prefix["paired"] and "ordered world episodes" in " ".join(prefix["mismatches"])


def test_identical_fixed_weights_can_act_differently_and_leave_no_common_eligible_samples(tmp_path, monkeypatch):
    # Both fresh networks follow the same controlled threshold on the first published scalar.
    # This tests pairing decisions, independently of what a trained policy learns.
    capture = DemoRunner._capture_native_boundary

    def threshold(runner):
        network = runner.population.q_network
        layers = [layer for layer in network.modules() if isinstance(layer, torch.nn.Linear)]
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.zero_()
            _, _, start, _ = runner.level.token_spec.row_layout()[1]
            layers[0].weight[0, start + 1] = 1.0
            layers[-1].weight[runner.env.action_ids["ALERT"], 0] = 1.0
            layers[-1].bias[runner.env.action_ids["SILENT"]] = 0.01
        return capture(runner)

    monkeypatch.setattr(DemoRunner, "_capture_native_boundary", threshold)
    a = transaction_pack(tmp_path / "pack-a", information="amount")
    b = transaction_pack(tmp_path / "pack-b", information="flag")
    for pack in (a, b):
        edit(pack / "learning.yaml", "measures", "fatigue_end", "select", value="fatigue >= 1.0")
    left, right = _initial_policy(a, tmp_path / "a"), _initial_policy(b, tmp_path / "b")
    result = _compare(left, right, "fatigue_end", "information")
    assert left["policy"]["parameter_digest"] == right["policy"]["parameter_digest"]
    assert result["paired"] and result["paired_input_events"] == 64
    assert all(row["a"]["action_counts"] != row["b"]["action_counts"] for row in result["worlds"])
    assert result["runs"]["a"]["summary"]["samples"] == 2 and result["runs"]["b"]["summary"]["samples"] == 0
    assert result["paired_world_episodes"] == 0 and result["mean_a_minus_b"] is None
    assert all(row["excluded_sides"] == ["b"] for row in result["worlds"])


def test_state_dependent_source_does_not_certify_an_information_pair(tmp_path):
    a = transaction_pack(tmp_path / "pack-a", information="amount")
    b = transaction_pack(tmp_path / "pack-b", information="flag")
    for pack in (a, b):
        edit(pack / "world.yaml", "rules", "rules", 0, "writes", 1, "expression", value="uniform(fatigue, 100.0)")
    left, right = _initial_policy(a, tmp_path / "a"), _initial_policy(b, tmp_path / "b")
    result = _compare(left, right, "fatigue_end", "information")
    assert not result["paired"] and "amount" in " ".join(result["mismatches"])
    assert result["runs"]["a"]["summary"]["samples"] == 2 and result["runs"]["b"]["summary"]["samples"] == 2


def _always(monkeypatch, choices):
    """Make each pack's fresh network take the first legal action listed for that pack's directory, whatever it sees."""
    capture = DemoRunner._capture_native_boundary

    def choose(runner):
        layers = [layer for layer in runner.population.q_network.modules() if isinstance(layer, torch.nn.Linear)]
        with torch.no_grad():
            for parameter in runner.population.q_network.parameters():
                parameter.zero_()
            wanted = choices[Path(runner.config_dir).name]
            for rank, name in enumerate(wanted):
                layers[-1].bias[runner.env.action_ids[name]] = float(len(wanted) - rank)
        return capture(runner)

    monkeypatch.setattr(DemoRunner, "_capture_native_boundary", choose)


def _uneven_pair(tmp_path, monkeypatch, treatment, episodes=2):
    """A tires and stops after four decisions. B stays silent for all 32."""
    _always(monkeypatch, {"pack-a": ["ALERT"], "pack-b": ["SILENT"]})
    reports = []
    for side, shown in (("a", "amount"), ("b", "flag")):
        pack = transaction_pack(tmp_path / f"pack-{side}", information=shown if treatment == "information" else None)
        edit(pack / "world.yaml", "terminals", value={"stops": ["tired"], "conditions": [{"id": "tired", "when": "fatigue >= 1.0"}]})
        if treatment == "reward" and side == "b":
            edit(pack / "learning.yaml", "drive", "extrinsic", 0, "value", value="handled_amount / 100.0 - 2.0 * fatigue")
        reports.append(_initial_policy(pack, tmp_path / side, episodes=episodes))
    return reports


@pytest.mark.parametrize("treatment", ["reward", "information"])
def test_a_policy_that_ends_its_world_sooner_still_pairs_on_the_inputs_both_met(tmp_path, monkeypatch, treatment):
    left, right = _uneven_pair(tmp_path, monkeypatch, treatment)
    result = _compare(left, right, "fatigue_end", treatment)
    assert result["paired"] and result["mismatches"] == []
    assert [(row["a"]["live_transitions"], row["b"]["live_transitions"]) for row in result["worlds"]] == [(4, 32)] * 4
    assert result["paired_input_events"] == 16 and result["unmatched_input_events"] == {"a": 0, "b": 112}
    assert result["mean_a_minus_b"] == 1.0
    for row in result["worlds"]:
        assert [event["tick"] for event in row["input_digests"]] == [0, 1, 2, 3]
        assert row["a"]["unmatched_inputs"] == [] and [event["tick"] for event in row["b"]["unmatched_inputs"]] == list(range(4, 32))
    # Which side ran on changes nothing.
    turned = _compare(right, left, "fatigue_end", treatment)
    assert turned["paired"] and turned["unmatched_input_events"] == {"a": 112, "b": 0} and turned["mean_a_minus_b"] == -1.0
    # An input only one trial reached is not compared. One that both met must agree.
    right["worlds"][0]["input_digests"][4]["digest"] = "elsewhere"
    assert _compare(left, right, "fatigue_end", treatment)["paired"]
    right["worlds"][0]["input_digests"][3]["digest"] = "elsewhere"
    changed = _compare(left, right, "fatigue_end", treatment)
    assert not changed["paired"] and changed["mismatches"] == ["different external inputs (amount) for eval0 episode 1 tick 3"]


def _assert_play_draws(result, treatment, *names):
    """A reward pair stands and discloses the draws. An information pair is withheld and names them."""
    for side in result["runs"].values():
        assert all(name in " ".join(side["play_draws"]) for name in names)
        assert side["summary"]["samples"] == 2
    if treatment == "reward":
        assert result["paired"] and result["mismatches"] == [] and result["paired_world_episodes"] == 2
        assert "each meets its own chance" in result["chance_note"]
    else:
        assert not result["paired"] and result["mean_a_minus_b"] is None and result["chance_note"] is None
        assert result["mismatches"] == result["runs"]["a"]["play_draws"]


@pytest.mark.parametrize("treatment", ["reward", "information"])
@pytest.mark.parametrize("source", ["write", "command"])
def test_a_draw_that_an_action_makes_is_part_of_a_reward_difference_only(tmp_path, monkeypatch, treatment, source):
    _always(monkeypatch, {"pack-a": ["ALERT"], "pack-b": ["SILENT"]})
    reports = []
    for side, shown in (("a", "amount"), ("b", "flag")):
        pack = transaction_pack(tmp_path / f"pack-{side}", information=shown if treatment == "information" else None)
        path = pack / "world.yaml"
        world = yaml.safe_load(path.read_text())
        drawn = world["rules"]["rules"][0]["writes"].pop()
        for action in world["actions"]["custom_actions"]:
            if source == "write":
                action["writes"].append({**drawn, "phase": "after_interactions", "priority": 0, "telemetry_label": "draw"})
            else:
                action["commands"] = [{"modify": "amount", "value": drawn["expression"]}]
        path.write_text(yaml.safe_dump(world, sort_keys=False))
        edit(pack / "learning.yaml", "measures", "fatigue_end", "source", "variable", value="amount")
        reports.append(_initial_policy(pack, tmp_path / side))
    result = _compare(*reports, "fatigue_end", treatment)
    _assert_play_draws(result, treatment, "ALERT", "SILENT", "amount")
    if treatment == "reward":
        assert result["mean_a_minus_b"] not in (None, 0.0) and result["paired_input_events"] == 0


@pytest.mark.parametrize("treatment", ["reward", "information"])
def test_a_random_replacement_of_an_item_is_part_of_a_reward_difference_only(tmp_path, monkeypatch, treatment):
    """A takes the apple under it, and chance decides when the next one comes. B leaves it."""
    _always(monkeypatch, {"pack-a": ["GET", "WAIT"], "pack-b": ["WAIT"]})
    reports = []
    for side, shown in (("a", "sun"), ("b", "rain")):
        view = {
            "exposed_to": ["agent"],
            "semantic_type": "custom",
            "normalization": {"kind": "minmax", "clip": True, "min": 0.0, "max": 1.0},
        }
        members = [
            member(name, readable_by=["engine", "agent"], **(view if treatment == "reward" or name == shown else {}))
            for name in ("sun", "rain")
        ]
        pack = write_command_pack(tmp_path / side, {}, members=[*members, member("taken")])
        pack = pack.rename(pack.with_name(f"pack-{side}"))
        level = pack / "levels" / LEVEL
        edit(level / "arena.yaml", "arena", "spawn", value={"type": "fixed", "at": [2, 2]})
        edit(level / "level.yaml", "level", "episode", "time_limit", value=20)
        edit(level / "evaluation.yaml", "evaluation", "epsilon", value=0.0)
        apple = {
            "item_type": "apple",
            "max_total": None,
            "when": None,
            "spawn_count": 1,
            "placement": {"mode": "fixed", "fixed_positions": [[2, 2]]},
            "schedule": {"type": "poisson", "rate": 0.3},
        }
        edit(level / "items.yaml", "items_appearance", "items", value=[apple])
        items = yaml.safe_load((pack / "items.yaml").read_text())
        items["items"]["item_types"][0]["programs"]["take"] = [{"modify": "taken", "value": "taken + 1.0"}, {"remove_item": "item"}]
        (pack / "items.yaml").write_text(yaml.safe_dump(items, sort_keys=False))
        measure = {
            "source": {"variable": "taken", "stat": "final"},
            "select": "true",
            "perspective": "actor",
            "aggregate": {"over": "worlds", "by": "mean"},
            "empty": None,
            "better": "higher",
        }
        (pack / "measures.yaml").write_text(yaml.safe_dump({"measures": {"taken": measure}}))
        reports.append(_initial_policy(pack, tmp_path / side, level=LEVEL))
    result = _compare(*reports, "taken", treatment)
    _assert_play_draws(result, treatment, "items:apple:replacement")
    if treatment == "reward":
        # More than the first apple, so replacements came and were taken.
        assert result["mean_a_minus_b"] > 1.0


@pytest.mark.parametrize("treatment", ["reward", "information"])
def test_a_draw_external_on_one_side_and_changed_by_play_on_the_other_never_pairs(tmp_path, treatment):
    a = transaction_pack(tmp_path / "pack-a", information="amount")
    b = transaction_pack(tmp_path / "pack-b", information="flag" if treatment == "information" else "amount")
    edit(b / "world.yaml", "actions", "custom_actions", 0, "commands", value=[{"modify": "amount", "value": "50.0"}])
    # Another seed gives each side its own parameters. Equal ones would be one policy.
    edit(b / "levels/L0/level.yaml", "run", "identity", "seed", value=53)
    result = _compare(_initial_policy(a, tmp_path / "a"), _initial_policy(b, tmp_path / "b"), "fatigue_end", treatment)
    assert not result["paired"] and "different external input sources" in result["mismatches"]
    assert result["runs"]["a"]["play_draws"] == [] and "ALERT writes amount" in result["runs"]["b"]["play_draws"][0]


def test_a_drawn_payment_is_named_and_leaves_the_pair_standing(tmp_path):
    a, b = transaction_pack(tmp_path / "pack-a"), transaction_pack(tmp_path / "pack-b")
    edit(b / "learning.yaml", "drive", "extrinsic", 0, "value", value="uniform(0.0, 1.0) - fatigue")
    # Another seed gives each side its own parameters. Equal ones would be one policy.
    edit(b / "levels/L0/level.yaml", "run", "identity", "seed", value=53)
    result = _compare(_initial_policy(a, tmp_path / "a"), _initial_policy(b, tmp_path / "b"), "fatigue_end", "reward")
    assert result["paired"] and result["paired_input_events"] == 64
    assert result["runs"]["a"]["pay_draws"] == [] and result["runs"]["b"]["pay_draws"] == ["drive:alert_value:value"]
    assert result["chance_note"] is None


def test_an_evaluation_is_the_same_after_a_fresh_cached_or_reloaded_compile(tmp_path, monkeypatch):
    pack = transaction_pack(tmp_path / "pack")
    fresh = _initial_policy(pack, tmp_path / "run")
    checkpoint = fresh["policy"]["checkpoint"]["path"]

    def again():
        return evaluate_policy(config=pack, level="L0", checkpoint=checkpoint, episodes=1, overrides={})

    assert not (pack / ".compiled").exists()
    UniverseCompiler().compile(pack)
    loads = []
    load = CompiledUniverse.load_from_cache.__func__
    monkeypatch.setattr(CompiledUniverse, "load_from_cache", classmethod(lambda cls, path: loads.append(path) or load(cls, path)))
    cached = again()
    assert loads
    compile_pack = UniverseCompiler._compile_declarations
    monkeypatch.setattr(
        UniverseCompiler, "_compile_declarations", lambda *args, **kw: CompiledUniverse.from_dict(compile_pack(*args, **kw).to_dict())
    )
    reloaded = again()
    for report in (cached, reloaded):
        assert report["comparison_contract"] == fresh["comparison_contract"]
        assert report["worlds"] == fresh["worlds"]
    # Another run, evaluated from its own cache, pairs with every one of them.
    other = transaction_pack(tmp_path / "other")
    edit(other / "levels/L0/level.yaml", "run", "identity", "seed", value=53)
    UniverseCompiler().compile(other)
    second = _initial_policy(other, tmp_path / "other-run")
    for report in (fresh, cached, reloaded):
        result = _compare(report, second, "fatigue_end", "reward")
        assert result["paired"] and result["paired_input_events"] == 64


def test_worlds_keep_their_inputs_when_their_order_changes(tmp_path):
    pack, other = transaction_pack(tmp_path / "pack"), transaction_pack(tmp_path / "other")
    edit(other / "levels/L0/level.yaml", "run", "identity", "seed", value=53)
    forward, second = _initial_policy(pack, tmp_path / "run"), _initial_policy(other, tmp_path / "other-run")
    paths = [report["policy"]["checkpoint"]["path"] for report in (forward, second)]
    for directory in (pack, other):
        edit(directory / "learning.yaml", "evaluation_worlds", "world_ids", value=["eval1", "eval0"])
    turned = [
        evaluate_policy(config=directory, level="L0", checkpoint=path, episodes=1, overrides={})
        for directory, path in zip((pack, other), paths, strict=True)
    ]
    assert [row["world_id"] for row in turned[0]["worlds"]] == ["eval1", "eval0"]
    by_world = [{row["world_id"]: row["input_digests"] for row in report["worlds"]} for report in (forward, *turned)]
    assert by_world[0] == by_world[1] == by_world[2]
    before, after = _compare(forward, second, "fatigue_end", "reward"), _compare(*turned, "fatigue_end", "reward")
    assert before["paired"] and after["paired"] and before["mean_a_minus_b"] == after["mean_a_minus_b"]
    # One side turned round is a different protocol, and the report says so.
    mixed = _compare(forward, turned[1], "fatigue_end", "reward")
    assert not mixed["paired"] and "world_ids" in mixed["mismatches"]
