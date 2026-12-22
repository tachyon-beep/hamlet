"""The same actor-independent physics and terminal accounting serve all evaluation policies."""

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from shutil import copy, copytree, ignore_patterns

import numpy as np
import pytest
import torch
import yaml

from scripts.evaluate_policy import _write_report
from scripts.evaluate_policy import main as evaluate_main
from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.demo.policy_evaluation import EVALUATION_SCHEMA, evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.training.load_modes import select_latest_checkpoint

LEVEL = "L0_goal"
ROOT = Path(__file__).resolve().parents[3]
WORLDS = ["river", "orchard", "pasture"]


def write(path, payload):
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def make_run(root, *, worlds, seed, episodes, guarded=False, training_cap=None, checkpoint_interval=None):
    pack = copytree(ROOT / "configs/test/terminal_goal", root / "pack", ignore=ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL
    write(pack / "evaluation.yaml", {"evaluation_worlds": {"world_ids": WORLDS}})
    run = yaml.safe_load((level / "run.yaml").read_text())
    run["run"]["identity"].update(worlds=worlds, seed=seed)
    if checkpoint_interval is not None:
        run["run"]["envelope"]["checkpoint_interval"] = checkpoint_interval
    write(level / "run.yaml", run)
    if training_cap is not None:
        settings = yaml.safe_load((level / "level.yaml").read_text())
        settings["level"]["episode"]["time_limit"] = training_cap
        write(level / "level.yaml", settings)
    protocol = yaml.safe_load((level / "evaluation.yaml").read_text())
    protocol["evaluation"]["baselines"]["go"] = {"kind": "constant", "action": "ADVANCE"}
    write(level / "evaluation.yaml", protocol)
    if guarded:
        actions = yaml.safe_load((pack / "actions.yaml").read_text())
        advance = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ADVANCE")
        advance["when"] = "progress < 1.0"
        write(pack / "actions.yaml", actions)
    variables = yaml.safe_load((pack / "groups.yaml").read_text())
    declarations = agent_members(variables)
    hidden = dict(declarations[1], exposed_to=[])
    del hidden["normalization"], hidden["semantic_type"]
    carry = dict(hidden, id="counter", lifetime="persistent")
    noise = dict(hidden, id="noise", expression="uniform(0.0, 1.0)")
    declarations.extend((carry, noise))
    write(pack / "groups.yaml", variables)
    rules = yaml.safe_load((level / "rules.yaml").read_text())
    writes = rules["rules"]["rules"][0]["writes"]
    writes.append(dict(writes[0], variable_id="counter", expression="1.0"))
    write(level / "rules.yaml", rules)
    copy(ROOT / "docs/config-schemas/examples/terminal_goal/measures.yaml", pack)
    scoring = yaml.safe_load((pack / "measures.yaml").read_text())
    for field in ("counter", "noise"):
        scoring["measures"][field] = dict(scoring["measures"]["fuel_left"], source={"variable": field, "stat": "final"})
    write(pack / "measures.yaml", scoring)
    with DemoRunner(pack, root / "run.db", root / "models", level_name=LEVEL, max_episodes=episodes) as runner:
        runner.run()
        ref = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
        assert ref is not None and ref.next_episode == episodes
    return dict(config=pack, level=LEVEL, checkpoint=ref.path, episodes=2)


@pytest.fixture(autouse=True)
def cpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_world_draws_and_episode_sequences_pair_across_different_training_histories(tmp_path):
    a = make_run(tmp_path / "a", worlds=1, seed=42, episodes=1)
    b = make_run(tmp_path / "b", worlds=4, seed=791, episodes=3, training_cap=3)
    reports = [evaluate_policy(**run, overrides={"episode_cap": 2, "seed": 99}) for run in (a, b)]
    assert [r["run"]["training_world_ids"] for r in reports] == [["w0"], ["w0", "w1", "w2", "w3"]]
    assert reports[0]["run"]["world_identity"] == reports[1]["run"]["world_identity"]
    assert reports[0]["evaluation_identity"] == reports[1]["evaluation_identity"]
    for report in reports:
        assert report["run"]["world_ids"] == WORLDS
        assert [(w["episode"], w["world_id"], w["world_episode_seq"]) for w in report["worlds"]] == [
            (ep, name, ep) for ep in (1, 2) for name in WORLDS
        ]
        assert [w["measures"]["counter"] for w in report["worlds"]] == [2.0] * 3 + [4.0] * 3

    def draws(report):
        return {(row["world_id"], row["episode"]): row["measures"]["noise"] for row in report["worlds"]}

    key_draws = draws(reports[0])
    assert len(set(key_draws.values())) == 6 and draws(reports[1]) == key_draws
    for baseline in ("wait", "random"):
        paired = evaluate_policy(**b, overrides={"episode_cap": 2, "seed": 99}, baseline=baseline)
        assert draws(paired) == key_draws
        assert paired["evaluation_identity"] != reports[1]["evaluation_identity"]
        assert paired["run"]["world_identity"] == reports[1]["run"]["world_identity"]
    changed = evaluate_policy(**b, overrides={"episode_cap": 2, "seed": 101})
    assert draws(changed) != key_draws
    write(b["config"] / "evaluation.yaml", {"evaluation_worlds": {"world_ids": list(reversed(WORLDS))}})
    permuted = evaluate_policy(**b, overrides={"episode_cap": 2, "seed": 99})
    assert draws(permuted) == key_draws
    assert permuted["evaluation_worlds_hash"] != reports[1]["evaluation_worlds_hash"]
    assert permuted["evaluation_identity"] != reports[1]["evaluation_identity"]


def test_reference_checkpoint_cli_baseline_produces_its_own_measures_and_action_counts(tmp_path):
    run = make_run(tmp_path, worlds=1, seed=42, episodes=1)
    args = [sys.executable, str(ROOT / "scripts/evaluate_policy.py")]
    for key, value in run.items():
        args.extend([f"--{key}", str(value)])
    before = hashlib.sha256(run["checkpoint"].read_bytes()).hexdigest()
    cli = subprocess.run([*args, "--baseline", "go"], text=True, capture_output=True, timeout=120)
    assert cli.returncode == 0, cli.stderr
    go = json.loads(cli.stdout)
    stay = evaluate_policy(**run, overrides={}, baseline="wait")
    for report, action, ticks, score in [(go, "ADVANCE", 3, 1.0), (stay, "WAIT", 4, 0.0)]:
        assert report["schema"] == EVALUATION_SCHEMA
        assert report["randomness"]["selection_domain"] is None
        assert report["randomness"]["dropout_domain"] is None
        assert report["policy"]["mode"] == "constant"
        assert report["policy"]["baseline"]["action"] == action
        assert report["policy"]["checkpoint"]["sha256"] == before
        assert report["epsilon"] is None
        assert report["summary"]["samples"] == 6
        assert report["summary"]["mean_live_transitions"] == ticks
        for row in report["worlds"]:
            assert row["action_counts"] == {action: ticks}
            assert row["live_transitions"] == ticks and row["measures"]["goal_rate"] == score
        assert [entry["measures"]["goal_rate"] for entry in report["episode_measures"]] == [
            {"samples": 3, "excluded": 0, "value": score}
        ] * 2
    assert go["policy"]["identity"] != stay["policy"]["identity"]
    assert go["evaluation_identity"] != stay["evaluation_identity"]
    assert before == hashlib.sha256(run["checkpoint"].read_bytes()).hexdigest()


def test_dynamic_masks_random_reproducibility_no_policy_or_rng_leakage(tmp_path):
    run = make_run(tmp_path, worlds=1, seed=42, episodes=1, guarded=True)
    before = random.getstate(), torch.get_rng_state(), np.random.get_state()
    with pytest.raises(ValueError, match="ADVANCE.*(unavailable|masked)"):
        evaluate_policy(**run, overrides={}, baseline="go")
    random_report = evaluate_policy(**run, overrides={}, baseline="random")
    assert random_report["policy"]["mode"] == "uniform_legal"
    assert random_report == evaluate_policy(**run, overrides={}, baseline="random")
    rows = random_report["worlds"]
    assert all(sum(row["action_counts"].values()) == row["live_transitions"] == 4 for row in rows)
    assert all(row["action_counts"].get("ADVANCE", 0) <= 1 for row in rows)
    assert any("ADVANCE" in row["action_counts"] for row in rows)
    assert random.getstate() == before[0] and torch.equal(torch.get_rng_state(), before[1])
    np.testing.assert_equal(np.random.get_state(), before[2])


def test_selection_refuses_unknown_and_inapplicable_controls_and_still_gates_the_source(tmp_path):
    run = make_run(tmp_path, worlds=1, seed=42, episodes=1)
    with pytest.raises(ValueError, match="unknown.*baseline|Unknown.*baseline"):
        evaluate_policy(**run, overrides={}, baseline="extra")
    for overrides in [{"epsilon": 0.2}, {"policy_mode": "mc_dropout"}]:
        with pytest.raises(ValueError, match="baseline"):
            evaluate_policy(**run, overrides=overrides, baseline="random")
    with pytest.raises(ValueError, match="seed"):
        evaluate_policy(**run, overrides={"seed": 42})
    path = run["config"] / "levels" / LEVEL / "run.yaml"
    changed = yaml.safe_load(path.read_text())
    changed["run"]["identity"]["worlds"] = 2
    write(path, changed)
    with pytest.raises(ValueError, match="run_hash|mismatch"):
        evaluate_policy(**run, overrides={}, baseline="wait")


def test_random_draws_match_exploratory_checkpoint_and_are_keyed_by_world(tmp_path):
    run = make_run(tmp_path, worlds=1, seed=42, episodes=1)
    ids = [f"held-{number}" for number in range(128)]
    write(run["config"] / "evaluation.yaml", {"evaluation_worlds": {"world_ids": ids}})
    sampled = evaluate_policy(**run, baseline="random", overrides={"episode_cap": 1})
    exploratory = evaluate_policy(**run, overrides={"epsilon": 1.0, "episode_cap": 1})
    assert sampled["worlds"] == exploratory["worlds"]
    advances = sum("ADVANCE" in row["action_counts"] for row in sampled["worlds"])
    assert 95 < advances < 161

    def counts(report):
        return {(row["world_id"], row["world_episode_seq"]): row["action_counts"] for row in report["worlds"]}

    write(run["config"] / "evaluation.yaml", {"evaluation_worlds": {"world_ids": list(reversed(ids))}})
    assert counts(evaluate_policy(**run, baseline="random", overrides={"episode_cap": 1})) == counts(sampled)


@pytest.mark.parametrize("reserved", ["writer.lock", ".checkpoint-report.json", ".checkpoint-stage/report.json"])
def test_evaluation_cannot_write_in_the_selected_store_control_paths(tmp_path, reserved):
    folder = tmp_path / "store"
    folder.mkdir()
    checkpoint = folder / "checkpoint_save00001_next00002.pt"
    checkpoint.touch()
    path = folder / reserved
    path.parent.mkdir(exist_ok=True)
    alias = tmp_path / "alias.json"
    alias.symlink_to(path)
    for output in (path, alias):
        with pytest.raises(ValueError, match="--output.*checkpoint"):
            _write_report(output, checkpoint, "{}")
        assert not path.exists()
    unrelated = tmp_path / reserved
    unrelated.parent.mkdir(exist_ok=True)
    _write_report(unrelated, checkpoint, "{}")
    assert json.loads(unrelated.read_text()) == {}


def test_cli_preserves_source_publications_and_rewrites_reports(tmp_path, capsys):
    run = make_run(tmp_path, worlds=1, seed=42, episodes=2, checkpoint_interval=1)
    args = [item for name, value in run.items() for item in (f"--{name}", str(value))]
    folder = run["checkpoint"].parent
    publications = sorted(folder.glob("checkpoint_save*.pt"))
    assert len(publications) >= 2
    members = publications + [file.with_suffix(".pt.sha256") for file in publications]
    before = {file: hashlib.sha256(file.read_bytes()).hexdigest() for file in members}
    for member in members:
        symlink = tmp_path / ("symlink-" + member.name)
        hardlink = tmp_path / ("hardlink-" + member.name)
        symlink.symlink_to(member)
        hardlink.hardlink_to(member)
        for output in (member, symlink, hardlink):
            with pytest.raises(SystemExit) as raised:
                evaluate_main([*args, "--baseline", "wait", "--output", str(output)])
            assert raised.value.code == 2
            message = capsys.readouterr().err
            assert "--output" in message and "checkpoint" in message
            assert output.samefile(member)
            assert hashlib.sha256(member.read_bytes()).hexdigest() == before[member]

    report = folder / "summary.json"
    report.write_text("previous report")
    report.chmod(0o600)
    for policy in ("random", "wait"):
        assert evaluate_main([*args, "--baseline", policy, "--output", str(report)]) == 0
        assert json.loads(report.read_text())["policy"]["baseline"]["name"] == policy
        assert report.stat().st_mode & 0o777 == 0o600
    for file in publications:
        assert evaluate_policy(**dict(run, checkpoint=file), overrides={})["policy"]["checkpoint"]["sha256"] == before[file]


def test_seed_override_boundaries(tmp_path):
    run = make_run(tmp_path, worlds=1, seed=42, episodes=1)
    assert evaluate_policy(**run, overrides={"seed": 2**64 - 1})["seeds"]["evaluation"] == 2**64 - 1
    with pytest.raises(ValueError, match="seed"):
        evaluate_policy(**run, overrides={"seed": 2**64})


def test_cli_reports_compilation_errors_without_traceback(tmp_path, capsys):
    run = make_run(tmp_path, worlds=1, seed=42, episodes=1)
    write(run["config"] / "evaluation.yaml", {"evaluation_worlds": {"world_ids": ["w0"]}})
    args = [item for name, value in run.items() for item in (f"--{name}", str(value))]
    with pytest.raises(SystemExit) as raised:
        evaluate_main(args)
    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert "EVALUATION_WORLD_OVERLAP" in captured.err and "Traceback" not in captured.err
    assert not captured.out
