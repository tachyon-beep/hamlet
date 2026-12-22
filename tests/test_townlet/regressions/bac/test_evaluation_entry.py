"""T32: a current declared evaluator for every brain family, reporting every world (S1)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, terminal_pay_terms, write_level_documents
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.policy_evaluation import EVALUATION_SCHEMA, QUALIFICATION, evaluate_policy
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.environment.viewer_world import ViewerWorld
from townlet.training.load_modes import select_latest_checkpoint
from townlet.universe.compiler import UniverseCompiler

REPO = Path(__file__).resolve().parents[4]
PACKS = REPO / "configs/test/bac_remediation"
LEVEL = "L0_0_minimal"
FAMILIES = ("feedforward", "dueling", "token_set", "recurrent")
ROSTER = WorldRosterDeclaration(("w0", "w1"))
CAP = 40
OVERRIDES = {"episode_cap": CAP, "seed": 99, "reward_metric": "extrinsic"}


def _trained(tmp_path: Path, family: str):
    pack = tmp_path / "pack"
    shutil.copytree(PACKS / family, pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / LEVEL
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 2
    config["level"]["episode"]["time_limit"] = 3
    config["evaluation"].update(seed=137, epsilon=0.0, reward_metric="total", policy_mode="greedy_eval")
    write_level_documents(level_dir, config)
    with DemoRunner(pack, tmp_path / "run.db", tmp_path / "models", max_episodes=1, level_name=LEVEL) as runner:
        runner.run()
    run_id = read_training_run(tmp_path / "run.db").run_id
    ref = select_latest_checkpoint(tmp_path / "models", run_id=run_id)
    assert ref is not None and ref.next_episode == 1
    return pack, ref


def _cli(*args: str) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run(
        [sys.executable, str(REPO / "scripts/evaluate_policy.py"), *args], capture_output=True, text=True, env=env, timeout=900
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout)


@pytest.mark.parametrize("family", FAMILIES)
def test_current_evaluator_all_families(tmp_path, monkeypatch, family):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack, ref = _trained(tmp_path, family)
    flags = [f"--{name.replace('_', '-')}={value}" for name, value in OVERRIDES.items()]
    report = _cli("--config", str(pack), "--level", LEVEL, "--checkpoint", str(ref.path), "--episodes", "2", *flags)
    compiled = UniverseCompiler().compile(pack)
    selected = compiled.get_level(LEVEL)
    assert report["schema"] == EVALUATION_SCHEMA and report["qualification"] == QUALIFICATION
    assert report["evaluation_hash"] == selected.evaluation_hash
    assert len(report["evaluation_identity"]) == 64
    policy = report["policy"]
    assert policy["identity"] == compiled.resume_hash_for_level(LEVEL) and policy["mode"] == "greedy_eval"
    brain = compiled.get_level(LEVEL).brain
    assert (policy["encoder"], policy["memory"], policy["head"]) == (brain.encoder.type, brain.memory.type, brain.head.type)
    assert policy["checkpoint"]["sequence"] == ref.sequence and policy["checkpoint"]["next_episode"] == ref.next_episode
    assert len(policy["checkpoint"]["sha256"]) == 64
    assert report["run"]["source_run_id"] == ref.run_id and report["run"]["training_world_ids"] == list(ROSTER.world_ids)
    assert report["run"]["world_ids"] == ["eval0", "eval1"]
    assert report["seeds"] == {"evaluation": 99, "training": selected.run.identity.seed}
    assert report["episode_cap"] == CAP and report["epsilon"] == 0.0 and report["overrides"] == OVERRIDES

    worlds = report["worlds"]
    assert [(w["episode"], w["world_id"]) for w in worlds] == [(1, "eval0"), (1, "eval1"), (2, "eval0"), (2, "eval1")]
    assert report["summary"]["samples"] == 4
    assert report["summary"]["mean_live_transitions"] == sum(w["live_transitions"] for w in worlds) / 4
    for world in worlds:
        # Each world is its own sample: own survival, own end, own reward components.
        assert 1 <= world["live_transitions"] <= CAP
        if world["completion_reason"] == "cap":
            assert world["live_transitions"] == CAP
            assert world["terminal_id"] is None and "success" not in world
        else:
            assert world["completion_reason"] == "authored_terminal"
            assert world["terminal_id"] == world["events"][-1]["terminal_id"]
            assert "terminal_outcome" not in world
        assert {"extrinsic", "intrinsic", "shaping", "adjustment", "composition"} <= set(world["reward_components"])
        assert world["metric_reward"] == pytest.approx(world["reward_components"]["extrinsic"])
    # One reset per episode advances each world's own episode cursor once.
    first, second = [w["world_episode_seq"] for w in worlds[:2]], [w["world_episode_seq"] for w in worlds[2:]]
    assert first == [1, 1] and second == [2, 2]

    if family == "feedforward":
        # A done bit without an authored winner must never be scored as a failure or a cap.
        original = ViewerWorld.step_viewer_episode

        def missing_winner(env, actions):
            obs, rewards, dones, info = original(env, actions)
            if env.step_counts.max() == 1:
                dones = dones.clone()
                dones[0] = True
            return obs, rewards, dones, info

        monkeypatch.setattr(ViewerWorld, "step_viewer_episode", missing_winner)
        with pytest.raises(ValueError, match="valid terminal id"):
            evaluate_policy(config=pack, level=LEVEL, checkpoint=ref.path, episodes=1, overrides=OVERRIDES)

    if family == "recurrent":
        # In-process entry, same declared view and CPU: hidden state resets once per episode, so results repeat exactly.
        again = evaluate_policy(config=pack, level=LEVEL, checkpoint=ref.path, episodes=2, overrides=OVERRIDES)
        assert again["worlds"] == worlds and again["policy"] == policy and again["seeds"] == report["seeds"]
        assert again["evaluation_identity"] == report["evaluation_identity"]
        evaluation = pack / "levels" / LEVEL / "evaluation.yaml"
        document = yaml.safe_load(evaluation.read_text())
        document["evaluation"]["epsilon"] = 0.25
        evaluation.write_text(yaml.safe_dump(document))
        changed = evaluate_policy(config=pack, level=LEVEL, checkpoint=ref.path, episodes=1, overrides=OVERRIDES)
        assert changed["policy"] == policy  # Evaluation changes do not gate the checkpoint.
        assert changed["evaluation_hash"] != report["evaluation_hash"]
        assert changed["evaluation_identity"] != report["evaluation_identity"]
        assert changed["epsilon"] == 0.25


def test_evaluation_keeps_the_first_terminal_per_world_and_scores_caps(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = shutil.copytree(REPO / "configs/test/terminal_goal", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    level = "L0_goal"
    shutil.copy(REPO / "docs/config-schemas/examples/terminal_goal/measures.yaml", pack)
    path = pack / "levels" / level / "run.yaml"
    run = yaml.safe_load(path.read_text())
    run["run"]["identity"]["worlds"] = 2
    path.write_text(yaml.safe_dump(run, sort_keys=False))
    with DemoRunner(pack, tmp_path / "run.db", tmp_path / "models", max_episodes=1, level_name=level) as runner:
        runner.run()
    ref = select_latest_checkpoint(tmp_path / "models", run_id=read_training_run(tmp_path / "run.db").run_id)
    assert ref is not None

    original_step = ViewerWorld.step_viewer_episode

    def play(env, actions):
        return original_step(env, actions.new_tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]]))

    monkeypatch.setattr(ViewerWorld, "step_viewer_episode", play)
    for cap, second, expected_rate in [
        (4, (4, "authored_terminal", "out_of_fuel", 0.0), 0.5),
        (3, (3, "cap", None, 0.0), 0.5),
        (2, (2, "cap", None, 0.0), 0.0),
    ]:
        report = evaluate_policy(config=pack, level=level, checkpoint=ref.path, episodes=2, overrides={"episode_cap": cap})
        rows = [
            (row["live_transitions"], row["completion_reason"], row["terminal_id"], row["measures"]["goal_rate"])
            for row in report["worlds"]
        ]
        first = (3, "authored_terminal", "goal", 1.0) if cap >= 3 else second
        assert rows == [first, second] * 2
        assert all(episode["measures"]["goal_rate"]["value"] == expected_rate for episode in report["episode_measures"])
        assert "success_rate" not in report["summary"] and "failure_rate" not in report["summary"]
        if cap == 4:
            assert report["worlds"][0]["total_reward"] == pytest.approx(1.23)


def test_report_breaks_reward_down_by_drive_term(tmp_path, monkeypatch):
    """Per-term values come from the program's own per-step contributions and sum to the reported components."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    source = tmp_path / "source"
    shutil.copytree(PACKS / "feedforward", source, ignore=shutil.ignore_patterns(".compiled"))
    drive_path = source / "levels" / LEVEL / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    # Two constant terms with distinct values: a mislabelled or swapped term cannot pass.
    drive["drive"]["extrinsic"] = [
        {"weight": "1.0", "eligibility": "continuing", "id": "quarter", "kind": "step", "when": "true", "value": "0.25"},
        {"weight": "1.0", "eligibility": "continuing", "id": "half", "kind": "step", "when": "true", "value": "0.5"},
        *terminal_pay_terms(source / "levels" / LEVEL),
    ]
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    pack = tmp_path / "pack"
    shutil.copytree(source, pack)
    level_dir = pack / "levels" / LEVEL
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 2
    config["level"]["episode"]["time_limit"] = 3
    config["evaluation"].update(seed=137, epsilon=0.0, reward_metric="total", policy_mode="greedy_eval")
    write_level_documents(level_dir, config)
    with DemoRunner(pack, tmp_path / "run.db", tmp_path / "models", max_episodes=1, level_name=LEVEL) as runner:
        runner.run()
    ref = select_latest_checkpoint(tmp_path / "models", run_id=read_training_run(tmp_path / "run.db").run_id)
    assert ref is not None
    report = evaluate_policy(config=pack, level=LEVEL, checkpoint=ref.path, episodes=1, overrides=OVERRIDES)
    assert report["schema"] == EVALUATION_SCHEMA
    program = UniverseCompiler().compile(pack).get_level(LEVEL).reward_program
    for world in report["worlds"]:
        terms, components = world["reward_terms"], world["reward_components"]
        assert set(terms) == {"extrinsic", "shaping", "intrinsic"}
        lethal = [term["id"] for term in terminal_pay_terms(source / "levels" / LEVEL)]
        assert list(terms["extrinsic"]) == ["quarter", "half", *lethal]
        assert all(terms["extrinsic"][term_id] == 0.0 for term_id in lethal)
        assert list(terms["shaping"]) == [term.id for term in program.terms if term.ledger == "shaping"]
        assert terms["extrinsic"]["quarter"] > 0 and terms["extrinsic"]["half"] == 2 * terms["extrinsic"]["quarter"]
        # Each ledger's terms sum to its reported component within float32 rounding of the per-step sums.
        tolerance = 1e-6 * max(1, world["live_transitions"])
        assert sum(terms["extrinsic"].values()) == pytest.approx(components["extrinsic"], abs=tolerance)
        assert sum(terms["shaping"].values()) == pytest.approx(components["shaping"], abs=tolerance)
        assert terms["intrinsic"] == components["intrinsic"]
        parts = sum(terms["extrinsic"].values()) + sum(terms["shaping"].values()) + terms["intrinsic"] + components["composition"]
        assert parts == pytest.approx(world["total_reward"], abs=tolerance)


@pytest.mark.parametrize("initialization", ["fresh", "source_snapshot"])
def test_held_out_width_can_exceed_shared_source_width(tmp_path, monkeypatch, initialization):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack, ref = _trained(tmp_path, "feedforward")
    ids = ["river", "field", "hill", "wood", "oak"]
    (pack / "evaluation.yaml").write_text(yaml.safe_dump({"evaluation_worlds": {"world_ids": ids}}))
    overrides = {"episode_cap": 3, "curiosity_initialization": initialization, "curiosity_update_policy": "local_learning"}
    run = dict(config=pack, level=LEVEL, checkpoint=ref.path, episodes=3, overrides=overrides)
    report = evaluate_policy(**run, baseline="random")
    assert report["run"]["world_ids"] == ids
    assert report["curiosity"]["curiosity_scope"] == "shared"
    assert report["curiosity"]["curiosity_initialization"] == initialization
    assert report["curiosity"]["curiosity_effective_update"] == "local_learning"
    assert report["worlds"] == evaluate_policy(**run, baseline="random")["worlds"]
