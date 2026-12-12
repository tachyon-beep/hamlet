"""What a level's brain cannot bind reaches every record of a run, and gates nothing.

`test/token_sums_only` is a linear row encoder under mean: the compiler stamps it sums only.
`test/token_none_distinct` binds tokens and has no twins: it is stamped with nothing. Each is
trained for one episode and evaluated; the lines must be in the compiled level, the reloaded
artifact, the database, the TensorBoard run text, the checkpoint, the evaluation report and the
evaluation script's stderr, and `[]` (no TensorBoard text) where there are none. The checkpoint's
copy is a record: identity ignores it, and a resume or a transfer recomputes it from the level.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.run_identity import read_training_run, training_event_directory
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import assert_checkpoint_identity, load_checkpoint_publication
from townlet.training.load_modes import select_latest_checkpoint
from townlet.training.transfer import TransferArtifact, transfer_artifact
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

REPO = Path(__file__).resolve().parents[4]
ROSTER = WorldRosterDeclaration(("world-a",))
SUMS_ONLY_LINES = [
    "degraded: a linear row encoder under aggregator mean reads sums: it cannot tell which affordance token holds which value",
    "degraded: a linear row encoder under aggregator mean reads sums: it cannot tell which variable_element token holds which value",
]
PACKS = {
    "sums_only": ("configs/test/token_sums_only", "L0_sums_only", SUMS_ONLY_LINES),
    "distinct": ("configs/test/token_none_distinct", "L0_distinct", []),
}


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _pack(tmp_path: Path, source: str, level: str) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(REPO / source, pack, ignore=shutil.ignore_patterns(".compiled"))
    documents = read_level_documents(pack / "levels" / level)
    documents["curriculum"]["episode"]["time_limit"] = 3
    write_level_documents(pack / "levels" / level, documents)
    return pack


def _train(tmp_path: Path, pack: Path, level: str, *, episodes: int):
    with DemoRunner(pack, tmp_path / "run.db", tmp_path / "models", max_episodes=episodes, level_name=level, world_roster=ROSTER) as runner:
        runner.run()
    run_id = read_training_run(tmp_path / "run.db").run_id
    ref = select_latest_checkpoint(tmp_path / "models", run_id=run_id)
    assert ref is not None and ref.next_episode == episodes
    return run_id, ref


def _system_state(db: Path, key: str) -> str | None:
    with closing(sqlite3.connect(db)) as connection:
        row = connection.execute("SELECT value FROM system_state WHERE key = ?", (key,)).fetchone()
    return None if row is None else row[0]


def _degraded_texts(db: Path, run_id: str) -> list[str]:
    texts = []
    for file in sorted(training_event_directory(db, run_id=run_id).rglob("events.out.tfevents.*")):
        for event in EventFileLoader(str(file)).Load():
            for value in event.summary.value:
                if value.tag == "Training/Degraded/text_summary":
                    texts.append(value.tensor.string_val[0].decode())
    return texts


def _event_tags(db: Path, run_id: str) -> set[str]:
    return {
        value.tag
        for file in training_event_directory(db, run_id=run_id).rglob("events.out.tfevents.*")
        for event in EventFileLoader(str(file)).Load()
        for value in event.summary.value
    }


@pytest.mark.parametrize("name", sorted(PACKS))
def test_the_lines_reach_every_record(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    source, level, lines = PACKS[name]
    pack = _pack(tmp_path, source, level)

    universe = UniverseCompiler().compile(pack, primary_level=level, use_cache=False)
    compiled = universe.get_level(level)
    assert [degradation.line for degradation in compiled.binding_degradations] == lines
    reloaded = CompiledUniverse.from_dict(universe.to_dict()).get_level(level)
    assert [degradation.line for degradation in reloaded.binding_degradations] == lines

    run_id, ref = _train(tmp_path, pack, level, episodes=1)
    assert json.loads(_system_state(tmp_path / "run.db", "binding_degradations")) == lines
    if lines:
        assert _degraded_texts(tmp_path / "run.db", run_id) == ["\n".join(lines)]
    else:
        assert "Training/Effective_Settings/text_summary" in _event_tags(tmp_path / "run.db", run_id)
        assert _degraded_texts(tmp_path / "run.db", run_id) == []
    _ref, checkpoint = load_checkpoint_publication(ref.path, source_run_id=run_id, requested_mode="inference")
    assert checkpoint["binding_degradations"] == lines

    report = evaluate_policy(config=pack, level=level, checkpoint=ref.path, episodes=1, overrides={"episode_cap": 3})
    assert report["degraded"] == lines


def test_the_evaluation_script_prints_the_lines_to_stderr_and_reports_them(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source, level, lines = PACKS["sums_only"]
    pack = _pack(tmp_path, source, level)
    _run_id, ref = _train(tmp_path, pack, level, episodes=1)
    done = subprocess.run(
        [sys.executable, str(REPO / "scripts/evaluate_policy.py"), "--config", str(pack), "--level", level]
        + ["--checkpoint", str(ref.path), "--episodes", "1", "--episode-cap", "3"],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    assert json.loads(done.stdout)["degraded"] == lines
    assert [line for line in done.stderr.splitlines() if line.startswith("degraded: ")] == lines


def test_the_checkpoint_copy_gates_nothing_and_a_resume_recomputes_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source, level, lines = PACKS["sums_only"]
    pack = _pack(tmp_path, source, level)
    run_id, ref = _train(tmp_path, pack, level, episodes=1)
    published = hashlib.sha256(ref.path.read_bytes()).hexdigest()
    _ref, checkpoint = load_checkpoint_publication(ref.path, source_run_id=run_id, requested_mode="inference")
    universe = UniverseCompiler().compile(pack, primary_level=level)
    for replacement in ([], ["degraded: some other line"]):
        edited = copy.copy(checkpoint)
        edited["binding_degradations"] = replacement
        assert assert_checkpoint_identity(edited, universe) is True
    assert hashlib.sha256(ref.path.read_bytes()).hexdigest() == published

    _run_id, resumed = _train(tmp_path, pack, level, episodes=2)
    assert resumed.path != ref.path
    _ref, checkpoint = load_checkpoint_publication(resumed.path, source_run_id=run_id, requested_mode="inference")
    assert checkpoint["binding_degradations"] == lines


def _without_food(pack: Path, level: str) -> None:
    """Deploy BED alone: one affordance token, so the affordance type is no longer read as a sum.
    The pack keeps this level alone, since its other levels deploy FOOD."""
    for other in (pack / "levels").iterdir():
        if other.name != level:
            shutil.rmtree(other)
    level_dir = pack / "levels" / level
    environment = pack / "environment.yaml"
    environment.write_text(environment.read_text().replace("    - name: FOOD\n", ""))
    affordances = level_dir / "affordances.yaml"
    text = affordances.read_text()
    affordances.write_text(text[: text.index("  - name: FOOD")])
    documents = read_level_documents(level_dir)
    documents["curriculum"]["enabled_affordances"].remove("FOOD")
    write_level_documents(level_dir, documents)
    arena = level_dir / "arena.yaml"
    arena.write_text("".join(line for line in arena.read_text().splitlines(keepends=True) if "FOOD:" not in line))


def test_a_transfer_made_checkpoint_carries_the_receiving_levels_lines(tmp_path, monkeypatch):
    """A receiver that takes a donor's weights writes its next checkpoint with its own level's
    lines, not the donor's: the donor deploys one affordance and is stamped for variables only."""
    monkeypatch.chdir(tmp_path)
    source, level, lines = PACKS["sums_only"]
    donor_dir, receiver_dir = tmp_path / "donor", tmp_path / "receiver"
    donor_dir.mkdir()
    receiver_dir.mkdir()
    donor_pack = _pack(donor_dir, source, level)
    _without_food(donor_pack, level)
    donor_run, donor_ref = _train(donor_dir, donor_pack, level, episodes=1)
    _ref, donor_checkpoint = load_checkpoint_publication(donor_ref.path, source_run_id=donor_run, requested_mode="inference")
    assert donor_checkpoint["binding_degradations"] == [line for line in lines if "variable_element" in line]
    artifact = TransferArtifact(
        donor_ref.path,
        source_db=donor_dir / "run.db",
        source_run_id=donor_run,
        source_universe=UniverseCompiler().compile(donor_pack, primary_level=level),
    )
    pack = _pack(receiver_dir, source, level)
    runner = DemoRunner(pack, receiver_dir / "run.db", receiver_dir / "models", max_episodes=1, level_name=level, world_roster=ROSTER)
    runner.run()
    runner._last_native_checkpoint = None
    transfer_artifact(runner.population, artifact, parameter_policy="strict_complete", state_policy="fresh_target")
    runner._capture_native_boundary()
    checkpoint = runner._last_native_checkpoint
    assert checkpoint is not None
    assert checkpoint["binding_degradations"] == lines
