"""Save/resume through the real runner: an output directory stays resumable and honest."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import read_checkpoint_frontier
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import load_checkpoint_publication
from townlet.training.load_modes import checkpoint_path, select_latest_checkpoint

_SOURCE = Path("configs/test/effects_smoke")
_LEVEL = "L0_effects"


def _pack(tmp_path: Path) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(_SOURCE, pack, ignore=shutil.ignore_patterns(".compiled"))
    return pack


def _run(root: Path, pack: Path, max_episodes: int, *, checkpoints: str | Path = "checkpoints") -> DemoRunner:
    root.mkdir(parents=True, exist_ok=True)
    with DemoRunner(
        config_dir=pack,
        db_path=root / "demo.db",
        checkpoint_dir=root / checkpoints,
        world_roster=WorldRosterDeclaration(("only",)),
        level_name=_LEVEL,
        max_episodes=max_episodes,
    ) as runner:
        runner.run()
    assert (runner.current_episode, runner._terminal_status) == (max_episodes, "completed")
    return runner


def _episodes(metrics: Path) -> list[int]:
    with sqlite3.connect(metrics) as connection:
        return [row[0] for row in connection.execute("select distinct episode_id from episodes order by episode_id")]


def _tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): "<directory>" if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if not path.name.endswith(".lock")
    }


def _resumed_in_place(root: Path, *, episodes: int) -> None:
    """One physical history: the resume continued the root sinks instead of branching a restart."""
    assert _episodes(root / "demo.db") == list(range(episodes))
    assert not (root / "demo.db.output-history" / "generations").exists()


def test_zero_episode_invocation_leaves_the_directory_startable(tmp_path: Path) -> None:
    pack, root = _pack(tmp_path), tmp_path / "run"
    _run(root, pack, 0)
    [checkpoint] = root.rglob("checkpoint_ep*.pt")
    ref, payload = load_checkpoint_publication(checkpoint, source_run_id=None, requested_mode="inference")
    assert ref.next_episode == 0 and payload["checkpoint_boundary"]["save_reason"] == "final"
    assert payload["native_boundary"]["kind"] == "INITIAL"

    _run(root, pack, 2)
    _run(root, pack, 3)

    _resumed_in_place(root, episodes=3)


@pytest.mark.parametrize("fault", ["deleted", "mistyped", "newest_deleted"])
def test_missing_checkpoint_refuses_naming_the_expected_file(tmp_path: Path, fault: str) -> None:
    pack, root = _pack(tmp_path), tmp_path / "run"
    runner = _run(root, pack, 5)
    latest = select_latest_checkpoint(root / "checkpoints", run_id=runner.training_run.run_id)
    assert latest is not None
    checkpoints = "checkpoints"
    if fault == "deleted":
        shutil.rmtree(latest.path.parent)
    elif fault == "mistyped":
        checkpoints = "checkpoint"
    else:
        latest.path.unlink()  # An orphan sidecar is not a publication.
    before = _tree(root)

    with pytest.raises(ValueError, match="new output directory") as refusal:
        _run(root, pack, 6, checkpoints=checkpoints)

    assert str(checkpoint_path(root / checkpoints, run_id=latest.run_id, sequence=latest.sequence)) in str(refusal.value)
    assert _tree(root) == before


def test_another_runs_checkpoint_directory_is_refused_untouched(tmp_path: Path) -> None:
    pack, root, other = _pack(tmp_path), tmp_path / "run", tmp_path / "other"
    runner = _run(root, pack, 5)
    latest = select_latest_checkpoint(root / "checkpoints", run_id=runner.training_run.run_id)
    assert latest is not None
    _run(other, pack, 5)
    before = _tree(tmp_path)

    with pytest.raises(ValueError, match=latest.path.name):
        _run(root, pack, 6, checkpoints=other / "checkpoints")

    assert _tree(tmp_path) == before


def test_cli_refuses_mistyped_store_without_creating_outputs(tmp_path: Path) -> None:
    _check_cli_refusal(tmp_path, log_fault="none")


def test_cli_refuses_blocked_log_without_changing_outputs(tmp_path: Path) -> None:
    _check_cli_refusal(tmp_path, log_fault="directory")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_cli_refuses_unwritable_log_before_a_rewind_cuts_anything(tmp_path: Path) -> None:
    _check_cli_refusal(tmp_path, log_fault="read_only_rewind")


def _check_cli_refusal(tmp_path: Path, *, log_fault: str) -> None:
    pack, root = _pack(tmp_path), tmp_path / "run"
    runner = _run(root, pack, 2)
    log = root / "training.log"
    blocked_log = log_fault != "none"
    if log_fault == "directory":
        log.mkdir()
    else:
        log.write_bytes(b"old log\n")
    if log_fault == "read_only_rewind":
        log.chmod(0o444)
    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps(runner.world_roster.to_dict()))
    shutil.rmtree(pack / ".compiled", ignore_errors=True)
    before = _tree(tmp_path)
    mistyped = root / "mistyped" / "nested"
    frontier = read_checkpoint_frontier(runner.db_path)
    expected = checkpoint_path(mistyped, run_id=runner.training_run.run_id, sequence=frontier.sequence)
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_demo.py",
            "--config",
            str(pack),
            "--level",
            _LEVEL,
            "--episodes",
            "3",
            "--world-roster",
            str(roster),
            "--inference-port",
            "0",
            "--metrics-db",
            str(runner.db_path),
            "--checkpoint-dir",
            str(runner.checkpoint_dir if blocked_log else mistyped),
            *(["--rewind-to-sequence", "1"] if log_fault == "read_only_rewind" else []),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1
    if blocked_log:
        assert str(log) in result.stderr
    else:
        assert "Missing expected checkpoint" in result.stderr
        assert str(expected) in result.stderr
    try:
        assert _tree(tmp_path) == before
    finally:
        if log.is_file():
            log.chmod(0o644)


@pytest.mark.parametrize("part", ["whole", "db_only", "store_only"])
def test_run_halves_move_freely(tmp_path: Path, part: str) -> None:
    pack, home = _pack(tmp_path), tmp_path / "home"
    root, store = home / "run", home / "store"
    _run(root, pack, 5, checkpoints=store)

    if part == "whole":
        new = tmp_path / "moved"
        shutil.move(home, new)
        root, store = new / "run", new / "store"
    elif part == "db_only":
        new = tmp_path / "moved"
        shutil.move(root, new)
        root = new
    else:
        new = tmp_path / "moved"
        shutil.move(store, new)
        store = new

    _run(root, pack, 6, checkpoints=store)
    _resumed_in_place(root, episodes=6)


def test_copied_run_directory_resumes_without_touching_the_original(tmp_path: Path) -> None:
    pack, original, copy = _pack(tmp_path), tmp_path / "run", tmp_path / "elsewhere" / "copy"
    _run(original, pack, 5)
    before = _tree(original)
    copy.parent.mkdir()
    shutil.copytree(original, copy)

    _run(copy, pack, 6)

    _resumed_in_place(copy, episodes=6)
    assert _tree(original) == before
    for path in copy.rglob("*.json"):
        assert str(original) not in path.read_text(), path


def test_description_only_edits_do_not_refuse_resume(tmp_path: Path) -> None:
    pack, root = _pack(tmp_path), tmp_path / "run"
    before = _run(root, pack, 5).compiled

    def edit(name: str, mutate) -> None:
        path = pack / name
        data = yaml.safe_load(path.read_text())
        mutate(data)
        path.write_text(yaml.safe_dump(data, sort_keys=False))

    edit("brain.yaml", lambda data: data["brain"].update(description="reworded brain"))
    edit("experiment.yaml", lambda data: data["experiment"]["metadata"].update(description="reworded experiment"))
    edit(
        "variables.yaml",
        lambda data: next(d for d in data["variables"]["declarations"] if d["id"] == "position").update(description="reworded variable"),
    )

    after = _run(root, pack, 6).compiled

    _resumed_in_place(root, episodes=6)
    assert after.get_level(_LEVEL).brain.description == "reworded brain" != before.get_level(_LEVEL).brain.description
    assert after.resume_hash_for_level(_LEVEL) == before.resume_hash_for_level(_LEVEL)
