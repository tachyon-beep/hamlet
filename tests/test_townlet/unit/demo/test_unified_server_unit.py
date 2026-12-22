"""Focused tests for UnifiedServer helper methods."""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path

import pytest
import yaml

from townlet.demo.unified_server import UnifiedServer


@pytest.fixture
def minimal_config_dir(tmp_path: Path) -> Path:
    """Use a complete admitted pack with explicit run metadata."""
    config_dir = shutil.copytree("configs/test/episode_lanes", tmp_path / "config_pack", ignore=shutil.ignore_patterns(".compiled"))
    level = config_dir / "levels" / "L0_test"
    level.rename(level.with_name("L1_full_observability"))
    training_yaml = level.with_name("L1_full_observability") / "run.yaml"
    document = yaml.safe_load(training_yaml.read_text())
    document["run"]["envelope"]["output_subdir"] = "Phase 1: Demo"
    training_yaml.write_text(yaml.safe_dump(document, sort_keys=False))
    return config_dir


@pytest.fixture
def unified_server(minimal_config_dir: Path) -> UnifiedServer:
    """Unified server instance pointing at the minimal config pack."""

    return UnifiedServer(
        config_dir=str(minimal_config_dir),
        total_episodes=10,
        checkpoint_dir=str(minimal_config_dir / "checkpoints"),
    )


def test_determine_run_directory_uses_sanitised_output_subdir(unified_server: UnifiedServer):
    run_dir = unified_server._determine_run_directory("2025-11-03_120000")

    assert run_dir == Path("runs") / "Phase_1_Demo" / "2025-11-03_120000"


def test_persist_config_snapshot_is_idempotent(unified_server: UnifiedServer, tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    cache = unified_server.config_dir / ".compiled"
    cache.mkdir(exist_ok=True)
    (cache / "old.msgpack").write_bytes(b"cached")

    unified_server._persist_config_snapshot(run_root)
    snapshot_dir = run_root / "config_snapshot"
    assert not (snapshot_dir / ".compiled").exists()
    snapshot_training = snapshot_dir / "levels" / "L1_full_observability" / "run.yaml"
    assert snapshot_training.exists()

    # Second call should no-op (directory already exists)
    snapshot_mtime = snapshot_training.stat().st_mtime
    unified_server._persist_config_snapshot(run_root)
    assert snapshot_training.stat().st_mtime == snapshot_mtime


def test_resume_with_changed_envelope_preserves_both_configurations(unified_server: UnifiedServer, tmp_path: Path):
    root = tmp_path / "run"
    root.mkdir()
    unified_server._persist_config_snapshot(root)
    path = unified_server.run_config_path
    relative = path.relative_to(unified_server.config_dir)
    original = path.read_text()
    data = yaml.safe_load(original)
    data["run"]["envelope"]["checkpoint_interval"] = 17
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    resumed = UnifiedServer(str(unified_server.config_dir), 20, str(root / "checkpoints"))
    resumed._persist_config_snapshot(root)
    assert (root / "config_snapshot" / relative).read_text() == original
    digest = resumed.resolved_launch.compiled.metadata.config_hash
    assert (root / f"config_snapshot-{digest}" / relative).read_text() == path.read_text()


def test_snapshot_copy_error_stops_preflight_without_a_partial_snapshot(unified_server: UnifiedServer, tmp_path: Path, monkeypatch):
    root = tmp_path / "run"
    unified_server.metrics_db = root / "metrics.db"

    def fail_copy(*args, **kwargs):
        raise OSError("snapshot copy failed")

    monkeypatch.setattr(shutil, "copy2", fail_copy)
    with pytest.raises(OSError, match="snapshot copy failed"):
        unified_server._preflight_training_outputs()
    assert not list(root.glob("*snapshot*"))
    assert not (root / "training.log").exists()
    assert not unified_server.metrics_db.exists()


def test_snapshot_refuses_a_pack_changed_after_launch_resolution(unified_server: UnifiedServer, tmp_path: Path):
    root = tmp_path / "run"
    root.mkdir()
    path = unified_server.run_config_path
    data = yaml.safe_load(path.read_text())
    data["run"]["identity"]["seed"] += 1
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(ValueError, match="snapshot"):
        unified_server._persist_config_snapshot(root)
    assert not (root / "config_snapshot").exists()


def test_setup_file_logging_opens_the_log_when_preflight_was_skipped(
    unified_server: UnifiedServer, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """A judged reopen that repairs an interrupted publication reaches admission without preflight."""
    run_dir = tmp_path / "runs" / "L1"
    run_dir.mkdir(parents=True)

    unified_server._setup_file_logging(run_dir)
    log_path = run_dir / "training.log"

    with caplog.at_level(logging.INFO):
        logging.getLogger().info("hello-without-preflight")

    unified_server.stop()

    assert "hello-without-preflight" in log_path.read_text()


def test_setup_file_logging_attaches_handler(unified_server: UnifiedServer, tmp_path: Path, caplog: pytest.LogCaptureFixture):
    run_dir = tmp_path / "runs" / "L1"
    run_dir.mkdir(parents=True)

    log_path = run_dir / "training.log"
    unified_server._open_training_log(log_path)  # preflight holds the append handle before admission
    unified_server._setup_file_logging(run_dir)

    with caplog.at_level(logging.INFO):
        logging.getLogger().info("hello-from-test")

    unified_server.stop()  # ensures handler is removed

    assert log_path.exists()
    assert "hello-from-test" in log_path.read_text()


def test_preflight_creates_a_fresh_run_directory(unified_server: UnifiedServer, tmp_path: Path, caplog: pytest.LogCaptureFixture):
    """A first launch names a timestamped run directory that does not exist yet; preflight must not crash on it."""
    run_dir = tmp_path / "runs" / "L0_0_minimal" / "2026-12-07_000000"
    unified_server.metrics_db = run_dir / "metrics.db"

    unified_server._preflight_training_outputs()
    unified_server._setup_file_logging(run_dir)
    with caplog.at_level(logging.INFO):
        logging.getLogger().info("hello-fresh-run")
    unified_server.stop()

    assert "hello-fresh-run" in (run_dir / "training.log").read_text()


def test_training_stops_before_the_viewer(unified_server: UnifiedServer) -> None:
    """A spectator can hear that training ended only while the viewer still serves."""
    stopped: list[str] = []
    asked = threading.Event()

    def work() -> None:
        assert asked.wait(10)
        stopped.append("training")

    class Runner:
        should_shutdown = property(None, lambda self, value: asked.set())

    class Session:
        process = None

        def close(self) -> None:
            stopped.append("viewer")

    unified_server.runner = Runner()  # type: ignore[assignment]
    unified_server.inference_session = Session()  # type: ignore[assignment]
    unified_server.training_thread = threading.Thread(target=work)
    unified_server.training_thread.start()
    unified_server.stop()
    assert stopped == ["training", "viewer"]
