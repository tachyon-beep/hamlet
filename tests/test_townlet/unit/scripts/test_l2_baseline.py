"""Unit tests for scripts/l2_baseline.py pure functions.

Only the pure functions are tested here — pack seed rewriting and IQM. Training,
greedy eval and curve extraction are exercised operationally (they need real GPU
runs).
"""

import csv
import importlib.util
import json
import sqlite3
from argparse import Namespace
from contextlib import closing
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[4] / "scripts" / "l2_baseline.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("l2_baseline", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def baseline():
    return _load_module()


def _make_pack(root: Path, seed: int = 42) -> Path:
    pack = root / "pack"
    level_dir = pack / "levels" / "L2_partial_observability"
    level_dir.mkdir(parents=True)
    (pack / "stratum.yaml").write_text("substrate:\n  type: grid\n")
    (level_dir / "run.yaml").write_text(
        "run:\n"
        "  identity:\n"
        f"    seed: {seed}\n"
        "    worlds: 8\n"
        "    episodes: 100\n"
        "  envelope:\n"
        "    checkpoint_interval: 10\n"
        "    recording: null\n"
        "    output_subdir: L2_partial_observability\n"
    )
    return pack


class TestRewriteSeed:
    def test_rewrite_changes_exactly_the_seed_line(self, baseline, tmp_path):
        src = _make_pack(tmp_path, seed=42)
        dst = tmp_path / "copy"
        diff = baseline.rewrite_seed(src, dst, seed=123)

        # The copy exists and carries the new seed; nothing else moved.
        new_text = (dst / "levels" / "L2_partial_observability" / "run.yaml").read_text()
        assert "    seed: 123\n" in new_text
        assert "seed: 42" not in new_text
        removed = [ln for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]
        added = [ln for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        assert removed == ["-    seed: 42"]
        assert added == ["+    seed: 123"]
        # The untouched sibling file is byte-identical.
        assert (dst / "stratum.yaml").read_text() == (src / "stratum.yaml").read_text()

    def test_zero_or_multiple_seed_lines_refuse(self, baseline, tmp_path):
        src = _make_pack(tmp_path, seed=42)
        cfg = src / "levels" / "L2_partial_observability" / "run.yaml"
        cfg.write_text(cfg.read_text() + "    seed: 7\n")  # a second seed line
        with pytest.raises(ValueError, match="exactly one"):
            baseline.rewrite_seed(src, tmp_path / "copy2", seed=123)

        cfg.write_text("run:\n  identity:\n    worlds: 8\n")  # no seed line
        with pytest.raises(ValueError, match="exactly one"):
            baseline.rewrite_seed(src, tmp_path / "copy3", seed=123)


class TestIQM:
    def test_iqm_drops_tails(self, baseline):
        assert baseline.iqm([0, 0, 10, 10, 10, 10, 100, 100]) == 10.0

    def test_iqm_small_n_falls_back_to_mean(self, baseline):
        # n < 4 cannot shed a quartile each side; documented fallback is the mean.
        assert baseline.iqm([1.0, 2.0, 3.0]) == 2.0

    def test_iqm_empty_refuses(self, baseline):
        with pytest.raises(ValueError):
            baseline.iqm([])


def _write_survival_event(writer, tag: str, value: int, step: int) -> None:
    from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
    from tensorboard.compat.proto.tensor_pb2 import TensorProto
    from tensorboard.compat.proto.types_pb2 import DT_INT64

    sample = Summary.Value(
        tag=tag,
        tensor=TensorProto(dtype=DT_INT64, int64_val=[value]),
        metadata=SummaryMetadata(plugin_data=SummaryMetadata.PluginData(plugin_name="scalars")),
    )
    writer._get_file_writer().add_summary(Summary(value=[sample]), step)


def _write_accounting_run(
    run_dir: Path, *, duplicate: bool, wrong_survival: bool, old_columns: bool, lane_steps: tuple[int, int] = (2, 5), episode_count: int = 2
) -> None:
    """Persist real SQL and event files; the exporter consumes both boundaries."""
    from torch.utils.tensorboard import SummaryWriter

    from tests.test_townlet.helpers.reporting_run import REPORTING_ROSTER
    from tests.test_townlet.helpers.run_declaration import declare_training_run
    from townlet.demo.database import DemoDatabase
    from townlet.demo.run_identity import training_event_directory

    survival, batch = lane_steps
    run_dir.mkdir()
    selected = declare_training_run(run_dir / "demo.db", world_roster=REPORTING_ROSTER)
    if old_columns:
        connection = sqlite3.connect(run_dir / "demo.db")
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("CREATE TABLE episodes (episode_id INTEGER, survival_time INTEGER, epsilon REAL, intrinsic_weight REAL)")
            connection.execute("INSERT INTO episodes VALUES (0, 2, 0.0, 0.0)")
            connection.commit()
        finally:
            connection.close()
    else:
        with DemoDatabase(run_dir / "demo.db") as database:
            for episode in range(episode_count):
                database.insert_episode(
                    episode_id=episode,
                    timestamp=1.0,
                    survival_time=survival,
                    batch_episode_steps=batch,
                    live_agent_transitions=survival + batch,
                    terminal_id="test_terminal",
                    terminal_outcome="failure",
                    completion_reason="authored_terminal",
                    total_reward=0.0,
                    extrinsic_reward=0.0,
                    intrinsic_reward=0.0,
                    shaping_reward=0.0,
                    composition_reward=0.0,
                    intrinsic_weight=0.0,
                    curriculum_stage=0,
                    epsilon=0.0,
                    observation_schema_hash="accounting-test",
                )
    writer = SummaryWriter(str(training_event_directory(run_dir / "demo.db", run_id=selected.run_id)), filename_suffix=".seg00000")
    try:
        for episode in range(episode_count):
            _write_survival_event(writer, "agent_0/Episode/Survival_Time", survival + int(wrong_survival), episode)
            _write_survival_event(writer, "agent_1/Episode/Survival_Time", batch, episode)
        if duplicate:
            _write_survival_event(writer, "agent_0/Episode/Survival_Time", survival, 0)
    finally:
        writer.close()


class TestEpisodeAccountingCurves:
    def test_lane_batch_and_live_units_are_distinct(self, baseline, tmp_path):
        run_dir = tmp_path / "run"
        _write_accounting_run(run_dir, duplicate=False, wrong_survival=False, old_columns=False)
        baseline.cmd_curves(Namespace(run_dir=str(run_dir)))
        with (run_dir / "curves.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert [row["survival_steps_agent0"] for row in rows] == ["2", "2"]
        assert [row["batch_episode_steps"] for row in rows] == ["5", "5"]
        assert [row["live_agent_transitions"] for row in rows] == ["7", "7"]
        assert [row["total_live_agent_transitions_cumulative"] for row in rows] == ["7", "14"]

    @pytest.mark.parametrize("survival", [16_777_217, 2**53 + 1])
    def test_curves_preserve_exact_survival_counts(self, baseline, tmp_path, survival):
        run_dir = tmp_path / "run"
        batch = survival + 2
        _write_accounting_run(run_dir, duplicate=False, wrong_survival=False, old_columns=False, lane_steps=(survival, batch))
        baseline.cmd_curves(Namespace(run_dir=str(run_dir)))
        with (run_dir / "curves.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert [row["survival_steps_agent0"] for row in rows] == [str(survival)] * 2
        assert [row["batch_episode_steps"] for row in rows] == [str(batch)] * 2
        assert [row["live_agent_transitions"] for row in rows] == [str(survival + batch)] * 2

    @pytest.mark.parametrize("source", ["summary", "second_lane", "missing_reason", "invalid_receipt"])
    def test_retired_ending_is_refused_on_export_and_committed_resume(self, baseline, tmp_path, source):
        from townlet.demo.database import OWNED_BATCH_PREFIX, inspect_training_database, read_metrics_identity
        from townlet.demo.run_identity import read_training_run

        run_dir = tmp_path / "run"
        _write_accounting_run(run_dir, duplicate=False, wrong_survival=False, old_columns=False)
        db = run_dir / "demo.db"
        with closing(sqlite3.connect(db)) as connection:
            if source == "summary":
                connection.execute(
                    "UPDATE episodes SET completion_reason=?, terminal_id=NULL, terminal_outcome=NULL WHERE episode_id=1", ("checkpoint",)
                )
            else:
                lanes = [{"completion_reason": "authored_terminal"}, {"completion_reason": "checkpoint"}]
                if source == "missing_reason":
                    lanes[1].clear()
                encoded = json.dumps({"batch_episode": 1, "lanes": lanes})
                if source == "invalid_receipt":
                    encoded = "{"
                connection.execute("INSERT INTO system_state (key, value) VALUES (?, ?)", (f"{OWNED_BATCH_PREFIX}1", encoded))
            connection.commit()
        original = db.read_bytes()
        with pytest.raises(ValueError, match="completion reason"):
            baseline.cmd_curves(Namespace(run_dir=str(run_dir)))
        assert not (run_dir / "curves.csv").exists()
        run_id = read_training_run(db).run_id
        identity = read_metrics_identity(db)
        with pytest.raises(ValueError, match="completion reason"):
            inspect_training_database(db, metrics_identity=identity, run_id=run_id, next_episode=2)
        # Recovery discards the uncommitted suffix, even when it is malformed.
        assert inspect_training_database(db, metrics_identity=identity, run_id=run_id, next_episode=1).has_tail
        assert db.read_bytes() == original

    @pytest.mark.parametrize("control", ["duplicate", "wrong_survival", "old_columns", "missing_events"])
    def test_incompatible_or_inconsistent_accounting_refuses_without_input_changes(self, baseline, tmp_path, control):
        run_dir = tmp_path / "run"
        _write_accounting_run(
            run_dir, duplicate=control == "duplicate", wrong_survival=control == "wrong_survival", old_columns=control == "old_columns"
        )
        if control == "missing_events":
            for path in (run_dir / "tensorboard").rglob("events.out.tfevents.*"):
                path.unlink()
        inputs = {path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
        with pytest.raises((ValueError, sqlite3.OperationalError)):
            baseline.cmd_curves(Namespace(run_dir=str(run_dir)))
        assert all(path.read_bytes() == value for path, value in inputs.items())
        assert not (run_dir / "demo.db-wal").exists()
        assert not (run_dir / "demo.db-shm").exists()
