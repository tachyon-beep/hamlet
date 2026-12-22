"""Offline reads preserve the complete retained SQLite artifact family."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import pytest

from tests.test_townlet.helpers.accounting import read_accounting_rows
from tests.test_townlet.unit.demo.test_episode_database_schema import _make_closed_supported_database
from tests.test_townlet.unit.scripts.test_l2_baseline import _write_accounting_run, _write_duration_event
from townlet.training.tensorboard_segments import event_segment_suffix


def _family(path: Path) -> dict[str, tuple[bytes, int, int, int, int, int] | None]:
    result = {}
    for suffix in ("", "-wal", "-shm", "-journal"):
        member = Path(str(path) + suffix)
        if not member.exists():
            result[suffix] = None
            continue
        metadata = member.stat()
        result[suffix] = (
            member.read_bytes(),
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
        )
    return result


@pytest.fixture(params=["reader", "baseline", "token_regression"])
def consume(request):
    if request.param == "reader":
        return read_accounting_rows
    script = Path(__file__).parents[4] / "scripts" / f"l2_{request.param}.py"
    spec = importlib.util.spec_from_file_location(f"custody_{request.param}", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return lambda run_dir: module.cmd_curves(Namespace(run_dir=str(run_dir)))


def _prepare(run_dir: Path, control: str) -> None:
    if control in {"absent", "empty", "malformed_current"}:
        from tests.test_townlet.helpers.reporting_run import REPORTING_ROSTER
        from tests.test_townlet.helpers.run_declaration import declare_training_run

        declare_training_run(run_dir / "demo.db", world_roster=REPORTING_ROSTER)
    if control in {"absent", "empty"}:
        if control == "empty":
            (run_dir / "demo.db").touch()
    elif control == "malformed_current":
        _make_closed_supported_database(run_dir / "demo.db", changed_table="episodes", defect="nullable")
    else:
        _write_accounting_run(
            run_dir,
            duplicate=False,
            wrong_duration=control == "late_tb_failure",
            old_columns=control == "legacy",
        )
    if control.startswith("zero_"):
        Path(str(run_dir / "demo.db") + "-" + control.removeprefix("zero_")).touch()
    if control == "accepted":
        from tests.test_townlet.helpers.reporting_run import publish_reporting_boundary

        publish_reporting_boundary(run_dir, ((2, 5), (2, 5)))
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": 14}))


@pytest.mark.parametrize(
    "control", ["legacy", "malformed_current", "late_tb_failure", "zero_wal", "zero_shm", "zero_journal", "absent", "empty"]
)
def test_refusal_preserves_family_and_never_opens_original_with_sqlite(consume, tmp_path: Path, control: str) -> None:
    run_dir = tmp_path / "run"
    _prepare(run_dir, control)
    database = run_dir / "demo.db"
    before = _family(database)
    real_connect = sqlite3.connect
    original_opens = []
    connections = []

    def observe_connect(target, *args, **kwargs):
        target_path = unquote(urlsplit(str(target)).path) if str(target).startswith("file:") else str(target)
        if Path(target_path).absolute() == database.absolute():
            original_opens.append(str(target))
        connection = real_connect(target, *args, **kwargs)
        connections.append(connection)
        return connection

    with patch("sqlite3.connect", side_effect=observe_connect):
        with pytest.raises((ValueError, FileNotFoundError, sqlite3.DatabaseError)):
            consume(run_dir)
    assert _family(database) == before
    assert original_opens == []
    assert not (run_dir / "curves.csv").exists()
    assert not (run_dir / "transitions.csv").exists()
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_accepted_closed_current_wal_read_preserves_family_and_uses_private_connections(consume, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _prepare(run_dir, "accepted")
    database = run_dir / "demo.db"
    before = _family(database)
    assert before[""] is not None
    assert before[""][0][18:20] == b"\x02\x02"  # Closed file still carries WAL journal mode.
    assert all(before[suffix] is None for suffix in ("-wal", "-shm", "-journal"))
    real_connect = sqlite3.connect
    opened_paths = []
    connections = []

    def observe_connect(target, *args, **kwargs):
        target_path = unquote(urlsplit(str(target)).path) if str(target).startswith("file:") else str(target)
        opened_paths.append(Path(target_path).absolute())
        connection = real_connect(target, *args, **kwargs)
        connections.append(connection)
        return connection

    with patch("sqlite3.connect", side_effect=observe_connect):
        rows = consume(run_dir)
    assert _family(database) == before
    assert opened_paths and database.absolute() not in opened_paths
    if rows is not None:
        assert [(row.live_transitions_agent0, row.batch_episode_steps, row.live_agent_transitions) for row in rows] == [(2, 5, 7)] * 2
    else:
        assert (run_dir / "curves.csv").is_file()
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_reader_uses_only_the_selected_runs_tensorboard_events(tmp_path: Path) -> None:
    from torch.utils.tensorboard import SummaryWriter

    from tests.test_townlet.helpers.reporting_run import REPORTING_ROSTER
    from tests.test_townlet.helpers.run_declaration import declare_training_run
    from townlet.demo.run_identity import training_event_directory

    run_dir = tmp_path / "run"
    _write_accounting_run(run_dir, duplicate=False, wrong_duration=False, old_columns=False)
    foreign = declare_training_run(tmp_path / "other" / "demo.db", world_roster=REPORTING_ROSTER)
    with SummaryWriter(
        str(training_event_directory(run_dir / "demo.db", run_id=foreign.run_id)), filename_suffix=event_segment_suffix(0)
    ) as writer:
        _write_duration_event(writer, "agent_0/Episode/Live_Transitions", 900, 0)
    assert [row.live_agent_transitions for row in read_accounting_rows(run_dir)] == [7, 7]


def test_reader_refuses_unsuffixed_event_file_by_name(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_accounting_run(run_dir, duplicate=False, wrong_duration=False, old_columns=False)
    (event_file,) = run_dir.rglob("events.out.tfevents.*")
    legacy = event_file.with_name(event_file.name.removesuffix(event_segment_suffix(0)))
    event_file.rename(legacy)
    with pytest.raises(ValueError, match=rf"checkpoint segment: .*{legacy.name}"):
        read_accounting_rows(run_dir)


def test_snapshot_requires_explicit_exclusive_custody_before_sqlite(tmp_path: Path) -> None:
    from townlet.demo.database import read_existing_demo_snapshot

    database = tmp_path / "absent.db"
    with patch("sqlite3.connect") as connect:
        with pytest.raises(ValueError, match="Exclusive"):
            with read_existing_demo_snapshot(database, exclusive_custody=False):
                pytest.fail("Snapshot admitted without custody")
    connect.assert_not_called()
    assert not database.exists()


def test_external_family_change_during_real_event_read_refuses_before_export(consume, tmp_path: Path) -> None:
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader

    run_dir = tmp_path / "run"
    _prepare(run_dir, "accepted")
    database = run_dir / "demo.db"
    before = _family(database)
    original_load = RawEventFileLoader.Load
    journal = Path(str(database) + "-journal")

    def load_then_external_change(loader):
        yield from original_load(loader)
        journal.write_bytes(b"external owner changed custody")

    with patch.object(RawEventFileLoader, "Load", load_then_external_change):
        with pytest.raises(ValueError, match="family changed"):
            consume(run_dir)
    after = _family(database)
    assert after[""] == before[""]
    assert after["-wal"] == before["-wal"]
    assert after["-shm"] == before["-shm"]
    assert journal.read_bytes() == b"external owner changed custody"
    assert not (run_dir / "curves.csv").exists()
    assert not (run_dir / "transitions.csv").exists()


@pytest.mark.parametrize(
    ("control", "diagnostic"),
    [
        ("legacy", "canonical"),
        ("collision", "canonical"),
        ("plugin", "canonical"),
        ("dtype", "int64"),
        ("rank", "rank-zero"),
        ("unknown_rank", "rank-zero"),
        ("empty", "int64"),
        ("multiple", "int64"),
        ("zero", "positive"),
        ("negative", "positive"),
        ("duplicate", "Duplicate"),
        ("missing", "Missing or extra"),
        ("extra", "Missing or extra"),
        ("precision_mismatch", "disagreement"),
    ],
)
def test_reader_and_exporters_refuse_invalid_duration_streams(consume, tmp_path: Path, control: str, diagnostic: str) -> None:
    from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
    from tensorboard.compat.proto.tensor_pb2 import TensorProto
    from tensorboard.compat.proto.tensor_shape_pb2 import TensorShapeProto
    from tensorboard.compat.proto.types_pb2 import DT_DOUBLE, DT_INT64
    from torch.utils.tensorboard import SummaryWriter

    from townlet.demo.run_identity import read_training_run, training_event_directory

    run_dir = tmp_path / "run"
    db = run_dir / "demo.db"
    duration, batch = 2**53 + 1, 2**53 + 3
    _write_accounting_run(run_dir, duplicate=False, wrong_duration=False, old_columns=False, lane_steps=(duration, batch))
    event_dir = training_event_directory(db, run_id=read_training_run(db).run_id)
    for path in event_dir.glob("events.out.tfevents.*"):
        path.unlink()
    tag = "agent_0/Episode/Live_Transitions"
    dtype = DT_DOUBLE if control == "dtype" else DT_INT64
    shape = TensorShapeProto(unknown_rank=control == "unknown_rank")
    if control == "rank":
        shape.dim.add(size=1)
    values = {"empty": [], "multiple": [duration, duration], "zero": [0], "negative": [-1], "precision_mismatch": [duration + 1]}
    tensor = TensorProto(dtype=dtype, tensor_shape=shape, int64_val=values.get(control, [duration]))
    metadata = SummaryMetadata(plugin_data=SummaryMetadata.PluginData(plugin_name="text" if control == "plugin" else "scalars"))
    with SummaryWriter(str(event_dir), filename_suffix=event_segment_suffix(0)) as writer:
        for step in (0, 1):
            _write_duration_event(writer, "agent_1/Episode/Live_Transitions", batch, step)
            if control == "legacy":
                writer.add_scalar(tag, duration, step)
            elif step == 0:
                _write_duration_event(writer, tag, duration, step)
            elif control != "missing":
                writer._get_file_writer().add_summary(Summary(value=[Summary.Value(tag=tag, tensor=tensor, metadata=metadata)]), step)
        if control == "collision":
            writer.add_scalar(tag, duration, 1)
        if control in {"duplicate", "extra"}:
            _write_duration_event(writer, tag, duration, 0 if control == "duplicate" else 2)

    before = _family(db)
    with pytest.raises(ValueError, match=diagnostic):
        consume(run_dir)
    assert _family(db) == before
    assert not (run_dir / "curves.csv").exists() and not (run_dir / "transitions.csv").exists()


def test_reader_keeps_all_duration_observations_above_chart_reservoir_size(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_accounting_run(run_dir, duplicate=False, wrong_duration=False, old_columns=False, episode_count=521)
    rows = read_accounting_rows(run_dir)
    assert [row.episode_id for row in rows] == list(range(521))
    assert [row.live_agent_transitions for row in rows] == [7] * 521


@pytest.mark.parametrize(
    "reason, stop, eligible",
    [
        ("authored_terminal", "settled", True),
        ("cap", None, True),
        ("budget", None, False),
        ("shutdown", None, False),
        ("failure", None, False),
    ],
)
def test_completion_at_the_same_tick_preserves_the_actual_last_observation_and_reason(reason, stop, eligible):
    import torch

    from townlet.training.episode import EpisodeCompletion, LaneEnding, eligible_outcome

    values = {
        "agent_idx": 0,
        "survival_time": 4,
        "reason": reason,
        "terminal": stop,
        "final_observation": torch.tensor([2.0, 4.0]),
        "final_state": torch.tensor([3.0]),
    }
    assert eligible_outcome(reason, stop) is eligible
    record = LaneEnding(batch_episode=0, world_id="w", world_episode_seq=0, **values)
    assert (record.survival_time, record.reason, record.terminal) == (4, reason, stop)
    assert record.final_observation.tolist() == [2.0, 4.0]
    if reason == "failure":
        with pytest.raises(ValueError, match="Unknown completion reason"):
            EpisodeCompletion(**values)
    else:
        assert EpisodeCompletion(**values).terminal == stop
