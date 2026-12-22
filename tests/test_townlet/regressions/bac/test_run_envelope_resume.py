"""Resume uses the saved sinks for recovery and the new envelope for future writes."""

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.regressions.bac.test_resume_truncation import (
    LEVEL,
    _check_recordings_and_events,
    _kill,
    _latest,
    _output_tree,
    _pack,
    _rows,
    _run,
    _state,
)
from townlet.demo import sink_truncation
from townlet.demo.database import (
    RECORDING_BINDING_KEY,
    RECORDING_BINDING_TAG,
    RECORDING_INDEX_VERSION,
    RUN_SINK_ENVELOPE_KEY,
    CheckpointFrontier,
    DemoDatabase,
    inspect_training_database,
    read_checkpoint_frontier,
    read_metrics_identity,
)
from townlet.demo.run_identity import read_training_run
from townlet.recording.replay import ReplayManager
from townlet.training.checkpoint_utils import _validate_source, load_checkpoint_for_mode
from townlet.training.load_modes import checkpoint_path, recording_root_locator, select_latest_checkpoint

_RECORDING = {
    "output_dir": "recordings",
    "max_queue_size": 1000,
    "lane": 0,
    "compression": "lz4",
    "criteria": {"periodic": {"interval": 1}},
}


def _change_envelope(pack, **changes):
    path = pack / "levels" / LEVEL / "run.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["run"]["envelope"].update(changes)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def _recordings(root):
    assert not list(root.rglob(".recording-*"))
    return sorted(int(path.name.split(".")[0].removeprefix("episode_")) for path in root.rglob("episode_*.msgpack*"))


def test_recording_binding_commits_at_full_sync_before_capture(tmp_path, monkeypatch):
    from townlet.recording.recorder import EpisodeRecorder

    pack = _pack(tmp_path, "feedforward", recording=True)
    events = []
    write = DemoDatabase._write_system_state
    initialize = EpisodeRecorder.__init__

    def observe_write(connection, key, value):
        if key == RUN_SINK_ENVELOPE_KEY:
            events.append(("binding", connection.execute("PRAGMA synchronous").fetchone()[0]))
        write(connection, key, value)

    def observe_capture(self, *args, **kwargs):
        with closing(sqlite3.connect(tmp_path / "run/demo.db")) as reader:
            row = reader.execute("SELECT value FROM system_state WHERE key=?", (RUN_SINK_ENVELOPE_KEY,)).fetchone()
        assert row is not None and "recordings" in row[0]
        events.append(("capture", None))
        initialize(self, *args, **kwargs)

    monkeypatch.setattr(DemoDatabase, "_write_system_state", staticmethod(observe_write))
    monkeypatch.setattr(EpisodeRecorder, "__init__", observe_capture)
    _run(pack, tmp_path / "run", 1)
    assert events == [("binding", 2), ("capture", None)]


def test_interrupted_first_checkpoint_in_new_root_is_cleaned_on_resume(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=False, interval=5)
    root = tmp_path / "run"
    _run(pack, root, 2)
    _change_envelope(pack, recording={**_RECORDING, "output_dir": "relocated"})
    _kill(pack, root, episode=3, limit=6)
    assert _recordings(root) == [2]
    _change_envelope(pack, recording=None)
    resumed = _run(pack, root, 6)
    assert resumed._loaded_model.checkpoint.next_episode == 2
    assert _recordings(root) == []


@pytest.mark.parametrize("swap", ["root", "lane", "file"])
def test_recording_cleanup_refuses_replacement_after_planning(tmp_path, swap):
    root = tmp_path / "recordings"
    lane = root / "lane-0"
    lane.mkdir(parents=True)
    path = lane / "episode_000003.msgpack"
    path.write_bytes(b"original")
    plan = sink_truncation.plan_recording_cleanup(tmp_path, saved_roots={Path("recordings")}, next_episode=3)
    target = {"root": root, "lane": lane, "file": path}[swap]
    saved = tmp_path / "saved"
    target.rename(saved)
    lane.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="changed"):
        sink_truncation.truncate_recording_files(plan)
    assert path.read_bytes() == b"replacement"
    assert (saved / path.relative_to(target)).read_bytes() == b"original"


def _assert_envelope(runner, *, recording, output_subdir):
    latest = _latest(runner)
    payload = load_checkpoint_for_mode(latest.path, source_run_id=latest.run_id, requested_mode="learned_fresh_episode")
    expected = {"recording": recording, "output_subdir": output_subdir}
    locator = None if recording is None else (Path(recording["output_dir"]) / runner.recordings_root.name).as_posix()
    assert payload["sink_envelope"] == {**expected, "recording_root": locator}
    inspection = inspect_training_database(
        runner.db_path,
        metrics_identity=read_metrics_identity(runner.db_path),
        run_id=latest.run_id,
        next_episode=latest.next_episode,
    )
    assert inspection.sink_envelope == expected
    if locator is not None:
        assert Path(locator) in inspection.recording_roots


def test_saved_recording_lane_must_belong_to_the_checkpoint_roster(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    _change_envelope(pack, recording=_RECORDING)
    runner = _run(pack, tmp_path / "run", 1)
    latest = _latest(runner)
    payload = load_checkpoint_for_mode(latest.path, source_run_id=latest.run_id, requested_mode="learned_fresh_episode")
    _validate_source(payload, run_id=latest.run_id)
    payload["sink_envelope"]["recording"]["lane"] = payload["run_identity"]["worlds"]
    with pytest.raises(ValueError, match=r"recording\.lane"):
        _validate_source(payload, run_id=latest.run_id)


def test_clean_resume_can_switch_recording_off_on_off(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "run"
    expected = _run(pack, tmp_path / "whole", 8)
    _run(pack, root, 2)
    for start, end, setting, recorded in (
        (2, 4, None, [0, 1]),
        (4, 6, _RECORDING, [0, 1, 4, 5]),
        (6, 8, None, [0, 1, 4, 5]),
    ):
        _change_envelope(pack, recording=setting, output_subdir="resumed")
        resumed = _run(pack, root, end)
        assert resumed._loaded_model.checkpoint.next_episode == start
        assert _recordings(root) == recorded
        _assert_envelope(resumed, recording=setting, output_subdir="resumed")

    assert _rows(resumed) == _rows(expected)
    assert_checkpoint_equal(_state(resumed), _state(expected))


@pytest.mark.parametrize("recording", [False, True], ids=["enable", "disable"])
def test_kill_resume_can_switch_recording(tmp_path, recording):
    pack = _pack(tmp_path, "feedforward", recording=recording, interval=3)
    root = tmp_path / "run"
    _kill(pack, root, episode=5, limit=6)
    assert read_checkpoint_frontier(root / "demo.db").next_episode == 3
    assert _recordings(root) == (list(range(5)) if recording else [])
    if recording:
        artifact = next(root.rglob("episode_*.msgpack.lz4"))
        artifact.with_name(".recording-interrupted").write_bytes(b"unfinished")
        shutil.copyfile(artifact, artifact.with_name("episode_000005.msgpack.lz4"))
    new_recording = None if recording else _RECORDING
    _change_envelope(pack, recording=new_recording, output_subdir="resumed")

    resumed = _run(pack, root, 6)

    assert resumed._loaded_model.checkpoint.next_episode == 3
    assert [row[0] for row in _rows(resumed)] == list(range(6))
    assert _recordings(root) == ([0, 1, 2] if recording else [3, 4, 5])
    _assert_envelope(resumed, recording=new_recording, output_subdir="resumed")


def test_relocated_recording_keeps_both_sinks_playable_after_a_crash(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "run"
    _kill(pack, root, episode=5, limit=8)
    recording = {
        **_RECORDING,
        "output_dir": "archive/new-sink",
        "compression": "none",
        "criteria": {"periodic": {"interval": 2}},
    }
    _change_envelope(pack, recording=recording, output_subdir="resumed")

    resumed = _run(pack, root, 8)
    assert resumed._loaded_model.checkpoint.next_episode == 3
    namespace = resumed._checkpoint_namespace
    assert _recordings(namespace / "recordings") == [0, 1, 2]
    assert _recordings(namespace / "archive/new-sink") == [4, 6]
    replay = ReplayManager(resumed.db_path, resumed.recordings_root, run_id=resumed.training_run.run_id, lane=0)
    assert all(replay.load_episode(episode) for episode in (0, 1, 2, 4, 6))
    _assert_envelope(resumed, recording=recording, output_subdir="resumed")

    # Neither selected checkpoint nor live binding names the relocated sink.
    _change_envelope(pack, recording=None)
    _run(pack, root, 9)
    _run(pack, root, 3, rewind_to_sequence=1)
    assert _recordings(root) == [0, 1, 2]


def test_resume_cleans_an_aliased_recording_sink_once(tmp_path):
    pack = _pack(tmp_path, "feedforward", interval=3)
    root = tmp_path / "run"
    stopped = _run(pack, root, 2)
    physical = stopped.recordings_root / "physical"
    physical.mkdir()
    alias = stopped.recordings_root / "alias"
    alias.symlink_to(physical, target_is_directory=True)
    _change_envelope(pack, recording={**_RECORDING, "output_dir": "alias"})
    _kill(pack, root, episode=5, limit=6)
    assert _recordings(physical) == [2, 3, 4]
    _change_envelope(pack, recording=None)

    resumed = _run(pack, root, 6)

    assert resumed._loaded_model.checkpoint.next_episode == 3
    assert _recordings(physical) == [2]


def test_recordings_written_through_an_alias_can_replay_after_moving_the_store(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    stopped = _run(pack, root, 2)
    physical = stopped.recordings_root / "physical"
    physical.mkdir()
    (stopped.recordings_root / "alias").symlink_to(physical, target_is_directory=True)
    _change_envelope(pack, recording={**_RECORDING, "output_dir": "alias"})

    recorded = _run(pack, root, 3)
    moved = tmp_path / "moved"
    shutil.move(recorded.checkpoint_dir, moved)
    run_id = recorded.training_run.run_id
    replay = ReplayManager(recorded.db_path, moved / recorded.recordings_root.name, run_id=run_id, lane=0)
    assert replay.load_episode(2)


def test_recovery_uses_the_admitted_sink_even_after_its_alias_moves(tmp_path):
    pack = _pack(tmp_path, "feedforward", interval=3)
    root = tmp_path / "run"
    stopped = _run(pack, root, 2)
    physical = stopped.recordings_root / "physical"
    physical.mkdir()
    alias = stopped.recordings_root / "alias"
    alias.symlink_to(physical, target_is_directory=True)
    _change_envelope(pack, recording={**_RECORDING, "output_dir": "alias"})
    _kill(pack, root, episode=5, limit=6)
    backup = stopped.recordings_root / "backup"
    shutil.copytree(physical, backup)
    alias.unlink()
    alias.symlink_to(backup, target_is_directory=True)
    before = _output_tree(backup)
    _change_envelope(pack, recording=None)

    resumed = _run(pack, root, 6)

    assert resumed._loaded_model.checkpoint.next_episode == 3
    assert _recordings(physical) == [2]
    assert _output_tree(backup) == before


@pytest.mark.parametrize(
    "reserved",
    ["writer.lock", "checkpoint_saves.pt", "checkpoint_save00002_next00003.pt.sha256", "checkpoint_ep00001.pt", ".checkpoint-recordings"],
)
def test_recording_alias_cannot_create_a_checkpoint_file_or_staging_directory(tmp_path, reserved):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    stopped = _run(pack, root, 1)
    before = _output_tree(root)
    target = stopped.recordings_root / reserved
    alias = stopped.recordings_root / "alias"
    alias.symlink_to(target, target_is_directory=True)
    _change_envelope(pack, recording={**_RECORDING, "output_dir": "alias/episodes"})

    with pytest.raises(ValueError, match="output_dir.*reserved.*checkpoint"):
        _run(pack, root, 2)

    assert not target.exists()
    assert alias.is_symlink()
    alias.unlink()
    assert _output_tree(root) == before


@pytest.mark.parametrize("component", ["scope", "lane"])
def test_recording_admission_refuses_redirect_inside_the_output_root(tmp_path, component):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    stopped = _run(pack, root, 2)
    output = stopped.recordings_root / "recordings"
    destination = output / "some-other-output"
    destination.mkdir(parents=True)
    scoped = output / stopped.recordings_root.name
    redirect = scoped if component == "scope" else scoped / "lane-0"
    redirect.parent.mkdir(parents=True, exist_ok=True)
    redirect.symlink_to(destination, target_is_directory=True)
    before = _output_tree(root)
    _change_envelope(pack, recording=_RECORDING)

    with pytest.raises(ValueError, match=rf"[Rr]ecording.*{redirect.name}"):
        _run(pack, root, 4)

    assert _output_tree(root) == before


def test_output_subdir_edit_resumes_in_the_same_output_tree(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "run"
    stopped = _run(pack, root, 2)
    _change_envelope(pack, output_subdir="different-output")

    resumed = _run(pack, root, 4)

    assert resumed.training_run.run_id == stopped.training_run.run_id
    assert resumed._loaded_model.checkpoint.next_episode == 2
    _check_recordings_and_events(resumed, episodes=4)
    _assert_envelope(resumed, recording=_RECORDING, output_subdir="different-output")


def test_resume_cleans_an_interrupted_digest_before_reusing_the_save_number(tmp_path):
    pack = _pack(tmp_path, "feedforward", interval=10)
    root = tmp_path / "run"
    stopped = _run(pack, root, 1)
    previous = _latest(stopped)
    interrupted = checkpoint_path(stopped.checkpoint_dir, run_id=previous.run_id, sequence=previous.sequence + 1, next_episode=2)
    digest = interrupted.with_suffix(".pt.sha256")
    digest.write_text("a" * 64)

    resumed = _run(pack, root, 3)

    assert not digest.exists()
    latest = _latest(resumed)
    assert (latest.sequence, latest.next_episode) == (previous.sequence + 1, 3)


def test_resume_changes_checkpoint_interval_and_replays_from_the_latest_cut(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "run"
    _kill(pack, root, episode=5, limit=6)
    run_id = read_training_run(root / "demo.db").run_id
    latest = select_latest_checkpoint(root / "checkpoints", run_id=run_id)
    assert latest is not None and latest.next_episode == 3
    # The writer can crash after publishing recording files but before index admission.
    artifacts = list(root.rglob("episode_*.msgpack.lz4"))
    assert len(artifacts) == 5
    orphan = artifacts[0].with_name("episode_000006.msgpack.lz4")
    shutil.copyfile(artifacts[0], orphan)
    _change_envelope(pack, checkpoint_interval=2)

    resumed = _run(pack, root, 6)

    assert resumed._loaded_model.checkpoint == latest
    assert [row[0] for row in _rows(resumed)] == list(range(6))
    _check_recordings_and_events(resumed, episodes=6)
    assert not orphan.exists()
    final = _latest(resumed)
    assert final.next_episode == 6
    assert read_checkpoint_frontier(resumed.db_path) == CheckpointFrontier(final.sequence, final.next_episode)
    first_after_resume = checkpoint_path(resumed.checkpoint_dir, run_id=run_id, sequence=latest.sequence + 1, next_episode=4)
    payload = load_checkpoint_for_mode(first_after_resume, source_run_id=run_id, requested_mode="learned_fresh_episode")
    boundary = payload["checkpoint_boundary"]
    assert (boundary["save_reason"], boundary["next_episode"]) == ("periodic", 4)


@pytest.mark.parametrize(
    "recording",
    [None, {**_RECORDING, "output_dir": "replacement"}],
    ids=["disable", "relocate"],
)
def test_pre_checkpoint_crash_restarts_with_changed_recording(tmp_path, recording, monkeypatch):
    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "run"
    _kill(pack, root, episode=1, limit=5)
    assert read_checkpoint_frontier(root / "demo.db") == CheckpointFrontier(0, 0)
    assert _recordings(root) == [0]
    _change_envelope(pack, recording=recording, output_subdir="resumed")
    original_plan = sink_truncation.plan_recording_cleanup

    def plan(namespace, *, saved_roots, next_episode):
        assert saved_roots == {Path("recordings") / namespace.name}
        return original_plan(namespace, saved_roots=saved_roots, next_episode=next_episode)

    monkeypatch.setattr(sink_truncation, "plan_recording_cleanup", plan)

    runner = _run(pack, root, 5)

    assert [row[0] for row in _rows(runner)] == list(range(5))
    assert not list((runner._checkpoint_namespace / "recordings").rglob("episode_*.msgpack*"))
    assert _recordings(root) == ([] if recording is None else list(range(5)))
    _assert_envelope(runner, recording=recording, output_subdir="resumed")


def test_pre_checkpoint_crash_restarts_unchanged_recording(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "run"
    _kill(pack, root, episode=1, limit=5)
    assert read_checkpoint_frontier(root / "demo.db") == CheckpointFrontier(0, 0)
    assert list(root.rglob("episode_*.msgpack.lz4"))

    runner = _run(pack, root, 5)

    assert [row[0] for row in _rows(runner)] == list(range(5))
    _check_recordings_and_events(runner, episodes=5)


def test_refused_identity_change_with_recording_toggle_leaves_the_crashed_tree_unchanged(tmp_path):
    """Recording recovery runs only after the launch is admitted: an identity refusal writes nothing."""
    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "run"
    _kill(pack, root, episode=5, limit=6)
    before = _output_tree(root)
    _change_envelope(pack, recording=None)
    path = pack / "levels" / LEVEL / "run.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["run"]["identity"]["seed"] += 1
    path.write_text(yaml.safe_dump(doc, sort_keys=False))

    with pytest.raises(ValueError, match="run_hash"):
        _run(pack, root, 6)

    assert _output_tree(root) == before


def test_finished_run_reopened_with_recording_toggled_changes_nothing(tmp_path):
    """A judged reopen neither cleans recordings nor rebinds the envelope."""
    pack = _pack(tmp_path, "feedforward", recording=True, declared=4, interval=2)
    root = tmp_path / "run"
    finished = _run(pack, root, 4)
    assert finished._terminal_status == "completed"
    before = _output_tree(root)
    _change_envelope(pack, recording=None)

    reopened = _run(pack, root, 4)

    assert reopened._terminal_status == "completed"
    assert _output_tree(root) == before


@pytest.mark.parametrize("judged", [True, False], ids=["judged", "admitted"])
def test_reopen_does_not_clean_unadmitted_recording_backup(tmp_path, judged):
    pack = _pack(tmp_path, "feedforward", recording=True, declared=4 if judged else 8, interval=2)
    root = tmp_path / "run"
    stopped = _run(pack, root, 4)
    scoped = stopped.recordings_root / "recordings" / stopped.recordings_root.name
    backup = stopped.recordings_root / "backup" / scoped.name
    shutil.copytree(scoped, backup)
    artifact = next(backup.rglob("episode_*.msgpack.lz4"))
    artifact.rename(artifact.with_name("episode_000009.msgpack.lz4"))
    before = _output_tree(root if judged else backup)
    _change_envelope(pack, recording=None)

    reopened = _run(pack, root, 4 if judged else 6)

    assert reopened.current_episode == (4 if judged else 6)
    assert _output_tree(root if judged else backup) == before


def test_reopen_refuses_checkpoint_namespace_redirect_before_touching_outside_store(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, declared=4, interval=2)
    root = tmp_path / "run"
    finished = _run(pack, root, 4)
    namespace = finished.recordings_root
    outside = tmp_path / "outside"
    namespace.rename(outside)
    namespace.symlink_to(outside, target_is_directory=True)
    artifact = next(outside.rglob("episode_*.msgpack.lz4"))
    shutil.copyfile(artifact, artifact.with_name("episode_000009.msgpack.lz4"))
    before, outside_before = _output_tree(root), _output_tree(outside)

    with pytest.raises(ValueError, match=rf"[Cc]heckpoint namespace escapes.*{namespace.name}"):
        _run(pack, root, 4)

    assert namespace.is_symlink()
    assert _output_tree(root) == before
    assert _output_tree(outside) == outside_before


def test_recording_index_v5_refuses_before_mutating_the_store(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, interval=2)
    root = tmp_path / "run"
    stopped = _run(pack, root, 4)
    index = stopped.db_path.with_name(stopped.db_path.name + ".recordings.sqlite3")
    # Construct the old, internally consistent index and association, leaving
    # the metrics schema current so its version cannot mask index acceptance.
    if RECORDING_INDEX_VERSION != 5:
        with closing(sqlite3.connect(index)) as connection:
            dump = "\n".join(connection.iterdump())
        dump = dump.replace(f"schema_version={RECORDING_INDEX_VERSION}", "schema_version=5").replace(
            f'INSERT INTO "recording_index_meta" VALUES(1,{RECORDING_INDEX_VERSION},', 'INSERT INTO "recording_index_meta" VALUES(1,5,'
        )
        index.unlink()
        with closing(sqlite3.connect(index)) as connection:
            connection.executescript(dump + "\nPRAGMA user_version=5;")
        with closing(sqlite3.connect(stopped.db_path)) as connection, connection:
            connection.execute(
                "UPDATE system_state SET key=?, value=replace(value,?,?) WHERE key=?",
                ("townlet.recording-index:v5", RECORDING_BINDING_TAG, "townlet-recording-index:v5", RECORDING_BINDING_KEY),
            )
    before = _output_tree(root)

    with pytest.raises(ValueError, match="recording-index association"):
        _run(pack, root, 6)

    assert _output_tree(root) == before


@pytest.mark.parametrize("reserved", ["writer.lock", "checkpoint_save00001_next00000.pt", ".checkpoint-stage"])
def test_recorded_root_cannot_reuse_checkpoint_control_paths(reserved):
    with pytest.raises(ValueError, match="recording root"):
        recording_root_locator(f"{reserved}/episodes", context="saved launch")
