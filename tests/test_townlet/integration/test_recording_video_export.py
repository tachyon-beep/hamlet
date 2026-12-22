"""
Tests for video export functionality.

Tests rendering frames and exporting to MP4.
"""

import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tests.test_townlet.helpers.recorded_facts import step_facts
from tests.test_townlet.utils.builders import TEST_METER_BOUNDS, TEST_METER_NAMES, make_recording_grid
from tests.test_townlet.utils.recording_index import index_fixture
from townlet.recording.data_structures import RECORDING_FORMAT_VERSION


class TestVideoRenderer:
    """Test video frame rendering."""

    def test_renderer_initialization(self):
        from townlet.recording.video_renderer import EpisodeVideoRenderer

        renderer = EpisodeVideoRenderer(width=8, height=8, dpi=100, style="dark")
        assert (renderer.width, renderer.height) == (8, 8)
        assert renderer.dpi == 100
        assert renderer.style == "dark"

    def test_render_simple_frame(self):
        from townlet.recording.video_renderer import EpisodeVideoRenderer

        renderer = EpisodeVideoRenderer(width=8, height=8, dpi=100, style="dark")
        step_data = {
            "step": 0,
            "position": [3, 4],
            "state": [0.8, 0.7, 0.6, 0.5, 0.9, 0.8, 0.7, 0.6],
            "action": 2,
            "reward": 1.0,
            "intrinsic_reward": 0.1,
            "done": False,
            "q_values": None,
        }
        metadata = {
            "episode_id": 100,
            "live_transitions": 50,
            "total_reward": 50.0,
            "curriculum_stage": 2,
            "substrate": make_recording_grid([8, 8]),
            "state_names": TEST_METER_NAMES,
            "state_bounds": TEST_METER_BOUNDS,
        }
        affordances = {
            "Bed": [2, 3],
            "Job": [5, 6],
        }
        frame = renderer.render_frame(step_data, metadata, affordances)
        assert isinstance(frame, np.ndarray)
        assert frame.ndim == 3
        assert frame.shape[2] == 3  # RGB channels
        assert frame.dtype == np.uint8

    def test_render_frame_with_q_values(self):
        from townlet.recording.video_renderer import EpisodeVideoRenderer

        renderer = EpisodeVideoRenderer(width=8, height=8, dpi=100, style="dark")
        step_data = {
            "step": 10,
            "position": [4, 4],
            "state": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            "action": 0,
            "reward": 1.0,
            "intrinsic_reward": 0.05,
            "done": False,
            "q_values": [0.1, 0.2, 0.3, 0.4, 0.5],
        }

        metadata = {
            "episode_id": 200,
            "live_transitions": 30,
            "total_reward": 30.0,
            "curriculum_stage": 1,
            "substrate": make_recording_grid([8, 8]),
            "state_names": TEST_METER_NAMES,
            "state_bounds": TEST_METER_BOUNDS,
        }

        frame = renderer.render_frame(step_data, metadata, {})

        assert isinstance(frame, np.ndarray)
        assert frame.shape[2] == 3

    def test_render_frame_with_temporal_mechanics(self):
        """Renderer should display temporal mechanics info."""
        from townlet.recording.video_renderer import EpisodeVideoRenderer

        renderer = EpisodeVideoRenderer(width=8, height=8, dpi=100, style="dark")

        step_data = {
            "step": 20,
            "position": [3, 3],
            "state": [0.7, 0.6, 0.5, 0.4, 0.8, 0.7, 0.6, 0.5],
            "action": 4,
            "reward": 1.0,
            "intrinsic_reward": 0.0,
            "done": False,
            "q_values": None,
            "time_of_day": 12,  # Noon
            "interaction_progress": 0.5,
        }

        metadata = {
            "episode_id": 300,
            "live_transitions": 40,
            "total_reward": 40.0,
            "curriculum_stage": 3,
            "substrate": make_recording_grid([8, 8]),
            "state_names": TEST_METER_NAMES,
            "state_bounds": TEST_METER_BOUNDS,
        }

        affordances = {"CoffeeShop": [1, 1]}

        frame = renderer.render_frame(step_data, metadata, affordances)

        assert isinstance(frame, np.ndarray)

    def test_renderer_consistent_dimensions(self):
        """Renderer should produce consistent frame dimensions."""
        from townlet.recording.video_renderer import EpisodeVideoRenderer

        renderer = EpisodeVideoRenderer(width=8, height=8, dpi=100, style="dark")

        frames = []
        for i in range(5):
            step_data = {
                "step": i,
                "position": [i % 8, i % 8],
                "state": [0.5] * 8,
                "action": i % 6,
                "reward": 1.0,
                "intrinsic_reward": 0.0,
                "done": False,
                "q_values": None,
            }

            metadata = {
                "episode_id": 400,
                "live_transitions": 10,
                "total_reward": 10.0,
                "curriculum_stage": 1,
                "substrate": make_recording_grid([8, 8]),
                "state_names": TEST_METER_NAMES,
                "state_bounds": TEST_METER_BOUNDS,
            }

            frame = renderer.render_frame(step_data, metadata, {})
            frames.append(frame)

        first_shape = frames[0].shape
        for frame in frames[1:]:
            assert frame.shape == first_shape


def _ffmpeg_available() -> bool:
    """Check if ffmpeg is available."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except subprocess.CalledProcessError, FileNotFoundError:
        return False


class TestVideoExport:
    """Test video export to MP4."""

    @pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg not installed")
    def test_export_episode_to_mp4(self):
        """Should export episode to MP4 file."""
        import time
        from dataclasses import asdict, replace

        import lz4.frame
        import msgpack

        from townlet.demo.database import DemoDatabase
        from townlet.recording.data_structures import EpisodeMetadata, RecordedStep
        from townlet.recording.video_export import export_episode_video

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            db_path = tmpdir_path / "test.db"
            recordings_dir = tmpdir_path / "recordings"
            recordings_dir.mkdir()

            # Create database and recording
            db = DemoDatabase(db_path)

            metadata = EpisodeMetadata(
                world_id="w0",
                world_episode_seq=1,
                measurements=None,
                adjustment_reward=0.0,
                episode_id=500,
                live_transitions=10,
                total_reward=10.0,
                extrinsic_reward=10.0,
                intrinsic_reward=0.0,
                curriculum_stage=1,
                epsilon=0.1,
                intrinsic_weight=0.5,
                timestamp=time.time(),
                affordance_layout={"Bed": (2, 3)},
                substrate=make_recording_grid([8, 8]),
                state_names=TEST_METER_NAMES,
                state_bounds=TEST_METER_BOUNDS,
                affordance_visits={"Bed": 2},
                custom_action_uses={},
                terminal_id="test_terminal",
                completion_reason="authored_terminal",
                shaping_reward=0.0,
                composition_reward=0.0,
            )

            steps = [
                RecordedStep(
                    **step_facts(i, i == 9, 1.0, width=6),
                    action_masks=(True,) * 6,
                    step=i,
                    position=(3 + i % 2, 4),
                    state=(0.8, 0.7, 0.6, 0.5, 0.9, 0.8, 0.7, 0.6),
                    action=i % 6,
                    reward=1.0,
                    intrinsic_reward=0.0,
                    done=(i == 9),
                    q_values=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6),  # 6 actions: UP, DOWN, LEFT, RIGHT, INTERACT, WAIT
                    extrinsic_reward=1.0,
                    shaping_reward=0.0,
                    composition_reward=0.0,
                )
                for i in range(10)
            ]

            # Serialize and write
            metadata = replace(
                metadata,
                live_transitions=len(steps),
                total_reward=sum(step.reward for step in steps),
                extrinsic_reward=sum(step.extrinsic_reward for step in steps),
                intrinsic_reward=sum(step.intrinsic_reward for step in steps),
                shaping_reward=sum(step.shaping_reward for step in steps),
                composition_reward=0.0,
            )
            episode_data = {
                "version": RECORDING_FORMAT_VERSION,
                "metadata": asdict(metadata),
                "steps": [asdict(step) for step in steps],
                "affordances": metadata.affordance_layout,
            }
            serialized = msgpack.packb(episode_data, use_bin_type=True)
            compressed = lz4.frame.compress(serialized)

            file_path = recordings_dir / "episode_000500.msgpack.lz4"
            file_path.write_bytes(compressed)

            index_fixture(db, file_path, root=tmpdir_path, run_id="replay-test", lane=0, reason="test")

            # Close database to prevent resource warnings
            db.close()

            # Export video
            output_path = tmpdir_path / "episode_500.mp4"
            export_episode_video(
                episode_id=500,
                database_path=db_path,
                recordings_base_dir=tmpdir_path,
                output_path=output_path,
                fps=10,
                dpi=80,
                run_id="replay-test",
                lane=0,
            )

            # Verify file exists
            assert output_path.exists()
            assert output_path.stat().st_size > 0


class TestBatchExport:
    """Test batch video export."""

    def test_batch_export_filters(self):
        """Should export multiple episodes with filters."""
        # This is more of an integration test
        # Just verify the API exists
        from townlet.recording import video_export

        assert hasattr(video_export, "batch_export_videos")


def _make_export_database(tmp_path: Path):
    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase

    path = tmp_path / "demo.db"
    with DemoDatabase(path) as db:
        for episode_id in (1, 2):
            payload = make_test_recording_payload(
                episode_id=episode_id, completion_reason="authored_terminal", substrate=make_recording_grid([5, 5], diagonals=False)
            )
            serialized = msgpack.packb(payload, use_bin_type=True)
            compressed = lz4.frame.compress(serialized)
            recording_path = tmp_path / f"episode_{episode_id:06d}.msgpack.lz4"
            recording_path.write_bytes(compressed)
            index_fixture(db, recording_path, root=tmp_path, run_id="replay-test", lane=0, reason="periodic")
    return path


@pytest.mark.parametrize("batch", [False, True])
def test_export_of_an_unrecorded_lane_names_the_recorded_lanes(tmp_path: Path, monkeypatch, caplog, batch: bool) -> None:
    """A run records only its declared lane; asking for another refuses and says which lanes exist (#107)."""
    from unittest.mock import Mock

    from townlet.recording import video_export

    database_path = _make_export_database(tmp_path)
    monkeypatch.setattr(video_export, "ffmpeg_available", lambda: True)
    renderer = Mock()
    monkeypatch.setattr(video_export, "EpisodeVideoRenderer", renderer)
    if batch:
        assert video_export.batch_export_videos(database_path, tmp_path, tmp_path / "videos", run_id="replay-test", lane=1) == 0
    else:
        assert not video_export.export_episode_video(1, database_path, tmp_path, tmp_path / "video.mp4", run_id="replay-test", lane=1)
    renderer.assert_not_called()
    assert "recorded no episodes of lane 1; it recorded lanes [0]" in caplog.text
    assert "run.envelope.recording.lane" in caplog.text


def _watch_read_only_queries(monkeypatch):
    from townlet.demo.database import DemoDatabase

    opened = []
    connect = sqlite3.connect

    def observe(*args, **kwargs):
        connection = connect(*args, **kwargs)
        opened.append(connection)
        return connection

    def refuse_writer(*args, **kwargs):
        pytest.fail("Export opened a writable DemoDatabase")

    def all_closed():
        assert opened
        for connection in opened:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")

    monkeypatch.setattr(sqlite3, "connect", observe)
    monkeypatch.setattr(DemoDatabase, "__init__", refuse_writer)
    return all_closed


def test_real_two_recording_batch_closes_query_and_each_loaded_reader_before_next_open(tmp_path: Path, monkeypatch) -> None:
    from townlet.recording import video_export
    from townlet.recording.replay import ReplayManager

    database_path = _make_export_database(tmp_path)
    all_closed = _watch_read_only_queries(monkeypatch)
    loaded, rendered = [], []
    original_load = ReplayManager.load_episode

    def observe_load(self, episode_id):
        all_closed()
        assert original_load(self, episode_id)
        loaded.append(episode_id)
        return True

    class FastRenderer:
        def __init__(self, **kwargs):
            all_closed()

        def render_frame(self, step, metadata, affordances):
            rendered.append((step, metadata, affordances))
            return np.zeros((2, 2, 3), dtype=np.uint8)

    def fast_encode(frames_dir, output_path, **kwargs):
        output_path.write_bytes(b"test encoded video")
        return True

    monkeypatch.setattr(ReplayManager, "load_episode", observe_load)
    monkeypatch.setattr(video_export, "EpisodeVideoRenderer", FastRenderer)
    monkeypatch.setattr(video_export, "_encode_video_ffmpeg", fast_encode)
    monkeypatch.setattr(video_export, "ffmpeg_available", lambda: True)
    assert (
        video_export.batch_export_videos(database_path, tmp_path, tmp_path / "videos", reason="periodic", run_id="replay-test", lane=0) == 2
    )
    assert loaded == [2, 1]
    all_closed()
    assert len(rendered) == 4
    for step, metadata, affordances in rendered:
        assert metadata["completion_reason"] == "authored_terminal"
        assert metadata["total_reward"] == 1.0
        assert metadata["shaping_reward"] == 0.125
        assert affordances == {"Bed": [2, 3]}
        assert step["reward"] == (1.0 if step["step"] == 0 else 0.0)
        assert step["extrinsic_reward"] == (0.5 if step["step"] == 0 else 0.0)
        assert step["intrinsic_reward"] == (0.375 if step["step"] == 0 else 0.0)
        assert step["shaping_reward"] == (0.125 if step["step"] == 0 else 0.0)
    assert not any(Path(str(database_path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))


@pytest.mark.parametrize("failure", ["missing_file", "invalid_payload", "load_exception"])
def test_real_export_releases_reader_custody_on_load_failure(tmp_path: Path, monkeypatch, failure: str) -> None:
    from townlet.demo.database import read_scoped_recordings
    from townlet.recording import video_export
    from townlet.recording.replay import ReplayManager

    database_path = _make_export_database(tmp_path)
    monkeypatch.setattr(video_export, "ffmpeg_available", lambda: True)
    all_closed = _watch_read_only_queries(monkeypatch)
    recording_path = tmp_path / "episode_000001.msgpack.lz4"
    if failure == "missing_file":
        recording_path.unlink()
    elif failure == "invalid_payload":
        recording_path.write_bytes(b"invalid LZ4")
    else:
        original_load = ReplayManager.load_episode

        def raise_from_load(self, episode_id):
            assert original_load(self, episode_id)
            raise RuntimeError("injected reader exception")

        monkeypatch.setattr(ReplayManager, "load_episode", raise_from_load)

    args = (1, database_path, tmp_path, tmp_path / "video.mp4")
    if failure == "load_exception":
        with pytest.raises(RuntimeError, match="injected reader"):
            video_export.export_episode_video(*args, run_id="replay-test", lane=0)
    else:
        assert video_export.export_episode_video(*args, run_id="replay-test", lane=0) is False
    all_closed()
    assert not (tmp_path / "video.mp4").exists()
    assert not any(Path(str(database_path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))
    assert any(row["episode_id"] == 2 for row in read_scoped_recordings(database_path, run_id="replay-test", lane=0))
    all_closed()


def test_real_batch_query_exception_closes_query_owner(tmp_path: Path, monkeypatch) -> None:
    from townlet.recording import video_export
    from townlet.recording.replay import ReplayManager

    database_path = _make_export_database(tmp_path)
    monkeypatch.setattr(video_export, "ffmpeg_available", lambda: True)
    all_closed = _watch_read_only_queries(monkeypatch)
    original_list = ReplayManager.list_recordings

    def raise_from_query(self, **kwargs):
        assert original_list(self, **kwargs)
        raise RuntimeError("injected query exception")

    monkeypatch.setattr(ReplayManager, "list_recordings", raise_from_query)
    with pytest.raises(RuntimeError, match="injected query"):
        video_export.batch_export_videos(database_path, tmp_path, tmp_path / "videos", run_id="replay-test", lane=0)
    all_closed()
    assert not (tmp_path / "videos").exists()
    assert not any(Path(str(database_path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))


def test_actual_renderer_labels_canonical_frame_total_and_episode_total() -> None:
    from matplotlib.figure import Figure

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.recording.video_renderer import EpisodeVideoRenderer

    payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
    renderer = EpisodeVideoRenderer(width=8, height=8, dpi=20, style="dark")
    for row in payload["steps"]:
        figure = Figure()
        axis = figure.add_subplot(111)
        renderer._render_info(axis, row, payload["metadata"])
        labels = {text.get_text() for text in axis.texts}
        assert f"Reward: {row['reward']:.2f}" in labels
        assert "Total: 1.0" in labels
        if row["step"] == 0:
            assert "Reward: 1.00" in labels
            assert "Reward: 0.50" not in labels  # Extrinsic is only one contributor.


@pytest.mark.parametrize(("action", "with_q"), [(14, False), (14, True), (0, True)])
def test_renderer_displays_recorded_action_indices_and_full_qvector(action, with_q) -> None:
    from matplotlib.figure import Figure

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.recording.video_renderer import EpisodeVideoRenderer

    payload = make_test_recording_payload(episode_id=7, completion_reason="budget")
    step = payload["steps"][0]
    q_values = [index / 10 for index in range(15)] if with_q else None
    step.update(action=action, q_values=q_values)
    renderer = EpisodeVideoRenderer(width=8, height=8, dpi=20)
    assert renderer.render_frame(step, payload["metadata"], payload["affordances"]).shape[-1] == 3
    grid, info, q_panel = Figure().subplots(1, 3)
    renderer._render_grid(grid, step, payload["affordances"], payload["metadata"]["substrate"]["blocked"])
    assert not grid.artists and not any(patch.__class__.__name__ == "FancyArrow" for patch in grid.patches)
    renderer._render_info(info, step, payload["metadata"])
    assert f"Action: index {action}" in {text.get_text() for text in info.texts}
    renderer._render_qvalues(q_panel, step)
    if with_q:
        assert [bar.get_height() for bar in q_panel.patches] == q_values
        assert [tick.get_text() for tick in q_panel.get_xticklabels()] == [str(index) for index in range(15)]
        assert q_panel.patches[action].get_facecolor() != q_panel.patches[(action + 1) % 15].get_facecolor()
    else:
        assert not q_panel.patches


@pytest.mark.asyncio
async def test_websocket_refused_recording_load_keeps_the_prior_one(tmp_path, monkeypatch) -> None:
    import asyncio
    import json

    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.database import DemoDatabase
    from townlet.demo.live_inference import LiveInferenceServer
    from townlet.demo.run_identity import TrainingRun, run_identity_path
    from townlet.training.load_modes import run_directory

    pack = Path(__file__).resolve().parents[3] / "configs/test/effects_smoke"
    roster = WorldRosterDeclaration(("replay-world",))
    # The viewer finds the run's recordings through its metrics database: the sink binding admits
    # the recording root, and index locators are relative to the run's checkpoint namespace.
    namespace = run_directory((tmp_path / "checkpoints").absolute(), "replay-test")
    namespace.mkdir(parents=True)
    database = _make_export_database(namespace)
    with DemoDatabase(database) as db:
        db.bind_run_sink_envelope({"recording": None, "output_subdir": "replay-test"}, recording_roots={Path("recordings")})
    run_identity_path(database).write_bytes(TrainingRun("replay-test", roster).encode())
    selected = namespace / "episode_000002.msgpack.lz4"
    world = "w0"  # as recorded in the fixture
    monkeypatch.chdir(tmp_path)
    server = LiveInferenceServer(
        tmp_path / "checkpoints",
        level_name="L0_effects",
        config_dir=pack,
        step_delay=4,
        source_run_id="replay-test",
        world_roster=roster,
        source_db_path=database,
    )
    original = selected.read_bytes()
    incoming, outgoing = asyncio.Queue(), asyncio.Queue()

    def send(**message):
        incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})

    async def receive():
        return json.loads((await asyncio.wait_for(outgoing.get(), timeout=10))["text"])

    await server.startup()
    incoming.put_nowait({"type": "websocket.connect"})
    scope = {"type": "websocket", "path": "/ws", "root_path": "", "headers": [], "query_string": b""}
    endpoint = asyncio.create_task(server.app(scope, incoming.get, outgoing.put))
    try:
        assert (await asyncio.wait_for(outgoing.get(), timeout=10))["type"] == "websocket.accept"
        send(command="follow", kind="recording", world_id=world, episode=1)
        while (frame := await receive())["type"] != "state_update" or frame["decision"]["attempt"] is not None:
            pass  # policy play is shown until the recording is
        assert (frame["episode_id"], frame["cursor"]) == (1, 0)
        selected.write_bytes(original + b"corrupt")
        send(command="follow", kind="recording", world_id=world, episode=2)
        refused = await receive()
        assert (refused["type"], refused["command"]) == ("refused", "follow")
        # The refused request left the recording where it was. It plays on from the frame on screen (#112).
        send(command="resume")
        source, frame = await receive(), await receive()
        assert source["type"] == "source" and source["playback"]["paused"] is False
        assert (frame["episode_id"], frame["cursor"]) == (1, 1)
        selected.write_bytes(original)
        send(command="follow", kind="recording", world_id=world, episode=2)
        while (frame := await receive())["type"] != "state_update":
            assert frame["type"] == "source" and frame["playback"]["paused"] is True
        assert (frame["episode_id"], frame["cursor"]) == (2, 0)
    finally:
        incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await endpoint
        await server.shutdown()


def test_meter_bars_span_each_variables_declared_bounds(monkeypatch):
    """A bar spans its variable's [low, high]; an unbounded lane shows its value as text, with no bar."""
    from townlet.recording.video_renderer import EpisodeVideoRenderer

    renderer = EpisodeVideoRenderer(width=8, height=8, dpi=20, style="dark")
    drawn = []
    original = renderer._render_meters

    def spy(ax, *args):
        drawn.append(ax)
        return original(ax, *args)

    monkeypatch.setattr(renderer, "_render_meters", spy)
    step_data = {
        "step": 0,
        "position": [3, 4],
        "state": [6.0, 5.0, 3.5],
        "action": 2,
        "reward": 1.0,
        "intrinsic_reward": 0.1,
        "done": False,
        "q_values": None,
    }
    metadata = {
        "episode_id": 1,
        "live_transitions": 1,
        "total_reward": 1.0,
        "curriculum_stage": 0,
        "substrate": make_recording_grid([8, 8]),
        "state_names": ["charge", "debt", "count"],
        "state_bounds": [[0.0, 12.0], [-10.0, 10.0], None],
    }
    renderer.render_frame(step_data, metadata, {})
    (ax,) = drawn
    widths = [patch.get_width() for patch in ax.patches]
    # Background then value bar for each bounded lane: 6 of [0, 12] is half, 5 of [-10, 10] three quarters.
    assert widths == [1.0, 0.5, 1.0, 0.75]
    assert "3.5" in [text.get_text() for text in ax.texts]
