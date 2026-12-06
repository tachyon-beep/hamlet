"""Comprehensive unit tests for video_export.py module.

This test suite focuses on testing video export logic with mocked dependencies
to achieve 70%+ coverage without requiring FFmpeg installation.

Test Coverage:
- export_episode_video() success and error paths
- _encode_video_ffmpeg() with subprocess mocking
- batch_export_videos() filtering and iteration
- Grid size auto-detection logic
- Error handling for missing dependencies
"""

import sqlite3
import subprocess
from unittest.mock import MagicMock, Mock, patch

import lz4.frame
import msgpack
import numpy as np
import pytest

from tests.test_townlet.utils.builders import make_recording_grid

# =============================================================================
# EXPORT_EPISODE_VIDEO TESTS
# =============================================================================


class TestExportEpisodeVideo:
    """Test export_episode_video() function with mocked dependencies."""

    @patch("townlet.recording.video_export.ReplayManager")
    @patch("townlet.recording.video_export.EpisodeVideoRenderer")
    @patch("townlet.recording.video_export._encode_video_ffmpeg")
    @patch("PIL.Image.fromarray")
    def test_export_success(self, mock_fromarray, mock_encode, mock_renderer_class, mock_replay_class, temp_test_dir):
        """Should successfully export an episode at its recorded extent."""
        from townlet.recording.video_export import export_episode_video

        db_path = temp_test_dir / "test.db"
        recordings_dir = temp_test_dir / "recordings"
        output_path = temp_test_dir / "output.mp4"
        output_path.touch()  # Create file for stat() call

        # Mock replay manager
        mock_replay = Mock()
        mock_replay_class.return_value = mock_replay
        mock_replay.load_episode.return_value = True
        mock_replay.get_metadata.return_value = {"curriculum_stage": 2, "substrate": make_recording_grid([8, 8])}
        mock_replay.get_affordances.return_value = {"Bed": [2, 3]}
        mock_replay.get_total_steps.return_value = 5

        # Mock step data
        mock_replay.get_current_step.return_value = {
            "step": 0,
            "position": [3, 4],
            "meters": [0.8, 0.7, 0.6, 0.5, 0.9, 0.8, 0.7, 0.6],
            "action": 2,
            "reward": 1.0,
        }

        # Mock renderer
        mock_renderer = Mock()
        mock_renderer_class.return_value = mock_renderer
        mock_renderer.render_frame.return_value = np.zeros((900, 1600, 3), dtype=np.uint8)

        # Mock Image.fromarray
        mock_img = Mock()
        mock_fromarray.return_value = mock_img

        # Mock ffmpeg encoding
        mock_encode.return_value = True

        # Execute
        result = export_episode_video(
            episode_id=100,
            database_path=db_path,
            recordings_base_dir=recordings_dir,
            output_path=output_path,
            fps=30,
            dpi=100,
            run_id="replay-test",
            lane=0,
        )

        # Verify success
        assert result is True

        # Verify replay loaded
        mock_replay_class.assert_called_once_with(db_path, recordings_dir, run_id="replay-test", lane=0)
        mock_replay.load_episode.assert_called_once_with(100)

        # Verify renderer initialized with correct grid size
        mock_renderer_class.assert_called_once_with(width=8, height=8, dpi=100, style="dark")

        # Verify all frames rendered
        assert mock_renderer.render_frame.call_count == 5
        assert mock_replay.seek.call_count == 5

        # Verify encoding called
        mock_encode.assert_called_once()

    @patch("townlet.recording.video_export.ReplayManager")
    def test_export_failure_episode_load_failed(self, mock_replay_class, temp_test_dir):
        """Should return False when episode load fails."""
        from townlet.recording.video_export import export_episode_video

        # Mock replay load failure
        mock_replay = Mock()
        mock_replay_class.return_value = mock_replay
        mock_replay.load_episode.return_value = False

        result = export_episode_video(
            episode_id=999,
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_path=temp_test_dir / "output.mp4",
            run_id="replay-test",
            lane=0,
        )

        assert result is False

    @patch("townlet.recording.video_export.ReplayManager")
    def test_export_failure_metadata_missing(self, mock_replay_class, temp_test_dir):
        """Should return False when metadata is None."""
        from townlet.recording.video_export import export_episode_video

        mock_replay = Mock()
        mock_replay_class.return_value = mock_replay
        mock_replay.load_episode.return_value = True
        mock_replay.get_metadata.return_value = None  # Metadata missing

        result = export_episode_video(
            episode_id=100,
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_path=temp_test_dir / "output.mp4",
            run_id="replay-test",
            lane=0,
        )

        assert result is False

    @patch("townlet.recording.video_export.ReplayManager")
    @patch("townlet.recording.video_export.EpisodeVideoRenderer")
    @patch("PIL.Image.fromarray")
    def test_export_renders_the_recorded_extent_not_a_guess(self, mock_fromarray, mock_renderer_class, mock_replay_class, temp_test_dir):
        """The renderer takes the recording's own arena, even where affordance coordinates suggest another."""
        from townlet.recording.video_export import export_episode_video

        output_path = temp_test_dir / "output.mp4"

        mock_replay = Mock()
        mock_replay_class.return_value = mock_replay
        mock_replay.load_episode.return_value = True
        mock_replay.get_metadata.return_value = {"curriculum_stage": 1, "substrate": make_recording_grid([4, 6])}
        mock_replay.get_affordances.return_value = {"Bed": [2, 3], "Job": [1, 5]}
        mock_replay.get_total_steps.return_value = 0  # No frames to render

        with patch("townlet.recording.video_export._encode_video_ffmpeg", return_value=True):
            output_path.touch()
            export_episode_video(
                episode_id=100,
                database_path=temp_test_dir / "test.db",
                recordings_base_dir=temp_test_dir / "recordings",
                output_path=output_path,
                run_id="replay-test",
                lane=0,
            )

        mock_renderer_class.assert_called_once()
        assert (mock_renderer_class.call_args[1]["width"], mock_renderer_class.call_args[1]["height"]) == (4, 6)

    @pytest.mark.parametrize("substrate", [{"kind": "aspatial", "rank": 0}, make_recording_grid([5, 5, 5, 5])])
    @patch("townlet.recording.video_export.ReplayManager")
    @patch("townlet.recording.video_export.EpisodeVideoRenderer")
    def test_export_refuses_a_recording_without_a_2d_grid(self, mock_renderer_class, mock_replay_class, substrate, temp_test_dir):
        from townlet.recording.video_export import export_episode_video

        mock_replay = Mock()
        mock_replay_class.return_value = mock_replay
        mock_replay.load_episode.return_value = True
        mock_replay.get_metadata.return_value = {"curriculum_stage": 1, "substrate": substrate}
        mock_replay.get_affordances.return_value = {}
        mock_replay.get_total_steps.return_value = 0

        result = export_episode_video(
            episode_id=100,
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_path=temp_test_dir / "output.mp4",
            run_id="replay-test",
            lane=0,
        )
        assert result is False
        mock_renderer_class.assert_not_called()

    @patch("townlet.recording.video_export.ReplayManager")
    @patch("townlet.recording.video_export.EpisodeVideoRenderer")
    @patch("townlet.recording.video_export._encode_video_ffmpeg")
    @patch("PIL.Image.fromarray")
    def test_export_failure_step_data_missing(self, mock_fromarray, mock_encode, mock_renderer_class, mock_replay_class, temp_test_dir):
        """Should return False when step data retrieval fails."""
        from townlet.recording.video_export import export_episode_video

        mock_replay = Mock()
        mock_replay_class.return_value = mock_replay
        mock_replay.load_episode.return_value = True
        mock_replay.get_metadata.return_value = {"curriculum_stage": 2, "substrate": make_recording_grid([8, 8])}
        mock_replay.get_affordances.return_value = {"Bed": [2, 3]}
        mock_replay.get_total_steps.return_value = 3
        mock_replay.get_current_step.return_value = None  # Step data missing

        result = export_episode_video(
            episode_id=100,
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_path=temp_test_dir / "output.mp4",
            run_id="replay-test",
            lane=0,
        )

        assert result is False

    @patch("townlet.recording.video_export.ReplayManager")
    @patch("townlet.recording.video_export.EpisodeVideoRenderer")
    @patch("townlet.recording.video_export._encode_video_ffmpeg")
    @patch("PIL.Image.fromarray")
    def test_export_failure_encoding_failed(self, mock_fromarray, mock_encode, mock_renderer_class, mock_replay_class, temp_test_dir):
        """Should return False when ffmpeg encoding fails."""
        from townlet.recording.video_export import export_episode_video

        mock_replay = Mock()
        mock_replay_class.return_value = mock_replay
        mock_replay.load_episode.return_value = True
        mock_replay.get_metadata.return_value = {"curriculum_stage": 2, "substrate": make_recording_grid([8, 8])}
        mock_replay.get_affordances.return_value = {"Bed": [2, 3]}
        mock_replay.get_total_steps.return_value = 2
        mock_replay.get_current_step.return_value = {
            "step": 0,
            "position": [3, 4],
            "meters": [0.5] * 8,
            "action": 0,
            "reward": 1.0,
        }

        mock_renderer = Mock()
        mock_renderer_class.return_value = mock_renderer
        mock_renderer.render_frame.return_value = np.zeros((900, 1600, 3), dtype=np.uint8)

        # Encoding fails
        mock_encode.return_value = False

        result = export_episode_video(
            episode_id=100,
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_path=temp_test_dir / "output.mp4",
            run_id="replay-test",
            lane=0,
        )

        assert result is False

    @patch("townlet.recording.video_export.ReplayManager")
    @patch("townlet.recording.video_export.EpisodeVideoRenderer")
    @patch("townlet.recording.video_export._encode_video_ffmpeg")
    @patch("PIL.Image.fromarray")
    def test_export_custom_style_and_dpi(self, mock_fromarray, mock_encode, mock_renderer_class, mock_replay_class, temp_test_dir):
        """Should pass custom style and DPI to renderer."""
        from townlet.recording.video_export import export_episode_video

        output_path = temp_test_dir / "output.mp4"
        output_path.touch()

        mock_replay = Mock()
        mock_replay_class.return_value = mock_replay
        mock_replay.load_episode.return_value = True
        mock_replay.get_metadata.return_value = {"curriculum_stage": 1, "substrate": make_recording_grid([8, 8])}
        mock_replay.get_affordances.return_value = {}
        mock_replay.get_total_steps.return_value = 0

        mock_encode.return_value = True

        export_episode_video(
            episode_id=100,
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_path=output_path,
            style="light",  # Custom style
            dpi=150,  # Custom DPI
            run_id="replay-test",
            lane=0,
        )

        # Verify renderer called with custom parameters
        mock_renderer_class.assert_called_once_with(width=8, height=8, dpi=150, style="light")


# =============================================================================
# _ENCODE_VIDEO_FFMPEG TESTS
# =============================================================================


class TestEncodeVideoFFmpeg:
    """Test _encode_video_ffmpeg() function with subprocess mocking."""

    @patch("townlet.recording.video_export.subprocess.run")
    def test_encode_success(self, mock_run, temp_test_dir):
        """Should successfully encode video when ffmpeg succeeds."""
        from townlet.recording.video_export import _encode_video_ffmpeg

        frames_dir = temp_test_dir / "frames"
        frames_dir.mkdir()
        output_path = temp_test_dir / "output.mp4"

        # Mock ffmpeg availability check (success)
        # Mock ffmpeg encoding (success)
        mock_run.side_effect = [
            Mock(returncode=0),  # Version check
            Mock(returncode=0),  # Encoding
        ]

        result = _encode_video_ffmpeg(frames_dir, output_path, fps=30, speed=1.0)

        assert result is True
        assert mock_run.call_count == 2

        # Verify ffmpeg command structure
        encoding_call = mock_run.call_args_list[1]
        cmd = encoding_call[0][0]
        assert "ffmpeg" in cmd
        assert "-framerate" in cmd
        assert "30" in cmd
        assert "-c:v" in cmd
        assert "libx264" in cmd

    @patch("townlet.recording.video_export.subprocess.run")
    def test_encode_ffmpeg_not_found(self, mock_run, temp_test_dir):
        """Should return False when ffmpeg is not installed."""
        from townlet.recording.video_export import _encode_video_ffmpeg

        # Mock ffmpeg not found
        mock_run.side_effect = FileNotFoundError("ffmpeg not found")

        result = _encode_video_ffmpeg(temp_test_dir / "frames", temp_test_dir / "output.mp4")

        assert result is False

    @patch("townlet.recording.video_export.subprocess.run")
    def test_encode_ffmpeg_version_check_failed(self, mock_run, temp_test_dir):
        """Should return False when ffmpeg version check fails."""
        from townlet.recording.video_export import _encode_video_ffmpeg

        # Mock ffmpeg version check failure
        mock_run.side_effect = subprocess.CalledProcessError(1, "ffmpeg")

        result = _encode_video_ffmpeg(temp_test_dir / "frames", temp_test_dir / "output.mp4")

        assert result is False

    @patch("townlet.recording.video_export.subprocess.run")
    def test_encode_ffmpeg_encoding_failed(self, mock_run, temp_test_dir):
        """Should return False when ffmpeg encoding fails."""
        from townlet.recording.video_export import _encode_video_ffmpeg

        # Mock version check success, encoding failure
        mock_run.side_effect = [
            Mock(returncode=0),  # Version check
            subprocess.CalledProcessError(1, "ffmpeg", stderr="Encoding error"),
        ]

        result = _encode_video_ffmpeg(temp_test_dir / "frames", temp_test_dir / "output.mp4")

        assert result is False

    @patch("townlet.recording.video_export.subprocess.run")
    def test_encode_speed_adjustment(self, mock_run, temp_test_dir):
        """Should adjust FPS based on speed multiplier."""
        from townlet.recording.video_export import _encode_video_ffmpeg

        mock_run.side_effect = [
            Mock(returncode=0),  # Version check
            Mock(returncode=0),  # Encoding
        ]

        _encode_video_ffmpeg(
            temp_test_dir / "frames",
            temp_test_dir / "output.mp4",
            fps=30,
            speed=2.0,  # 2x speed
        )

        # Verify effective FPS = 30 * 2.0 = 60
        encoding_call = mock_run.call_args_list[1]
        cmd = encoding_call[0][0]
        framerate_idx = cmd.index("-framerate")
        assert cmd[framerate_idx + 1] == "60"

    @patch("townlet.recording.video_export.subprocess.run")
    def test_encode_custom_fps(self, mock_run, temp_test_dir):
        """Should use custom FPS value."""
        from townlet.recording.video_export import _encode_video_ffmpeg

        mock_run.side_effect = [
            Mock(returncode=0),
            Mock(returncode=0),
        ]

        _encode_video_ffmpeg(
            temp_test_dir / "frames",
            temp_test_dir / "output.mp4",
            fps=60,  # Custom FPS
            speed=1.0,
        )

        encoding_call = mock_run.call_args_list[1]
        cmd = encoding_call[0][0]
        framerate_idx = cmd.index("-framerate")
        assert cmd[framerate_idx + 1] == "60"


# =============================================================================
# BATCH_EXPORT_VIDEOS TESTS
# =============================================================================


class TestBatchExportVideos:
    """Test batch_export_videos() function."""

    @patch("townlet.recording.video_export.ReplayManager", new_callable=MagicMock)
    @patch("townlet.recording.video_export._export_replay")
    def test_batch_export_success(self, mock_export, mock_reader_class, temp_test_dir):
        """Should export multiple episodes and return success count."""
        from townlet.recording.video_export import batch_export_videos

        mock_reader_class.return_value.list_recordings.return_value = [
            {"episode_id": 100},
            {"episode_id": 200},
            {"episode_id": 300},
        ]

        # Mock export success
        mock_export.return_value = True

        result = batch_export_videos(
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_dir=temp_test_dir / "videos",
            run_id="replay-test",
            lane=0,
        )

        # Should export 3 videos
        assert result == 3
        assert mock_export.call_count == 3

        # Verify output directory created
        assert (temp_test_dir / "videos").exists()

    @patch("townlet.recording.video_export.ReplayManager", new_callable=MagicMock)
    @patch("townlet.recording.video_export._export_replay")
    def test_batch_export_partial_failures(self, mock_export, mock_reader_class, temp_test_dir):
        """Should count only successful exports."""
        from townlet.recording.video_export import batch_export_videos

        mock_reader_class.return_value.list_recordings.return_value = [
            {"episode_id": 100},
            {"episode_id": 200},
            {"episode_id": 300},
        ]

        # Mock mixed success/failure
        mock_export.side_effect = [True, False, True]  # 2 successes, 1 failure

        result = batch_export_videos(
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_dir=temp_test_dir / "videos",
            run_id="replay-test",
            lane=0,
        )

        # Should return 2 (only successful exports)
        assert result == 2

    @patch("townlet.recording.video_export.ReplayManager", new_callable=MagicMock)
    @patch("townlet.recording.video_export._export_replay")
    def test_batch_export_with_filters(self, mock_export, mock_reader_class, temp_test_dir):
        """Should pass filters to database query."""
        from townlet.recording.video_export import batch_export_videos

        mock_reader_class.return_value.list_recordings.return_value = []

        batch_export_videos(
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_dir=temp_test_dir / "videos",
            stage=2,
            reason="high_reward",
            min_reward=50.0,
            max_reward=100.0,
            limit=10,
            run_id="replay-test",
            lane=0,
        )

        mock_reader_class.assert_called_once_with(temp_test_dir / "test.db", temp_test_dir / "recordings", run_id="replay-test", lane=0)
        # Verify filters passed to the scoped reader
        mock_reader_class.return_value.list_recordings.assert_called_once_with(
            stage=2,
            reason="high_reward",
            min_reward=50.0,
            max_reward=100.0,
            limit=10,
        )

    @patch("townlet.recording.video_export.ReplayManager", new_callable=MagicMock)
    @patch("townlet.recording.video_export._export_replay")
    def test_batch_export_custom_rendering_params(self, mock_export, mock_reader_class, temp_test_dir):
        """Should pass custom rendering parameters to export function."""
        from townlet.recording.video_export import batch_export_videos

        mock_reader_class.return_value.list_recordings.return_value = [{"episode_id": 100}]
        mock_export.return_value = True

        batch_export_videos(
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_dir=temp_test_dir / "videos",
            fps=60,  # Custom FPS
            speed=2.0,  # Custom speed
            dpi=150,  # Custom DPI
            style="light",  # Custom style
            run_id="replay-test",
            lane=0,
        )

        # Verify custom parameters passed to export
        call_args = mock_export.call_args
        assert call_args[1]["fps"] == 60
        assert call_args[1]["speed"] == 2.0
        assert call_args[1]["dpi"] == 150
        assert call_args[1]["style"] == "light"

    @patch("townlet.recording.video_export.ReplayManager", new_callable=MagicMock)
    @patch("townlet.recording.video_export._export_replay")
    def test_batch_export_output_filename_format(self, mock_export, mock_reader_class, temp_test_dir):
        """Should generate correct output filenames."""
        from townlet.recording.video_export import batch_export_videos

        mock_reader_class.return_value.list_recordings.return_value = [
            {"episode_id": 42},
            {"episode_id": 1000},
        ]
        mock_export.return_value = True

        batch_export_videos(
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_dir=temp_test_dir / "videos",
            run_id="replay-test",
            lane=0,
        )

        # Verify output paths have correct format
        calls = mock_export.call_args_list
        assert calls[0].args[2] == temp_test_dir / "videos" / "episode_000042.mp4"
        assert calls[1].args[2] == temp_test_dir / "videos" / "episode_001000.mp4"

    @patch("townlet.recording.video_export.ReplayManager", new_callable=MagicMock)
    def test_batch_export_no_recordings_found(self, mock_reader_class, temp_test_dir):
        """Should return 0 when no recordings match filters."""
        from townlet.recording.video_export import batch_export_videos

        mock_reader_class.return_value.list_recordings.return_value = []  # No recordings

        result = batch_export_videos(
            database_path=temp_test_dir / "test.db",
            recordings_base_dir=temp_test_dir / "recordings",
            output_dir=temp_test_dir / "videos",
            run_id="replay-test",
            lane=0,
        )

        assert result == 0


def test_batch_reuses_one_replay_reader_for_query_and_children(tmp_path, monkeypatch):
    from townlet.recording import video_export

    reader = Mock()
    events = []

    def list_recordings(**_):
        events.append("list")
        return [{"episode_id": 2}, {"episode_id": 1}]

    def child_export(replay, episode, output, **_):
        assert replay is reader
        events.append(episode)
        return True

    reader.list_recordings.side_effect = list_recordings
    open_reader = Mock(return_value=reader)
    monkeypatch.setattr(video_export, "ReplayManager", open_reader)
    monkeypatch.setattr(video_export, "_export_replay", child_export)
    assert video_export.batch_export_videos(tmp_path / "demo.db", tmp_path, tmp_path / "videos", run_id="replay-test", lane=0) == 2
    open_reader.assert_called_once_with(tmp_path / "demo.db", tmp_path, run_id="replay-test", lane=0)
    assert events == ["list", 2, 1]


@pytest.mark.parametrize("corrupt", [False, True])
def test_real_video_ingress_is_read_only_and_closes_query_before_rendering(tmp_path, monkeypatch, corrupt):
    from tests.test_townlet.utils.builders import make_test_recording_payload
    from tests.test_townlet.utils.recording_index import index_fixture
    from townlet.demo.database import DemoDatabase, demo_family_snapshot
    from townlet.recording import video_export

    metrics = tmp_path / "demo.db"
    artifact = tmp_path / "episode.msgpack.lz4"
    payload = make_test_recording_payload(episode_id=1, completion_reason="budget")
    artifact.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
    with DemoDatabase(metrics) as db:
        index_fixture(db, artifact, root=tmp_path, run_id="replay-test", lane=0, reason="periodic")
    if corrupt:
        artifact.write_bytes(artifact.read_bytes() + b"corrupt")
    paths = [metrics, metrics.with_name(metrics.name + ".recordings.sqlite3"), artifact]
    before = [demo_family_snapshot(path) for path in paths]
    connections = []
    real_connect = sqlite3.connect

    def observe_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    def check_closed():
        assert connections
        for connection in connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")

    def encode(_frames, output, **_):
        check_closed()
        output.write_bytes(b"encoded")
        return True

    monkeypatch.setattr(sqlite3, "connect", observe_connect)
    monkeypatch.setattr(DemoDatabase, "__init__", Mock(side_effect=AssertionError("Writable open during video export")))
    renderer = Mock()
    renderer.render_frame.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(video_export, "EpisodeVideoRenderer", Mock(return_value=renderer))
    monkeypatch.setattr(video_export, "_encode_video_ffmpeg", encode)
    output = tmp_path / "video.mp4"
    assert video_export.export_episode_video(1, metrics, tmp_path, output, run_id="replay-test", lane=0) is not corrupt
    assert output.exists() is not corrupt
    check_closed()
    assert [demo_family_snapshot(path) for path in paths] == before


@pytest.mark.parametrize("reader", ["list", "replay", "video", "batch", "batch-cli"])
def test_real_format_four_row_refuses_with_version_diagnostic(tmp_path, caplog, monkeypatch, reader):
    import hashlib
    import json
    from contextlib import closing

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from tests.test_townlet.utils.recording_index import index_fixture
    from townlet.demo.database import DemoDatabase
    from townlet.recording.replay import ReplayManager
    from townlet.recording.video_export import batch_export_videos, export_episode_video

    episode = 7
    run_id = "replay-test"
    metrics, artifact = tmp_path / "demo.db", tmp_path / "episode.msgpack.lz4"
    payload = make_test_recording_payload(episode_id=episode, completion_reason="budget")
    artifact.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
    with DemoDatabase(metrics) as db:
        index_fixture(db, artifact, root=tmp_path, run_id=run_id, lane=0, reason="periodic")
        index = db.owned_family_paths[1]

    # Format 4 used the same index DDL, but stored grid_extent instead of substrate and meter_names.
    payload["version"] = 4
    metadata = payload["metadata"]
    metadata["grid_extent"] = metadata.pop("substrate")["sizes"]
    del metadata["meter_names"]
    raw = msgpack.packb(payload, use_bin_type=True)
    compressed = lz4.frame.compress(raw)
    artifact.write_bytes(compressed)
    with closing(sqlite3.connect(index)) as conn:
        conn.execute(
            "UPDATE recordings SET file_sha256=?, file_size_bytes=?, compressed_size_bytes=?, metadata_json=?",
            (hashlib.sha256(compressed).hexdigest(), len(raw), len(compressed), json.dumps(metadata)),
        )
        conn.commit()

    message = "Unsupported recording format version 4; expected 6"
    replay = ReplayManager(metrics, tmp_path, run_id=run_id, lane=0)
    output = tmp_path / "video.mp4"
    if reader == "list":
        with pytest.raises(ValueError, match=message):
            replay.list_recordings()
    elif reader == "replay":
        assert not replay.load_episode(episode)
    elif reader == "video":
        assert not export_episode_video(episode, metrics, tmp_path, output, run_id=run_id, lane=0)
    elif reader == "batch":
        assert batch_export_videos(metrics, tmp_path, tmp_path / "videos", run_id=run_id, lane=0) == 0
        assert not (tmp_path / "videos").exists()
    else:
        import sys

        from townlet.recording.__main__ import main

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "townlet.recording",
                "batch",
                "--run-id",
                run_id,
                "--lane",
                "0",
                "--database",
                str(metrics),
                "--recordings",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "videos"),
            ],
        )
        assert main() == 1
        assert not (tmp_path / "videos").exists()
    if reader != "list":
        assert message in caplog.text
    assert not output.exists()
