"""Comprehensive unit tests for video_export.py module.

This test suite focuses on testing video export logic with mocked dependencies
to achieve 70%+ coverage without requiring FFmpeg installation.

Test Coverage:
- export_episode_video() success and error paths
- _encode_video_ffmpeg() and ffmpeg_available() with subprocess mocking
- batch_export_videos() filtering and iteration
- Grid size auto-detection logic
- Error handling for missing dependencies
"""

import sqlite3
import subprocess
import sys
from unittest.mock import MagicMock, Mock, patch

import lz4.frame
import msgpack
import numpy as np
import pytest

from tests.test_townlet.utils.builders import make_recording_grid
from tests.test_townlet.utils.demo_db import recording_index_path


@pytest.fixture(autouse=True)
def ffmpeg_present(monkeypatch):
    """This box need not have ffmpeg: exports see it as present unless a test says otherwise."""
    from townlet.recording import video_export

    monkeypatch.setattr(video_export, "ffmpeg_available", lambda: True, raising=False)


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
            "state": [0.8, 0.7, 0.6, 0.5, 0.9, 0.8, 0.7, 0.6],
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
            presentation=None,
        )

        # Verify success
        assert result is True

        # Verify replay loaded
        mock_replay_class.assert_called_once_with(db_path, recordings_dir, run_id="replay-test", lane=0)
        mock_replay.load_episode.assert_called_once_with(100)

        # Verify renderer initialized with correct grid size
        mock_renderer_class.assert_called_once_with(width=8, height=8, presentation=None, dpi=100, style="dark")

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
            presentation=None,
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
            presentation=None,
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
                presentation=None,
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
            presentation=None,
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
            presentation=None,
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
            "state": [0.5] * 8,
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
            presentation=None,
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
            presentation=None,
        )

        # Verify renderer called with custom parameters
        mock_renderer_class.assert_called_once_with(width=8, height=8, presentation=None, dpi=150, style="light")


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
        mock_run.return_value = Mock(returncode=0)

        result = _encode_video_ffmpeg(frames_dir, output_path, fps=30, speed=1.0)

        assert result is True
        assert mock_run.call_count == 1, "Availability is checked before rendering, not again by the encoder"

        # Verify ffmpeg command structure
        cmd = mock_run.call_args_list[0][0][0]
        assert "ffmpeg" in cmd
        assert "-framerate" in cmd
        assert "30" in cmd
        assert "-c:v" in cmd
        assert "libx264" in cmd

    @patch("townlet.recording.video_export.subprocess.run")
    def test_encode_ffmpeg_encoding_failed(self, mock_run, temp_test_dir):
        """Should return False when ffmpeg encoding fails."""
        from townlet.recording.video_export import _encode_video_ffmpeg

        mock_run.side_effect = subprocess.CalledProcessError(1, "ffmpeg", stderr="Encoding error")

        result = _encode_video_ffmpeg(temp_test_dir / "frames", temp_test_dir / "output.mp4", fps=30, speed=1.0)

        assert result is False

    @pytest.mark.parametrize(
        ("fps", "speed", "rate"),
        [(30, 2.0, "60"), (60, 1.0, "60"), (30, 0.25, "15/2"), (1, 0.1, "1/10"), (24, 1.5, "36")],
    )
    @patch("townlet.recording.video_export.subprocess.run")
    def test_encode_passes_the_exact_playback_rate(self, mock_run, temp_test_dir, fps, speed, rate):
        """The rate is fps x speed, exact: never truncated to an integer (0.25 x 30 is 7.5, not 7)."""
        from townlet.recording.video_export import _encode_video_ffmpeg

        mock_run.return_value = Mock(returncode=0)
        _encode_video_ffmpeg(temp_test_dir / "frames", temp_test_dir / "output.mp4", fps=fps, speed=speed)

        cmd = mock_run.call_args_list[0][0][0]
        assert cmd[cmd.index("-framerate") + 1] == rate


class TestFFmpegAvailability:
    """ffmpeg_available() is the one availability check."""

    @pytest.fixture(autouse=True)
    def ffmpeg_present(self):
        """Exercise the real check (overrides the module's always-present fixture)."""

    @pytest.mark.parametrize("failure", [FileNotFoundError("ffmpeg not found"), subprocess.CalledProcessError(1, "ffmpeg")])
    @patch("townlet.recording.video_export.subprocess.run")
    def test_missing_or_broken_ffmpeg_is_unavailable(self, mock_run, failure):
        from townlet.recording.video_export import ffmpeg_available

        mock_run.side_effect = failure
        assert ffmpeg_available() is False

    @patch("townlet.recording.video_export.subprocess.run")
    def test_answering_ffmpeg_is_available(self, mock_run):
        from townlet.recording.video_export import ffmpeg_available

        mock_run.return_value = Mock(returncode=0)
        assert ffmpeg_available() is True
        assert mock_run.call_args[0][0] == ["ffmpeg", "-version"]


class TestExportPreconditions:
    """Missing ffmpeg and invalid rates refuse before any recording is read or frame rendered (#104)."""

    @pytest.mark.parametrize("batch", [False, True])
    def test_missing_ffmpeg_refuses_before_reading_or_rendering(self, monkeypatch, temp_test_dir, batch):
        from townlet.recording import video_export

        reader, renderer = Mock(), Mock()
        monkeypatch.setattr(video_export, "ffmpeg_available", Mock(return_value=False), raising=False)
        monkeypatch.setattr(video_export, "ReplayManager", reader)
        monkeypatch.setattr(video_export, "EpisodeVideoRenderer", renderer)
        if batch:
            result = video_export.batch_export_videos(
                temp_test_dir / "demo.db", temp_test_dir, temp_test_dir / "videos", run_id="replay-test", lane=0, presentation=None
            )
            assert result == 0
            assert not (temp_test_dir / "videos").exists()
        else:
            result = video_export.export_episode_video(
                1, temp_test_dir / "demo.db", temp_test_dir, temp_test_dir / "video.mp4", run_id="replay-test", lane=0, presentation=None
            )
            assert result is False
        reader.assert_not_called()
        renderer.assert_not_called()
        video_export.ffmpeg_available.assert_called_once_with()

    def test_batch_checks_ffmpeg_once_not_per_episode(self, monkeypatch, temp_test_dir):
        from townlet.recording import video_export

        available = Mock(return_value=True)
        reader = Mock()
        reader.return_value.list_recordings.return_value = [{"episode_id": 2}, {"episode_id": 1}]
        monkeypatch.setattr(video_export, "ffmpeg_available", available, raising=False)
        monkeypatch.setattr(video_export, "ReplayManager", reader)
        monkeypatch.setattr(video_export, "_export_replay", Mock(return_value=True))
        assert (
            video_export.batch_export_videos(
                temp_test_dir / "demo.db", temp_test_dir, temp_test_dir / "v", run_id="r", lane=0, presentation=None
            )
            == 2
        )
        available.assert_called_once_with()

    @pytest.mark.parametrize(
        ("fps", "speed"), [(0, 1.0), (-30, 1.0), (30, 0.0), (30, -1.0), (30, float("nan")), (30, float("inf")), (30.0, 1.0), (True, 1.0)]
    )
    @pytest.mark.parametrize("batch", [False, True])
    def test_invalid_rate_refuses_before_any_work(self, monkeypatch, temp_test_dir, fps, speed, batch):
        from townlet.recording import video_export

        available, reader = Mock(return_value=True), Mock()
        monkeypatch.setattr(video_export, "ffmpeg_available", available, raising=False)
        monkeypatch.setattr(video_export, "ReplayManager", reader)
        with pytest.raises(ValueError, match="fps|speed"):
            if batch:
                video_export.batch_export_videos(
                    temp_test_dir / "demo.db",
                    temp_test_dir,
                    temp_test_dir / "v",
                    fps=fps,
                    speed=speed,
                    run_id="r",
                    lane=0,
                    presentation=None,
                )
            else:
                video_export.export_episode_video(
                    1,
                    temp_test_dir / "demo.db",
                    temp_test_dir,
                    temp_test_dir / "o.mp4",
                    fps=fps,
                    speed=speed,
                    run_id="r",
                    lane=0,
                    presentation=None,
                )
        available.assert_not_called()
        reader.assert_not_called()


class TestCommandLine:
    """The CLI configures logging in main, from --verbose, and validates rates in argparse (#104)."""

    @staticmethod
    def _argv(command, tmp_path, *extra):
        common = ["--run-id", "r", "--lane", "0", "--database", str(tmp_path / "demo.db"), "--recordings", str(tmp_path)]
        if command == "export":
            return ["export", "1", *common, "--output", str(tmp_path / "o.mp4"), *extra]
        return ["batch", *common, "--output-dir", str(tmp_path / "videos"), *extra]

    def test_importing_the_cli_configures_no_logging(self):
        import importlib
        import logging

        import townlet.recording.__main__ as cli

        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        importlib.reload(cli)
        assert list(root.handlers) == handlers and root.level == level

    @pytest.mark.parametrize("command", ["export", "batch"])
    def test_a_missing_recording_extra_is_reported_by_name(self, monkeypatch, tmp_path, caplog, command):
        from townlet.recording import __main__ as cli

        for name in ("townlet.recording.video_export", "townlet.recording.video_renderer"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setitem(sys.modules, "matplotlib", None)

        assert cli.main(self._argv(command, tmp_path)) == 1
        assert "`recording` extra" in caplog.text and "matplotlib" in caplog.text

    def test_help_works_without_the_recording_extra(self):
        """A fresh interpreter: a module already imported here would hide a top-level import."""
        script = (
            "import runpy, sys\n"
            "sys.modules['matplotlib'] = sys.modules['PIL'] = None\n"
            "sys.argv = ['townlet.recording', '--help']\n"
            "runpy.run_module('townlet.recording', run_name='__main__')\n"
        )
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        assert "batch" in done.stdout

    @pytest.mark.parametrize("command", ["export", "batch"])
    @pytest.mark.parametrize("verbose", [False, True])
    def test_verbose_sets_the_root_level(self, monkeypatch, tmp_path, command, verbose):
        import logging

        from townlet.recording import __main__ as cli

        monkeypatch.setattr(cli, "export_episode_video", Mock(return_value=False))
        monkeypatch.setattr(cli, "batch_export_videos", Mock(return_value=0))
        root = logging.getLogger()
        saved = list(root.handlers), root.level
        try:
            monkeypatch.setattr(sys, "argv", ["townlet.recording", *self._argv(command, tmp_path, *(["--verbose"] if verbose else []))])
            assert cli.main() == 1
            assert root.level == (logging.INFO if verbose else logging.WARNING)
        finally:
            root.handlers[:] = saved[0]
            root.setLevel(saved[1])

    @pytest.mark.parametrize("command", ["export", "batch"])
    @pytest.mark.parametrize("flag", [("--fps", "0"), ("--fps", "-5"), ("--speed", "0"), ("--speed", "-1"), ("--speed", "nan")])
    def test_invalid_rates_are_refused_by_the_parser(self, monkeypatch, tmp_path, command, flag):
        from townlet.recording import __main__ as cli

        export, batch = Mock(), Mock()
        monkeypatch.setattr(cli, "export_episode_video", export)
        monkeypatch.setattr(cli, "batch_export_videos", batch)
        with pytest.raises(SystemExit) as exited:
            monkeypatch.setattr(sys, "argv", ["townlet.recording", *self._argv(command, tmp_path, *flag)])
            cli.main()
        assert exited.value.code == 2
        export.assert_not_called()
        batch.assert_not_called()

    @staticmethod
    def _exporter(cli, monkeypatch, command):
        """Stand in for the export the command runs, reporting success."""
        exporter = Mock(return_value=1)
        monkeypatch.setattr(cli, {"export": "export_episode_video", "batch": "batch_export_videos"}[command], exporter)
        return exporter

    @pytest.mark.parametrize("command", ["export", "batch"])
    def test_the_named_pack_supplies_the_presentation(self, monkeypatch, tmp_path, capsys, command):
        from townlet.recording import __main__ as cli

        exporter = self._exporter(cli, monkeypatch, command)
        assert cli.main(self._argv(command, tmp_path, "--config", "configs/default_curriculum")) == 0
        assert exporter.call_args.kwargs["presentation"].meters["energy"].label == "Energy"
        assert "neutral" not in capsys.readouterr().out

    @pytest.mark.parametrize("command", ["export", "batch"])
    @pytest.mark.parametrize(
        ("extra", "reason"),
        [((), "no presentation was given"), (("--config", "configs/reference/dispatch_a"), "dispatch_a declares no presentation")],
    )
    def test_the_output_says_why_colours_are_neutral(self, monkeypatch, tmp_path, capsys, command, extra, reason):
        from townlet.recording import __main__ as cli

        exporter = self._exporter(cli, monkeypatch, command)
        assert cli.main(self._argv(command, tmp_path, *extra)) == 0
        assert exporter.call_args.kwargs["presentation"] is None
        output = capsys.readouterr().out
        assert "Colours are neutral" in output and reason in output

    @pytest.mark.parametrize("command", ["export", "batch"])
    def test_an_unusable_pack_exports_nothing(self, monkeypatch, tmp_path, caplog, command):
        from townlet.recording import __main__ as cli

        exporter = self._exporter(cli, monkeypatch, command)
        assert cli.main(self._argv(command, tmp_path, "--config", str(tmp_path / "missing"))) == 1
        exporter.assert_not_called()
        assert "Could not read the presentation" in caplog.text

    @pytest.mark.parametrize("name", ["export_episode_video", "batch_export_videos"])
    def test_the_export_functions_require_a_presentation_or_none(self, name):
        import inspect

        from townlet.recording import video_export

        assert inspect.signature(getattr(video_export, name)).parameters["presentation"].default is inspect.Parameter.empty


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
            presentation=None,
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
            presentation=None,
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
            presentation=None,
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
            presentation=None,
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
            presentation=None,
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
            presentation=None,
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
    assert (
        video_export.batch_export_videos(
            tmp_path / "demo.db", tmp_path, tmp_path / "videos", run_id="replay-test", lane=0, presentation=None
        )
        == 2
    )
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
    assert video_export.export_episode_video(1, metrics, tmp_path, output, run_id="replay-test", lane=0, presentation=None) is not corrupt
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
        index = recording_index_path(db)

    # Format 4 used the same index DDL, but stored grid_extent instead of substrate and meter_names.
    payload["version"] = 4
    metadata = payload["metadata"]
    metadata["grid_extent"] = metadata.pop("substrate")["sizes"]
    del metadata["state_names"]
    raw = msgpack.packb(payload, use_bin_type=True)
    compressed = lz4.frame.compress(raw)
    artifact.write_bytes(compressed)
    with closing(sqlite3.connect(index)) as conn:
        conn.execute(
            "UPDATE recordings SET file_sha256=?, file_size_bytes=?, compressed_size_bytes=?, metadata_json=?",
            (hashlib.sha256(compressed).hexdigest(), len(raw), len(compressed), json.dumps(metadata)),
        )
        conn.commit()

    from townlet.recording.data_structures import RECORDING_FORMAT_VERSION

    message = f"Unsupported recording format version 4; expected {RECORDING_FORMAT_VERSION}"
    replay = ReplayManager(metrics, tmp_path, run_id=run_id, lane=0)
    output = tmp_path / "video.mp4"
    if reader == "list":
        with pytest.raises(ValueError, match=message):
            replay.list_recordings()
    elif reader == "replay":
        assert not replay.load_episode(episode)
    elif reader == "video":
        assert not export_episode_video(episode, metrics, tmp_path, output, run_id=run_id, lane=0, presentation=None)
    elif reader == "batch":
        assert batch_export_videos(metrics, tmp_path, tmp_path / "videos", run_id=run_id, lane=0, presentation=None) == 0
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
