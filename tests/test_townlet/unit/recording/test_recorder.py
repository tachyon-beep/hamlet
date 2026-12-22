"""Recorder admission, writer selection, queue transport and artifact regressions."""

import hashlib
import queue
import threading
from contextlib import nullcontext
from unittest.mock import Mock, patch

import lz4.frame
import msgpack
import pytest
import torch

from tests.test_townlet.helpers.recorded_facts import step_facts
from tests.test_townlet.utils.builders import (
    TEST_METER_BOUNDS,
    TEST_METER_NAMES,
    make_recording_grid,
    make_test_episode_metadata,
    make_test_recorded_step,
)
from tests.test_townlet.utils.recording_config import recording_config
from townlet.environment.reward_ledger import derive_composition
from townlet.recording.data_structures import RECORDING_FORMAT_VERSION, EpisodeEndMarker, EpisodeMetadata, RecordedStep
from townlet.recording.receipts import RecordingTicket


def _writer(recording_output_dir, config, *, database=None, output_dir=None):
    from townlet.recording.recorder import RecordingWriter

    return RecordingWriter(
        queue.Queue(),
        config,
        recording_output_dir if output_dir is None else output_dir,
        database,
        None,
        run_id="unit-run",
        lane=0,
        recordings_root=recording_output_dir,
    )


def _recorder(recording_output_dir, config, *, lane=0):
    from townlet.recording.recorder import EpisodeRecorder

    return EpisodeRecorder(config, recording_output_dir, None, None, run_id="unit-run", lane=lane, locator_root=recording_output_dir)


def _frame(**fields):
    frame = dict(
        step=0,
        positions=torch.tensor([3, 5]),
        position_dtype=torch.long,
        state=torch.ones(8),
        action=0,
        reward=1.0,
        extrinsic_reward=1.0,
        intrinsic_reward=0.0,
        shaping_reward=0.0,
        composition_reward=0.0,
        done=False,
        q_values=None,
        epsilon=None,
        action_masks=(True,) * 6,
        time_of_day=None,
        interaction_progress=None,
    )
    frame.update(fields)
    frame.update(
        step_facts(
            frame["step"],
            frame["done"],
            frame["reward"],
            width=len(frame["action_masks"]),
            intrinsic=frame["intrinsic_reward"],
            shaping=frame["shaping_reward"],
            extrinsic=frame["extrinsic_reward"],
        )
    )
    return frame


@patch("townlet.recording.recorder.RecordingWriter")
@patch("townlet.recording.recorder.threading.Thread")
def test_record_step_uses_recording_output_dir_fixture(mock_thread, mock_writer_class, recording_output_dir):
    """EpisodeRecorder should respect the shared recording_output_dir fixture."""

    from townlet.recording.recorder import EpisodeRecorder

    mock_writer_class.return_value = Mock(receipts=[], errors=[], running=True)
    recorder = _recorder(recording_output_dir, recording_config(max_queue_size=10))
    assert isinstance(recorder, EpisodeRecorder)
    recorder.begin_episode(0, start=torch.tensor([3, 5]), position_dtype=torch.long)
    recorder.record_bound_step(**_frame(positions=torch.tensor([0, 1]), action=1, reward=0.5, extrinsic_reward=0.5))

    assert recording_output_dir.exists()
    assert recorder.queue.qsize() == 1


def test_recorder_requires_a_declared_scope(recording_output_dir):
    """There is one constructor: every recorder names its run and recorded lane."""
    from townlet.recording.recorder import EpisodeRecorder

    with pytest.raises(TypeError):
        EpisodeRecorder(recording_config(), recording_output_dir, None, None)
    assert not hasattr(EpisodeRecorder, "record_step"), "Unbound legacy capture is deleted"


@pytest.mark.parametrize(
    ("coordinates", "expected", "wrong"),
    [
        ([3, 5], torch.long, torch.int32),
        ([], torch.long, torch.float32),
        ([0.5, 1.25], torch.float32, torch.float64),
    ],
    ids=["grid", "aspatial", "continuous"],
)
def test_wrong_position_dtype_is_refused_before_admission(recording_output_dir, coordinates, expected, wrong):
    recorder = _recorder(recording_output_dir, recording_config())
    try:
        # Conversion would erase the difference, including for an empty position.
        invalid = torch.tensor(coordinates, dtype=wrong)
        valid = torch.tensor(coordinates, dtype=expected)
        assert invalid.tolist() == valid.tolist()
        with pytest.raises(ValueError, match="position.*dtype"):
            recorder.begin_episode(7, start=invalid, position_dtype=expected)
        recorder.begin_episode(7, start=valid, position_dtype=expected)
        with pytest.raises(ValueError, match="position.*dtype"):
            recorder.record_bound_step(**_frame(positions=invalid, position_dtype=expected))
        ticket = recorder.record_bound_step(**_frame(positions=valid, position_dtype=expected))
        assert ticket == RecordingTicket(sequence=0, episode=7, lane=0)
    finally:
        recorder.discard_episode()
        recorder.shutdown()


# =============================================================================
# EPISODE RECORDER TESTS
# =============================================================================


class TestEpisodeRecorderEdgeCases:
    """Test EpisodeRecorder edge cases and error paths."""

    @patch("townlet.recording.recorder.RecordingWriter")
    @patch("townlet.recording.recorder.threading.Thread")
    def test_record_step_with_list_q_values(self, mock_thread, mock_writer_class, recording_output_dir):
        """Should handle q_values as list (line 107 else branch)."""
        from townlet.recording.recorder import EpisodeRecorder

        mock_writer_class.return_value = Mock(receipts=[], errors=[], running=True)
        config = recording_config(max_queue_size=100)

        recorder = _recorder(recording_output_dir, config)
        assert isinstance(recorder, EpisodeRecorder)
        recorder.begin_episode(0, start=torch.tensor([3, 5]), position_dtype=torch.long)

        meters = torch.tensor([1.0, 0.9, 0.8, 0.5, 0.7, 0.6, 0.95, 0.85])

        # Provide q_values as plain list (not tensor)
        q_values_list = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

        recorder.record_bound_step(
            **_frame(
                state=meters,
                action=2,
                reward=1.0,
                intrinsic_reward=0.125,
                q_values=q_values_list,  # List, not tensor
                extrinsic_reward=0.875,
                composition_reward=derive_composition(1.0, 0.875, 0.125, 0.0, 0.0),
            )
        )

        # Should convert list to tuple without error
        item = recorder.queue.get_nowait()
        assert isinstance(item.frame, RecordedStep)
        assert item.frame.q_values == tuple(q_values_list)

    @patch("townlet.recording.recorder.RecordingWriter")
    @patch("townlet.recording.recorder.threading.Thread")
    def test_record_step_with_list_action_masks(self, mock_thread, mock_writer_class, recording_output_dir):
        """Should handle action_masks as list (lines 113-116 else branch)."""
        from townlet.recording.recorder import EpisodeRecorder

        mock_writer_class.return_value = Mock(receipts=[], errors=[], running=True)
        config = recording_config(max_queue_size=100)

        recorder = _recorder(recording_output_dir, config)
        assert isinstance(recorder, EpisodeRecorder)
        recorder.begin_episode(0, start=torch.tensor([3, 5]), position_dtype=torch.long)

        meters = torch.tensor([1.0, 0.9, 0.8, 0.5, 0.7, 0.6, 0.95, 0.85])

        # Provide action_masks as plain list (not tensor)
        action_masks_list = [True, False, True, True, True, False]

        recorder.record_bound_step(
            **_frame(
                state=meters,
                action=2,
                reward=1.0,
                intrinsic_reward=0.125,
                action_masks=action_masks_list,  # List, not tensor
                extrinsic_reward=0.875,
                composition_reward=derive_composition(1.0, 0.875, 0.125, 0.0, 0.0),
            )
        )

        # Should convert list to tuple without error
        item = recorder.queue.get_nowait()
        assert isinstance(item.frame, RecordedStep)
        assert item.frame.action_masks == tuple(action_masks_list)

    @pytest.mark.parametrize("route", ["frame", "finish"])
    @patch("townlet.recording.recorder.RecordingWriter")
    @patch("townlet.recording.recorder.threading.Thread")
    def test_queue_full_is_refused_without_changing_admission(self, mock_thread, mock_writer_class, recording_output_dir, route):
        mock_writer_class.return_value = Mock(receipts=[], errors=[], running=True)
        recorder = _recorder(recording_output_dir, recording_config(max_queue_size=1), lane=2)
        recorder.begin_episode(100, start=torch.tensor([3, 5]), position_dtype=torch.long)
        recorder.record_bound_step(**_frame())
        accepted = recorder.queue.queue[0]
        state = (recorder._sequence, recorder._active_episode, recorder._open_frames, recorder.queue.unfinished_tasks)
        with pytest.raises(queue.Full):
            if route == "finish":
                recorder.finish_episode(make_test_episode_metadata(episode_id=100, live_transitions=1, total_reward=1.0))
            else:
                recorder.record_bound_step(**_frame())
        assert (recorder._sequence, recorder._active_episode, recorder._open_frames, recorder.queue.unfinished_tasks) == state
        assert list(recorder.queue.queue) == [accepted]

    @patch("townlet.recording.recorder.RecordingWriter")
    def test_shutdown_method(self, mock_writer_class, recording_output_dir):
        """Shutdown drains the closed accepted set before returning immutable receipts."""
        from townlet.recording.recorder import EpisodeRecorder

        config = recording_config(max_queue_size=100)

        mock_writer = Mock(receipts=[], errors=[], running=False)
        mock_writer_class.return_value = mock_writer

        mock_thread = Mock()

        with patch("townlet.recording.recorder.threading.Thread", return_value=mock_thread):
            recorder = _recorder(recording_output_dir, config)
            assert isinstance(recorder, EpisodeRecorder)

            assert recorder.shutdown() == ()
            assert recorder.shutdown() == ()
            assert recorder.queue.unfinished_tasks == 0
            with pytest.raises(RuntimeError, match="admission is closed"):
                recorder.begin_episode(1, start=torch.tensor([3, 5]), position_dtype=torch.long)
            with pytest.raises(RuntimeError, match="admission is closed"):
                recorder.record_bound_step(**_frame())
            with pytest.raises(RuntimeError, match="admission is closed"):
                recorder.finish_episode(make_test_episode_metadata(episode_id=1, live_transitions=1, total_reward=1.0))

            mock_writer.stop.assert_called_once()
            mock_thread.join.assert_called_once_with()


# =============================================================================
# RECORDING WRITER TESTS
# =============================================================================


class TestRecordingWriterProcessing:
    """Test RecordingWriter episode processing logic."""

    def test_writer_loop_publishes_a_complete_file_only_episode(self, recording_output_dir):
        """A bound capture and its end marker publish a complete file-only episode before stop."""
        from townlet.recording.recorder import _Boundary, _Capture

        writer = _writer(recording_output_dir, recording_config(1, compression="lz4"))
        test_queue = writer.queue

        step = RecordedStep(
            **step_facts(0, True, 1.5, width=3, intrinsic=0.5, shaping=0.25 + 2**-25, extrinsic=0.75),
            step=0,
            position=(3, 5),
            state=(1.0, 0.5),
            action=2,
            reward=1.5,
            extrinsic_reward=0.75,
            intrinsic_reward=0.5,
            shaping_reward=0.25 + 2**-25,
            composition_reward=-(2**-25),
            done=True,
            q_values=(1.0, 2.0, 3.0),
            epsilon=0.25,
            action_masks=(True, False, True),
            time_of_day=7,
            interaction_progress=0.75,
        )
        metadata = EpisodeMetadata(
            world_id="w0",
            world_episode_seq=1,
            measurements=None,
            adjustment_reward=0.0,
            episode_id=37,
            live_transitions=1,
            terminal_id="test_terminal",
            completion_reason="authored_terminal",
            total_reward=1.5,
            extrinsic_reward=0.75,
            intrinsic_reward=0.5,
            shaping_reward=0.25 + 2**-25,
            composition_reward=-(2**-25),
            curriculum_stage=2,
            epsilon=0.25,
            intrinsic_weight=0.4,
            timestamp=1234567890.0,
            affordance_layout={"Bed": (2, 3)},
            substrate=make_recording_grid([8, 8]),
            state_names=("charge", "signal"),
            state_bounds=tuple((0.0, 1.0) for _ in ("charge", "signal")),
            affordance_visits={"Bed": 1},
            custom_action_uses={"WAIT": 1},
        )
        test_queue.put(_Capture(step, 0, RecordingTicket(0, 37, 0)))
        test_queue.put(_Boundary(EpisodeEndMarker(metadata=metadata), RecordingTicket(1, 37, 0), 1, start=(3, 5)))
        writer.stop()
        worker = threading.Thread(target=writer.writer_loop, daemon=True)
        worker.start()
        worker.join(timeout=5.0)

        assert not worker.is_alive()
        assert writer.running is False
        assert test_queue.unfinished_tasks == 0
        assert not writer.errors
        expected_path = recording_output_dir / "episode_000037.msgpack.lz4"
        assert expected_path.is_file()
        assert len(writer.receipts) == 2
        assert [receipt.ticket for receipt in writer.receipts] == [RecordingTicket(0, 37, 0), RecordingTicket(1, 37, 0)]
        receipt = writer.receipts[-1]
        assert receipt.ticket.episode == metadata.episode_id
        assert receipt.ticket.lane == 0
        assert receipt.status == "persisted"
        assert receipt.storage_mode == "file_only"
        assert receipt.path is not None
        assert receipt.path.is_absolute()
        assert receipt.path == expected_path
        assert receipt.index_id is None
        assert receipt.error is None
        published = receipt.path.read_bytes()
        payload = msgpack.unpackb(lz4.frame.decompress(published), raw=False)
        assert payload == {
            "version": RECORDING_FORMAT_VERSION,
            "metadata": {
                "episode_id": 37,
                "live_transitions": 1,
                "completion_reason": "authored_terminal",
                "terminal_id": "test_terminal",
                "world_id": "w0",
                "world_episode_seq": 1,
                "measurements": None,
                "adjustment_reward": 0.0,
                "total_reward": 1.5,
                "extrinsic_reward": 0.75,
                "intrinsic_reward": 0.5,
                "shaping_reward": 0.25 + 2**-25,
                "composition_reward": -(2**-25),
                "curriculum_stage": 2,
                "epsilon": 0.25,
                "intrinsic_weight": 0.4,
                "timestamp": 1234567890.0,
                "affordance_layout": {"Bed": [2, 3]},
                "substrate": make_recording_grid([8, 8]),
                "state_names": ["charge", "signal"],
                "state_bounds": [[0.0, 1.0] for _ in ["charge", "signal"]],
                "affordance_visits": {"Bed": 1},
                "custom_action_uses": {"WAIT": 1},
            },
            "steps": [
                {
                    **step_facts(0, True, 1.5, width=3, intrinsic=0.5, shaping=0.25 + 2**-25, extrinsic=0.75),
                    "active_effects": [],
                    "successor_action_masks": [True] * 3,
                    "step": 0,
                    "position": [3, 5],
                    "state": [1.0, 0.5],
                    "action": 2,
                    "reward": 1.5,
                    "extrinsic_reward": 0.75,
                    "intrinsic_reward": 0.5,
                    "shaping_reward": 0.25 + 2**-25,
                    "composition_reward": -(2**-25),
                    "done": True,
                    "q_values": [1.0, 2.0, 3.0],
                    "epsilon": 0.25,
                    "action_masks": [True, False, True],
                    "time_of_day": 7,
                    "interaction_progress": 0.75,
                }
            ],
            "start_position": [3, 5],
            "affordances": {"Bed": [2, 3]},
        }

    def test_writer_loop_rejects_unsupported_queue_item(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config())
        test_queue = writer.queue
        test_queue.put(object())
        writer.stop()
        worker = threading.Thread(target=writer.writer_loop, daemon=True)
        worker.start()
        worker.join(timeout=5.0)

        assert not worker.is_alive()
        assert writer.running is False
        assert test_queue.unfinished_tasks == 0
        assert len(writer.errors) == 1
        assert isinstance(writer.errors[0], TypeError)
        assert not writer.receipts
        assert not list(recording_output_dir.glob("*.msgpack.lz4"))

    def test_writer_loop_refuses_an_episode_without_its_end(self, recording_output_dir):
        from townlet.recording.recorder import _Capture

        writer = _writer(recording_output_dir, recording_config())
        test_queue = writer.queue
        ticket = RecordingTicket(0, 5, 0)
        test_queue.put(_Capture(make_test_recorded_step(), 0, ticket))
        writer.stop()
        worker = threading.Thread(target=writer.writer_loop, daemon=True)
        worker.start()
        worker.join(timeout=5.0)

        assert not worker.is_alive()
        assert writer.running is False
        assert test_queue.unfinished_tasks == 0
        assert len(writer.errors) == 1
        assert isinstance(writer.errors[0], ValueError)
        assert "Missing episode-end marker" in str(writer.errors[0])
        assert [(receipt.ticket, receipt.status) for receipt in writer.receipts] == [(ticket, "failed")]
        assert not list(recording_output_dir.glob("*.msgpack.lz4"))

    def test_process_episode_end_clears_buffer(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config(7))  # Episode 100 is not a multiple of 7.

        writer.episode_buffer.append(make_test_recorded_step(done=True))
        metadata = make_test_episode_metadata(live_transitions=1, total_reward=1.0)
        ticket = RecordingTicket(sequence=1, episode=metadata.episode_id, lane=0)
        writer._process_episode_end(metadata, ticket, accepted_frames=len(writer.episode_buffer), start=(3, 5))

        assert writer.episode_buffer == []
        assert len(writer.receipts) == 1
        assert writer.receipts[0].ticket == ticket
        assert writer.receipts[0].status == "not_selected"

    def test_process_episode_end_should_record_true(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config(100))

        writer.episode_buffer.append(make_test_recorded_step(done=True))
        metadata = EpisodeMetadata(
            world_id="w0",
            world_episode_seq=1,
            measurements=None,
            adjustment_reward=0.0,
            episode_id=100,
            live_transitions=1,
            total_reward=1.0,
            extrinsic_reward=1.0,
            intrinsic_reward=0.0,
            curriculum_stage=1,
            epsilon=0.5,
            intrinsic_weight=0.0,
            timestamp=1234567890.0,
            affordance_layout={"Bed": (2, 3)},
            substrate=make_recording_grid([8, 8]),
            state_names=TEST_METER_NAMES,
            state_bounds=TEST_METER_BOUNDS,
            affordance_visits={"Bed": 1},
            custom_action_uses={},
            terminal_id="test_terminal",
            completion_reason="authored_terminal",
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        ticket = RecordingTicket(sequence=1, episode=metadata.episode_id, lane=0)
        expected_path = recording_output_dir / "episode_000100.msgpack.lz4"
        with (
            patch.object(writer, "_write_episode", wraps=writer._write_episode) as mock_write,
            patch("townlet.recording.recorder.logger") as mock_logger,
        ):
            writer._process_episode_end(metadata, ticket, accepted_frames=len(writer.episode_buffer), start=(3, 5))
            mock_write.assert_called_once_with(metadata, (3, 5))
            mock_logger.info.assert_called_once()
        assert writer.receipts[0].status == "persisted"
        assert expected_path.is_file()
        immutable_path = writer.receipts[0].path
        assert immutable_path == expected_path

    def test_process_episode_end_should_record_false(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config(100))

        writer.episode_buffer.append(make_test_recorded_step(done=True))
        metadata = EpisodeMetadata(
            world_id="w0",
            world_episode_seq=1,
            measurements=None,
            adjustment_reward=0.0,
            episode_id=42,
            live_transitions=1,
            total_reward=1.0,
            extrinsic_reward=1.0,
            intrinsic_reward=0.0,
            curriculum_stage=1,
            epsilon=0.5,
            intrinsic_weight=0.0,
            timestamp=1234567890.0,
            affordance_layout={"Bed": (2, 3)},
            substrate=make_recording_grid([8, 8]),
            state_names=TEST_METER_NAMES,
            state_bounds=TEST_METER_BOUNDS,
            affordance_visits={"Bed": 1},
            custom_action_uses={},
            terminal_id="test_terminal",
            completion_reason="authored_terminal",
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        ticket = RecordingTicket(sequence=1, episode=metadata.episode_id, lane=0)
        with patch.object(writer, "_write_episode") as mock_write, patch("townlet.recording.recorder.logger") as mock_logger:
            writer._process_episode_end(metadata, ticket, accepted_frames=len(writer.episode_buffer), start=(3, 5))
            mock_write.assert_not_called()
            mock_logger.debug.assert_called_once()
        assert writer.receipts[0].status == "not_selected"

    def test_should_record_episode_periodic_enabled(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config(50))

        metadata = make_test_episode_metadata(episode_id=100)
        assert writer._should_record_episode(metadata) is True

    def test_should_record_episode_periodic_skips_non_multiples(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config(50))

        metadata = make_test_episode_metadata(episode_id=101)
        assert writer._should_record_episode(metadata) is False

    def test_write_episode_with_lz4_compression(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config(compression="lz4"))

        writer.episode_buffer.append(make_test_recorded_step(done=True))
        writer._write_episode(make_test_episode_metadata(episode_id=42, live_transitions=1, total_reward=1.0), start=(3, 5))

        expected_path = recording_output_dir / "episode_000042.msgpack.lz4"
        assert expected_path.exists()
        assert expected_path.stat().st_size > 0

    def test_write_episode_no_compression(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config(compression="none"))

        writer.episode_buffer.append(make_test_recorded_step(done=True))
        writer._write_episode(make_test_episode_metadata(episode_id=99, live_transitions=1, total_reward=1.0), start=(3, 5))

        expected_path = recording_output_dir / "episode_000099.msgpack"
        assert expected_path.exists()

    def test_write_episode_with_database_insertion(self, recording_output_dir):
        mock_database = Mock()
        mock_database.recording_publication.return_value = nullcontext()
        mock_database.insert_scoped_recording.return_value = 7
        extra_dir = recording_output_dir / "nested"
        extra_dir.mkdir(exist_ok=True)

        writer = _writer(recording_output_dir, recording_config(1, compression="lz4"), database=mock_database, output_dir=extra_dir)

        writer.episode_buffer.append(make_test_recorded_step(done=True))
        metadata = make_test_episode_metadata(episode_id=55, live_transitions=1, total_reward=1.0)
        ticket = RecordingTicket(sequence=1, episode=metadata.episode_id, lane=0)
        writer._process_episode_end(metadata, ticket, accepted_frames=len(writer.episode_buffer), start=(3, 5))

        mock_database.recording_publication.assert_called_once_with(run_id="unit-run", episode_id=55, lane=0)
        mock_database.insert_scoped_recording.assert_called_once()
        call_kwargs = mock_database.insert_scoped_recording.call_args.kwargs
        expected_path = extra_dir / "episode_000055.msgpack.lz4"
        assert len(writer.receipts) == 1
        immutable_path = writer.receipts[0].path
        assert immutable_path is not None
        assert immutable_path == expected_path
        assert immutable_path.is_file()
        published = immutable_path.read_bytes()
        serialized = lz4.frame.decompress(published)
        payload = msgpack.unpackb(serialized, raw=False)
        assert call_kwargs["metadata"] == metadata
        assert call_kwargs["metadata"].episode_id == 55
        assert call_kwargs["reason"] == "periodic"
        assert call_kwargs["lane"] == 0
        assert call_kwargs["sequence"] == ticket.sequence
        assert "generation" not in call_kwargs
        assert call_kwargs["file_path"] == "nested/episode_000055.msgpack.lz4"
        assert "legacy" not in call_kwargs and "legacy_file_path" not in call_kwargs
        assert call_kwargs["file_sha256"] == hashlib.sha256(published).hexdigest()
        assert call_kwargs["frame_count"] == 1
        assert call_kwargs["final_done"] is True
        assert call_kwargs["file_size"] == len(serialized)
        assert call_kwargs["compressed_size"] == len(published)
        assert payload["metadata"]["episode_id"] == 55
        assert payload["metadata"]["total_reward"] == 1.0
        assert payload["steps"][0]["reward"] == 1.0
        assert payload["steps"][0]["done"] is True
        assert len(writer.receipts) == 1
        assert writer.receipts[0].status == "persisted"
        assert writer.receipts[0].path == immutable_path
        assert writer.receipts[0].index_id == 7
        assert not writer.errors

    def test_stop_method(self, recording_output_dir):
        writer = _writer(recording_output_dir, recording_config())

        assert writer.running is True
        writer.stop()
        writer.writer_loop()
        assert writer.running is False
        assert writer.queue.unfinished_tasks == 0


@pytest.mark.parametrize("interrupt_after_close", [False, True])
def test_writer_close_retries_after_interruption(recording_output_dir, monkeypatch, interrupt_after_close):
    from townlet.recording.recorder import _Capture

    writer = _writer(recording_output_dir, recording_config())
    work = writer.queue
    work.put(_Capture(make_test_recorded_step(), 0, RecordingTicket(0, 5, 0)))

    def interrupt_call(original):
        def interrupt(*args, **kwargs):
            if interrupt_after_close:
                original(*args, **kwargs)
            raise KeyboardInterrupt("recording close interrupted")

        return interrupt

    with monkeypatch.context() as patch:
        patch.setattr(work, "put", interrupt_call(work.put))
        patch.setattr(work, "shutdown", interrupt_call(work.shutdown))
        with pytest.raises(KeyboardInterrupt, match="recording close interrupted"):
            writer.stop()

    writer.stop()
    with pytest.raises(queue.ShutDown):
        work.put_nowait(object())
    worker = threading.Thread(target=writer.writer_loop, daemon=True)
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    assert work.unfinished_tasks == 0
    assert len(writer.errors) == 1
    assert "Missing episode-end marker" in str(writer.errors[0])
    assert [receipt.status for receipt in writer.receipts] == ["failed"]
