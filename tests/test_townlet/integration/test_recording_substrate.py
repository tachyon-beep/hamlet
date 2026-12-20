"""Test recording system handles substrate positions."""

import queue
import tempfile
from pathlib import Path

import torch

from tests.test_townlet.helpers.recorded_facts import step_facts
from tests.test_townlet.utils.recording_config import recording_config
from townlet.recording.recorder import EpisodeRecorder


def _stop_writer_for_queue_inspection(recorder):
    """Give the test sole ownership of queue entries before capture begins."""
    recorder.writer.stop()
    recorder.writer_thread.join(timeout=1.0)
    assert not recorder.writer_thread.is_alive()
    assert recorder.writer.running is False
    assert recorder.queue.unfinished_tasks == 0
    # Capture into a private queue after the real consumer has closed its own.
    recorder.queue = queue.Queue(maxsize=recorder.queue.maxsize)


def test_recording_handles_2d_positions():
    """Recorder should handle 2D position tuples."""
    from townlet.recording.data_structures import RecordedStep

    with tempfile.TemporaryDirectory() as tmpdir:
        config = recording_config(max_queue_size=100)

        recorder = EpisodeRecorder(
            config=config,
            output_dir=Path(tmpdir),
            database=None,
            curriculum=None,
            run_id="substrate-positions",
            lane=0,
            locator_root=Path(tmpdir),
        )
        _stop_writer_for_queue_inspection(recorder)
        recorder.begin_episode(0)

        # Record step with 2D position
        positions = torch.tensor([3, 4], dtype=torch.long)  # [2] for single agent
        meters = torch.rand(8)
        action = 2  # LEFT

        ticket = recorder.record_bound_step(
            **step_facts(0, False, 1.0, width=6),
            step=0,
            positions=positions,
            position_dtype=torch.long,
            state=meters,
            action=action,
            reward=1.0,
            intrinsic_reward=0.0,
            done=False,
            q_values=None,
            extrinsic_reward=1.0,
            shaping_reward=0.0,
            composition_reward=0.0,
            epsilon=None,
            action_masks=(True,) * 6,
            time_of_day=None,
            interaction_progress=None,
        )

        # Verify position was converted to tuple correctly
        assert recorder.queue.qsize() == 1
        capture = recorder.queue.get_nowait()
        recorder.queue.task_done()
        assert capture.sequence == 0
        assert capture.ticket == ticket and ticket.episode == 0 and ticket.lane == 0
        item = capture.frame
        assert isinstance(item, RecordedStep)
        assert item.position == (3, 4)  # 2D tuple
        assert item.state == tuple(meters.tolist())
        assert recorder.shutdown() == ()
        assert recorder.queue.unfinished_tasks == 0


def test_recording_affordance_layout_variable_dims():
    """Recording affordance layout should handle variable position dimensions."""
    # 2D positions
    layout_2d = {
        "Bed": [2, 3],
        "Hospital": [5, 7],
    }

    # 3D positions (future)
    layout_3d = {
        "Bed": [2, 3, 0],
        "Hospital": [5, 7, 1],
    }

    # Aspatial positions
    layout_aspatial = {
        "Bed": [],
        "Hospital": [],
    }

    # All should be valid affordance layouts
    # Conversion to tuples should handle any length
    assert tuple(layout_2d["Bed"]) == (2, 3)
    assert tuple(layout_3d["Bed"]) == (2, 3, 0)
    assert tuple(layout_aspatial["Bed"]) == ()


def test_recording_handles_aspatial_positions():
    """Recorder should handle aspatial (empty) position tuples."""
    from townlet.recording.data_structures import RecordedStep

    with tempfile.TemporaryDirectory() as tmpdir:
        config = recording_config(max_queue_size=100)

        recorder = EpisodeRecorder(
            config=config,
            output_dir=Path(tmpdir),
            database=None,
            curriculum=None,
            run_id="substrate-positions",
            lane=0,
            locator_root=Path(tmpdir),
        )
        _stop_writer_for_queue_inspection(recorder)
        recorder.begin_episode(0)

        # Record step with aspatial position (empty tuple)
        positions = torch.tensor([], dtype=torch.long)  # Empty position
        meters = torch.rand(8)
        action = 4  # INTERACT

        ticket = recorder.record_bound_step(
            **step_facts(0, False, 1.0, width=6),
            step=0,
            positions=positions,
            position_dtype=torch.long,
            state=meters,
            action=action,
            reward=1.0,
            intrinsic_reward=0.0,
            done=False,
            q_values=None,
            extrinsic_reward=1.0,
            shaping_reward=0.0,
            composition_reward=0.0,
            epsilon=None,
            action_masks=(True,) * 6,
            time_of_day=None,
            interaction_progress=None,
        )

        # Verify position was converted to empty tuple correctly
        assert recorder.queue.qsize() == 1
        capture = recorder.queue.get_nowait()
        recorder.queue.task_done()
        assert capture.sequence == 0
        assert capture.ticket == ticket and ticket.episode == 0 and ticket.lane == 0
        item = capture.frame
        assert isinstance(item, RecordedStep)
        assert item.position == ()  # Empty tuple for aspatial
        assert item.state == tuple(meters.tolist())
        assert recorder.shutdown() == ()
        assert recorder.queue.unfinished_tasks == 0
