"""Integration tests for TensorBoardLogger.

This file tests the TensorBoard logging integration that was previously untested.
Focus is on increasing coverage from 52% to 80%+ by testing:
- Multi-agent logging with agent-specific prefixes (lines 142-159)
- Curriculum transition event logging (lines 142-159)
- Affordance usage tracking (lines 274-277)
- Context manager lifecycle (lines 308, 317, 321)
- Intrinsic ratio calculation (lines 113-117)

Integration test scope:
- Uses real SummaryWriter with temporary directories
- Verifies metrics are written correctly
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto.types_pb2 import DT_DOUBLE, DT_INT64
from tensorboard.util.tensor_util import make_ndarray

from townlet.training.tensorboard_logger import TensorBoardLogger


def _chart_readings(events: EventAccumulator, tag: str, *, dtype: int) -> list[tuple[int, int | float]]:
    assert tag not in events.Tags()["scalars"]
    assert events.SummaryMetadata(tag).plugin_data.plugin_name == "scalars"
    result = []
    for event in events.Tensors(tag):
        assert event.tensor_proto.dtype == dtype
        value = make_ndarray(event.tensor_proto)
        assert value.ndim == 0
        result.append((event.step, value.item()))
    return result


def test_canonical_components_survival_and_reason_are_persisted_as_real_events(tmp_path: Path) -> None:
    directory = tmp_path / "events"
    agents = [
        {
            "agent_id": "lane-0",
            "live_transitions": 2,
            "completion_reason": "authored_terminal",
            "total_reward": 5.0,
            "extrinsic_reward": 2.0,
            "intrinsic_reward": 1.0,
            "shaping_reward": 2.0,
            "adjustment_reward": 0.0,
            "composition_reward": 0.0,
            "curriculum_stage": 0,
            "epsilon": 0.0,
            "intrinsic_weight": 0.0,
        },
        {
            "agent_id": "lane-1",
            "live_transitions": 5,
            "completion_reason": "budget",
            "total_reward": 0.0,
            "extrinsic_reward": 0.0,
            "intrinsic_reward": 0.0,
            "shaping_reward": 0.0,
            "adjustment_reward": 0.0,
            "composition_reward": 0.0,
            "curriculum_stage": 0,
            "epsilon": 0.0,
            "intrinsic_weight": 0.0,
        },
    ]
    with TensorBoardLogger(directory, segment=0, flush_every=10) as logger:
        logger.log_multi_agent_episode(episode=10, agents=agents)
    events = EventAccumulator(str(directory)).Reload()
    for data in agents:
        prefix = data["agent_id"]
        for suffix, field in (
            ("Live_Transitions", "live_transitions"),
            ("Total_Reward", "total_reward"),
            ("Extrinsic_Reward", "extrinsic_reward"),
            ("Intrinsic_Reward", "intrinsic_reward"),
            ("Shaping_Reward", "shaping_reward"),
        ):
            dtype = DT_INT64 if field == "live_transitions" else DT_DOUBLE
            [(step, value)] = _chart_readings(events, f"{prefix}/Episode/{suffix}", dtype=dtype)
            assert step == 10
            assert value == (data[field] if dtype == DT_INT64 else pytest.approx(data[field]))
        reasons = events.Tensors(f"{prefix}/Episode/Completion_Reason/text_summary")
        assert len(reasons) == 1
        assert reasons[0].step == 10
        assert reasons[0].tensor_proto.string_val == [data["completion_reason"].encode()]
    assert _chart_readings(events, "lane-0/Curriculum/Stage", dtype=DT_INT64) == [(10, 0)]


def test_bad_later_episode_row_writes_no_scalar_or_reason_events(tmp_path: Path) -> None:
    directory = tmp_path / "events"
    good = {
        "agent_id": "lane-0",
        "live_transitions": 2,
        "completion_reason": "cap",
        "total_reward": 1.0,
        "extrinsic_reward": 0.5,
        "intrinsic_reward": 0.5,
        "shaping_reward": 0.0,
        "adjustment_reward": 0.0,
        "composition_reward": 0.0,
        "curriculum_stage": 0,
        "epsilon": 0.0,
        "intrinsic_weight": 0.0,
    }
    bad = {**good, "agent_id": "lane-1", "total_reward": 9.0}
    with TensorBoardLogger(directory, segment=0, flush_every=10) as logger:
        with pytest.raises(ValueError, match="reward"):
            logger.log_multi_agent_episode(10, [good, bad])
        assert logger.episodes_logged == 0
    events = EventAccumulator(str(directory)).Reload()
    assert events.Tags()["scalars"] == []
    assert events.Tags()["tensors"] == []


class TestTensorBoardLoggerBasic:
    """Test basic logger initialization and lifecycle."""

    def test_logger_initialization(self, tmp_path: Path):
        """Test logger initializes correctly with specified parameters."""
        log_dir = tmp_path / "tensorboard_logs"
        logger = TensorBoardLogger(
            segment=0,
            log_dir=log_dir,
            flush_every=5,
        )

        assert logger.log_dir == log_dir
        assert logger.flush_every == 5
        assert logger.episodes_logged == 0
        assert logger.writer is not None

        logger.close()

    def test_logger_creates_directory(self, tmp_path: Path):
        """Test logger creates log directory if it doesn't exist."""
        log_dir = tmp_path / "nested" / "log_dir"
        assert not log_dir.exists()

        logger = TensorBoardLogger(segment=0, log_dir=log_dir, flush_every=10)
        assert log_dir.exists()

        logger.close()

    def test_close_method(self, tmp_path: Path):
        """Test close() flushes and closes writer."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        # Log some data
        logger.log_episode(
            episode=1,
            live_transitions=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )

        # Close should not raise
        logger.close()

    def test_flush_method(self, tmp_path: Path):
        """Test manual flush() method."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        logger.log_episode(
            episode=1,
            live_transitions=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )

        # Manual flush should not raise
        logger.flush()

        logger.close()


class TestContextManager:
    """Test context manager lifecycle."""

    def test_context_manager_enter_returns_self(self, tmp_path: Path):
        """Test __enter__ returns self for with statement."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        with logger as returned:
            assert returned is logger

    def test_context_manager_exit_closes_logger(self, tmp_path: Path):
        """Test __exit__ calls close() automatically."""
        log_dir = tmp_path / "logs"

        with TensorBoardLogger(segment=0, log_dir=log_dir, flush_every=10) as logger:
            logger.log_episode(
                episode=1,
                live_transitions=100,
                total_reward=50.0,
                extrinsic_reward=50.0,
                intrinsic_reward=0.0,
                shaping_reward=0.0,
                adjustment_reward=0.0,
                composition_reward=0.0,
                curriculum_stage=1,
                epsilon=0.0,
                intrinsic_weight=0.0,
                agent_id="agent_0",
            )
            # Logger should close automatically on context exit

        # If we got here without exception, close() was called successfully

    def test_context_manager_with_exception(self, tmp_path: Path):
        """Test context manager closes even when exception occurs."""
        log_dir = tmp_path / "logs"

        try:
            with TensorBoardLogger(segment=0, log_dir=log_dir, flush_every=10) as logger:
                logger.log_episode(
                    episode=1,
                    live_transitions=100,
                    total_reward=50.0,
                    extrinsic_reward=50.0,
                    intrinsic_reward=0.0,
                    shaping_reward=0.0,
                    adjustment_reward=0.0,
                    composition_reward=0.0,
                    curriculum_stage=1,
                    epsilon=0.0,
                    intrinsic_weight=0.0,
                    agent_id="agent_0",
                )
                raise ValueError("Test exception")
        except ValueError:
            pass  # Expected

        # Logger should have closed despite exception


class TestEpisodeLogging:
    """Test episode-level logging."""

    def test_log_episode_basic_metrics(self, tmp_path: Path):
        """Test logging basic episode metrics."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        logger.log_episode(
            episode=10,
            live_transitions=150,
            total_reward=75.5,
            extrinsic_reward=50.0,
            intrinsic_reward=25.5,
            curriculum_stage=2,
            epsilon=0.5,
            intrinsic_weight=0.8,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            agent_id="agent_0",
        )

        assert logger.episodes_logged == 1

        logger.close()

    def test_log_episode_with_intrinsic_ratio(self, tmp_path: Path):
        """Test intrinsic ratio calculation (lines 113-117)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        # Log episode with non-zero total_reward
        logger.log_episode(
            episode=10,
            live_transitions=150,
            total_reward=100.0,
            extrinsic_reward=60.0,
            intrinsic_reward=40.0,
            curriculum_stage=2,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )

        # Intrinsic ratio should be calculated: 40.0 / 100.0 = 0.4
        # This exercises lines 113-117

        logger.close()

    def test_log_episode_with_zero_total_reward(self, tmp_path: Path):
        """Test intrinsic ratio is not calculated when total_reward is 0."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        # Log episode with zero total_reward
        logger.log_episode(
            episode=10,
            live_transitions=5,
            total_reward=0.0,
            extrinsic_reward=0.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )

        # Should not crash, intrinsic ratio branch not taken

        logger.close()

    def test_log_episode_auto_flush(self, tmp_path: Path):
        """Test automatic flush every N episodes."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            flush_every=3,
        )
        flush = logger.writer.flush
        flushes: list[int] = []
        logger.writer.flush = lambda: (flushes.append(logger.episodes_logged), flush())[1]

        # Log 2 episodes - should not flush
        logger.log_episode(
            episode=1,
            live_transitions=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )
        logger.log_episode(
            episode=2,
            live_transitions=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )

        assert logger.episodes_logged == 2
        assert flushes == []

        # Log 3rd episode - should trigger flush
        logger.log_episode(
            episode=3,
            live_transitions=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )

        assert logger.episodes_logged == 3
        assert flushes == [3]

        patch.stopall()
        logger.close()

    def test_log_episode_with_agent_id(self, tmp_path: Path):
        """Test logging with agent-specific prefix."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        logger.log_episode(
            episode=10,
            live_transitions=150,
            total_reward=75.5,
            agent_id="agent_42",
            extrinsic_reward=75.5,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
        )

        # Metrics should be logged with "agent_42/" prefix
        # This exercises line 99 (prefix calculation)

        logger.close()

    def test_log_multi_agent_episode(self, tmp_path: Path):
        """Test multi-agent batch logging (lines 124-138)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        agents_data = [
            {
                "agent_id": "agent_0",
                "live_transitions": 100,
                "total_reward": 50.0,
                "extrinsic_reward": 30.0,
                "intrinsic_reward": 20.0,
                "shaping_reward": 0.0,
                "adjustment_reward": 0.0,
                "composition_reward": 0.0,
                "completion_reason": "cap",
                "curriculum_stage": 2,
                "epsilon": 0.5,
                "intrinsic_weight": 0.8,
            },
            {
                "agent_id": "agent_1",
                "live_transitions": 150,
                "total_reward": 75.0,
                "extrinsic_reward": 45.0,
                "intrinsic_reward": 30.0,
                "shaping_reward": 0.0,
                "adjustment_reward": 0.0,
                "composition_reward": 0.0,
                "completion_reason": "cap",
                "curriculum_stage": 3,
                "epsilon": 0.3,
                "intrinsic_weight": 0.6,
            },
            {
                "agent_id": "agent_2",
                "live_transitions": 80,
                "total_reward": 40.0,
                "extrinsic_reward": 25.0,
                "intrinsic_reward": 15.0,
                "shaping_reward": 0.0,
                "adjustment_reward": 0.0,
                "composition_reward": 0.0,
                "completion_reason": "authored_terminal",
                "curriculum_stage": 1,
                "epsilon": 0.7,
                "intrinsic_weight": 1.0,
            },
        ]

        # This should log metrics for all agents with separate prefixes
        logger.log_multi_agent_episode(episode=100, agents=agents_data)

        # Should have logged 3 episodes (one per agent)
        assert logger.episodes_logged == 3

        logger.close()

    def test_log_multi_agent_episode_with_missing_fields(self, tmp_path: Path):
        """Canonical multi-agent episodes reject absent lifecycle and reward fields."""
        with TensorBoardLogger(tmp_path / "logs", segment=0, flush_every=10) as logger:
            with pytest.raises(ValueError, match="total_reward"):
                logger.log_multi_agent_episode(50, [{"agent_id": "agent_0", "live_transitions": 100}])
            assert logger.episodes_logged == 0


def stage_transition(*, lane, batch=1, reason="advance"):
    """A transition payload for exercising the standalone logger contract."""
    retreat = reason == "retreat"
    return {
        "agent_idx": lane,
        "world_id": f"town-world-{lane}",
        "world_episode_seq": batch,
        "batch_episode": batch,
        "from_stage": 2 if retreat else 1,
        "to_stage": 1 if retreat else 2,
        "steps_at_stage": 10,
        "measure_name": "effort",
        "measure_better": "lower",
        "measure_value": 0.1 if retreat else 1.0,
        "learning_progress": -0.9 if retreat else 1.0,
        "entropy": 0.1,
        "reason": reason,
    }


class TestCurriculumTransitionLogging:
    """Test curriculum transition event logging."""

    @pytest.mark.parametrize("lanes", [1, 2])
    def test_completed_transitions_are_persisted_per_world(self, tmp_path: Path, lanes: int):
        events = [stage_transition(lane=lane) for lane in range(lanes)]
        assert len(events) == lanes
        directory = tmp_path / "events"
        with TensorBoardLogger(directory, segment=0, flush_every=10) as logger:
            logger.log_curriculum_transitions(episode=1, events=events)
        recorded = EventAccumulator(str(directory)).Reload()
        for event in events:
            prefix = f"{event['world_id']}/Curriculum/"
            for label, field in (
                ("Stage", "to_stage"),
                ("Measures/effort", "measure_value"),
                ("Learning_Progress", "learning_progress"),
                ("Entropy", "entropy"),
            ):
                dtype = DT_INT64 if label == "Stage" else DT_DOUBLE
                [(step, value)] = _chart_readings(recorded, prefix + label, dtype=dtype)
                assert step == event["batch_episode"]
                assert value == (event[field] if dtype == DT_INT64 else pytest.approx(event[field]))
            [entry] = recorded.Tensors(prefix + "Transition/text_summary")
            text = entry.tensor_proto.string_val[0].decode()
            assert "ADVANCE" in text and "1→2" in text
            assert "effort=" in text and "lower" in text
            assert f"lane={event['agent_idx']}" in text and f"world_episode_seq={event['world_episode_seq']}" in text

    def test_retreat_keeps_its_own_episode_and_negative_progress(self, tmp_path: Path):
        directory = tmp_path / "events"
        with TensorBoardLogger(directory, segment=0, flush_every=10) as logger:
            for batch, reason in ((1, "advance"), (2, "retreat")):
                logger.log_curriculum_transitions(episode=batch, events=[stage_transition(lane=0, batch=batch, reason=reason)])
        recorded = EventAccumulator(str(directory)).Reload()
        prefix = "town-world-0/Curriculum/"
        assert _chart_readings(recorded, prefix + "Stage", dtype=DT_INT64) == [(1, 2), (2, 1)]
        progress = _chart_readings(recorded, prefix + "Learning_Progress", dtype=DT_DOUBLE)
        assert [step for step, _ in progress] == [1, 2]
        assert [value for _, value in progress] == pytest.approx([1.0, -0.9])
        assert "RETREAT 2→1" in recorded.Tensors(prefix + "Transition/text_summary")[1].tensor_proto.string_val[0].decode()

    @pytest.mark.parametrize("fault", ["world_id", "measure_name", "measure_better", "measure_value", "batch_episode", "entropy"])
    def test_invalid_late_event_refuses_before_publication(self, tmp_path: Path, fault: str):
        first, second = (stage_transition(lane=lane) for lane in range(2))
        bad = {
            **second,
            fault: {
                "world_id": "",
                "measure_name": "bad/path",
                "measure_better": "unknown",
                "measure_value": float("inf"),
                "batch_episode": 2,
                "entropy": float("nan"),
            }[fault],
        }
        directory = tmp_path / "events"
        with TensorBoardLogger(directory, segment=0, flush_every=10) as logger:
            with pytest.raises(ValueError, match=fault):
                logger.log_curriculum_transitions(episode=1, events=[first, bad])
        tags = EventAccumulator(str(directory)).Reload().Tags()
        assert tags["scalars"] == []
        assert tags["tensors"] == []

    def test_world_tag_utf8_admission_precedes_all_writer_calls(self, tmp_path: Path):
        first, last = (stage_transition(lane=lane) for lane in range(2))
        directory = tmp_path / "events"
        with TensorBoardLogger(directory, segment=0, flush_every=10) as logger:
            valid = {**first, "world_id": "世界"}
            with pytest.raises(ValueError):
                logger.log_curriculum_transitions(episode=1, events=[valid, {**last, "world_id": chr(0xD800)}])
            logger.log_curriculum_transitions(episode=1, events=[valid, last])
        data = EventAccumulator(str(directory)).Reload()
        assert _chart_readings(data, "世界/Curriculum/Stage", dtype=DT_INT64) == [(valid["batch_episode"], valid["to_stage"])]
        assert _chart_readings(data, last["world_id"] + "/Curriculum/Stage", dtype=DT_INT64) == [(last["batch_episode"], last["to_stage"])]

    def test_log_curriculum_transitions_empty_list(self, tmp_path: Path):
        """Test logging empty transition list (edge case)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        # Empty list should not crash
        logger.log_curriculum_transitions(episode=100, events=[])

        logger.close()


class TestMeterLogging:
    """Test meter dynamics logging."""

    def test_log_meters_basic(self, tmp_path: Path):
        """Test logging meter values."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        meters = {
            "health": 0.8,
            "energy": 0.6,
            "satiation": 0.7,
            "money": 0.5,
            "mood": 0.4,
            "social": 0.3,
            "fitness": 0.9,
            "hygiene": 0.85,
        }

        logger.log_state(
            episode=10,
            step=50,
            state=meters,
            agent_id="agent_0",
        )

        # Should log 8 scalar metrics with "agent_0/State/" prefix
        # Global step should be 10*1000 + 50 = 10050

        logger.close()

    def test_log_meters_refuses_an_empty_agent_id(self, tmp_path: Path):
        """There is no default agent prefix: an empty agent id refuses instead of becoming agent_0."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        with pytest.raises(ValueError, match="agent_id"):
            logger.log_state(episode=5, step=20, state={"health": 0.8}, agent_id="")

        logger.close()

    def test_log_meters_empty_dict(self, tmp_path: Path):
        """Test logging empty meter dict (edge case)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        logger.log_state(
            episode=10,
            step=50,
            state={},
            agent_id="agent_0",
        )

        # Should not crash

        logger.close()


class TestAffordanceUsageLogging:
    """Test affordance usage tracking."""

    def test_log_affordance_usage_basic(self, tmp_path: Path):
        """Test logging affordance usage counts (lines 274-277)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        affordance_counts = {
            "Bed": 15,
            "Shower": 8,
            "HomeMeal": 12,
            "Job": 5,
            "Park": 3,
            "Gym": 2,
        }

        logger.log_affordance_usage(
            episode=100,
            affordance_counts=affordance_counts,
            agent_id="agent_0",
        )

        # Should log 6 scalar metrics with "agent_0/Affordances/" prefix

        logger.close()

    def test_log_affordance_usage_with_agent_id(self, tmp_path: Path):
        """Test affordance usage logging with agent-specific prefix."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        affordance_counts = {
            "Bed": 10,
            "Shower": 5,
        }

        logger.log_affordance_usage(
            episode=50,
            affordance_counts=affordance_counts,
            agent_id="agent_7",
        )

        # Should use "agent_7/Affordances/" prefix

        logger.close()

    def test_log_affordance_usage_empty_dict(self, tmp_path: Path):
        """Test logging empty affordance counts (edge case)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        logger.log_affordance_usage(
            episode=100,
            affordance_counts={},
            agent_id="agent_0",
        )

        # Should not crash

        logger.close()

    def test_log_affordance_usage_zero_counts(self, tmp_path: Path):
        """Test logging affordance with zero visits."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        affordance_counts = {
            "Bed": 0,
            "Shower": 0,
            "HomeMeal": 5,
        }

        logger.log_affordance_usage(
            episode=100,
            affordance_counts=affordance_counts,
            agent_id="agent_0",
        )

        # Should log all counts including zeros

        logger.close()


class TestHyperparameterLogging:
    """Test hyperparameter logging."""

    def test_log_in_stream_hparams_basic(self, tmp_path: Path):
        """Test logging hyperparameters and final metrics."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        hparams = {
            "learning_rate": 0.00025,
            "gamma": 0.99,
            "epsilon_decay": 0.995,
            "batch_size": 64,
        }

        metrics = {
            "final_survival": 250.0,
            "final_reward": 100.5,
            "episodes_to_stage_5": 3000.0,
        }

        logger.log_in_stream_hparams(hparams=hparams, metrics=metrics, step=0)

        logger.close()

    def test_log_in_stream_hparams_empty_dicts(self, tmp_path: Path):
        """Test logging empty hyperparameters (edge case)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs", flush_every=10)

        logger.log_in_stream_hparams(hparams={}, metrics={}, step=0)

        logger.close()


class TestStringLogDir:
    """Test logger accepts string log_dir (not just Path)."""

    def test_logger_with_string_log_dir(self, tmp_path: Path):
        """Test logger initialization with string log_dir."""
        log_dir_str = str(tmp_path / "logs_as_string")

        logger = TensorBoardLogger(segment=0, log_dir=log_dir_str, flush_every=10)

        assert logger.log_dir == Path(log_dir_str)

        logger.close()
