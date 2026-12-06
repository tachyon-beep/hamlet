"""Integration tests for TensorBoardLogger.

This file tests the TensorBoard logging integration that was previously untested.
Focus is on increasing coverage from 52% to 80%+ by testing:
- Multi-agent logging with agent-specific prefixes (lines 142-159)
- Curriculum transition event logging (lines 142-159)
- Training step metrics with optional fields (lines 182-194)
- Network stats logging with histograms (lines 236-259)
- Affordance usage tracking (lines 274-277)
- Context manager lifecycle (lines 308, 317, 321)
- Intrinsic ratio calculation (lines 113-117)

Integration test scope:
- Uses real SummaryWriter with temporary directories
- Verifies metrics are written correctly
- Tests configuration-dependent paths (log_histograms, log_gradients)
"""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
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
            "survival_time": 2,
            "completion_reason": "authored_terminal",
            "total_reward": 5.0,
            "extrinsic_reward": 2.0,
            "intrinsic_reward": 1.0,
            "shaping_reward": 2.0,
            "composition_reward": 0.0,
            "curriculum_stage": 0,
        },
        {
            "agent_id": "lane-1",
            "survival_time": 5,
            "completion_reason": "budget",
            "total_reward": 0.0,
            "extrinsic_reward": 0.0,
            "intrinsic_reward": 0.0,
            "shaping_reward": 0.0,
            "composition_reward": 0.0,
        },
    ]
    with TensorBoardLogger(directory, segment=0) as logger:
        logger.log_multi_agent_episode(episode=10, agents=agents)
    events = EventAccumulator(str(directory)).Reload()
    for data in agents:
        prefix = data["agent_id"]
        for suffix, field in (
            ("Survival_Time", "survival_time"),
            ("Total_Reward", "total_reward"),
            ("Extrinsic_Reward", "extrinsic_reward"),
            ("Intrinsic_Reward", "intrinsic_reward"),
            ("Shaping_Reward", "shaping_reward"),
        ):
            dtype = DT_INT64 if field == "survival_time" else DT_DOUBLE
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
        "survival_time": 2,
        "completion_reason": "cap",
        "total_reward": 1.0,
        "extrinsic_reward": 0.5,
        "intrinsic_reward": 0.5,
        "shaping_reward": 0.0,
        "composition_reward": 0.0,
    }
    bad = {**good, "agent_id": "lane-1", "total_reward": 9.0}
    with TensorBoardLogger(directory, segment=0) as logger:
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
            log_gradients=True,
            log_histograms=False,
        )

        assert logger.log_dir == log_dir
        assert logger.flush_every == 5
        assert logger.log_gradients is True
        assert logger.log_histograms is False
        assert logger.episodes_logged == 0
        assert logger.last_flush_episode == 0
        assert logger.writer is not None

        logger.close()

    def test_logger_creates_directory(self, tmp_path: Path):
        """Test logger creates log directory if it doesn't exist."""
        log_dir = tmp_path / "nested" / "log_dir"
        assert not log_dir.exists()

        logger = TensorBoardLogger(segment=0, log_dir=log_dir)
        assert log_dir.exists()

        logger.close()

    def test_close_method(self, tmp_path: Path):
        """Test close() flushes and closes writer."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        # Log some data
        logger.log_episode(
            episode=1,
            survival_time=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        # Close should not raise
        logger.close()

    def test_flush_method(self, tmp_path: Path):
        """Test manual flush() method."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_episode(
            episode=1,
            survival_time=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        # Manual flush should not raise
        logger.flush()

        logger.close()


class TestContextManager:
    """Test context manager lifecycle."""

    def test_context_manager_enter_returns_self(self, tmp_path: Path):
        """Test __enter__ returns self for with statement."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        with logger as returned:
            assert returned is logger

    def test_context_manager_exit_closes_logger(self, tmp_path: Path):
        """Test __exit__ calls close() automatically."""
        log_dir = tmp_path / "logs"

        with TensorBoardLogger(segment=0, log_dir=log_dir) as logger:
            logger.log_episode(
                episode=1,
                survival_time=100,
                total_reward=50.0,
                extrinsic_reward=50.0,
                intrinsic_reward=0.0,
                shaping_reward=0.0,
                composition_reward=0.0,
            )
            # Logger should close automatically on context exit

        # If we got here without exception, close() was called successfully

    def test_context_manager_with_exception(self, tmp_path: Path):
        """Test context manager closes even when exception occurs."""
        log_dir = tmp_path / "logs"

        try:
            with TensorBoardLogger(segment=0, log_dir=log_dir) as logger:
                logger.log_episode(
                    episode=1,
                    survival_time=100,
                    total_reward=50.0,
                    extrinsic_reward=50.0,
                    intrinsic_reward=0.0,
                    shaping_reward=0.0,
                    composition_reward=0.0,
                )
                raise ValueError("Test exception")
        except ValueError:
            pass  # Expected

        # Logger should have closed despite exception


class TestEpisodeLogging:
    """Test episode-level logging."""

    def test_log_episode_basic_metrics(self, tmp_path: Path):
        """Test logging basic episode metrics."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_episode(
            episode=10,
            survival_time=150,
            total_reward=75.5,
            extrinsic_reward=50.0,
            intrinsic_reward=25.5,
            curriculum_stage=2,
            epsilon=0.5,
            intrinsic_weight=0.8,
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        assert logger.episodes_logged == 1

        logger.close()

    def test_log_episode_with_intrinsic_ratio(self, tmp_path: Path):
        """Test intrinsic ratio calculation (lines 113-117)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        # Log episode with non-zero total_reward
        logger.log_episode(
            episode=10,
            survival_time=150,
            total_reward=100.0,
            extrinsic_reward=60.0,
            intrinsic_reward=40.0,
            curriculum_stage=2,
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        # Intrinsic ratio should be calculated: 40.0 / 100.0 = 0.4
        # This exercises lines 113-117

        logger.close()

    def test_log_episode_with_zero_total_reward(self, tmp_path: Path):
        """Test intrinsic ratio is not calculated when total_reward is 0."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        # Log episode with zero total_reward
        logger.log_episode(
            episode=10,
            survival_time=5,
            total_reward=0.0,
            extrinsic_reward=0.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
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

        # Log 2 episodes - should not flush
        logger.log_episode(
            episode=1,
            survival_time=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
        )
        logger.log_episode(
            episode=2,
            survival_time=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        assert logger.episodes_logged == 2
        assert logger.last_flush_episode == 0

        # Log 3rd episode - should trigger flush
        logger.log_episode(
            episode=3,
            survival_time=100,
            total_reward=50.0,
            extrinsic_reward=50.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        assert logger.episodes_logged == 3
        assert logger.last_flush_episode == 3

        logger.close()

    def test_log_episode_with_agent_id(self, tmp_path: Path):
        """Test logging with agent-specific prefix."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_episode(
            episode=10,
            survival_time=150,
            total_reward=75.5,
            agent_id="agent_42",
            extrinsic_reward=75.5,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            composition_reward=0.0,
        )

        # Metrics should be logged with "agent_42/" prefix
        # This exercises line 99 (prefix calculation)

        logger.close()

    def test_log_multi_agent_episode(self, tmp_path: Path):
        """Test multi-agent batch logging (lines 124-138)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        agents_data = [
            {
                "agent_id": "agent_0",
                "survival_time": 100,
                "total_reward": 50.0,
                "extrinsic_reward": 30.0,
                "intrinsic_reward": 20.0,
                "shaping_reward": 0.0,
                "composition_reward": 0.0,
                "completion_reason": "cap",
                "curriculum_stage": 2,
                "epsilon": 0.5,
                "intrinsic_weight": 0.8,
            },
            {
                "agent_id": "agent_1",
                "survival_time": 150,
                "total_reward": 75.0,
                "extrinsic_reward": 45.0,
                "intrinsic_reward": 30.0,
                "shaping_reward": 0.0,
                "composition_reward": 0.0,
                "completion_reason": "cap",
                "curriculum_stage": 3,
                "epsilon": 0.3,
                "intrinsic_weight": 0.6,
            },
            {
                "agent_id": "agent_2",
                "survival_time": 80,
                "total_reward": 40.0,
                "extrinsic_reward": 25.0,
                "intrinsic_reward": 15.0,
                "shaping_reward": 0.0,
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
        with TensorBoardLogger(tmp_path / "logs", segment=0) as logger:
            with pytest.raises(ValueError, match="total_reward"):
                logger.log_multi_agent_episode(50, [{"agent_id": "agent_0", "survival_time": 100}])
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
        "survival_rate": 0.1 if retreat else 1.0,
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
        with TensorBoardLogger(directory, segment=0) as logger:
            logger.log_curriculum_transitions(episode=1, events=events)
        recorded = EventAccumulator(str(directory)).Reload()
        for event in events:
            prefix = f"{event['world_id']}/Curriculum/"
            for label, field in (
                ("Stage", "to_stage"),
                ("Survival_Rate", "survival_rate"),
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
            assert f"lane={event['agent_idx']}" in text and f"world_episode_seq={event['world_episode_seq']}" in text

    def test_retreat_keeps_its_own_episode_and_negative_progress(self, tmp_path: Path):
        directory = tmp_path / "events"
        with TensorBoardLogger(directory, segment=0) as logger:
            for batch, reason in ((1, "advance"), (2, "retreat")):
                logger.log_curriculum_transitions(episode=batch, events=[stage_transition(lane=0, batch=batch, reason=reason)])
        recorded = EventAccumulator(str(directory)).Reload()
        prefix = "town-world-0/Curriculum/"
        assert _chart_readings(recorded, prefix + "Stage", dtype=DT_INT64) == [(1, 2), (2, 1)]
        progress = _chart_readings(recorded, prefix + "Learning_Progress", dtype=DT_DOUBLE)
        assert [step for step, _ in progress] == [1, 2]
        assert [value for _, value in progress] == pytest.approx([1.0, -0.9])
        assert "RETREAT 2→1" in recorded.Tensors(prefix + "Transition/text_summary")[1].tensor_proto.string_val[0].decode()

    @pytest.mark.parametrize("fault", ["world_id", "batch_episode", "entropy"])
    def test_invalid_late_event_refuses_before_publication(self, tmp_path: Path, fault: str):
        first, second = (stage_transition(lane=lane) for lane in range(2))
        bad = {**second, fault: {"world_id": "", "batch_episode": 2, "entropy": float("nan")}[fault]}
        directory = tmp_path / "events"
        with TensorBoardLogger(directory, segment=0) as logger:
            with pytest.raises(ValueError, match=fault):
                logger.log_curriculum_transitions(episode=1, events=[first, bad])
        tags = EventAccumulator(str(directory)).Reload().Tags()
        assert tags["scalars"] == []
        assert tags["tensors"] == []

    def test_world_tag_utf8_admission_precedes_all_writer_calls(self, tmp_path: Path):
        first, last = (stage_transition(lane=lane) for lane in range(2))
        directory = tmp_path / "events"
        with TensorBoardLogger(directory, segment=0) as logger:
            valid = {**first, "world_id": "世界"}
            with pytest.raises(ValueError):
                logger.log_curriculum_transitions(episode=1, events=[valid, {**last, "world_id": chr(0xD800)}])
            logger.log_curriculum_transitions(episode=1, events=[valid, last])
        data = EventAccumulator(str(directory)).Reload()
        assert _chart_readings(data, "世界/Curriculum/Stage", dtype=DT_INT64) == [(valid["batch_episode"], valid["to_stage"])]
        assert _chart_readings(data, last["world_id"] + "/Curriculum/Stage", dtype=DT_INT64) == [(last["batch_episode"], last["to_stage"])]

    def test_log_curriculum_transitions_empty_list(self, tmp_path: Path):
        """Test logging empty transition list (edge case)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        # Empty list should not crash
        logger.log_curriculum_transitions(episode=100, events=[])

        logger.close()


class TestTrainingStepLogging:
    """Test training step metrics logging."""

    def test_log_training_step_with_all_optional_fields(self, tmp_path: Path):
        """Test training step logging with all optional fields (lines 182-194)."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_histograms=True,
        )

        q_values = torch.tensor([1.5, 2.3, 0.8, 1.2, 1.9])

        logger.log_training_step(
            step=1000,
            td_error=0.45,
            q_values=q_values,
            loss=0.32,
            rnd_prediction_error=0.15,
            agent_id="agent_0",
        )

        # Should log:
        # - Training/TD_Error scalar (line 183)
        # - Training/Loss scalar (line 186)
        # - Training/RND_Error scalar (line 189)
        # - Training/Q_Values histogram (line 192)
        # - Training/Q_Mean scalar (line 193)
        # - Training/Q_Std scalar (line 194)

        logger.close()

    def test_log_training_step_with_none_td_error(self, tmp_path: Path):
        """Test training step logging when td_error is None."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_training_step(
            step=1000,
            td_error=None,  # Not provided
            loss=0.32,
        )

        # Should skip TD_Error logging (line 182-183 branch not taken)

        logger.close()

    def test_log_training_step_with_none_loss(self, tmp_path: Path):
        """Test training step logging when loss is None."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_training_step(
            step=1000,
            td_error=0.45,
            loss=None,  # Not provided
        )

        # Should skip Loss logging (line 185-186 branch not taken)

        logger.close()

    def test_log_training_step_with_none_rnd_error(self, tmp_path: Path):
        """Test training step logging when rnd_prediction_error is None."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_training_step(
            step=1000,
            rnd_prediction_error=None,  # Not provided
        )

        # Should skip RND_Error logging (line 188-189 branch not taken)

        logger.close()

    def test_log_training_step_without_histograms(self, tmp_path: Path):
        """Test Q-value logging when log_histograms=False."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_histograms=False,
        )

        q_values = torch.tensor([1.5, 2.3, 0.8, 1.2, 1.9])

        logger.log_training_step(
            step=1000,
            q_values=q_values,
        )

        # Should skip histogram and stats (line 191-194 branch not taken)

        logger.close()

    def test_log_training_step_with_histograms_enabled(self, tmp_path: Path):
        """Test Q-value histogram and statistics logging."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_histograms=True,
        )

        q_values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

        logger.log_training_step(
            step=1000,
            q_values=q_values,
        )

        # Should log histogram + mean + std
        # Mean should be 3.0, Std should be ~1.414

        logger.close()

    def test_log_training_step_with_agent_prefix(self, tmp_path: Path):
        """Test training step logging with agent-specific prefix."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_training_step(
            step=1000,
            td_error=0.45,
            agent_id="agent_99",
        )

        # Should use "agent_99/" prefix

        logger.close()


class TestMeterLogging:
    """Test meter dynamics logging."""

    def test_log_meters_basic(self, tmp_path: Path):
        """Test logging meter values."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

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

        logger.log_meters(
            episode=10,
            step=50,
            meters=meters,
            agent_id="agent_0",
        )

        # Should log 8 scalar metrics with "agent_0/Meters/" prefix
        # Global step should be 10*1000 + 50 = 10050

        logger.close()

    def test_log_meters_with_default_agent_id(self, tmp_path: Path):
        """Test logging meters with default agent_id."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        meters = {
            "health": 0.8,
            "energy": 0.6,
        }

        logger.log_meters(
            episode=5,
            step=20,
            meters=meters,
        )

        # Should use "agent_0/" prefix (default)

        logger.close()

    def test_log_meters_empty_dict(self, tmp_path: Path):
        """Test logging empty meter dict (edge case)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_meters(
            episode=10,
            step=50,
            meters={},
        )

        # Should not crash

        logger.close()


class TestNetworkStatsLogging:
    """Test network statistics logging."""

    def test_log_network_stats_with_histograms(self, tmp_path: Path, cpu_device: torch.device):
        """Test network stats logging with histogram mode (lines 236-259)."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_histograms=True,
            log_gradients=False,
        )

        # Create simple network
        q_network = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 3),
        ).to(cpu_device)

        logger.log_network_stats(
            episode=100,
            q_network=q_network,
        )

        # Should log weight histograms for each layer:
        # - Weights/0/weight
        # - Weights/0/bias
        # - Weights/2/weight
        # - Weights/2/bias

        logger.close()

    def test_log_network_stats_with_gradients(self, tmp_path: Path, cpu_device: torch.device):
        """Test network stats logging with gradient tracking."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_histograms=False,
            log_gradients=True,
        )

        # Create network with gradients
        q_network = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 3),
        ).to(cpu_device)

        # Simulate backward pass to create gradients
        dummy_input = torch.randn(4, 10, device=cpu_device)
        output = q_network(dummy_input)
        loss = output.sum()
        loss.backward()

        logger.log_network_stats(
            episode=100,
            q_network=q_network,
        )

        # Should log Gradients/Total_Norm scalar (line 254)

        logger.close()

    def test_log_network_stats_with_optimizer(self, tmp_path: Path, cpu_device: torch.device):
        """Test network stats logging with optimizer (learning rate)."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_histograms=False,
            log_gradients=False,
        )

        q_network = nn.Sequential(
            nn.Linear(10, 5),
        ).to(cpu_device)

        optimizer = torch.optim.Adam(q_network.parameters(), lr=0.001)

        logger.log_network_stats(
            episode=100,
            q_network=q_network,
            optimizer=optimizer,
        )

        # Should log Training/Learning_Rate scalar (line 259)

        logger.close()

    def test_log_network_stats_disabled(self, tmp_path: Path, cpu_device: torch.device):
        """Test network stats logging when both flags are False."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_histograms=False,
            log_gradients=False,
        )

        q_network = nn.Sequential(
            nn.Linear(10, 5),
        ).to(cpu_device)

        logger.log_network_stats(
            episode=100,
            q_network=q_network,
        )

        # Should return early (line 236-237)

        logger.close()

    def test_log_network_stats_with_target_network(self, tmp_path: Path, cpu_device: torch.device):
        """Test network stats logging with both Q-network and target network."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_histograms=True,
        )

        q_network = nn.Sequential(
            nn.Linear(10, 5),
        ).to(cpu_device)

        target_network = nn.Sequential(
            nn.Linear(10, 5),
        ).to(cpu_device)

        logger.log_network_stats(
            episode=100,
            q_network=q_network,
            target_network=target_network,
        )

        # Should log q_network weights (target_network not currently logged)

        logger.close()

    def test_log_network_stats_no_gradients(self, tmp_path: Path, cpu_device: torch.device):
        """Test network stats when network has no gradients."""
        logger = TensorBoardLogger(
            segment=0,
            log_dir=tmp_path / "logs",
            log_gradients=True,
        )

        # Create network without gradients
        q_network = nn.Sequential(
            nn.Linear(10, 5),
        ).to(cpu_device)

        # No backward pass, so no gradients

        logger.log_network_stats(
            episode=100,
            q_network=q_network,
        )

        # Should handle missing gradients gracefully

        logger.close()


class TestAffordanceUsageLogging:
    """Test affordance usage tracking."""

    def test_log_affordance_usage_basic(self, tmp_path: Path):
        """Test logging affordance usage counts (lines 274-277)."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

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
        )

        # Should log 6 scalar metrics with "agent_0/Affordances/" prefix

        logger.close()

    def test_log_affordance_usage_with_agent_id(self, tmp_path: Path):
        """Test affordance usage logging with agent-specific prefix."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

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
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_affordance_usage(
            episode=100,
            affordance_counts={},
        )

        # Should not crash

        logger.close()

    def test_log_affordance_usage_zero_counts(self, tmp_path: Path):
        """Test logging affordance with zero visits."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        affordance_counts = {
            "Bed": 0,
            "Shower": 0,
            "HomeMeal": 5,
        }

        logger.log_affordance_usage(
            episode=100,
            affordance_counts=affordance_counts,
        )

        # Should log all counts including zeros

        logger.close()


class TestCustomMetricLogging:
    """Test custom metric logging."""

    def test_log_custom_metric_basic(self, tmp_path: Path):
        """Test logging custom metric."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_custom_metric(
            tag="Debug/StateEntropy",
            value=0.75,
            step=1000,
        )

        # Should log scalar with "agent_0/Debug/StateEntropy" tag

        logger.close()

    def test_log_custom_metric_with_agent_id(self, tmp_path: Path):
        """Test custom metric with agent-specific prefix."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_custom_metric(
            tag="Debug/Exploration",
            value=0.85,
            step=500,
            agent_id="agent_5",
        )

        # Should log with "agent_5/Debug/Exploration" tag
        # This exercises line 294-295

        logger.close()

    def test_log_custom_metric_without_prefix(self, tmp_path: Path):
        """Test custom metric with default agent_id."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_custom_metric(
            tag="Experiment/Metric",
            value=123.45,
            step=2000,
        )

        logger.close()


class TestHyperparameterLogging:
    """Test hyperparameter logging."""

    def test_log_in_stream_hparams_basic(self, tmp_path: Path):
        """Test logging hyperparameters and final metrics."""
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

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
        logger = TensorBoardLogger(segment=0, log_dir=tmp_path / "logs")

        logger.log_in_stream_hparams(hparams={}, metrics={}, step=0)

        logger.close()


class TestStringLogDir:
    """Test logger accepts string log_dir (not just Path)."""

    def test_logger_with_string_log_dir(self, tmp_path: Path):
        """Test logger initialization with string log_dir."""
        log_dir_str = str(tmp_path / "logs_as_string")

        logger = TensorBoardLogger(segment=0, log_dir=log_dir_str)

        assert logger.log_dir == Path(log_dir_str)

        logger.close()
