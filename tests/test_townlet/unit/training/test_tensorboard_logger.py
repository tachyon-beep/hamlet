"""Parametrized unit tests for TensorBoardLogger using mocked SummaryWriter."""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest
from tensorboard.compat.proto.types_pb2 import DT_DOUBLE, DT_INT64
from tensorboard.util.tensor_util import make_ndarray


@contextmanager
def logger_with_writer(temp_dir, *, auto_close: bool = True, **logger_kwargs):
    """Patch SummaryWriter and yield (logger, writer, writer_class_mock)."""

    from townlet.training.tensorboard_logger import TensorBoardLogger

    with patch("townlet.training.tensorboard_logger.SummaryWriter") as writer_cls:
        writer = Mock()
        writer_cls.return_value = writer
        log_dir = logger_kwargs.pop("log_dir", temp_dir)
        logger_kwargs.setdefault("flush_every", 10)
        logger = TensorBoardLogger(segment=0, log_dir=log_dir, **logger_kwargs)
        try:
            yield logger, writer, writer_cls
        finally:
            if auto_close:
                logger.close()


_DISPLAY = {"curriculum_stage": 1, "epsilon": 0.0, "intrinsic_weight": 0.0, "agent_id": "agent_0"}


def _chart_writes(writer):
    writes = []
    for call in writer._get_file_writer.return_value.add_summary.call_args_list:
        summary, step = call.args
        for value in summary.value:
            assert value.metadata.plugin_data.plugin_name == "scalars"
            encoded = make_ndarray(value.tensor)
            assert encoded.ndim == 0
            writes.append((value.tag, step, value.tensor.dtype, encoded.item()))
    return writes


def test_logger_initialization_creates_directory(temp_test_dir):
    log_dir = temp_test_dir / "logs"
    assert not log_dir.exists()

    with logger_with_writer(log_dir) as (_, _, writer_cls):
        writer_cls.assert_called_once_with(str(log_dir), filename_suffix=".seg00000")

    assert log_dir.exists()


def test_logger_initialization_respects_custom_flags(temp_test_dir):
    with logger_with_writer(temp_test_dir, flush_every=20) as (logger, _, _):
        assert logger.flush_every == 20
        assert logger.episodes_logged == 0


@pytest.mark.parametrize("flush_every", [0, -1, 1.5, True])
def test_logger_refuses_a_flush_interval_that_is_not_a_positive_integer(temp_test_dir, flush_every):
    with pytest.raises(ValueError, match="flush_every"), logger_with_writer(temp_test_dir, flush_every=flush_every):
        pass


@pytest.mark.parametrize(
    ("total_reward", "intrinsic_reward", "expected_calls"),
    [(100.0, 40.0, 1), (0.0, 0.0, 0)],
    ids=["with_ratio", "no_ratio"],
)
def test_log_episode_intrinsic_ratio(temp_test_dir, total_reward, intrinsic_reward, expected_calls):
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        logger.log_episode(
            episode=1,
            live_transitions=10,
            total_reward=total_reward,
            intrinsic_reward=intrinsic_reward,
            extrinsic_reward=total_reward - intrinsic_reward,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )

    ratio_calls = [(step, dtype, value) for tag, step, dtype, value in _chart_writes(writer) if tag.endswith("/Intrinsic_Ratio")]
    assert ratio_calls == [(1, DT_DOUBLE, 0.4)] * expected_calls
    assert not any(call.args[0].endswith("/Intrinsic_Ratio") for call in writer.add_scalar.call_args_list)


def test_log_episode_triggers_auto_flush(temp_test_dir):
    with logger_with_writer(temp_test_dir, auto_close=False, flush_every=2) as (logger, writer, _):
        logger.log_episode(
            episode=1,
            live_transitions=5,
            total_reward=1.0,
            extrinsic_reward=1.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )
        assert writer.flush.call_count == 0
        logger.log_episode(
            episode=2,
            live_transitions=5,
            total_reward=1.0,
            extrinsic_reward=1.0,
            intrinsic_reward=0.0,
            shaping_reward=0.0,
            adjustment_reward=0.0,
            composition_reward=0.0,
            curriculum_stage=1,
            epsilon=0.0,
            intrinsic_weight=0.0,
            agent_id="agent_0",
        )
        writer.flush.assert_called_once()
        logger.close()


@pytest.mark.parametrize("has_add_text", [True, False], ids=["with_text", "without_text"])
def test_log_curriculum_transitions_handles_add_text(temp_test_dir, has_add_text):
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        if has_add_text:
            writer.add_text = Mock()
        elif hasattr(writer, "add_text"):
            del writer.add_text

        logger.log_curriculum_transitions(
            episode=42,
            events=[
                {
                    "agent_idx": 0,
                    "world_id": "town-world-0",
                    "world_episode_seq": 3,
                    "batch_episode": 42,
                    "from_stage": 1,
                    "to_stage": 2,
                    "measure_name": "effort",
                    "measure_better": "lower",
                    "measure_value": 0.8,
                    "learning_progress": 0.9,
                    "entropy": 0.5,
                    "reason": "advance",
                    "steps_at_stage": 100,
                }
            ],
        )

    assert _chart_writes(writer) == [
        ("town-world-0/Curriculum/Stage", 42, DT_INT64, 2),
        ("town-world-0/Curriculum/Measures/effort", 42, DT_DOUBLE, 0.8),
        ("town-world-0/Curriculum/Learning_Progress", 42, DT_DOUBLE, 0.9),
        ("town-world-0/Curriculum/Entropy", 42, DT_DOUBLE, 0.5),
    ]
    if has_add_text:
        writer.add_text.assert_called_once()
    else:
        assert not any("Transition" in call[0][0] for call in writer.add_scalar.call_args_list if len(call[0]) > 0)


def test_log_multi_agent_episode_counts_agents(temp_test_dir):
    with logger_with_writer(temp_test_dir) as (logger, _, _):
        logger.log_multi_agent_episode(
            episode=5,
            agents=[
                {
                    "agent_id": "agent_0",
                    "live_transitions": 10,
                    "completion_reason": "cap",
                    "total_reward": 5.0,
                    "extrinsic_reward": 3.0,
                    "intrinsic_reward": 1.0,
                    "shaping_reward": 1.0,
                    "adjustment_reward": 0.0,
                    "composition_reward": 0.0,
                    "curriculum_stage": 0,
                    "epsilon": 0.0,
                    "intrinsic_weight": 0.0,
                },
                {
                    "agent_id": "agent_1",
                    "live_transitions": 20,
                    "completion_reason": "budget",
                    "total_reward": 8.0,
                    "extrinsic_reward": 6.0,
                    "intrinsic_reward": 2.0,
                    "shaping_reward": 0.0,
                    "adjustment_reward": 0.0,
                    "composition_reward": 0.0,
                    "curriculum_stage": 0,
                    "epsilon": 0.0,
                    "intrinsic_weight": 0.0,
                },
            ],
        )
        assert logger.episodes_logged == 2


def _canonical_agent() -> dict:
    return {
        "agent_id": "lane-0",
        "live_transitions": 2,
        "completion_reason": "authored_terminal",
        "total_reward": 5.0,
        "extrinsic_reward": 2.0,
        "intrinsic_reward": 1.0,
        "shaping_reward": 2.0,
        "adjustment_reward": 0.0,
        "composition_reward": 0.0,
        "curriculum_stage": 2,
        "epsilon": 0.4,
        "intrinsic_weight": 0.6,
    }


@pytest.mark.parametrize(
    "field", ["agent_id", "live_transitions", "completion_reason", "total_reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward"]
)
def test_canonical_episode_requires_fields_before_any_agent_publication(temp_test_dir, field):
    good = _canonical_agent()
    bad = {**_canonical_agent(), "agent_id": "lane-1"}
    del bad[field]
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        with pytest.raises(ValueError, match=field):
            logger.log_multi_agent_episode(3, [good, bad])
        writer.add_scalar.assert_not_called()
        writer._get_file_writer.return_value.add_summary.assert_not_called()
        writer.add_text.assert_not_called()
        assert logger.episodes_logged == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("live_transitions", True),
        ("live_transitions", 2.0),
        ("live_transitions", "2"),
        ("live_transitions", 0),
        ("live_transitions", -2),
        ("total_reward", float("nan")),
        ("extrinsic_reward", float("inf")),
        ("intrinsic_reward", -float("inf")),
        ("shaping_reward", True),
        ("intrinsic_reward", "1.0"),
        ("total_reward", 9.0),
        ("completion_reason", "death"),
        ("completion_reason", None),
        ("completion_reason", True),
        ("agent_id", ""),
        ("agent_id", None),
        ("epsilon", float("nan")),
        ("intrinsic_weight", float("inf")),
        ("curriculum_stage", True),
    ],
)
def test_canonical_episode_refuses_bad_later_row_without_partial_publication(temp_test_dir, field, value):
    good = _canonical_agent()
    bad = {**_canonical_agent(), "agent_id": "lane-1", field: value}
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        with pytest.raises(ValueError):
            logger.log_multi_agent_episode(3, [good, bad])
        writer.add_scalar.assert_not_called()
        writer._get_file_writer.return_value.add_summary.assert_not_called()
        writer.add_text.assert_not_called()
        assert logger.episodes_logged == 0


@pytest.mark.parametrize("reason", ["authored_terminal", "cap", "budget", "shutdown"])
def test_canonical_episode_forwards_components_and_shared_reason(temp_test_dir, reason):
    data = {**_canonical_agent(), "completion_reason": reason}
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        logger.log_multi_agent_episode(3, [data])
        writes = _chart_writes(writer)
        for suffix, expected in (("Total", 5.0), ("Extrinsic", 2.0), ("Intrinsic", 1.0), ("Shaping", 2.0)):
            tag = f"lane-0/Episode/{suffix}_Reward"
            assert [write for write in writes if write[0] == tag] == [(tag, 3, DT_DOUBLE, expected)]
            assert not any(call.args[0] == tag for call in writer.add_scalar.call_args_list)
        writer.add_text.assert_called_once_with("lane-0/Episode/Completion_Reason", reason, 3)


@pytest.mark.parametrize("episode", [True, -1, 1.5, "3"])
def test_canonical_episode_requires_nonnegative_integer_episode_before_publication(temp_test_dir, episode):
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        with pytest.raises(ValueError, match="episode"):
            logger.log_multi_agent_episode(episode, [_canonical_agent()])
        writer.add_scalar.assert_not_called()
        writer._get_file_writer.return_value.add_summary.assert_not_called()
        writer.add_text.assert_not_called()


def test_canonical_episode_includes_the_delivery_residual_and_emits_zero_shaping(temp_test_dir):
    data = {
        **_canonical_agent(),
        "total_reward": 0.1 + 0.2,
        "extrinsic_reward": 0.1,
        "intrinsic_reward": 0.2,
        "shaping_reward": 0.0,
        "adjustment_reward": 0.0,
        "composition_reward": 2**-55,
    }
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        logger.log_multi_agent_episode(3, [data])
        [shaping] = [write for write in _chart_writes(writer) if write[0] == "lane-0/Episode/Shaping_Reward"]
        assert shaping == ("lane-0/Episode/Shaping_Reward", 3, DT_DOUBLE, 0.0)


def test_log_meters_emits_expected_scalars(temp_test_dir):
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        logger.log_state(episode=10, step=5, state={"health": 0.8, "energy": 0.6}, agent_id="agent_0")
    assert len(writer.add_scalar.call_args_list) == 2


def test_log_affordance_usage_logs_each_entry(temp_test_dir):
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        logger.log_affordance_usage(episode=3, affordance_counts={"Bed": 4, "Shower": 2}, agent_id="agent_0")
    assert len(writer.add_scalar.call_args_list) == 2


def test_flush_invokes_writer_flush(temp_test_dir):
    with logger_with_writer(temp_test_dir, auto_close=False) as (logger, writer, _):
        logger.flush()
        writer.flush.assert_called_once()
        logger.close()


def test_close_invokes_writer_flush_and_close(temp_test_dir):
    with logger_with_writer(temp_test_dir, auto_close=False) as (logger, writer, _):
        logger.close()
        assert writer.flush.call_count >= 1
        writer.close.assert_called_once()


def test_context_manager_closes_logger(temp_test_dir):
    with patch("townlet.training.tensorboard_logger.SummaryWriter") as writer_cls:
        writer = Mock()
        writer_cls.return_value = writer
        from townlet.training.tensorboard_logger import TensorBoardLogger

        with TensorBoardLogger(segment=0, log_dir=temp_test_dir, flush_every=10) as logger:
            assert logger is not None

        assert writer.flush.call_count >= 1
        writer.close.assert_called_once()


def test_log_episode_requires_and_reconciles_composition_before_writing(temp_test_dir):
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        rewards = {
            "total_reward": 2.0,
            "extrinsic_reward": 5.0,
            "intrinsic_reward": 0.0,
            "shaping_reward": 0.0,
            "adjustment_reward": 0.0,
            **_DISPLAY,
        }
        with pytest.raises(ValueError, match="composition"):
            logger.log_episode(episode=1, live_transitions=1, composition_reward=0.0, **rewards)
        with pytest.raises(TypeError, match="composition_reward"):
            logger.log_episode(episode=1, live_transitions=1, **rewards)
        assert not _chart_writes(writer)
        logger.log_episode(episode=1, live_transitions=1, composition_reward=-3.0, **rewards)
        assert ("agent_0/Episode/Composition_Reward", 1, DT_DOUBLE, -3.0) in _chart_writes(writer)


def test_tensorboard_has_no_per_tick_or_last_update_training_publishers():
    from townlet.training.tensorboard_logger import TensorBoardLogger

    for removed in (
        "log_reward_component_means",
        "log_reward_components",
        "log_training_step",
        "log_network_stats",
        "log_custom_metric",
    ):
        assert not hasattr(TensorBoardLogger, removed), removed


@pytest.mark.parametrize("agent_id", ["", "   "])
def test_agent_scoped_charts_refuse_an_empty_agent_id(temp_test_dir, agent_id):
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        with pytest.raises(ValueError, match="agent_id"):
            logger.log_state(episode=1, step=1, state={"energy": 0.5}, agent_id=agent_id)
        with pytest.raises(ValueError, match="agent_id"):
            logger.log_affordance_usage(episode=1, affordance_counts={"Bed": 1}, agent_id=agent_id)
    assert writer.add_scalar.call_count == 0


def test_episode_charts_reject_a_wrong_residual_at_cancellation_scale(temp_test_dir):
    data = {
        **_canonical_agent(),
        "total_reward": 0.0,
        "extrinsic_reward": float(2**60),
        "intrinsic_reward": 1.0,
        "shaping_reward": float(-(2**60)),
        "adjustment_reward": 0.0,
    }
    with logger_with_writer(temp_test_dir) as (logger, writer, _):
        with pytest.raises(ValueError, match="composition"):
            logger.log_multi_agent_episode(3, [data])
        assert not _chart_writes(writer)
        logger.log_multi_agent_episode(3, [{**data, "composition_reward": -1.0}])


def test_segment_rotation_respects_the_episode_boundary(tmp_path):
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto.event_pb2 import Event

    from townlet.training.tensorboard_logger import TensorBoardLogger

    with TensorBoardLogger(tmp_path, segment=2, flush_every=10) as logger:
        logger.begin_episode()
        logger.writer.add_scalar("tick", 7, 7)
        with pytest.raises(RuntimeError, match="open episode"):
            logger.close_segment()
        logger.commit_episode()
        logger.close_segment()
        logger.begin_segment(3)
        logger.begin_episode()
        logger.writer.add_scalar("tick", 8, 8)
        logger.discard_episode()
        logger.writer.add_scalar("tick", 9, 9)

    steps_by_segment = {}
    for path in tmp_path.glob("events.out.tfevents.*"):
        events = (Event.FromString(record) for record in RawEventFileLoader(str(path)).Load())
        steps_by_segment[path.suffix] = [event.step for event in events if event.summary.value]
    assert steps_by_segment == {".seg00002": [7], ".seg00003": [9]}


def test_in_stream_hparams_have_no_subrun(tmp_path):
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto.event_pb2 import Event

    from townlet.training.tensorboard_logger import TensorBoardLogger

    with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
        logger.log_in_stream_hparams(hparams={"lr": 0.01}, metrics={"final_reward": 10.0}, step=2)
    [path] = tmp_path.iterdir()
    assert path.is_file()
    events = (Event.FromString(record) for record in RawEventFileLoader(str(path)).Load())
    assert {(value.tag, event.step) for event in events for value in event.summary.value} == {
        ("_hparams_/experiment", 2),
        ("_hparams_/session_start_info", 2),
        ("_hparams_/session_end_info", 2),
        ("final_reward", 2),
    }
