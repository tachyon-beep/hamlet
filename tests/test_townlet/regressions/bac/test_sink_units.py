"""Exact clock and owned-ending round trips through the three telemetry sinks."""

import json
from dataclasses import replace

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet.utils.demo_db import owned_batch
from townlet.demo.database import DemoDatabase
from townlet.population import runtime_registry
from townlet.training.clock_ledger import ClockLedger
from townlet.training.tensorboard_logger import OwnedEpisodeDisplay, TensorBoardLogger

SHARED_CURIOSITY = dict(
    curiosity_scope="shared",
    service_clock_unit="vector_tick",
    scope_guarantee="shared_population_state",
    state_initialization="declared",
    learning_resets=0,
)


def _events(world, episode, length, reason):
    if reason != "authored_terminal":
        return ()
    return (
        dict(
            world_id=world,
            world_episode_seq=episode,
            actor=0,
            decision_tick=length - 1,
            tick=length,
            matched=["test_terminal"],
            terminal_id="test_terminal",
        ),
    )


def _owned_batch(batch_episode, endings, clocks):
    lanes = tuple(
        runtime_registry.OwnedSinkLane(
            lane_index=index,
            agent_id=f"agent_{index}",
            world_id=world,
            world_episode_seq=batch_episode,
            events=_events(world, batch_episode, survival, reason),
            live_transitions=survival,
            native_completion=completed,
            terminal_id="test_terminal" if reason == "authored_terminal" else None,
            completion_reason=reason,
            total_reward=survival * 1.75,
            extrinsic_reward=survival * 2.0,
            intrinsic_reward=survival * 0.25,
            shaping_reward=survival * -0.5,
            adjustment_reward=0.0,
            composition_reward=0.0,
            runtime_intrinsic_scale=0.25,
        )
        for index, (world, survival, completed, reason) in enumerate(endings)
    )
    return runtime_registry.OwnedSinkBatch(
        batch_episode=batch_episode,
        clocks=clocks,
        lanes=lanes,
        measurements=None,
        curiosity=SHARED_CURIOSITY,
        committed_checkpoint_sequence=4,
        loaded_model_run_id="source-run",
        loaded_checkpoint_sequence=2,
        loaded_model_age_optimizer_updates=1,
        mean_absolute_td_error=5e38 if clocks.optimizer_updates else None,
        td_optimizer_update=clocks.optimizer_updates if clocks.optimizer_updates else None,
        practice=None,
        candidate=None,
    )


def _event_payload(events, batch_episode):
    matches = [event for event in events.Tensors("Owned/Batch/text_summary") if event.step == batch_episode]
    assert len(matches) == 1
    return json.loads(make_ndarray(matches[0].tensor_proto).item())


def _scalar_value(events, tag):
    (event,) = events.Tensors(tag)
    return make_ndarray(event.tensor_proto).item()


def _registry_survival(registry, count):
    snapshots = [registry.get_snapshot_for_agent(index) for index in range(count)]
    return {snapshot.agent_id: snapshot.survival_time for snapshot in snapshots}


def test_success_curve_counts_caps_and_omits_external_cuts(tmp_path):
    batch = _owned_batch(
        0,
        [
            ("won", 3, True, "authored_terminal"),
            ("lost", 3, True, "authored_terminal"),
            ("limit", 3, True, "cap"),
            ("cut", 3, True, "budget"),
        ],
        ClockLedger(vector_ticks=3, eligible_transitions=12, optimizer_updates=0, completed_batch_episodes=1),
    )
    displays = tuple(
        OwnedEpisodeDisplay(agent_id=lane.agent_id, curriculum_stage=0, epsilon=0.125, intrinsic_weight=0.25) for lane in batch.lanes
    )
    with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
        logger.log_owned_batch(batch, episode_metrics=displays)
    events = EventAccumulator(str(tmp_path)).Reload()
    assert all(f"agent_{index}/Episode/Success" not in events.Tags()["scalars"] for index in range(4))
    assert all(f"agent_{index}/Episode/Terminal/text_summary" in events.Tags()["tensors"] for index in range(2))
    assert "agent_2/Episode/Terminal/text_summary" not in events.Tags()["tensors"]


def test_owned_sink_reconciliation(tmp_path):
    worlds = ["world-Z", "world-A"]
    registry = runtime_registry.AgentRuntimeRegistry(["agent_0", "agent_1"], torch.device("cpu"))
    registry.record_survival_time(0, 2)
    registry.record_survival_time(1, 5)
    assert [registry.get_survival_time(index) for index in range(2)] == [2, 5]
    assert hasattr(DemoDatabase, "insert_owned_batch"), "SQL must accept a complete owned batch"

    batch = _owned_batch(
        0,
        [(worlds[0], 2, True, "authored_terminal"), (worlds[1], 5, True, "budget")],
        ClockLedger(vector_ticks=5, eligible_transitions=7, optimizer_updates=3, completed_batch_episodes=1),
    )
    log_path = tmp_path / "events"
    with DemoDatabase(tmp_path / "metrics.db") as db, TensorBoardLogger(log_path, segment=0, flush_every=10) as tensorboard:
        registry.record_owned_batch(batch, survival_by_agent=_registry_survival(registry, len(batch.lanes)))
        db.insert_owned_batch(batch)
        displays = tuple(
            OwnedEpisodeDisplay(agent_id=f"agent_{index}", curriculum_stage=index + 2, epsilon=0.125, intrinsic_weight=0.25)
            for index in range(2)
        )
        tensorboard.log_owned_batch(batch, episode_metrics=displays)
        tensorboard.flush()
        events = EventAccumulator(str(log_path)).Reload()
        expected_lanes = [
            dict(
                lane_index=index,
                agent_id=f"agent_{index}",
                world_id=world,
                world_episode_seq=0,
                events=list(_events(world, 0, survival, reason)),
                live_transitions=survival,
                native_completion=True,
                completion_reason=reason,
                terminal_id="test_terminal" if reason == "authored_terminal" else None,
                total_reward=survival * 1.75,
                extrinsic_reward=survival * 2,
                intrinsic_reward=survival * 0.25,
                shaping_reward=survival * -0.5,
                adjustment_reward=0.0,
                composition_reward=0.0,
                runtime_intrinsic_scale=0.25,
            )
            for index, (world, survival, reason) in enumerate([(worlds[0], 2, "authored_terminal"), (worlds[1], 5, "budget")])
        ]
        sql = owned_batch(db, 0)
        tb = _event_payload(events, 0)
        reg = registry.get_owned_batch(0)
        runtime_registry.verify_owned_sink_reconciliation(batch, sql=sql, tensorboard=tb, registry=reg)
        for payload in (sql, tb, reg):
            assert payload["lanes"] == expected_lanes
            assert payload["clocks"]["vector_ticks"] == 5
            assert payload["clocks"]["eligible_transitions"] == 7
            assert payload["clocks"]["optimizer_updates"] == 3
            assert payload["native_completions"] == 2
            assert payload["committed_checkpoint_sequence"] == 4
            assert payload["loaded_model_age_optimizer_updates"] == 1
            assert payload["loaded_model_run_id"] == "source-run"
            assert payload["loaded_checkpoint_sequence"] == 2
            assert payload["mean_absolute_td_error"] == 5e38
            assert payload["td_optimizer_update"] == 3
        (event,) = events.Tensors("Owned/mean_absolute_td_error")
        assert (event.step, make_ndarray(event.tensor_proto).item()) == (3, 5e38)
        assert _scalar_value(events, "Batch/Vector_Ticks") == 5
        assert _scalar_value(events, "Batch/Live_Agent_Transitions") == 7
        for index, lane in enumerate(expected_lanes):
            prefix = f"agent_{index}"
            assert _scalar_value(events, f"{prefix}/Episode/Live_Transitions") == lane["live_transitions"]
            for component in ("Total", "Extrinsic", "Intrinsic", "Shaping"):
                assert _scalar_value(events, f"{prefix}/Episode/{component}_Reward") == lane[f"{component.lower()}_reward"]
            (ending,) = events.Tensors(f"{prefix}/Episode/Completion_Reason/text_summary")
            assert make_ndarray(ending.tensor_proto).item().decode() == lane["completion_reason"]
            assert _scalar_value(events, f"{prefix}/Curriculum/Stage") == index + 2
            assert _scalar_value(events, f"{prefix}/Exploration/Epsilon") == 0.125
            assert _scalar_value(events, f"{prefix}/Exploration/Intrinsic_Weight") == 0.25

        tb["lanes"][0]["live_transitions"] = 3
        with pytest.raises(ValueError, match="TensorBoard"):
            runtime_registry.verify_owned_sink_reconciliation(batch, sql=sql, tensorboard=tb, registry=reg)
        for field, value in [("native_completions", 3), ("batch_episode", False)]:
            wrong = dict(sql, **{field: value})
            with pytest.raises(ValueError, match="SQL"):
                runtime_registry.verify_owned_sink_reconciliation(batch, sql=wrong, tensorboard=_event_payload(events, 0), registry=reg)
        registry.record_survival_time(0, 3)
        with pytest.raises(ValueError, match="survival"):
            registry.record_owned_batch(batch, survival_by_agent=_registry_survival(registry, len(batch.lanes)))


@pytest.mark.parametrize("status,suffix_reason,native", [("interrupted", "shutdown", False), ("failed", "budget", True)])
def test_owned_sink_terminal_keeps_confirmed_prefix(tmp_path, status, suffix_reason, native):
    registry = runtime_registry.AgentRuntimeRegistry(["agent_0"], torch.device("cpu"))
    registry.record_survival_time(0, 2)
    prefix = _owned_batch(0, [("world", 2, True, "cap")], ClockLedger(vector_ticks=2, eligible_transitions=2, completed_batch_episodes=1))
    suffix = _owned_batch(
        1,
        [("world", 2, native, suffix_reason)],
        ClockLedger(vector_ticks=2, eligible_transitions=2, completed_batch_episodes=int(native)),
    )
    log_path = tmp_path / "events"
    with DemoDatabase(tmp_path / "metrics.db") as db, TensorBoardLogger(log_path, segment=0, flush_every=10) as tensorboard:
        for batch in (prefix, suffix):
            registry.record_owned_batch(batch, survival_by_agent=_registry_survival(registry, len(batch.lanes)))
            db.insert_owned_batch(batch)
            tensorboard.log_owned_batch(batch, episode_metrics=None)
            tensorboard.flush()
            number = batch.batch_episode
            sql = owned_batch(db, number)
            tb = _event_payload(EventAccumulator(str(log_path)).Reload(), number)
            reg = registry.get_owned_batch(number)
            runtime_registry.verify_owned_sink_reconciliation(batch, sql=sql, tensorboard=tb, registry=reg)
            assert sql["native_completions"] == (1 if batch is prefix else int(native))
            assert sql["lanes"][0]["completion_reason"] == ("cap" if batch is prefix else suffix_reason)
        tensorboard.close()
        db.close_training(status=status)
        assert db.confirmed_training_status == status
        registry.record_owned_terminal(status=db.confirmed_training_status)
    with TensorBoardLogger(log_path, segment=0, flush_every=10) as terminal_publisher:
        terminal_publisher.log_owned_terminal(status=status, batch_episode=1)
    events = EventAccumulator(str(log_path)).Reload()
    (event,) = events.Tensors("Owned/Terminal_Status/text_summary")
    assert event.step == 1
    assert make_ndarray(event.tensor_proto).item().decode() == registry.owned_terminal_status == status
    with DemoDatabase(tmp_path / "metrics.db") as persisted:
        assert persisted.get_system_state("training_status") == status


@pytest.mark.parametrize("td_error", [0.5, 1.9999999360571385e38, 5e38], ids=["modest", "large-finite", "wide-finite"])
def test_x04_td_metric_round_trips_tensorboard(tmp_path, td_error):
    from townlet.training.telemetry import EpisodeScalars

    scalars = EpisodeScalars(by_update_clock={"Learner/TD_Abs_Mean": td_error}, by_predictor_clock={}, by_episode={})
    with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
        logger.log_episode_telemetry(scalars=scalars, episode=1, optimizer_updates=3, predictor_minibatches=0)
    events = EventAccumulator(str(tmp_path)).Reload()
    (event,) = events.Tensors("Learner/TD_Abs_Mean")
    assert event.step == 3
    assert make_ndarray(event.tensor_proto).item() == td_error


@pytest.mark.parametrize("run_id", [b"byte-id", "\ud800", " "])
def test_owned_sink_refuses_invalid_loaded_run_identity(run_id):
    batch = _owned_batch(0, [("world", 1, True, "budget")], ClockLedger(vector_ticks=1, eligible_transitions=1))
    with pytest.raises(ValueError, match="run ID"):
        replace(batch, loaded_model_run_id=run_id)


@pytest.mark.parametrize("reason", ["authored_terminal", "cap", "budget"])
def test_owned_sink_refuses_synthetic_native_ending(reason):
    with pytest.raises(ValueError, match="Synthetic"):
        _owned_batch(0, [("world", 1, False, reason)], ClockLedger(vector_ticks=1, eligible_transitions=1))


@pytest.mark.parametrize("reason", ["shutdown", "failure"])
def test_owned_sink_accepts_synthetic_prefix_ending(reason):
    batch = _owned_batch(0, [("world", 1, False, reason)], ClockLedger(vector_ticks=1, eligible_transitions=1))
    assert batch.to_payload()["native_completions"] == 0
    assert batch.to_payload()["lanes"][0]["completion_reason"] == reason


def test_owned_sink_refuses_checkpoint_as_an_ending():
    with pytest.raises(ValueError, match="completion reason"):
        _owned_batch(0, [("world", 1, True, "checkpoint")], ClockLedger(vector_ticks=1, eligible_transitions=1))


def test_owned_clock_preserves_wide_integer_tensor(tmp_path):
    wide = 2**53 + 1
    batch = _owned_batch(
        0,
        [("world", 1, True, "budget")],
        ClockLedger(vector_ticks=1, eligible_transitions=1, optimizer_updates=wide),
    )
    with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
        logger.log_owned_batch(batch, episode_metrics=None)
    events = EventAccumulator(str(tmp_path)).Reload()
    (event,) = events.Tensors("Owned/optimizer_updates")
    value = make_ndarray(event.tensor_proto).item()
    assert type(value) is int and value == wide
    assert _event_payload(events, 0)["clocks"]["optimizer_updates"] == wide
    clock_tags = {f"Owned/{unit}" for unit in batch.to_payload()["clocks"]}
    assert clock_tags | {"Owned/native_completions"} <= events.PluginTagToContent("scalars").keys()


def test_owned_clock_bounds_reject_before_tensorboard_publication(tmp_path):
    batch = _owned_batch(
        0,
        [("world", 1, True, "budget")],
        ClockLedger(vector_ticks=1, eligible_transitions=1, optimizer_updates=1),
    )
    with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
        with pytest.raises(ValueError, match="TensorBoard event step"):
            logger.log_owned_batch(replace(batch, td_optimizer_update=2**63), episode_metrics=None)
    assert not EventAccumulator(str(tmp_path)).Reload().Tags()["tensors"]


def test_owned_episode_projection_refuses_wrong_agent_before_writing(tmp_path):
    batch = _owned_batch(0, [("world", 1, True, "budget")], ClockLedger(vector_ticks=1, eligible_transitions=1))
    wrong = OwnedEpisodeDisplay(agent_id="agent_1", curriculum_stage=2, epsilon=0.125, intrinsic_weight=0.25)
    with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
        with pytest.raises(ValueError, match="agent IDs"):
            logger.log_owned_batch(batch, episode_metrics=(wrong,))
    tags = EventAccumulator(str(tmp_path)).Reload().Tags()
    assert not tags["scalars"] and not tags["tensors"]


def test_owned_public_projection_persists_exact_counts_and_wide_rewards(tmp_path):
    count = 2**24 + 1
    batch = _owned_batch(7, [("world", count, True, "budget")], ClockLedger(vector_ticks=count, eligible_transitions=count))
    lane = replace(
        batch.lanes[0], total_reward=5e38, extrinsic_reward=5e38, intrinsic_reward=0.0, shaping_reward=0.0, composition_reward=0.0
    )
    batch = replace(batch, lanes=(lane,))
    metrics = (OwnedEpisodeDisplay(agent_id="agent_0", curriculum_stage=3, epsilon=0.125, intrinsic_weight=0.25),)
    with TensorBoardLogger(tmp_path, segment=0, flush_every=10) as logger:
        logger.log_owned_batch(batch, episode_metrics=metrics)
    events = EventAccumulator(str(tmp_path)).Reload()
    expected = {
        "Batch/Vector_Ticks": count,
        "Batch/Live_Agent_Transitions": count,
        "agent_0/Episode/Live_Transitions": count,
        "agent_0/Curriculum/Stage": 3,
        "agent_0/Episode/Total_Reward": 5e38,
        "agent_0/Episode/Extrinsic_Reward": 5e38,
        "agent_0/Episode/Intrinsic_Reward": 0.0,
        "agent_0/Episode/Shaping_Reward": 0.0,
        "agent_0/Episode/Intrinsic_Ratio": 0.0,
        "agent_0/Exploration/Epsilon": 0.125,
        "agent_0/Exploration/Intrinsic_Weight": 0.25,
    }
    assert expected.keys() <= events.PluginTagToContent("scalars").keys()
    for tag, value in expected.items():
        (event,) = events.Tensors(tag)
        restored = make_ndarray(event.tensor_proto)
        assert restored.dtype.name == ("int64" if type(value) is int else "float64")
        assert (event.step, restored.item()) == (7, value)
    assert _event_payload(events, 7)["lanes"][0]["total_reward"] == 5e38


def test_owned_sink_lane_scales_and_summary():
    batch = _owned_batch(0, [("A", 1, True, "budget"), ("B", 1, True, "budget")], ClockLedger(vector_ticks=1, eligible_transitions=2))
    assert batch.to_payload()["intrinsic_scale_summary"] == {"statistic": "shared_population_scale", "value": 0.25}
    lanes = (replace(batch.lanes[0], runtime_intrinsic_scale=0.2), replace(batch.lanes[1], runtime_intrinsic_scale=0.8))
    private = replace(batch, lanes=lanes, curiosity=dict(SHARED_CURIOSITY, curiosity_scope="per_world")).to_payload()
    assert private["intrinsic_scale_summary"] == {"statistic": "mean_of_private_world_scales", "value": 0.5}
    assert [lane["runtime_intrinsic_scale"] for lane in private["lanes"]] == [0.2, 0.8]
    for scale in (None, float("nan"), -0.1, 1):
        with pytest.raises(ValueError, match="runtime intrinsic scale"):
            replace(batch.lanes[0], runtime_intrinsic_scale=scale)
    with pytest.raises(ValueError, match="runtime intrinsic scale"):
        replace(batch.lanes[0], live_transitions=0, native_completion=False, completion_reason="shutdown")


def test_owned_lane_refuses_a_wrong_residual_at_cancellation_scale():
    batch = _owned_batch(0, [("world", 1, True, "cap")], ClockLedger(vector_ticks=1, eligible_transitions=1, completed_batch_episodes=1))
    fields = dict(total_reward=0.0, extrinsic_reward=float(2**60), intrinsic_reward=1.0, shaping_reward=float(-(2**60)))
    with pytest.raises(ValueError, match="composition"):
        replace(batch.lanes[0], **fields)
    assert replace(batch.lanes[0], composition_reward=-1.0, **fields).composition_reward == -1.0
