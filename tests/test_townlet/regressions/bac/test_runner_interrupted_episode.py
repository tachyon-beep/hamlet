"""Public demo runs must resolve participated lanes after a failed vector step."""

import hashlib
import json
import math
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from queue import Full

import msgpack
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto.types_pb2 import DT_INT64
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet.helpers.config_builder import PRIMARY_LEVEL_NAME
from tests.test_townlet.utils.demo_db import latest_episodes
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import DemoDatabase
from townlet.demo.run_identity import training_event_directory
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.runtime_registry import AgentRuntimeRegistry
from townlet.population.vectorized import VectorizedPopulation
from townlet.recording.receipts import RecordingDrainError
from townlet.recording.recorder import EpisodeRecorder
from townlet.training.load_modes import select_latest_checkpoint
from townlet.training.tensorboard_logger import TensorBoardLogger


def _make_runner(tmp_path, config_pack_factory, *, lanes, horizon=3, learner=False, recorded_lane=0):
    def configure(data):
        data["run"]["identity"]["worlds"] = lanes
        data["curriculum"]["episode"]["time_limit"] = horizon
        if learner:
            data["learner"]["update"]["train_frequency"] = 2
            data["learner"]["replay"]["batch_size"] = 1
            data["learner"]["replay"]["min_size"] = 1
        data["run"]["envelope"]["checkpoint_interval"] = 1
        data["run"]["envelope"]["recording"] = {
            "enabled": True,
            "output_dir": "recordings",
            "max_queue_size": 10,
            "compression": "none",
            "criteria": {"periodic": {"interval": 1}},
            "lane": recorded_lane,
        }

    return DemoRunner(
        config_dir=config_pack_factory(modifier=configure),
        db_path=tmp_path / "metrics.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(tuple(f"failure-test-world-{lane}" for lane in range(lanes))),
        level_name=PRIMARY_LEVEL_NAME,
        max_episodes=1,
    )


def _read_outputs(runner, *, recorded_lane=0):
    with closing(DemoDatabase(runner.db_path)) as observed:
        return (
            observed.get_system_state("training_status"),
            latest_episodes(observed, limit=100),
            observed.list_scoped_recordings(run_id=runner.training_run.run_id, lane=recorded_lane),
        )


def _owned_payload(runner, *, batch_episode):
    with closing(DemoDatabase(runner.db_path)) as observed:
        raw = observed.get_system_state(f"townlet.owned-batch:{batch_episode}")
    return json.loads(raw) if raw is not None else None


def _owned_events(runner):
    return EventAccumulator(str(training_event_directory(runner.db_path, run_id=runner.training_run.run_id))).Reload()


def _event_value(event):
    return make_ndarray(event.tensor_proto).item()


def _assert_owned_across_sinks(runner, *, status, batch_episode=0):
    payload = _owned_payload(runner, batch_episode=batch_episode)
    assert payload is not None
    registry = runner.population.runtime_registry
    assert registry.get_owned_batch(batch_episode) == payload
    assert registry.owned_terminal_status == status
    events = _owned_events(runner)
    (batch_event,) = [event for event in events.Tensors("Owned/Batch/text_summary") if event.step == batch_episode]
    assert json.loads(_event_value(batch_event)) == payload
    assert _event_value(events.Tensors("Owned/Terminal_Status/text_summary")[-1]) == status.encode()
    return payload


def _assert_recorded(runner, rows, *, reason, steps):
    (row,) = rows
    locator = Path(row["file_path"])
    assert not locator.is_absolute()
    raw = (runner.recordings_root / locator).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["file_sha256"]
    artifact = msgpack.unpackb(raw, raw=False)
    assert artifact["metadata"] == json.loads(row["metadata_json"])
    assert artifact["metadata"]["completion_reason"] == reason
    assert artifact["metadata"]["survival_steps"] == row["frame_count"] == steps
    assert [frame["step"] for frame in artifact["steps"]] == list(range(steps))
    assert artifact["steps"][-1]["done"] == (reason == "authored_terminal")


def _force_meter_depletion(monkeypatch, *, lane, tick):
    real_depletion = VectorizedHamletEnv._apply_vtc_passive_depletion
    ticks = 0

    def deplete(env, *args, **kwargs):
        nonlocal ticks
        real_depletion(env, *args, **kwargs)
        ticks += 1
        if ticks == tick:
            env.vfs_registry.agent_state()[lane].zero_()

    monkeypatch.setattr(VectorizedHamletEnv, "_apply_vtc_passive_depletion", deplete)


@pytest.mark.parametrize(
    ("error_type", "reason", "status", "mutate"),
    [
        (KeyboardInterrupt, "shutdown", "interrupted", False),
        (RuntimeError, "failure", "failed", False),
        (RuntimeError, "failure", "failed", True),
    ],
)
def test_run_finishes_only_the_confirmed_prefix(tmp_path, config_pack_factory, monkeypatch, error_type, reason, status, mutate):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=2, learner=mutate)
    real_step = VectorizedPopulation.step_population
    real_capture = EpisodeRecorder._capture
    original = error_type("fault after an accepted vector tick")
    captured = []
    checkpoints = []
    meters = []
    curriculum_effects = []
    monkeypatch.setattr(runner, "_publish_checkpoint", lambda *, save_reason: checkpoints.append(save_reason))
    if mutate:
        _force_meter_depletion(monkeypatch, lane=0, tick=2)
    real_complete = runner._complete_training_episode

    def complete():
        curriculum_effects.append(True)
        return real_complete()

    def step(population, env):
        if captured:
            assert population.episode_step_counts.tolist() == [1, 1]
            meters.append(env.vfs_registry.agent_state().detach().cpu().clone())
            if mutate:
                failed_tick = real_step(population, env)
                assert population.clock_ledger.optimizer_updates == 1
                assert population.episode_step_counts.tolist() == [2, 2]
                (unconfirmed_terminal,) = failed_tick.info["episode_completions"]
                assert unconfirmed_terminal.agent_idx == 0
                env.vfs_registry.agent_state().zero_()
            raise original
        return real_step(population, env)

    def capture(recorder, *args, **kwargs):
        ticket = real_capture(recorder, *args, **kwargs)
        captured.append(ticket)
        return ticket

    monkeypatch.setattr(runner, "_complete_training_episode", complete)
    monkeypatch.setattr(VectorizedPopulation, "step_population", step)
    monkeypatch.setattr(EpisodeRecorder, "_capture", capture)
    with pytest.raises(error_type) as caught:
        runner.run()

    assert caught.value is original
    assert caught.value.__cause__ is None
    (ticket,) = captured
    assert (ticket.sequence, ticket.episode, ticket.lane) == (0, 0, 0)
    assert runner.completed_live_agent_steps == 2
    assert runner.current_episode == 0
    assert runner.population.clock_ledger.completed_batch_episodes == 0
    assert not curriculum_effects
    assert set(checkpoints) <= {"initial"}
    assert runner.env.world_phase != "released-completed"
    assert not runner.recorder.writer_thread.is_alive()
    assert runner.recorder.queue.unfinished_tasks == 0
    assert len(runner.episode_termination) == 2
    for lane, outcome in enumerate(runner.episode_termination):
        assert (outcome.batch_episode, outcome.agent_idx, outcome.survival_time, outcome.reason) == (0, lane, 1, reason)
        assert outcome.world_id == f"failure-test-world-{lane}"
        torch.testing.assert_close(outcome.final_state, meters[0][lane])

    observed_status, metrics, rows = _read_outputs(runner)
    assert observed_status == status
    (metric,) = metrics
    assert (metric["completion_reason"], metric["survival_time"], metric["batch_episode_steps"], metric["live_agent_transitions"]) == (
        reason,
        1,
        1,
        2,
    )
    _assert_recorded(runner, rows, reason=reason, steps=1)
    payload = _assert_owned_across_sinks(runner, status=status)
    assert payload["clocks"]["vector_ticks"] == 1
    assert payload["clocks"]["eligible_transitions"] == 2
    assert payload["clocks"]["completed_batch_episodes"] == 0
    assert payload["clocks"]["optimizer_updates"] == 0
    assert [(lane["survival_time"], lane["completion_reason"], lane["native_completion"]) for lane in payload["lanes"]] == [
        (1, reason, False),
        (1, reason, False),
    ]


def test_run_reports_bound_receipts_when_interrupted_publication_collides(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=1)
    real_step = VectorizedPopulation.step_population
    original = KeyboardInterrupt("fault after an accepted frame")
    collisions = []

    def step(population, env):
        if int(population.episode_step_counts[0]):
            collision = runner.recorder.output_dir / "episode_000000.msgpack"
            collision.write_bytes(b"existing immutable path")
            collisions.append(collision)
            raise original
        return real_step(population, env)

    monkeypatch.setattr(VectorizedPopulation, "step_population", step)
    with pytest.raises(KeyboardInterrupt) as caught:
        runner.run()

    assert caught.value is original
    drain = caught.value.__cause__
    assert isinstance(drain, RecordingDrainError)
    assert drain.run_id == runner.training_run.run_id
    assert [(r.ticket.sequence, r.ticket.episode, r.ticket.lane, r.status) for r in runner.recorder.writer.receipts] == [
        (0, 0, 0, "failed"),
        (1, 0, 0, "failed"),
    ]
    (error,) = drain.errors
    assert error.phase == "artifact"
    assert isinstance(error.cause, FileExistsError)
    (collision,) = collisions
    assert collision.read_bytes() == b"existing immutable path"
    assert not runner.recorder.writer_thread.is_alive()
    with pytest.raises(RecordingDrainError) as repeated:
        runner._cleanup()
    assert repeated.value is drain
    status, metrics, rows = _read_outputs(runner)
    assert status == "failed"
    assert not rows
    assert metrics[0]["completion_reason"] == "shutdown"


def test_run_refuses_incomplete_recording_after_capture_admission_fails(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=1)
    real_capture = EpisodeRecorder.record_bound_step
    original = Full("second frame was refused")

    def capture(recorder, **kwargs):
        if kwargs["step"] == 1:
            raise original
        return real_capture(recorder, **kwargs)

    monkeypatch.setattr(EpisodeRecorder, "record_bound_step", capture)
    with pytest.raises(Full) as caught:
        runner.run()
    assert caught.value is original
    drain = caught.value.__cause__
    assert isinstance(drain, RecordingDrainError)
    assert drain.run_id == runner.training_run.run_id
    assert [(r.ticket.sequence, r.ticket.episode, r.ticket.lane, r.status) for r in runner.recorder.writer.receipts] == [
        (0, 0, 0, "failed"),
        (1, 0, 0, "failed"),
    ]
    (error,) = drain.errors
    assert error.phase == "admission"
    assert "Recording frame count must equal eligible survival" in str(error.cause)
    assert not runner.recorder.writer_thread.is_alive()
    status, metrics, rows = _read_outputs(runner)
    assert status == "failed"
    assert (metrics[0]["completion_reason"], metrics[0]["survival_time"]) == ("failure", 2)
    assert not rows
    assert not tuple(runner.recorder.output_dir.glob("episode_*.msgpack"))


def test_run_does_not_invent_a_completed_tick_when_the_first_step_raises(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=1)
    original = RuntimeError("first vector tick failed after mutating the environment")
    real_step = VectorizedPopulation.step_population

    def step(population, env):
        real_step(population, env)
        assert int(population.episode_step_counts[0]) == 1
        raise original

    monkeypatch.setattr(VectorizedPopulation, "step_population", step)
    with pytest.raises(RuntimeError) as caught:
        runner.run()
    assert caught.value is original
    assert caught.value.__cause__ is None
    assert runner.completed_live_agent_steps == 0
    assert runner.population.clock_ledger.completed_batch_episodes == 0
    assert not runner.recorder.writer_thread.is_alive()
    status, metrics, rows = _read_outputs(runner)
    assert status == "failed"
    assert not metrics and not rows
    assert _owned_payload(runner, batch_episode=0) is None
    assert runner.population.runtime_registry.get_owned_batch(0) is None
    assert "Owned/Batch/text_summary" not in _owned_events(runner).Tags()["tensors"]


@pytest.mark.parametrize("terminal_lane", [0, 1])
def test_run_keeps_a_previously_terminal_lane_when_a_peer_fails(tmp_path, config_pack_factory, monkeypatch, terminal_lane):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=2, horizon=30)
    real_step = VectorizedPopulation.step_population
    original = RuntimeError("surviving peer failed on the next tick")
    natural = []

    def step(population, env):
        if natural:
            raise original
        state = real_step(population, env)
        if not state.info["episode_completions"]:
            return state
        (completion,) = state.info["episode_completions"]
        assert completion.agent_idx == terminal_lane
        assert completion.reason == "authored_terminal"
        (event,) = population.completed_outcomes
        natural.append((completion, event))
        return state

    _force_meter_depletion(monkeypatch, lane=terminal_lane, tick=9)
    monkeypatch.setattr(VectorizedPopulation, "step_population", step)
    with pytest.raises(RuntimeError) as caught:
        runner.run()
    assert caught.value is original
    assert caught.value.__cause__ is None
    ((completion, event),) = natural
    assert runner.episode_termination[terminal_lane].reason == completion.reason
    assert runner.episode_termination[1 - terminal_lane].reason == "failure"
    torch.testing.assert_close(runner.episode_termination[terminal_lane].final_state, completion.final_state)
    assert runner.population.clock_ledger.completed_batch_episodes == 0
    status, metrics, rows = _read_outputs(runner)
    expected_recording_reason = completion.reason if terminal_lane == 0 else "failure"
    assert status == "failed"
    assert metrics[0]["completion_reason"] == expected_recording_reason
    _assert_recorded(runner, rows, reason=expected_recording_reason, steps=9)
    payload = _assert_owned_across_sinks(runner, status=status)
    _assert_native_rewards(payload["lanes"][terminal_lane], event)
    if terminal_lane == 0:
        _assert_native_rewards(metrics[0], event)
        _assert_native_rewards(json.loads(rows[0]["metadata_json"]), event)
    observed = _owned_events(runner)
    for tag in ("Batch/Vector_Ticks", "agent_0/Episode/Survival_Time"):
        assert tag not in observed.Tags()["scalars"]
        assert observed.SummaryMetadata(tag).plugin_data.plugin_name == "scalars"
        (event,) = observed.Tensors(tag)
        assert event.tensor_proto.dtype == DT_INT64
        assert make_ndarray(event.tensor_proto).ndim == 0
        assert (event.step, _event_value(event)) == (0, 9)
    for lane, row in enumerate(payload["lanes"]):
        assert row["native_completion"] is (lane == terminal_lane)
        assert row["completion_reason"] == (completion.reason if lane == terminal_lane else "failure")


@pytest.mark.parametrize("terminal_lane", [0, 1])
def test_failed_episode_records_the_declared_lane(tmp_path, config_pack_factory, monkeypatch, terminal_lane):
    """On the failure path the recording is the declared lane's ending, the metrics row lane 0's (#107)."""
    runner = _make_runner(tmp_path, config_pack_factory, lanes=2, horizon=30, recorded_lane=1)
    real_step = VectorizedPopulation.step_population
    original = RuntimeError("surviving peer failed on the next tick")
    natural = []

    def step(population, env):
        if natural:
            raise original
        state = real_step(population, env)
        if state.info["episode_completions"]:
            natural.extend(state.info["episode_completions"])
        return state

    _force_meter_depletion(monkeypatch, lane=terminal_lane, tick=9)
    monkeypatch.setattr(VectorizedPopulation, "step_population", step)
    with pytest.raises(RuntimeError) as caught:
        runner.run()
    assert caught.value is original
    status, metrics, rows = _read_outputs(runner, recorded_lane=1)
    _, _, lane_zero_rows = _read_outputs(runner, recorded_lane=0)
    assert status == "failed" and lane_zero_rows == []
    assert metrics[0]["completion_reason"] == ("authored_terminal" if terminal_lane == 0 else "failure")
    _assert_recorded(runner, rows, reason="authored_terminal" if terminal_lane == 1 else "failure", steps=9)
    assert Path(rows[0]["file_path"]).parent.name == "lane-1"


def test_run_finishes_and_records_an_ordinary_episode(tmp_path, config_pack_factory):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=1)
    runner.run()
    runner._cleanup()
    status, metrics, rows = _read_outputs(runner)
    assert status == "completed"
    assert runner.population.clock_ledger.completed_batch_episodes == 1
    completion = runner.population.episode_completions[0]
    assert metrics[0]["completion_reason"] == completion.reason
    _assert_recorded(runner, rows, reason=completion.reason, steps=3)


@pytest.mark.parametrize(
    ("lanes", "fault", "error_type"),
    [
        (1, "after_completion", RuntimeError),
        (2, "after_population_commit", KeyboardInterrupt),
        (2, "before_population_commit", RuntimeError),
        (2, "after_metrics_publication", RuntimeError),
        (2, "after_recording_marker", RuntimeError),
    ],
)
def test_healthy_budget_endings_survive_later_run_failure(tmp_path, config_pack_factory, monkeypatch, lanes, fault, error_type):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=lanes)
    runner.max_environment_steps = lanes  # Exactly one real vector tick.
    original = error_type(f"fault {fault}")
    real_step = VectorizedPopulation.step_population
    checkpoints = []
    confirmed = []
    monkeypatch.setattr(runner, "_publish_checkpoint", lambda *, save_reason: checkpoints.append(save_reason))
    if lanes == 2:
        _force_meter_depletion(monkeypatch, lane=1, tick=1)

    def step(population, env):
        state = real_step(population, env)
        confirmed.append(state.survival_times.detach().cpu().tolist())
        return state

    def fail_after(operation):
        def fail(*args, **kwargs):
            operation(*args, **kwargs)
            raise original

        return fail

    def fail_before(*args, **kwargs):
        raise original

    monkeypatch.setattr(VectorizedPopulation, "step_population", step)
    if fault == "after_completion":
        monkeypatch.setattr(runner, "_complete_training_episode", fail_after(runner._complete_training_episode))
    elif fault == "after_population_commit":
        commit = VectorizedPopulation.commit_episode_outcomes
        monkeypatch.setattr(VectorizedPopulation, "commit_episode_outcomes", fail_after(commit))
    elif fault == "before_population_commit":
        monkeypatch.setattr(VectorizedPopulation, "commit_episode_outcomes", fail_before)
    elif fault == "after_metrics_publication":
        monkeypatch.setattr(DemoDatabase, "insert_episode", fail_after(DemoDatabase.insert_episode))
    else:
        # The entry stage and epsilon are read before the episode runs, so nothing
        # fallible remains between completion and the first sink publication.
        monkeypatch.setattr(EpisodeRecorder, "finish_episode", fail_after(EpisodeRecorder.finish_episode))

    with pytest.raises(error_type) as caught:
        runner.run()

    assert caught.value is original
    assert caught.value.__cause__ is None
    assert runner.population.clock_ledger.completed_batch_episodes == (fault != "before_population_commit")
    (steps,) = confirmed
    assert steps == [1] * lanes
    assert set(checkpoints) <= {"initial"}
    assert tuple(ending.agent_idx for ending in runner.episode_termination) == tuple(range(lanes))
    events = sorted(runner.population.completed_outcomes, key=lambda event: event.outcome.agent_idx)
    for ending, event in zip(runner.episode_termination, events, strict=True):
        assert ending.batch_episode == event.batch_episode == 0
        assert ending.world_id == event.world_id
        assert ending.world_episode_seq == event.world_episode_seq
        assert ending.agent_idx == event.outcome.agent_idx
        assert ending.reason == event.outcome.reason
        assert ending.survival_time == event.outcome.survival_time == steps[ending.agent_idx]
        torch.testing.assert_close(ending.final_state, event.outcome.final_state)
        torch.testing.assert_close(ending.final_observation, event.outcome.final_observation)

    status, metrics, rows = _read_outputs(runner)
    assert status == ("interrupted" if error_type is KeyboardInterrupt else "failed")
    assert metrics[0]["completion_reason"] == "budget"
    _assert_recorded(runner, rows, reason="budget", steps=steps[0])
    runner._cleanup()
    assert _read_outputs(runner) == (status, metrics, rows)
    payload = _assert_owned_across_sinks(runner, status=status)
    assert payload["clocks"]["completed_batch_episodes"] == (fault != "before_population_commit")
    assert [row["completion_reason"] for row in payload["lanes"]] == [event.outcome.reason for event in events]
    assert all(row["native_completion"] for row in payload["lanes"])


def test_run_preserves_only_the_acknowledged_healthy_flushes(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=2)
    runner.max_environment_steps = 2
    flush = VectorizedPopulation.flush_episode
    original = RuntimeError("second lane flush did not return")

    def fail_after_second_lane_flush(population, *, agent_idx, reason):
        flush(population, agent_idx=agent_idx, reason=reason)
        if agent_idx == 1:
            raise original

    monkeypatch.setattr(VectorizedPopulation, "flush_episode", fail_after_second_lane_flush)
    with pytest.raises(RuntimeError) as caught:
        runner.run()

    assert caught.value is original
    assert caught.value.__cause__ is None
    assert runner.population.clock_ledger.completed_batch_episodes == 0
    assert [(ending.agent_idx, ending.reason, ending.survival_time) for ending in runner.episode_termination] == [
        (0, "budget", 1),
        (1, "failure", 1),
    ]
    assert runner.population.episode_completions[1].reason == "budget"
    status, metrics, rows = _read_outputs(runner)
    assert status == "failed"
    assert metrics[0]["completion_reason"] == "budget"
    _assert_recorded(runner, rows, reason="budget", steps=1)
    payload = _assert_owned_across_sinks(runner, status=status)
    assert [(lane["completion_reason"], lane["native_completion"]) for lane in payload["lanes"]] == [
        ("budget", True),
        ("failure", False),
    ]


def test_run_publishes_owned_multi_lane_batch(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=2, horizon=5, learner=True)
    _force_meter_depletion(monkeypatch, lane=0, tick=2)
    runner.run()

    outcomes = sorted(runner.population.completed_outcomes, key=lambda event: event.outcome.agent_idx)
    assert [event.outcome.survival_time for event in outcomes] == [2, 5]
    ledger = runner.population.clock_ledger
    assert (ledger.vector_ticks, ledger.eligible_transitions, ledger.completed_batch_episodes) == (5, 7, 1)
    assert 0 < ledger.optimizer_updates < ledger.vector_ticks
    payload = _owned_payload(runner, batch_episode=0)
    assert payload is not None, "ordinary DemoRunner.run did not publish the owned batch to SQL"
    assert payload["clocks"] == {
        "vector_ticks": 5,
        "eligible_transitions": 7,
        "optimizer_updates": ledger.optimizer_updates,
        "completed_batch_episodes": 1,
        "predictor_admitted_rows": ledger.predictor_admitted_rows,
        "predictor_consumed_minibatches": ledger.predictor_consumed_minibatches,
        "predictor_dropped_rows": ledger.predictor_dropped_rows,
    }
    for lane, (row, event) in enumerate(zip(payload["lanes"], outcomes, strict=True)):
        assert row == {
            "lane_index": lane,
            "agent_id": f"agent_{lane}",
            "world_id": event.world_id,
            "world_episode_seq": event.world_episode_seq,
            "survival_time": event.outcome.survival_time,
            "native_completion": True,
            "completion_reason": event.outcome.reason,
            "terminal_id": event.outcome.terminal,
            "terminal_outcome": event.outcome.terminal_outcome,
            "total_reward": event.reward_total,
            "extrinsic_reward": event.reward_extrinsic,
            "intrinsic_reward": event.reward_intrinsic,
            "shaping_reward": event.reward_shaping,
            "composition_reward": event.reward_composition,
            "runtime_intrinsic_scale": runner.compiled.exploration_policy_for_level(runner.level_name).initial_intrinsic_weight,
        }
        assert row["world_id"] == f"failure-test-world-{lane}"
    assert payload["loaded_model_run_id"] is None
    assert payload["loaded_checkpoint_sequence"] is None
    assert payload["loaded_model_age_optimizer_updates"] is None
    assert payload["td_optimizer_update"] == ledger.optimizer_updates
    assert math.isfinite(payload["mean_absolute_td_error"])
    assert payload["mean_absolute_td_error"] == runner.population.get_training_metrics()["td_error"]

    events = _owned_events(runner)
    (batch_event,) = events.Tensors("Owned/Batch/text_summary")
    assert batch_event.step == 0
    assert json.loads(_event_value(batch_event)) == payload
    for clock, expected in payload["clocks"].items():
        (clock_event,) = events.Tensors(f"Owned/{clock}")
        assert (clock_event.step, _event_value(clock_event)) == (0, expected)
    (completion_event,) = events.Tensors("Owned/native_completions")
    assert (completion_event.step, _event_value(completion_event)) == (0, 2)
    (td_event,) = events.Tensors("Owned/mean_absolute_td_error")
    assert (td_event.step, _event_value(td_event)) == (ledger.optimizer_updates, payload["mean_absolute_td_error"])
    (terminal_event,) = events.Tensors("Owned/Terminal_Status/text_summary")
    assert (terminal_event.step, _event_value(terminal_event)) == (0, b"completed")
    registry = runner.population.runtime_registry
    assert registry.get_owned_batch(0) == payload
    assert registry.owned_terminal_status == "completed"


def test_run_attempts_pending_sinks_after_tensorboard_publication_raises(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=2)
    log_owned_batch = TensorBoardLogger.log_owned_batch
    original = RuntimeError("lost acknowledgement after TensorBoard accepted the batch")

    def fail_after_publish(tb_logger, batch, *, episode_metrics):
        log_owned_batch(tb_logger, batch, episode_metrics=episode_metrics)
        raise original

    monkeypatch.setattr(TensorBoardLogger, "log_owned_batch", fail_after_publish)
    with pytest.raises(RuntimeError) as caught:
        runner.run()
    assert caught.value is original
    assert caught.value.__cause__ is None
    assert not runner.recorder.writer_thread.is_alive()
    assert runner.recorder.queue.unfinished_tasks == 0
    assert _read_outputs(runner)[0] == "failed"
    payload = _assert_owned_across_sinks(runner, status="failed")
    assert payload["clocks"]["completed_batch_episodes"] == 1
    native = sorted(runner.population.completed_outcomes, key=lambda event: event.outcome.agent_idx)
    assert [lane["completion_reason"] for lane in payload["lanes"]] == [event.outcome.reason for event in native]
    assert all(lane["native_completion"] for lane in payload["lanes"])


def test_run_reports_loaded_checkpoint_age_in_new_optimizer_updates(tmp_path, config_pack_factory, monkeypatch):
    initial = _make_runner(tmp_path, config_pack_factory, lanes=1, horizon=5, learner=True)
    write_checkpoint = initial._write_checkpoint
    publications = {}

    def trace_publication(*, save_reason):
        published = write_checkpoint(save_reason=save_reason)
        publications[save_reason] = published
        return published

    monkeypatch.setattr(initial, "_write_checkpoint", trace_publication)
    initial.run()
    base_updates = initial.population.clock_ledger.optimizer_updates
    selected = select_latest_checkpoint(initial.checkpoint_dir, run_id=initial.training_run.run_id)
    assert selected is not None
    fresh = _owned_payload(initial, batch_episode=0)
    assert fresh["loaded_model_age_optimizer_updates"] is None
    initial_checkpoint = publications.get("initial")
    assert fresh["committed_checkpoint_sequence"] == (None if initial_checkpoint is None else initial_checkpoint.sequence)
    assert selected == publications.get("final", publications["periodic"])

    resumed = DemoRunner(
        config_dir=initial.config_dir,
        db_path=initial.db_path,
        checkpoint_dir=initial.checkpoint_dir,
        world_roster=initial.world_roster,
        level_name=initial.level_name,
        max_episodes=2,
    )
    resumed.run()
    payload = _assert_owned_across_sinks(resumed, status="completed", batch_episode=1)
    assert payload["loaded_model_run_id"] == selected.run_id
    assert payload["loaded_checkpoint_sequence"] == selected.sequence
    assert payload["committed_checkpoint_sequence"] == selected.sequence
    updates_since_load = resumed.population.clock_ledger.optimizer_updates - base_updates
    assert updates_since_load > 0
    assert payload["loaded_model_age_optimizer_updates"] == payload["clocks"]["optimizer_updates"] == updates_since_load


def test_run_refuses_unreconciled_survival_before_owned_sink_writes(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=2, horizon=5)
    _force_meter_depletion(monkeypatch, lane=0, tick=2)
    real_snapshot = AgentRuntimeRegistry.get_snapshot_for_agent

    def snapshot(registry, agent_idx):
        observed = real_snapshot(registry, agent_idx)
        if agent_idx == 0 and observed.survival_time == 2:
            return replace(observed, survival_time=3)
        return observed

    monkeypatch.setattr(AgentRuntimeRegistry, "get_snapshot_for_agent", snapshot)
    with pytest.raises(ValueError, match="Runtime registry survival disagrees"):
        runner.run()
    assert _read_outputs(runner)[0] == "failed"
    assert _owned_payload(runner, batch_episode=0) is None
    assert runner.population.runtime_registry.get_owned_batch(0) is None
    assert "Owned/Batch/text_summary" not in _owned_events(runner).Tags()["tensors"]


def test_confirmed_terminal_survives_a_lost_sql_close_acknowledgement(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=1)
    close_training = DemoDatabase.close_training
    original = RuntimeError("lost acknowledgement after completed SQL close")

    def fail_after_close(database, *, status):
        close_training(database, status=status)
        raise original

    monkeypatch.setattr(DemoDatabase, "close_training", fail_after_close)
    with pytest.raises(RuntimeError) as caught:
        runner.run()
    assert caught.value is original
    assert _read_outputs(runner)[0] == "completed"
    _assert_owned_across_sinks(runner, status="completed")
    with pytest.raises(RuntimeError) as repeated:
        runner._cleanup()
    assert repeated.value is original
    (terminal_event,) = _owned_events(runner).Tensors("Owned/Terminal_Status/text_summary")
    assert _event_value(terminal_event) == b"completed"


def _assert_native_rewards(row, event):
    assert (row["total_reward"], row["extrinsic_reward"], row["intrinsic_reward"], row["shaping_reward"]) == (
        event.reward_total,
        event.reward_extrinsic,
        event.reward_intrinsic,
        event.reward_shaping,
    )


def test_run_preserves_native_rewards_when_batch_commit_refuses(tmp_path, config_pack_factory, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory, lanes=2, horizon=30)
    _force_meter_depletion(monkeypatch, lane=0, tick=9)
    original = LookupError("refused before batch commit")

    def fail_before_commit(population, events):
        raise original

    monkeypatch.setattr(VectorizedPopulation, "commit_episode_outcomes", fail_before_commit)
    with pytest.raises(LookupError) as caught:
        runner.run()
    assert caught.value is original
    assert caught.value.__cause__ is None
    payload = _assert_owned_across_sinks(runner, status="failed")
    assert payload["clocks"]["completed_batch_episodes"] == 0
    for event in runner.boundary_work["events"]:
        row = payload["lanes"][event.outcome.agent_idx]
        assert row["native_completion"] is True
        _assert_native_rewards(row, event)
