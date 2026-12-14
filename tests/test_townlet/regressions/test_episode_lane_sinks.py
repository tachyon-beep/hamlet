"""Ordinary runner sinks must describe the independently observed eligible lanes."""

from __future__ import annotations

import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import lz4.frame
import msgpack
import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto.types_pb2 import DT_DOUBLE, DT_INT64
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, action_ids, copy_authored_config
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.curriculum.static import StaticCurriculum
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation


def run_lane_runner(
    run_dir: Path,
    *,
    episodes: int,
    budget: int | None,
    cap: int | None,
    end_ticks: tuple[int, int],
    real_dac: bool,
    recording: bool,
    recorded_lane: int = 0,
) -> tuple[DemoRunner, list[dict], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Control selection only; compiler, forward, runner and all sinks execute normally."""
    run_dir.mkdir(parents=True)
    config = copy_authored_config(run_dir / "pack", lifespan=10 if cap is None else cap, num_agents=2)
    level_dir = config / "levels" / LEVEL_NAME
    training = read_level_documents(level_dir)
    training["learner"]["replay"]["batch_size"] = 128
    training["run"]["envelope"]["recording"] = {
        "enabled": recording,
        "output_dir": "recordings",
        "max_queue_size": 100,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
        "lane": recorded_lane,
    }
    write_level_documents(level_dir, training)
    if real_dac:
        drive_path = config / "levels" / LEVEL_NAME / "drive.yaml"
        drive = yaml.safe_load(drive_path.read_text())
        drive["drive"]["intrinsic"]["weight"] = "where(energy >= 0.2, 0.5, 0.0)"
        drive["drive"]["shaping"][0]["value"] = 'clamp(0.01 * (1.0 - distance_to_affordance("EAT") / 100.0), 0.0, 0.01)'
        drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    else:
        drive_path = config / "levels" / LEVEL_NAME / "drive.yaml"
        drive = yaml.safe_load(drive_path.read_text())
        drive["drive"]["intrinsic"] = {"strategy": "none"}
        drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    ticks: list[dict] = []
    curricula: list[tuple[torch.Tensor, torch.Tensor]] = []
    original_reset = VectorizedPopulation.reset
    original_step = VectorizedHamletEnv.step
    original_curriculum = StaticCurriculum.commit_prepared_episode_outcomes
    episode = -1

    def reset(population: VectorizedPopulation, *, reservation, retired_world_ids):
        nonlocal episode
        result = original_reset(population, reservation=reservation, retired_world_ids=retired_world_ids)
        episode += 1
        env = population.env
        assert env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]].tolist() == [1.0, 1.0]

        def select(q_values, agent_states, action_masks, *, draws):
            eligible = torch.nonzero(~env.dones & ~population.episode_completed, as_tuple=False).flatten()
            count = eligible.numel()
            assert q_values.shape == (count, env.action_dim) and torch.isfinite(q_values).all()
            assert agent_states.observations.shape[0] == count
            tick = env.global_tick + 1
            names = tuple("END_LANE" if tick >= ending else "WAIT" for ending in end_ticks)
            actions = action_ids(env, names)
            assert actions.shape == (env.num_agents,)
            selected = actions[eligible]
            assert selected.shape == (count,)
            assert action_masks is not None
            assert action_masks.shape == (count, env.action_dim)
            assert action_masks[torch.arange(count, device=env.device), selected].all()
            return selected

        population.exploration.select_actions = select
        return result

    def step(env: VectorizedHamletEnv, actions: torch.Tensor, *, vector_step):
        active = (~env.dones).clone()
        result = original_step(env, actions, vector_step=vector_step)
        observations, rewards, dones, info = result
        ticks.append(
            {
                "episode": episode,
                "tick": env.global_tick,
                "active": active,
                "terminal": active & dones,
                "dones": dones.clone(),
                "actions": actions.clone(),
                "observations": observations.detach().cpu().clone(),
                "meters": env.vfs_registry.agent_state().detach().cpu().clone(),
                "layout": env.affordance_positions.detach().cpu().clone(),
                "rewards": rewards.detach().cpu().clone(),
                "components": {key: value.detach().cpu().clone() for key, value in info["reward_components"].items()},
                "weights": info["intrinsic_weight"].detach().cpu().clone(),
            }
        )
        return result

    def curriculum(manager, prepared):
        result = original_curriculum(manager, prepared)
        readings = [item.to_outcome().outcome for item in prepared.outcomes]
        curricula.append(
            (
                torch.tensor([item.survival_time for item in readings]),
                torch.tensor([item.reason == "authored_terminal" for item in readings]),
            )
        )
        return result

    with (
        patch.object(VectorizedPopulation, "reset", reset),
        patch.object(VectorizedHamletEnv, "step", step),
        patch.object(StaticCurriculum, "commit_prepared_episode_outcomes", curriculum),
        DemoRunner(
            config_dir=config,
            world_roster=WorldRosterDeclaration(("sink-A", "sink-B")),
            db_path=run_dir / "demo.db",
            checkpoint_dir=run_dir / "checkpoints",
            max_episodes=episodes,
            level_name=LEVEL_NAME,
            max_environment_steps=budget,
        ) as runner,
    ):
        runner.run()
    return runner, ticks, curricula


def events_for(runner: DemoRunner) -> EventAccumulator:
    assert runner.tb_logger is not None
    accumulator = EventAccumulator(str(runner.tb_logger.log_dir), size_guidance={"scalars": 0, "tensors": 0})
    accumulator.Reload()
    return accumulator


def chart_value(accumulator: EventAccumulator, tag: str, *, episode: int, dtype: int) -> int | float:
    assert tag not in accumulator.Tags()["scalars"]
    assert accumulator.SummaryMetadata(tag).plugin_data.plugin_name == "scalars"
    [event] = [event for event in accumulator.Tensors(tag) if event.step == episode]
    assert event.tensor_proto.dtype == dtype
    reading = make_ndarray(event.tensor_proto)
    assert reading.ndim == 0
    return reading.item()


@pytest.mark.parametrize("end_ticks", [(2, 5), (5, 2)])
def test_ordinary_runner_db_tb_curriculum_and_snapshots_match_two_episode_ledger(tmp_path: Path, end_ticks: tuple[int, int]) -> None:
    runner, ticks, curricula = run_lane_runner(
        tmp_path / "run", episodes=2, budget=None, cap=None, end_ticks=end_ticks, real_dac=False, recording=False
    )
    with closing(sqlite3.connect(runner.db_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute("SELECT * FROM episodes ORDER BY episode_id")]
    assert len(rows) == len(curricula) == 2
    acc = events_for(runner)
    for episode, row in enumerate(rows):
        observed = [item for item in ticks if item["episode"] == episode]
        counts = torch.stack([item["active"] for item in observed]).sum(dim=0).tolist()
        assert counts == list(end_ticks)
        assert len(observed) == row["batch_episode_steps"] == 5
        assert row["survival_time"] == end_ticks[0]
        assert row["live_agent_transitions"] == sum(counts) == 7
        assert row["completion_reason"] == "authored_terminal"
        assert chart_value(acc, "Batch/Vector_Ticks", episode=episode, dtype=DT_INT64) == 5
        assert chart_value(acc, "Batch/Live_Agent_Transitions", episode=episode, dtype=DT_INT64) == 7
        assert curricula[episode][0].tolist() == counts
        assert curricula[episode][1].tolist() == [True, True]
        for agent in range(2):
            assert chart_value(acc, f"agent_{agent}/Episode/Survival_Time", episode=episode, dtype=DT_INT64) == counts[agent]
            reason = acc.Tensors(f"agent_{agent}/Episode/Completion_Reason/text_summary")[episode]
            assert reason.tensor_proto.string_val == [b"authored_terminal"]
    assert runner.population is not None
    final_episode = [item for item in ticks if item["episode"] == 1]
    for agent, ending in enumerate(end_ticks):
        completion = runner.population.episode_completions[agent]
        assert torch.equal(completion.final_state, final_episode[ending - 1]["meters"][agent])
        assert torch.equal(completion.final_observation, final_episode[ending - 1]["observations"][agent])
        usage = Counter(int(item["actions"][agent]) for item in final_episode if bool(item["active"][agent]))
        assert usage[runner.env.action_ids["END_LANE"]] == 1
        assert acc.Scalars(f"agent_{agent}/CustomActions/END_LANE")[1].value == 1


def test_real_dac_db_and_tb_publish_effective_components_and_zero_terminal_frame(tmp_path: Path) -> None:
    runner, ticks, _ = run_lane_runner(
        tmp_path / "run", episodes=1, budget=None, cap=None, end_ticks=(2, 5), real_dac=True, recording=False
    )
    acc = events_for(runner)
    assert ticks[0]["rewards"][0] > 0
    assert ticks[1]["rewards"][0] == 0
    assert any(item["components"]["shaping"].abs().sum() > 0 for item in ticks)
    assert any(
        bool(item["active"][agent])
        and item["components"]["intrinsic"][agent] > 0
        and not torch.isclose(item["components"]["intrinsic"][agent], item["components"]["intrinsic_raw"][agent].double() * 0.1)
        for item in ticks
        for agent in range(2)
    )
    with closing(sqlite3.connect(runner.db_path)) as connection:
        connection.row_factory = sqlite3.Row
        row = dict(connection.execute("SELECT * FROM episodes").fetchone())
    for agent in range(2):
        totals = {
            key: sum(float(item["components"][key][agent]) for item in ticks if bool(item["active"][agent]))
            for key in ("extrinsic", "intrinsic", "shaping", "composition")
        }
        total = sum(float(item["rewards"][agent]) for item in ticks if bool(item["active"][agent]))
        assert math.isclose(total, sum(totals.values()), rel_tol=1e-5, abs_tol=1e-6)
        for name, value in (("Total", total), *((name.title(), value) for name, value in totals.items())):
            assert chart_value(acc, f"agent_{agent}/Episode/{name}_Reward", episode=0, dtype=DT_DOUBLE) == pytest.approx(
                value, rel=1e-5, abs=1e-6
            )
        if agent == 0:
            assert row["total_reward"] == pytest.approx(total, rel=1e-5, abs=1e-6)
            for name, value in totals.items():
                assert row[f"{name}_reward"] == pytest.approx(value, rel=1e-5, abs=1e-6)


def test_budget_six_retains_terminal_and_once_only_survivor_truncation(tmp_path: Path) -> None:
    runner, ticks, curricula = run_lane_runner(
        tmp_path / "run", episodes=1, budget=6, cap=None, end_ticks=(2, 5), real_dac=False, recording=False
    )
    assert len(ticks) == 4
    assert torch.stack([item["active"] for item in ticks]).sum(dim=0).tolist() == [2, 4]
    assert runner.completed_live_agent_steps == 6
    assert len(curricula) == 1
    assert runner.population is not None
    outcomes = tuple(runner.population.episode_completions)
    assert [(item.survival_time, item.reason) for item in outcomes] == [(2, "authored_terminal"), (4, "budget")]
    cut = runner.curriculum.get_stage_info(1)
    assert cut["survival_time"] == 4 and cut["success"] is None
    assert runner.curriculum.get_stage_info(0)["success"] == float(outcomes[0].terminal_outcome == "success")
    replay = runner.population.replay_buffer
    assert len(replay) == 6
    assert replay.dones[:6].sum() == 1
    assert not replay.dones[5]
    with pytest.raises(ValueError, match="released-completed"):
        runner.population.flush_episode(1, reason="checkpoint")
    assert tuple(runner.population.episode_completions) == outcomes
    assert len(replay) == 6 and runner.completed_live_agent_steps == 6


@pytest.mark.parametrize("end_ticks", [(2, 5), (5, 2)])
def test_task_cap_keeps_authored_terminal_and_live_bootstrap(tmp_path: Path, end_ticks: tuple[int, int]) -> None:
    runner, ticks, curricula = run_lane_runner(
        tmp_path / "run", episodes=1, budget=None, cap=3, end_ticks=end_ticks, real_dac=False, recording=False
    )
    assert len(ticks) == 3
    expected = [min(ending, 3) for ending in end_ticks]
    assert torch.stack([item["active"] for item in ticks]).sum(dim=0).tolist() == expected
    assert runner.completed_live_agent_steps == 5
    assert len(curricula) == 1 and curricula[0][0].tolist() == expected
    assert runner.population is not None
    assert [(item.survival_time, item.reason) for item in runner.population.episode_completions] == [
        (count, "authored_terminal" if ending == 2 else "cap") for count, ending in zip(expected, end_ticks, strict=True)
    ]
    replay = runner.population.replay_buffer
    assert len(replay) == 5 and replay.dones[:5].sum() == 1 and not replay.dones[4]
    with closing(sqlite3.connect(runner.db_path)) as connection:
        row = connection.execute(
            "SELECT survival_time,batch_episode_steps,live_agent_transitions,completion_reason FROM episodes"
        ).fetchone()
    assert row == (expected[0], 3, 5, "authored_terminal" if end_ticks[0] == 2 else "cap")


def test_indivisible_zero_work_budget_publishes_no_episode(tmp_path: Path) -> None:
    runner, ticks, curricula = run_lane_runner(
        tmp_path / "run", episodes=1, budget=1, cap=None, end_ticks=(2, 5), real_dac=False, recording=True
    )
    assert not ticks and not curricula
    assert runner.current_episode == runner.completed_live_agent_steps == 0
    assert runner.environment_step_budget_shortfall == 1
    with closing(sqlite3.connect(runner.db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 0
    with DemoDatabase(runner.db_path) as database:
        assert database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0) == []
    acc = events_for(runner)
    assert not any("/Episode/" in tag for tag in acc.Tags()["scalars"])
    assert runner.population is not None
    assert all(item is None for item in runner.population.episode_completions)


def test_declared_recording_lane_records_that_world(tmp_path: Path) -> None:
    """run.envelope.recording.lane selects the recorded world; the metrics row stays world 0 (#107).

    World 0 ends at tick 2 and world 1 at tick 5, so a recorder that ignores the declaration and
    captures world 0 records two frames, not five.
    """
    runner, ticks, _ = run_lane_runner(
        tmp_path / "run", episodes=1, budget=None, cap=None, end_ticks=(2, 5), real_dac=False, recording=True, recorded_lane=1
    )
    run_id = runner.training_run.run_id
    with DemoDatabase(runner.db_path) as database:
        assert database.list_scoped_recordings(run_id=run_id, lane=0) == []
        (row,) = database.list_scoped_recordings(run_id=run_id, lane=1)
    assert Path(row["file_path"]).parent.name == "lane-1"
    assert row["frame_count"] == 5 and row["final_done"]
    payload = msgpack.unpackb(lz4.frame.decompress((runner.recordings_root / row["file_path"]).read_bytes()), raw=False)
    metadata = payload["metadata"]
    assert metadata["survival_steps"] == 5 and metadata["completion_reason"] == "authored_terminal"
    observed = [tick for tick in ticks if bool(tick["active"][1])]
    assert len(payload["steps"]) == len(observed) == 5
    for frame, tick in zip(payload["steps"], observed, strict=True):
        assert frame["action"] == int(tick["actions"][1])
        assert frame["done"] == bool(tick["dones"][1])
        assert frame["state"] == pytest.approx(tick["meters"][1].tolist())
        assert frame["reward"] == pytest.approx(float(tick["rewards"][1]), rel=1e-5, abs=1e-6)
    # The metrics episodes row is still world 0's.
    with closing(sqlite3.connect(runner.db_path)) as connection:
        assert connection.execute("SELECT survival_time FROM episodes").fetchall() == [(2,)]


def test_runner_publishes_owned_completion_meters_after_live_storage_changes(tmp_path: Path) -> None:
    original = DemoRunner._complete_training_episode

    def mutate_storage(runner):
        result = original(runner)
        runner.env.vfs_registry.agent_state().add_(0.25)
        return result

    # Explicit aliasing control after completion, rather than authored state.
    with patch.object(DemoRunner, "_complete_training_episode", mutate_storage):
        runner, ticks, _ = run_lane_runner(
            tmp_path / "run", episodes=1, budget=None, cap=None, end_ticks=(2, 5), real_dac=False, recording=False
        )
    acc = events_for(runner)
    for agent, ending in enumerate((2, 5)):
        expected = ticks[ending - 1]["meters"][agent]
        assert not torch.equal(expected, runner.env.vfs_registry.agent_state()[agent].to(expected.device))
        for meter_index, name in enumerate(runner.env.vfs_registry.agent_state_names):
            event = acc.Scalars(f"agent_{agent}/State/{name}")[0]
            assert event.step == ending
            assert event.value == pytest.approx(float(expected[meter_index]))


def test_task_cap_completes_lanes_before_curriculum_publication(tmp_path: Path) -> None:
    original = DemoRunner._complete_training_episode

    def require_completions(runner):
        population = runner.population
        assert all(item is not None for item in population.episode_completions)
        assert [item.reason for item in population.episode_completions] == ["authored_terminal", "cap"]
        return original(runner)

    with patch.object(DemoRunner, "_complete_training_episode", require_completions):
        run_lane_runner(tmp_path / "run", episodes=1, budget=None, cap=3, end_ticks=(2, 5), real_dac=False, recording=False)
