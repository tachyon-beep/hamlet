"""Current checkpoint production, refusal, restoration and continued training."""

import shutil
import sqlite3
import tempfile
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.integration.test_live_inference_checkpoint_identity import _copy_pack
from tests.test_townlet.regressions.bac.test_curriculum_events import commit, outcome
from tests.test_townlet.regressions.bac.test_curriculum_events import curriculum as event_curriculum
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    build_authored_parent,
    build_compiled_parent,
    controlled_action_schedule,
    resumed_scheduled_parents,
    start_pack_parent,
    step_named_actions,
)
from tests.test_townlet.regressions.fixtures.training_parent import make_configured_parent
from townlet.config.world_roster import WorldRosterDeclaration, world_execution_identity
from townlet.demo.runner import DemoRunner
from townlet.exploration.adaptive_intrinsic import AdaptiveIntrinsicExploration
from townlet.population.vectorized import POPULATION_CHECKPOINT_FORMAT_VERSION
from townlet.training.checkpoint_utils import CHECKPOINT_FORMAT_VERSION, persist_checkpoint_digest
from townlet.training.load_modes import run_directory, select_latest_checkpoint
from townlet.training.replay_buffer import REPLAY_BUFFER_FORMAT_VERSION
from townlet.universe.families import resume_gate_hash

LEVEL_NAME = "L0_test"


def write_unbound_checkpoint(runner, original_path, payload, directory):
    """Supply a newly checksummed physical candidate without rewriting an admitted publication."""
    folder = run_directory(directory, runner.training_run.run_id)
    folder.mkdir(parents=True)
    path = folder / original_path.name
    torch.save(payload, path)
    persist_checkpoint_digest(path)
    return path


def test_runner_refuses_population_version_five_before_all_consumer_mutation(completed_demo, tmp_path, monkeypatch):
    target, path = completed_demo
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["population_state"]["version"] = 5
    _assert_population_refusal(
        completed_demo,
        checkpoint,
        tmp_path,
        monkeypatch,
        rf"population checkpoint version.*5.*expected={POPULATION_CHECKPOINT_FORMAT_VERSION}",
        fresh_receiver=False,
    )


@pytest.mark.parametrize(
    ("defect", "diagnostic"),
    [
        ("key", "Population checkpoint key set mismatch"),
        ("optimizer", "optimizer parameter-group count mismatch"),
        ("replay", rf"standard.*format_version 7.*expected {REPLAY_BUFFER_FORMAT_VERSION}"),
    ],
)
def test_runner_refuses_malformed_population_or_optimizer_before_all_consumer_mutation(
    completed_demo, tmp_path, monkeypatch, defect, diagnostic
):
    _, path = completed_demo
    checkpoint = torch.load(path, weights_only=False)
    population = checkpoint["population_state"]
    if defect == "key":
        population["malformed_checkpoint_extra"] = True
    elif defect == "replay":
        population["replay_buffer"]["format_version"] = 7
    else:
        population["optimizer"]["param_groups"].clear()
    _assert_population_refusal(completed_demo, checkpoint, tmp_path, monkeypatch, diagnostic, fresh_receiver=(defect == "optimizer"))


def _assert_population_refusal(completed_demo, checkpoint, tmp_path, monkeypatch, diagnostic, *, fresh_receiver):
    from tests.test_townlet.unit.population.test_vectorized_population import _assert_recursive_state_equal

    producer, path = completed_demo
    first_weight = next(iter(checkpoint["population_state"]["q_network"]))
    checkpoint["population_state"]["q_network"][first_weight] += 1.0
    directory = tmp_path / "invalid-population"
    write_unbound_checkpoint(producer, path, checkpoint, directory)

    def snapshot(target):
        return deepcopy(
            {
                "weights": target.population.q_network.state_dict(),
                "optimizer": target.population.optimizer.state_dict(),
                "curriculum": target.curriculum.checkpoint_state(),
                "layout": target.env.affordance_positions.clone(),
                "world_phase": target.env.world_phase,
                "ids": target.population.agent_ids,
                "budget": (
                    target.completed_live_agent_steps,
                    target.environment_step_budget_shortfall,
                    target.environment_step_budget_reached,
                ),
                "episode": target.current_episode,
                "observations": target.population.current_obs,
            }
        )

    if fresh_receiver:
        with _new_checkpoint_receiver(producer) as target:
            target.checkpoint_dir = directory
            load = target.load_checkpoint
            before = {}

            def observe_load():
                assert target.env.world_phase == "fresh-bound"
                before.update(snapshot(target))
                return load()

            monkeypatch.setattr(target, "load_checkpoint", observe_load)
            with pytest.raises(ValueError, match=diagnostic):
                target.run()
            _assert_recursive_state_equal(before, snapshot(target))
    else:
        before = snapshot(producer)
        monkeypatch.setattr(producer, "checkpoint_dir", directory)
        with pytest.raises(ValueError, match=diagnostic):
            producer.load_checkpoint()
        _assert_recursive_state_equal(before, snapshot(producer))


@pytest.mark.parametrize("mode", ["standard", "recurrent"])
def test_current_checkpoint_closes_pending_lanes_once_and_resumes_fresh_episode(tmp_path: Path, mode: str) -> None:
    from tests.test_townlet.regressions.test_episode_lane_population import make_lane_population
    from tests.test_townlet.unit.population.test_vectorized_population import _assert_recursive_state_equal
    from townlet.training.sequential_replay_buffer import SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION, SequentialReplayBuffer

    config = tmp_path / "pack"
    source = make_lane_population(
        config,
        mode=mode,
        num_agents=2,
        lifespan=20,
        batch_size=128,
        sequence_length=1,
        rnd_batch_size=128,
        double_dqn=False,
    )
    population = source.population
    with controlled_action_schedule(source.runtime, source.env, [("WAIT", "WAIT")]):
        result = population.step_population(source.env)
    successor_masks = result.info["successor_action_masks"].clone()
    events = source.complete()
    assert [event.outcome.reason for event in events] == ["budget", "budget"]
    assert [event.outcome.survival_time for event in events] == [1, 1]
    checkpoint = source.completed_transport()
    _assert_recursive_state_equal(checkpoint, source.completed_transport())
    learned_state = checkpoint["population_state"]
    assert learned_state["version"] == POPULATION_CHECKPOINT_FORMAT_VERSION
    assert not {"episode_completed", "episode_completions", "current_obs", "rollout_hidden", "current_episodes"}.intersection(learned_state)
    source_replay = learned_state["replay_buffer"]
    if mode == "recurrent":
        assert isinstance(population.replay_buffer, SequentialReplayBuffer)
        assert set(source_replay) == {
            "replay_kind",
            "format_version",
            "capacity",
            "num_transitions",
            "action_dim",
            "legality_mode",
            "replay_options",
            "next_episode_id",
            "next_transition_id",
            "episodes",
        }
        assert source_replay["replay_kind"] == "sequential"
        assert type(source_replay["format_version"]) is int and source_replay["format_version"] == SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
        assert source_replay["num_transitions"] == population.replay_buffer.retained_transitions == 2
        assert source_replay["action_dim"] == population.env.action_dim
        assert source_replay["legality_mode"] == "captured"
        assert source_replay["replay_options"] == population.replay_buffer.replay_options.model_dump()
        assert set(source_replay["replay_options"]) == {"type", "sequence_mode", "retention_mode", "sequence_objective"}
        assert source_replay["replay_options"]["type"] == "sequential_uniform"
        assert all(value is not None for value in source_replay["replay_options"].values())
        assert source_replay["next_episode_id"] == source_replay["next_transition_id"] == 2
        assert [len(episode["actions"]) for episode in source_replay["episodes"]] == [1, 1]
        assert successor_masks.shape == (2, population.env.action_dim)
        for agent_idx, episode in enumerate(source_replay["episodes"]):
            assert set(episode) == {
                "observations",
                "actions",
                "rewards",
                "dones",
                "next_observations",
                "next_action_masks",
                "legality_recorded",
                "transition_ids",
                "episode_id",
                "original_length",
                "start_offset",
            }
            assert not episode["dones"].any()  # Checkpoint truncation retains its real successor.
            assert episode["episode_id"] == agent_idx
            assert episode["original_length"] == 1 and episode["start_offset"] == 0
            assert episode["transition_ids"].dtype == torch.int64
            assert episode["transition_ids"].tolist() == [agent_idx]
            assert episode["legality_recorded"].dtype == torch.bool
            assert episode["legality_recorded"].tolist() == [True]
            assert episode["next_action_masks"].dtype == torch.bool
            assert episode["next_action_masks"].shape == (1, population.env.action_dim)
            assert torch.equal(episode["next_action_masks"].cpu(), successor_masks[agent_idx : agent_idx + 1].cpu())

    receiver = build_authored_parent(config, source.env.world_ids)
    receiver.restore_completed(checkpoint)
    restored = receiver.population
    _assert_recursive_state_equal(source_replay, restored.replay_buffer.serialize())
    assert restored.replay_buffer.retained_transitions == 2
    receiver.enter(batch=1)
    assert restored.episode_completions == [None, None]
    assert restored.episode_step_counts.tolist() == receiver.env.step_counts.tolist() == [0, 0]
    assert not receiver.env.dones.any()
    if mode == "recurrent":
        assert all(not episode["observations"] for episode in restored.current_episodes)
        assert all(not tensor.any() for tensor in restored.rollout_hidden)
    else:
        assert not restored.replay_buffer.dones[:2].any()
    _assert_recursive_state_equal(learned_state, source.completed_transport()["population_state"])


class TestEnvironmentCheckpointing:
    def test_environment_checkpoint_rederives_affordance_layout(self, tmp_path):
        def layouts_by_world(env):
            return {world_id: env.affordance_map_for_world(lane=lane) for lane, world_id in enumerate(env.world_ids)}

        pack = tmp_path / "scheduled"
        source = start_pack_parent(Path("configs/test/episode_lanes"), pack, LEVEL_NAME, ("north", "south"))
        step_named_actions(source, ("WAIT", "WAIT"))
        source.complete()
        checkpoint = source.completed_transport()
        assert "affordance_layout" not in checkpoint
        layouts = layouts_by_world(source.env)
        assert layouts["north"] != layouts["south"]
        roster = WorldRosterDeclaration(source.env.world_ids)
        target = build_compiled_parent(source.env.universe, ("south", "north"), world_roster=roster, level_name=source.env.level_name)
        target.restore_completed(checkpoint)
        assert layouts_by_world(target.env) == layouts
        assert dict(target.env.accepted_episode_seqs) == dict(source.env.accepted_episode_seqs)

        recheckpoint = target.completed_transport()
        third = build_compiled_parent(source.env.universe, source.env.world_ids, world_roster=roster, level_name=source.env.level_name)
        third.restore_completed(recheckpoint)
        assert layouts_by_world(third.env) == layouts
        assert dict(third.env.accepted_episode_seqs) == dict(source.env.accepted_episode_seqs)

    def test_environment_checkpoint_preserves_agent_state(self, tmp_path):
        source, _ = resumed_scheduled_parents(tmp_path)
        checkpoint = source.completed_transport()

        def physical_trace(parent):
            parent.enter(batch=1)
            readings = []
            with controlled_action_schedule(parent.runtime, parent.env, (("WAIT",),) * 5):
                for _ in range(5):
                    parent.population.step_population(parent.env)
                    readings.append(
                        (parent.env.positions.clone(), parent.env.vfs_registry.agent_state().clone(), parent.env.step_counts.clone())
                    )
            return readings

        expected = physical_trace(source)
        target = build_authored_parent(tmp_path / "scheduled", source.env.world_ids)
        target.restore_completed(checkpoint)
        for original, restored in zip(expected, physical_trace(target), strict=True):
            for first, second in zip(original, restored, strict=True):
                assert torch.equal(first, second)


class TestPopulationCheckpointing:
    @pytest.fixture
    def resumed(self, tmp_path):
        return resumed_scheduled_parents(tmp_path)

    def test_population_checkpoint_contains_required_keys(self, resumed):
        from tests.test_townlet.unit.population.test_vectorized_population import POPULATION_CHECKPOINT_KEYS

        source, _ = resumed
        checkpoint = source.completed_transport()["population_state"]
        assert set(checkpoint) == POPULATION_CHECKPOINT_KEYS
        assert checkpoint["version"] == POPULATION_CHECKPOINT_FORMAT_VERSION

    def test_population_checkpoint_preserves_network_weights(self, resumed):
        source, target = resumed
        assert source.population.training_step_counter == target.population.training_step_counter == 3
        for name in ("q_network", "target_network"):
            original = getattr(source.population, name).state_dict()
            restored = getattr(target.population, name).state_dict()
            assert set(original) == set(restored)
            for key, tensor in original.items():
                assert torch.equal(restored[key], tensor)

    def test_population_checkpoint_preserves_replay_buffer(self, resumed):
        from tests.test_townlet.unit.population.test_vectorized_population import _assert_recursive_state_equal

        source, target = resumed
        original = source.population.replay_buffer
        restored = target.population.replay_buffer
        assert restored.retained_transitions == original.retained_transitions == 3
        _assert_recursive_state_equal(original.serialize(), restored.serialize())


class TestCurriculumCheckpointing:
    def test_curriculum_checkpoint_preserves_independent_lane_clocks(self):
        source = event_curriculum(lanes=3)
        commit(source, *(outcome(lane=lane, steps=steps) for lane, steps in enumerate((10, 5, 2))))
        before = [source.get_stage_info(lane) for lane in range(3)]
        assert [item["steps_at_stage"] for item in before] == [10, 5, 2]
        target = event_curriculum(lanes=3)
        target.load_state(source.checkpoint_state())
        assert [target.get_stage_info(lane) for lane in range(3)] == before

    def test_curriculum_checkpoint_preserves_performance_history(self):
        source = event_curriculum(lanes=2)
        for batch in range(1, 11):
            commit(source, *(outcome(lane=lane, batch=batch, extrinsic=lane + batch) for lane in range(2)))
        state = source.checkpoint_state()
        assert [row["identity"] for row in state["completion"]["last_commit"]] == [(10, 0), (10, 1)]
        assert [row["event"]["reward_extrinsic"] for row in state["completion"]["metrics"]] == [10.0, 11.0]
        assert [lane["episodes_at_stage"] for lane in state["completion"]["lanes"]] == [10, 10]
        target = event_curriculum(lanes=2)
        target.load_state(state)
        from tests.test_townlet.unit.population.test_vectorized_population import _assert_recursive_state_equal

        _assert_recursive_state_equal(target.checkpoint_state(), state)


class TestExplorationCheckpointing:
    """Test exploration state (RND networks, epsilon, annealing) preservation.

    Verifies exploration strategies can be saved and restored correctly.
    """

    def test_adaptive_intrinsic_exploration_checkpoint_completeness(self, cpu_device, basic_env):
        """AdaptiveIntrinsicExploration should save all required state for restoration."""
        exploration = AdaptiveIntrinsicExploration(
            cardinality=1,
            obs_dim=basic_env.observation_dim,
            embed_dim=128,
            initial_intrinsic_weight=1.0,
            variance_threshold=100.0,
            survival_window=50,
            epsilon_start=0.8,
            epsilon_min=0.05,
            epsilon_decay=0.99,
            device=cpu_device,
            rng=None,
            service_clock_unit="vector_tick",
        )

        # Get checkpoint state
        state = exploration.checkpoint_state()

        # Verify checkpoint structure - AdaptiveIntrinsicExploration wraps RND state
        assert "rnd_state" in state, "Should have rnd_state"
        rnd_state = state["rnd_state"]
        # RND networks are in rnd_state
        assert "fixed_network" in rnd_state, "Should have fixed_network in rnd_state"
        assert "predictor_network" in rnd_state, "Should have predictor_network in rnd_state"
        assert "optimizer" in rnd_state, "Should have RND optimizer in rnd_state"
        # Epsilon parameters are nested in rnd_state
        assert "epsilon" in rnd_state, "Should have epsilon in rnd_state"
        assert "epsilon_min" in rnd_state, "Should have epsilon_min in rnd_state"
        assert "epsilon_decay" in rnd_state, "Should have epsilon_decay in rnd_state"
        # RND uses "epsilon" not "epsilon_start"
        assert rnd_state["epsilon"] == 0.8, f"Expected epsilon=0.8, got {rnd_state.get('epsilon', 'missing')}"

        # Verify annealing state (uses "current_intrinsic_weight" not "intrinsic_weight")
        assert "current_intrinsic_weight" in state, "Should have current_intrinsic_weight"
        assert "min_intrinsic_weight" in state, "Should have min_intrinsic_weight"
        assert "variance_threshold" in state, "Should have variance_threshold"
        assert "survival_window" in state, "Should have survival_window"
        assert "decay_rate" in state, "Should have decay_rate"
        assert "survival_history" in state, "Should have survival_history"

    def test_exploration_checkpoint_preserves_epsilon_decay(self, cpu_device, basic_env):
        """Epsilon decay progression should be preserved across checkpoint cycle."""
        exploration1 = AdaptiveIntrinsicExploration(
            cardinality=1,
            obs_dim=basic_env.observation_dim,
            embed_dim=128,
            epsilon_start=1.0,
            epsilon_min=0.1,
            epsilon_decay=0.99,
            device=cpu_device,
            rng=None,
            service_clock_unit="vector_tick",
        )

        # Decay epsilon through multiple steps
        for _ in range(50):
            exploration1.decay_epsilon()

        decayed_epsilon = exploration1.rnd.epsilon
        assert decayed_epsilon < 1.0, "Epsilon should have decayed"

        # Save checkpoint
        state = exploration1.checkpoint_state()

        # Create new exploration and load
        exploration2 = AdaptiveIntrinsicExploration(
            cardinality=1,
            obs_dim=basic_env.observation_dim,
            embed_dim=128,
            epsilon_start=1.0,  # Fresh start
            epsilon_min=0.1,
            epsilon_decay=0.99,
            device=cpu_device,
            rng=None,
            service_clock_unit="vector_tick",
        )

        # Before load, epsilon should be fresh
        assert exploration2.rnd.epsilon == 1.0, "Fresh exploration should have epsilon=1.0"

        # Load checkpoint
        exploration2.load_state(state)

        # Verify epsilon restored
        assert (
            abs(exploration2.rnd.epsilon - decayed_epsilon) < 1e-6
        ), f"Epsilon should be restored: {decayed_epsilon} vs {exploration2.rnd.epsilon}"


# =============================================================================
# TEST CLASS 5: Runner Checkpointing (3 tests)
# =============================================================================


@pytest.fixture
def completed_demo(tmp_path):
    pack = _copy_pack(tmp_path, "checkpoint-training")
    roster = WorldRosterDeclaration(tuple(f"checkpoint-{lane}" for lane in range(8)))
    with DemoRunner(
        config_dir=pack,
        world_roster=roster,
        checkpoint_dir=tmp_path / "checkpoints",
        db_path=tmp_path / "training.db",
        level_name=LEVEL_NAME,
        max_episodes=7,
    ) as runner:
        runner.run()
        publication = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
        assert publication is not None and publication.next_episode == 7
        yield runner, publication.path


def _new_checkpoint_receiver(producer):
    return DemoRunner(
        config_dir=producer.config_dir,
        world_roster=producer.world_roster,
        checkpoint_dir=producer.checkpoint_dir,
        db_path=producer.db_path,
        level_name=LEVEL_NAME,
        max_episodes=7,
    )


class TestRunnerCheckpointing:
    def test_runner_checkpoint_includes_all_components(self, completed_demo):
        from townlet.training.checkpoint_utils import DEMO_CHECKPOINT_KEYS

        _, path = completed_demo
        checkpoint = torch.load(path, weights_only=False)
        assert set(checkpoint) == DEMO_CHECKPOINT_KEYS
        assert checkpoint["version"] == CHECKPOINT_FORMAT_VERSION
        assert "affordance_layout" not in checkpoint
        assert checkpoint["native_boundary"]["kind"] == "COMPLETED"
        assert checkpoint["population_state"]["q_network"]
        assert checkpoint["curriculum_state"]["completion"]["last_commit"]

    def test_runner_refuses_previous_checkpoint_format(self, completed_demo, tmp_path):
        producer, path = completed_demo
        checkpoint = torch.load(path, weights_only=False)
        checkpoint["version"] = 26
        directory = tmp_path / "old-layout-format"
        write_unbound_checkpoint(producer, path, checkpoint, directory)

        with _new_checkpoint_receiver(producer) as target:
            target.checkpoint_dir = directory
            with pytest.raises(ValueError, match="Unsupported checkpoint version: 26"):
                target.run()

    def test_runner_refuses_resume_on_variables_hash_mismatch(self, completed_demo, tmp_path):
        producer, path = completed_demo
        checkpoint = torch.load(path, weights_only=False)
        assert checkpoint["variables_hash"] == producer.compiled.variables_hash
        checkpoint["variables_hash"] = "deadbeef" * 8
        # A coherent but different source must reach the receiving universe's named gate.
        checkpoint["native_boundary"]["world_state"]["execution_identity"] = world_execution_identity(
            resume_gate_hash(checkpoint), producer.world_roster, checkpoint["run_identity"]["seed"]
        )
        directory = tmp_path / "invalid-variables"
        write_unbound_checkpoint(producer, path, checkpoint, directory)

        with _new_checkpoint_receiver(producer) as target:
            target.checkpoint_dir = directory
            with pytest.raises(ValueError, match="variables_hash mismatch"):
                target.run()
            assert target.current_episode == 0

    def test_runner_checkpoint_preserves_episode_number(self, completed_demo):
        producer, _ = completed_demo
        with _new_checkpoint_receiver(producer) as target:
            target.run()
            assert target.current_episode == producer.current_episode == 7

    def test_runner_checkpoint_round_trip_preserves_training_state(self, completed_demo):
        from tests.test_townlet.unit.population.test_vectorized_population import _assert_recursive_state_equal

        producer, _ = completed_demo
        with _new_checkpoint_receiver(producer) as target:
            target.run()
            _assert_recursive_state_equal(producer.population.q_network.state_dict(), target.population.q_network.state_dict())
            _assert_recursive_state_equal(producer.curriculum.checkpoint_state(), target.curriculum.checkpoint_state())
            assert producer.population._get_current_epsilon_value() == target.population._get_current_epsilon_value()
            assert producer.population.replay_buffer.retained_transitions > 0
            _assert_recursive_state_equal(producer.population.replay_buffer.serialize(), target.population.replay_buffer.serialize())


class TestCheckpointRoundTrip:
    def test_checkpoint_roundtrip_training_resumption(self, tmp_path):
        from tests.test_townlet.unit.population.test_vectorized_population import _assert_recursive_state_equal

        source, _ = resumed_scheduled_parents(tmp_path)
        checkpoint = source.completed_transport()
        before = checkpoint["population_state"]
        assert before["training_step_counter"] == 3

        def continue_learning(parent):
            for batch in range(1, 11):
                parent.enter(batch)
                with controlled_action_schedule(parent.runtime, parent.env, (("WAIT",),) * 5):
                    for _ in range(5):
                        parent.population.step_population(parent.env)
                parent.complete()
            state = parent.completed_transport()["population_state"]
            assert state["total_steps"] == before["total_steps"] + 50
            assert state["training_step_counter"] == before["training_step_counter"] + 50
            assert any(not torch.equal(value, before["q_network"][key]) for key, value in state["q_network"].items())
            return state

        expected = continue_learning(source)
        target = build_authored_parent(tmp_path / "scheduled", source.env.world_ids)
        target.restore_completed(checkpoint)
        _assert_recursive_state_equal(expected, continue_learning(target))

    def test_checkpoint_roundtrip_multi_component_consistency(self, tmp_path):
        from tests.test_townlet.unit.population.test_vectorized_population import _assert_recursive_state_equal

        source, target = resumed_scheduled_parents(tmp_path)
        assert torch.equal(target.env.affordance_positions, source.env.affordance_positions)
        assert dict(target.env.accepted_episode_seqs) == dict(source.env.accepted_episode_seqs)
        _assert_recursive_state_equal(source.population.curriculum.checkpoint_state(), target.population.curriculum.checkpoint_state())
        assert target.population.replay_buffer.retained_transitions == source.population.replay_buffer.retained_transitions == 3
        assert target.runtime.epsilon == source.runtime.epsilon
        checkpoint = source.completed_transport()
        source.enter(batch=1)
        target = build_authored_parent(tmp_path / "scheduled", source.env.world_ids)
        target.restore_completed(checkpoint)
        target.enter(batch=1)
        assert torch.equal(target.env.positions, source.env.positions)
        assert torch.equal(target.env.vfs_registry.agent_state(), source.env.vfs_registry.agent_state())
        assert torch.equal(target.record.observation, source.record.observation)


def _meters(level) -> list[str]:
    """A level's meters: its bounded agent-scope scalar variables, in declaration order."""
    return [v.id for v in level.vfs_variables if v.scope == "agent" and v.type == "scalar" and v.bounds is not None]


class TestVariableMeterCheckpoints:
    @pytest.fixture
    def four_meter(self, task001_env_4meter):
        env = task001_env_4meter
        worlds = tuple(f"meter-{i}" for i in range(env.level.run.identity.worlds))
        parent = build_authored_parent(env.config_pack_path, worlds, level_name=env.level_name)
        parent.enter()
        with controlled_action_schedule(parent.runtime, parent.env, [("WAIT",) * len(worlds)]):
            parent.population.step_population(parent.env)
        parent.complete()
        return parent

    def test_checkpoint_includes_meter_metadata(self, four_meter):
        state = four_meter.completed_transport()["population_state"]
        assert state["version"] == POPULATION_CHECKPOINT_FORMAT_VERSION
        metadata = state["universe_metadata"]
        assert metadata["observation_schema_hash"] == four_meter.env.level.observation_schema_hash
        # The agent state roster replaces the meter count and names: every stored agent scalar in
        # declaration order, here the four meters and the pack's two stored progress scalars.
        assert metadata["agent_state_names"] == list(four_meter.env.vfs_registry.agent_state_names)
        assert [name for name in metadata["agent_state_names"] if name in _meters(four_meter.env.level)] == [
            "energy",
            "health",
            "money",
            "mood",
        ]
        assert "meter_count" not in metadata and "meter_names" not in metadata

    def test_loading_checkpoint_validates_agent_state_roster(self, four_meter, tmp_path):
        checkpoint = four_meter.completed_transport()
        target = build_authored_parent(four_meter.env.config_pack_path, four_meter.env.world_ids, level_name=four_meter.env.level_name)
        assert checkpoint["population_state"]["universe_metadata"]["agent_state_names"] == list(target.env.vfs_registry.agent_state_names)
        other = build_authored_parent(_copy_pack(tmp_path, "eight-meter"), tuple(f"meter-{i}" for i in range(8)))
        assert len(_meters(other.env.level)) == 8
        with pytest.raises(ValueError, match="observation_schema_hash mismatch"):
            other.population.validate_native_checkpoint_data(checkpoint["population_state"], mode="completed_boundary")
        checkpoint["population_state"]["universe_metadata"]["agent_state_names"] = list(other.env.vfs_registry.agent_state_names)
        with pytest.raises(ValueError, match="agent state roster mismatch"):
            target.restore_completed(checkpoint)
        assert target.env.world_phase == "fresh-bound"

    def test_loading_checkpoint_with_matching_meters_succeeds(self, four_meter):
        checkpoint = four_meter.completed_transport()
        target = build_authored_parent(four_meter.env.config_pack_path, four_meter.env.world_ids, level_name=four_meter.env.level_name)
        target.restore_completed(checkpoint)
        target.enter(batch=1)
        assert target.env.vfs_registry.agent_state().shape == (
            len(four_meter.env.world_ids),
            len(four_meter.env.vfs_registry.agent_state_names),
        )
        assert target.record.observation.shape[-1] == four_meter.env.observation_dim

    @pytest.mark.parametrize(
        ("mutation", "message"),
        (
            pytest.param(lambda checkpoint: checkpoint.__setitem__("version", 2), "population checkpoint version", id="wrong-version"),
            pytest.param(
                lambda checkpoint: checkpoint["universe_metadata"].pop("observation_schema_hash"),
                "universe_metadata key set mismatch",
                id="missing-observation-schema-hash",
            ),
            pytest.param(
                lambda checkpoint: checkpoint["universe_metadata"].__setitem__("observation_schema_hash", "0" * 64),
                "observation_schema_hash mismatch",
                id="mismatched-observation-schema-hash",
            ),
            pytest.param(
                lambda checkpoint: checkpoint["universe_metadata"].pop("action_dim"),
                "universe_metadata key set mismatch",
                id="missing-action-dim",
            ),
            pytest.param(
                lambda checkpoint: checkpoint["universe_metadata"].__setitem__("action_dim", -1),
                "action_dim mismatch",
                id="mismatched-action-dim",
            ),
        ),
    )
    def test_population_checkpoint_refuses_foreign_or_incomplete_observation_identity(self, four_meter, mutation, message):
        checkpoint = four_meter.completed_transport()
        mutation(checkpoint["population_state"])
        target = build_authored_parent(four_meter.env.config_pack_path, four_meter.env.world_ids, level_name=four_meter.env.level_name)
        weights = deepcopy(target.population.q_network.state_dict())
        with pytest.raises(ValueError, match=message):
            target.restore_completed(checkpoint)
        for key, value in target.population.q_network.state_dict().items():
            assert torch.equal(value, weights[key])
        assert target.env.world_phase == "fresh-bound"

    def test_population_checkpoint_uses_selected_level_identity_before_loading_state(
        self,
        compile_universe,
        tmp_path: Path,
    ) -> None:
        """A sibling level with equal width but changed semantics must refuse an exact resume."""
        source_level = "L0_4meter"
        selected_level = "L1_changed_depletion"
        pack = tmp_path / "selected-level-checkpoint"
        shutil.copytree(Path("configs/test/model_config_4meter"), pack)
        shutil.copytree(pack / "levels" / source_level, pack / "levels" / selected_level)

        # A meter is pack-wide (its variable declaration) and its dynamics are rules, which no token
        # encodes; the level changes what an observed affordance is: SLEEP now takes three ticks.
        # A multi-tick interaction needs the level's temporal mechanics, so the pack gains a clock.
        variables_path = pack / "variables.yaml"
        variables = yaml.safe_load(variables_path.read_text())
        variables["variables"]["declarations"].append(
            {
                "id": "day_phase",
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "scope": "global",
                "type": "scalar",
                "lifetime": "episode",
                "semantic_type": "temporal",
                "exposed_to": ["agent"],
                "expression": "tick",
                "normalization": {"kind": "cyclical_sin_cos", "period": 24},
                "initial_value": 0.0,
                "bounds": None,
            }
        )
        variables_path.write_text(yaml.safe_dump(variables, sort_keys=False))
        curriculum_path = pack / "levels" / selected_level / "curriculum.yaml"
        curriculum = yaml.safe_load(curriculum_path.read_text())
        curriculum["curriculum"].update(active_temporal=True, day_length={"period_of": "day_phase"})
        curriculum_path.write_text(yaml.safe_dump(curriculum, sort_keys=False))
        affordances_path = pack / "levels" / selected_level / "affordances.yaml"
        affordances = yaml.safe_load(affordances_path.read_text())
        sleep = next(affordance for affordance in affordances["affordances"]["affordances"] if affordance["name"] == "SLEEP")
        assert sleep["interaction_type"] == "instant", "fixture drifted: re-derive the edit"
        sleep.update(interaction_type="multi_tick", duration_ticks=3)
        # A multi-tick interaction pays on completion.
        stages = sleep["interactions"]
        stages["on_start"], stages["on_completion"] = [], stages["on_start"] + stages["on_completion"]
        affordances_path.write_text(yaml.safe_dump(affordances, sort_keys=False))

        universe = compile_universe(pack)
        worlds = tuple(f"level-{lane}" for lane in range(universe.get_level(source_level).run.identity.worlds))

        def parent(level_name):
            level = universe.get_level(level_name)
            return make_configured_parent(
                universe,
                worlds,
                universe.exploration_policy_for_level(level_name),
                level_name=level_name,
                train_frequency=level.learner.update.train_frequency,
                batch_size=level.learner.replay.batch_size,
                sequence_length=1,
                max_grad_norm=level.learner.update.max_grad_norm,
                max_episodes=level.run.identity.episodes,
                horizon=level.curriculum.curriculum.episode.time_limit,
                min_transitions=level.learner.replay.min_size,
            )

        source, target = parent(source_level), parent(selected_level)
        assert source.env.observation_dim == target.env.observation_dim
        assert source.env.level.layout_hash == target.env.level.layout_hash
        assert source.env.level.observation_schema_hash != target.env.level.observation_schema_hash
        source.enter()
        with controlled_action_schedule(source.runtime, source.env, [("WAIT",) * len(worlds)]):
            source.population.step_population(source.env)
        source.complete()
        checkpoint = source.completed_transport()
        state = checkpoint["population_state"]
        assert state["universe_metadata"]["observation_schema_hash"] == universe.get_level(source_level).observation_schema_hash
        first = next(iter(state["q_network"]))
        state["q_network"][first] = torch.full_like(state["q_network"][first], 7)
        before = deepcopy(target.population.q_network.state_dict())
        with pytest.raises(ValueError, match="observation_schema_hash mismatch"):
            target.population.validate_native_checkpoint_data(state, mode="completed_boundary")
        with pytest.raises(ValueError, match="checkpoint world identity disagrees with the receiving environment"):
            target.restore_completed(checkpoint)
        assert target.env.world_phase == "fresh-bound"
        assert all(torch.equal(value, before[key]) for key, value in target.population.q_network.state_dict().items())

    def test_checkpoint_rejects_missing_universe_metadata(self, four_meter):
        checkpoint = four_meter.completed_transport()
        del checkpoint["population_state"]["universe_metadata"]
        target = build_authored_parent(four_meter.env.config_pack_path, four_meter.env.world_ids, level_name=four_meter.env.level_name)
        with pytest.raises(ValueError, match="missing=.*universe_metadata"):
            target.restore_completed(checkpoint)
        assert target.env.world_phase == "fresh-bound"


class TestDemoRunnerResourceManagement:
    """Test DemoRunner context manager and resource cleanup (QUICK-002)."""

    def test_runner_closes_database_on_context_exit(self, tmp_path, cpu_device, config_pack_factory, monkeypatch):
        """DemoRunner should close database when exiting context manager."""
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()
        config_dir = config_pack_factory(name="demo_runner_config")

        # Create runner in context manager
        with DemoRunner(
            config_dir=config_dir,
            db_path=tmp_path / "test.db",
            checkpoint_dir=checkpoint_dir,
            max_episodes=1,
            world_roster=WorldRosterDeclaration(tuple(f"cleanup-{lane}" for lane in range(8))),
            level_name=LEVEL_NAME,
        ) as runner:
            assert not runner.db_path.exists()
            connections = []
            open_outputs = runner._open_training_outputs

            def observe_open():
                open_outputs()
                assert runner.db.conn.execute("SELECT 1").fetchone()[0] == 1
                connections.append(runner.db.conn)

            monkeypatch.setattr(runner, "_open_training_outputs", observe_open)
            runner.run()

        (connection,) = connections
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")

    def test_runner_cleanup_is_idempotent(self, tmp_path, cpu_device, config_pack_factory):
        """Calling _cleanup() multiple times should be safe."""
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()
        config_dir = config_pack_factory(name="demo_runner_cleanup")

        runner = DemoRunner(
            config_dir=config_dir,
            db_path=tmp_path / "test.db",
            checkpoint_dir=checkpoint_dir,
            max_episodes=1,
            world_roster=WorldRosterDeclaration(tuple(f"cleanup-{lane}" for lane in range(8))),
            level_name=LEVEL_NAME,
        )

        # Call cleanup multiple times - should not raise
        runner._cleanup()
        runner._cleanup()  # Second call should be safe
        runner._cleanup()  # Third call should be safe

    def test_runner_context_manager_propagates_exceptions(self, tmp_path, cpu_device, config_pack_factory):
        """Context manager should propagate exceptions, not suppress them."""
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()
        config_dir = config_pack_factory(name="demo_runner_exception")

        # Exception inside with block should propagate
        with pytest.raises(ValueError, match="test exception"):
            with DemoRunner(
                config_dir=config_dir,
                db_path=tmp_path / "test.db",
                checkpoint_dir=checkpoint_dir,
                max_episodes=1,
                world_roster=WorldRosterDeclaration(tuple(f"cleanup-{lane}" for lane in range(8))),
                level_name=LEVEL_NAME,
            ) as runner:
                assert runner is not None  # Runner created successfully
                raise ValueError("test exception")

    def test_database_close_is_idempotent(self, cpu_device):
        """DemoDatabase.close() should be safe to call multiple times and track closed state."""
        from pathlib import Path

        from townlet.demo.database import DemoDatabase

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            db_path = tmpdir / "test.db"

            # Create database
            db = DemoDatabase(db_path)
            assert not db._closed, "Database should start as not closed"

            # Close multiple times - should not raise and should track state
            db.close()
            assert db._closed, "Database should be marked as closed after first close()"

            db.close()  # Second call should be safe
            assert db._closed, "Database should remain closed after second close()"

            db.close()  # Third call should be safe
            assert db._closed, "Database should remain closed after third close()"
