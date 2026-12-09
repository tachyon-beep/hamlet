"""Tests for VectorizedPopulation Double DQN configuration."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from tests.test_townlet.integration.test_intrinsic_exploration import make_intrinsic_parent, wait_steps
from tests.test_townlet.regressions.fixtures.episode_lanes import resumed_scheduled_parents
from townlet.config.brain_config import (
    BrainConfig,
)
from townlet.config.exploration_policy import build_exploration
from townlet.config.learner_config import (
    ConstantScheduleConfig,
    ExponentialScheduleConfig,
    HuberLossConfig,
    PrioritizedReplayConfig,
    StepDecayScheduleConfig,
)
from townlet.environment.vectorized_env import WorldReceiptIssuer
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.population.vectorized import POPULATION_CHECKPOINT_FORMAT_VERSION, VectorizedPopulation
from townlet.training.prioritized_replay_buffer import PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION

POPULATION_CHECKPOINT_KEYS = {
    "version",
    "q_network",
    "optimizer",
    "scheduler",
    "total_steps",
    "exploration_state",
    "universe_metadata",
    "target_network",
    "training_step_counter",
    "optimizer_parameter_updates",
    "optimizer_update_origin",
    "clock_ledger",
    "vector_step_progress",
    "replay_buffer",
}
POPULATION_UNIVERSE_METADATA_KEYS = {
    "agent_state_names",
    "version",
    "obs_dim",
    "observation_schema_hash",
    "action_dim",
}


def _make_population(
    env,
    curriculum,
    exploration,
    device,
    brain_config,
    **overrides,
):
    """Create VectorizedPopulation with explicit required runtime params for tests."""

    params = {
        "obs_dim": env.observation_dim,
        "action_dim": env.action_dim,
        "learner_config": env.level.learner,
        "run_config": env.level.run,
    }
    params.update(overrides)
    return VectorizedPopulation(
        env=env,
        curriculum=curriculum,
        exploration=exploration,
        agent_ids=["agent_0"],
        device=device,
        brain_config=brain_config,
        **params,
    )


def _make_authored_population(*, env, curriculum, device, brain_config, **overrides):
    policy = env.universe.exploration_policy_for_level(env.level_name)
    descriptor = WorldCuriosityDescriptor.from_policy(
        policy,
        world_ids=env.world_ids,
        observation_dim=env.observation_dim,
        action_dim=env.action_dim,
        training_seed=env.level.run.identity.seed,
    )
    runtime = build_exploration(
        policy=policy,
        descriptor=descriptor,
        device=device,
        validate_accepted_episode=env.validate_accepted_episode,
        issuer_factory=lambda owner: WorldReceiptIssuer(owner=owner),
        report_allocation=lambda estimate: None,
        validate_committed_batch=lambda **kw: population.validate_committed_batch(**kw),
        validate_parent_cadence=lambda **kw: population.validate_parent_cadence(**kw),
    )
    population = _make_population(
        env=env, curriculum=curriculum, exploration=runtime, device=device, brain_config=brain_config, **overrides
    )
    return population


@pytest.fixture
def resumed_learning_pair(tmp_path):
    source, target = resumed_scheduled_parents(tmp_path)
    return source.population, target.population


def _population_runtime_snapshot(population) -> dict:
    return deepcopy(
        {
            "q_network": population.q_network.state_dict(),
            "target_network": population.target_network.state_dict(),
            "optimizer": population.optimizer.state_dict(),
            "scheduler": population.scheduler.state_dict() if population.scheduler is not None else None,
            "total_steps": population.total_steps,
            "training_step_counter": population.training_step_counter,
            "replay_buffer": population.replay_buffer.serialize(),
            "exploration_state": population.exploration.checkpoint_state(),
        }
    )


def _assert_recursive_state_equal(expected, actual) -> None:
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        assert torch.equal(expected, actual)
    elif isinstance(expected, np.ndarray):
        assert np.array_equal(expected, actual)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            _assert_recursive_state_equal(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual)
        for expected_item, actual_item in zip(expected, actual):
            _assert_recursive_state_equal(expected_item, actual_item)
    else:
        assert expected == actual


class TestTrainingDeclaredLearnerParameters:
    """gamma, target cadence, Double DQN, learning rate and capacity have one home: learner.yaml."""

    def test_population_reads_the_levels_learner_declaration(self, basic_env, static_curriculum, cpu_device, minimal_brain_config):
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        learner = basic_env.level.learner
        assert population._learner.algorithm == learner.algorithm
        assert population.optimizer.param_groups[0]["lr"] == learner.optimizer.learning_rate
        assert population.replay_buffer.capacity == learner.replay.capacity


@pytest.fixture
def simple_brain_config():
    """Create a simple BrainConfig for testing."""
    return BrainConfig.model_validate(
        dict(
            description="Test brain config",
            encoder=dict(type="flat_mlp", hidden=[128, 64], activation="relu", dropout=0.0, layer_norm=False),
            memory=dict(type="none"),
            head=dict(type="q", hidden=[]),
        )
    )


class TestBrainConfigIntegration:
    """Test BrainConfig parameter plumbing."""

    def test_population_accepts_brain_config_parameter(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        simple_brain_config,
    ):
        """VectorizedPopulation should accept brain_config parameter."""
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=simple_brain_config,
        )

        assert population.brain_config is simple_brain_config

    def test_population_builds_network_from_brain_config(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        simple_brain_config,
    ):
        """VectorizedPopulation should build Q-network from brain_config."""
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=simple_brain_config,
        )

        linear_layers = [layer for layer in population.q_network.modules() if isinstance(layer, torch.nn.Linear)]
        assert [layer.out_features for layer in linear_layers] == [128, 64, population.action_dim]

    def test_population_builds_optimizer_from_learner_config(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        simple_brain_config,
    ):
        """VectorizedPopulation should build optimizer from learner_config."""
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=simple_brain_config,
        )

        # Optimizer should be Adam with config parameters
        import torch.optim as optim

        assert isinstance(population.optimizer, optim.Adam)

    def test_configured_loss_function_is_used(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """Configured loss function should be used in training."""
        learner = basic_env.level.learner.model_copy(update={"loss": HuberLossConfig(type="huber", huber_delta=2.0)})
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
            learner_config=learner,
        )
        # Huber with delta=2 is linear beyond 2.
        torch.testing.assert_close(population._learner._loss_values(torch.tensor([1.0, 3.0]), torch.zeros(2)), torch.tensor([0.5, 4.0]))


class TestSchedulerIntegration:
    """Test learning rate scheduler integration (Phase 2)."""

    def test_population_unpacks_scheduler_from_optimizer_factory(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """VectorizedPopulation should unpack (optimizer, scheduler) tuple."""
        from torch.optim.lr_scheduler import StepLR

        learner = basic_env.level.learner
        optimizer = learner.optimizer.model_copy(update={"schedule": StepDecayScheduleConfig(type="step_decay", step_size=100, gamma=0.1)})
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
            learner_config=learner.model_copy(update={"optimizer": optimizer}),
        )

        # Should unpack scheduler from OptimizerFactory.build()
        assert hasattr(population, "scheduler")
        assert isinstance(population.scheduler, StepLR)

    def test_population_has_no_scheduler_for_constant_schedule(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """VectorizedPopulation should have scheduler=None for constant schedule."""
        learner = basic_env.level.learner
        optimizer = learner.optimizer.model_copy(update={"schedule": ConstantScheduleConfig(type="constant")})
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
            learner_config=learner.model_copy(update={"optimizer": optimizer}),
        )

        # Constant schedule should result in scheduler=None
        assert hasattr(population, "scheduler")
        assert population.scheduler is None

    def test_exponential_scheduler_support(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """VectorizedPopulation should support ExponentialLR scheduler."""
        from torch.optim.lr_scheduler import ExponentialLR

        learner = basic_env.level.learner
        optimizer = learner.optimizer.model_copy(update={"schedule": ExponentialScheduleConfig(type="exponential", gamma=0.9999)})
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
            learner_config=learner.model_copy(update={"optimizer": optimizer}),
        )

        assert isinstance(population.scheduler, ExponentialLR)

    def test_scheduler_state_persists_across_checkpoint_save_load(self, resumed_learning_pair):
        source, target = resumed_learning_pair
        assert source.scheduler.last_epoch == source.training_step_counter > 0
        assert source.scheduler.state_dict() == target.scheduler.state_dict()
        assert source.optimizer.param_groups[0]["lr"] == target.optimizer.param_groups[0]["lr"]


class TestPopulationCheckpointSchema:
    """Exact current checkpoint schema and restoration contract."""

    def _standard_population(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
        **overrides,
    ):
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
            **overrides,
        )
        observations = torch.zeros((2, basic_env.observation_dim), dtype=torch.float32, device=cpu_device)
        population.replay_buffer.push(
            observations,
            torch.zeros(2, dtype=torch.long, device=cpu_device),
            torch.zeros(2, dtype=torch.float32, device=cpu_device),
            observations.clone(),
            torch.zeros(2, dtype=torch.bool, device=cpu_device),
        )
        return population

    def _scheduled_population(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        learner = basic_env.level.learner
        optimizer = learner.optimizer.model_copy(update={"schedule": StepDecayScheduleConfig(type="step_decay", step_size=10, gamma=0.5)})
        learner = learner.model_copy(update={"optimizer": optimizer})
        return self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
            learner_config=learner,
        )

    def test_immediately_previous_population_version_refuses_without_mutation(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        previous = POPULATION_CHECKPOINT_FORMAT_VERSION - 1
        checkpoint["version"] = previous
        before = _population_runtime_snapshot(population)

        pattern = rf"population checkpoint version.*{previous}.*expected={POPULATION_CHECKPOINT_FORMAT_VERSION}"
        with pytest.raises(ValueError, match=pattern):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    @pytest.mark.parametrize("invalid_version", (11.0, True))
    def test_population_version_requires_an_exact_integer_before_mutation(
        self,
        invalid_version,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["version"] = invalid_version
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="population checkpoint version"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    @pytest.mark.parametrize(
        ("invalid_case", "message"),
        (
            pytest.param("optimizer-lr", r"optimizer.*lr", id="optimizer-negative-lr"),
            pytest.param("optimizer-betas", r"optimizer.*betas", id="optimizer-invalid-betas"),
            pytest.param("scheduler-gamma", r"scheduler\.gamma", id="scheduler-gamma"),
            pytest.param("scheduler-step-size", r"scheduler\.step_size", id="scheduler-step-size"),
        ),
    )
    def test_optimizer_and_scheduler_invalid_configuration_refuses_whole_state_before_mutation(
        self,
        invalid_case,
        message,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._scheduled_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = deepcopy(population.get_checkpoint_state())
        if invalid_case == "optimizer-lr":
            checkpoint["optimizer"]["param_groups"][0]["lr"] = -123
        elif invalid_case == "optimizer-betas":
            checkpoint["optimizer"]["param_groups"][0]["betas"] = "not-betas"
        elif invalid_case == "scheduler-gamma":
            checkpoint["scheduler"]["gamma"] = 9
        else:
            checkpoint["scheduler"]["step_size"] = -4
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match=message):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    @pytest.mark.parametrize(
        "invalid_case",
        ("replay-kind", "replay-version", "replay-width", "current-env-width"),
    )
    def test_nested_replay_and_runtime_width_refuse_before_any_population_mutation(
        self,
        invalid_case,
        monkeypatch,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        assert checkpoint["version"] == POPULATION_CHECKPOINT_FORMAT_VERSION
        replay_state = checkpoint["replay_buffer"]
        assert replay_state["format_version"] == 8
        assert replay_state["replay_kind"] == "standard"
        expected_message = ""
        if invalid_case == "replay-kind":
            replay_state["replay_kind"] = "prioritized"
            expected_message = "replay_kind"
        elif invalid_case == "replay-version":
            replay_state["format_version"] = 3
            expected_message = "format_version"
        elif invalid_case == "replay-width":
            replay_state["observations"] = replay_state["observations"][:, :-1]
            replay_state["next_observations"] = replay_state["next_observations"][:, :-1]
            expected_message = "obs_dim"
        else:
            monkeypatch.setattr(basic_env, "observation_dim", basic_env.observation_dim + 1)
            expected_message = "token_spec.total_dims"
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match=expected_message):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)
            population._validate_checkpoint_replay(checkpoint, current_obs_dim=population.env.observation_dim)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_per_wrong_kind_refuses_before_any_population_mutation(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        learner = basic_env.level.learner
        replay_config = PrioritizedReplayConfig(
            **learner.replay.model_dump(exclude={"type"}),
            type="prioritized",
            priority_alpha=0.6,
            priority_beta=0.4,
            priority_beta_annealing=True,
            sampling_mode="successive_without_replacement",
        )
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
            learner_config=learner.model_copy(update={"replay": replay_config}),
        )
        checkpoint = population.get_checkpoint_state()
        assert checkpoint["version"] == POPULATION_CHECKPOINT_FORMAT_VERSION
        replay_state = checkpoint["replay_buffer"]
        assert replay_state["format_version"] == PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
        assert replay_state["replay_kind"] == "prioritized"
        replay_state["replay_kind"] = "standard"
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="replay_kind"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_producer_emits_exact_current_key_sets(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )

        checkpoint = population.get_checkpoint_state()

        assert set(checkpoint) == POPULATION_CHECKPOINT_KEYS
        assert set(checkpoint["universe_metadata"]) == POPULATION_UNIVERSE_METADATA_KEYS

    def test_validator_is_public_non_mutating_and_refuses_network_shape_mismatch(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        before = {key: value.clone() for key, value in population.q_network.state_dict().items()}
        first_key = next(iter(checkpoint["q_network"]))
        checkpoint["q_network"][first_key] = checkpoint["q_network"][first_key][:-1]

        with pytest.raises(ValueError, match="q_network.*shape mismatch"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        after = population.q_network.state_dict()
        assert all(torch.equal(before[key], after[key]) for key in before)

    def test_loader_refuses_network_dtype_mismatch_before_any_population_mutation(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        first_key = next(iter(checkpoint["target_network"]))
        checkpoint["target_network"][first_key] = checkpoint["target_network"][first_key].to(torch.float64)
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="target_network.*dtype mismatch"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_loader_refuses_invalid_optimizer_before_network_mutation(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = deepcopy(population.get_checkpoint_state())
        checkpoint["optimizer"]["param_groups"][0]["params"].pop()
        with torch.no_grad():
            next(population.q_network.parameters()).add_(1.0)
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="optimizer.*parameter count"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_validator_refuses_boolean_optimizer_parameter_id(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = deepcopy(population.get_checkpoint_state())
        checkpoint["optimizer"]["state"][True] = {}
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="optimizer.state entries must map integer ids"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_loader_refuses_exploration_configuration_mismatch_before_mutation(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        exploration = checkpoint["exploration_state"]
        exploration["selector"]["epsilon_decay"] = 0.5
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="selector schedule differs from policy"):
            population.exploration.validate_restore_data(
                state=exploration, mode=population.native_exploration_restore_mode(state=exploration, boundary_mode="initial")
            )

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    @pytest.mark.parametrize("counter", ("total_steps", "training_step_counter"))
    def test_loader_refuses_invalid_counter_before_any_population_mutation(
        self,
        counter,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            static_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint[counter] = -1
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match=counter):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    @pytest.mark.parametrize("missing_key", sorted(POPULATION_CHECKPOINT_KEYS))
    def test_loader_refuses_every_missing_top_level_key(
        self,
        missing_key,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint.pop(missing_key)

        expected_message = "population checkpoint version" if missing_key == "version" else "Population checkpoint key set mismatch"
        with pytest.raises(ValueError, match=expected_message):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

    def test_loader_refuses_unknown_top_level_key(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["removed_field"] = 1

        with pytest.raises(ValueError, match="Population checkpoint key set mismatch"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

    @pytest.mark.parametrize("missing_key", sorted(POPULATION_UNIVERSE_METADATA_KEYS))
    def test_loader_refuses_every_missing_universe_metadata_key(
        self,
        missing_key,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["universe_metadata"].pop(missing_key)

        with pytest.raises(ValueError, match="Population universe_metadata key set mismatch"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

    def test_loader_refuses_unknown_universe_metadata_key(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["universe_metadata"]["removed_field"] = 1

        with pytest.raises(ValueError, match="Population universe_metadata key set mismatch"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        (
            pytest.param("agent_state_names", ["wrong"], "agent state roster mismatch", id="agent-state-roster"),
            pytest.param("agent_state_names", ("wrong",), "must be a list of strings", id="agent-state-roster-type"),
            pytest.param("version", "wrong", "bar config version mismatch", id="bar-version"),
        ),
    )
    def test_loader_validates_every_universe_metadata_value(
        self,
        field,
        value,
        message,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["universe_metadata"][field] = value

        with pytest.raises(ValueError, match=message):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

    @pytest.mark.parametrize("state_key", ("target_network", "replay_buffer", "exploration_state"))
    def test_loader_refuses_null_mandatory_state(
        self,
        state_key,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint[state_key] = None

        with pytest.raises(ValueError, match=f"{state_key} must contain state"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

    def test_loader_refuses_scheduler_state_when_current_scheduler_is_absent(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["scheduler"] = {"last_epoch": 7}

        with pytest.raises(ValueError, match="scheduler nullability mismatch"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

    def test_loader_refuses_null_scheduler_when_current_scheduler_exists(
        self,
        basic_env,
        static_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        learner = basic_env.level.learner
        optimizer = learner.optimizer.model_copy(update={"schedule": StepDecayScheduleConfig(type="step_decay", step_size=10, gamma=0.5)})
        learner = learner.model_copy(update={"optimizer": optimizer})
        population = _make_authored_population(
            env=basic_env,
            curriculum=static_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
            learner_config=learner,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["scheduler"] = None

        with pytest.raises(ValueError, match="scheduler nullability mismatch"):
            population._prepare_native_checkpoint_data(checkpoint, mode="initial", world_ids=population.env.world_ids)

    def test_loader_restores_counters_and_exploration_exactly(self, resumed_learning_pair):
        source, target = resumed_learning_pair
        assert target.total_steps == source.total_steps == 3
        assert target.training_step_counter == source.training_step_counter > 0
        assert target.clock_ledger == source.clock_ledger
        _assert_recursive_state_equal(source.exploration.checkpoint_state(), target.exploration.checkpoint_state())


def test_brain_config_none_raises_valueerror(basic_env, static_curriculum, epsilon_greedy_exploration, cpu_device):
    """VectorizedPopulation should reject brain_config=None per WP-C2."""
    import pytest

    from townlet.population.vectorized import VectorizedPopulation

    with pytest.raises(ValueError, match="brain_config is required"):
        VectorizedPopulation(
            env=basic_env,
            curriculum=static_curriculum,
            exploration=epsilon_greedy_exploration,
            agent_ids=["agent_0"],
            device=cpu_device,
            obs_dim=basic_env.observation_dim,
            action_dim=basic_env.action_dim,
            learner_config=basic_env.level.learner,
            run_config=basic_env.level.run,
            brain_config=None,  # Should raise ValueError
        )


@pytest.mark.parametrize("missing", [False, True], ids=["null", "absent"])
def test_population_requires_compiled_token_spec(basic_env, static_curriculum, cpu_device, minimal_brain_config, missing):
    if missing:
        del basic_env.token_spec
    else:
        basic_env.token_spec = None
    with pytest.raises(ValueError, match="token_spec is required"):
        _make_authored_population(env=basic_env, curriculum=static_curriculum, device=cpu_device, brain_config=minimal_brain_config)


def test_device_mismatch_refuses_before_the_physical_step(tmp_path):
    parent = make_intrinsic_parent(tmp_path, weight=0.5, horizon=10, feature_dim=4, predictor_batch=4)
    population = parent.population
    population.current_obs = torch.empty_like(population.current_obs, device="meta")
    with pytest.raises(ValueError, match="Observation tensor on meta but the accepted observation is on cpu"):
        population.step_population(parent.env)
    assert parent.env.global_tick == 0
    assert parent.env.world_phase == "quarantined"


class TestPopulationExplorationTelemetry:
    """The runtime publishes global epsilon and the scale applied to each lane."""

    @pytest.mark.parametrize(
        ("strategy", "epsilon", "weight", "expected_scale"),
        [
            ("none", 0.31, 1.0, 0.0),
            ("rnd", 0.27, 0.0, 0.0),
            ("rnd", 0.27, 0.52, 0.52),
            ("adaptive_rnd", 0.19, 0.43, 0.43),
        ],
    )
    def test_exact_values_for_all_supported_strategies(self, tmp_path, strategy, epsilon, weight, expected_scale):
        parent = make_intrinsic_parent(
            tmp_path, weight=weight, horizon=10, feature_dim=32, predictor_batch=16, strategy=strategy, epsilon_start=epsilon
        )
        (state,) = wait_steps(parent, 1)
        (telemetry,) = parent.population.build_telemetry_snapshot()["agents"]
        assert parent.runtime.epsilon == parent.population._get_current_epsilon_value() == epsilon
        assert telemetry["epsilon"] == pytest.approx(epsilon)
        assert state.info["reward_components"]["runtime_intrinsic_scale"].item() == pytest.approx(expected_scale)
        assert telemetry["intrinsic_weight"] == pytest.approx(expected_scale)
        if strategy == "none":
            assert state.intrinsic_rewards.item() == 0.0
        else:
            assert state.intrinsic_rewards.item() > 0.0

    def test_unsupported_strategy_refuses_instead_of_falling_back(self, tmp_path):
        parent = make_intrinsic_parent(tmp_path, weight=0.43, horizon=10, feature_dim=32, predictor_batch=16)
        pop = parent.population
        before = pop.clock_ledger
        with pytest.raises(TypeError, match="requires the selected current ExplorationRuntime"):
            _make_population(
                env=parent.env, curriculum=pop.curriculum, exploration=object(), device=pop.device, brain_config=pop.brain_config
            )
        assert pop.exploration is parent.runtime and pop.clock_ledger == before
        (state,) = wait_steps(parent, 1)
        assert state.info["reward_components"]["runtime_intrinsic_scale"].item() == pytest.approx(0.43)


class TestRewardComponentWiring:
    @pytest.fixture
    def reward_parent(self, tmp_path):
        return make_intrinsic_parent(tmp_path, weight=0.5, horizon=10, feature_dim=4, predictor_batch=4, strategy="rnd")

    def test_components_extracted_from_info_dict(self, reward_parent):
        (state,) = wait_steps(reward_parent, 1)
        components = state.info["reward_components"]
        torch.testing.assert_close(
            state.rewards.double(), sum(components[key] for key in ("extrinsic", "intrinsic", "shaping", "composition"))
        )
        torch.testing.assert_close(state.intrinsic_rewards, components["provider_intrinsic_raw"])
        assert components["intrinsic"].item() > 0

    def test_replay_stores_delivered_reward(self, reward_parent):
        (state,) = wait_steps(reward_parent, 1)
        buffer = reward_parent.population.replay_buffer
        assert buffer.retained_transitions == 1
        torch.testing.assert_close(buffer.rewards[:1], state.rewards)

    def test_tensorboard_reward_means_keep_double_precision(self, reward_parent, tmp_path):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from tensorboard.compat.proto.types_pb2 import DT_DOUBLE
        from tensorboard.util.tensor_util import make_ndarray

        from townlet.training.tensorboard_logger import TensorBoardLogger

        population = reward_parent.population
        log_dir = tmp_path / "tb_logs"
        components = {
            "extrinsic": torch.tensor([2**25, 2**25], dtype=torch.float64),
            "intrinsic": torch.zeros(2, dtype=torch.float64),
            "shaping": torch.zeros(2, dtype=torch.float64),
            "composition": torch.tensor([1 - 2**25, 1 - 2**25], dtype=torch.float64),
        }
        logger = TensorBoardLogger(segment=0, log_dir=log_dir)
        population.tb_logger = logger
        try:
            population._log_reward_components(components, intrinsic_weight=None)
        finally:
            logger.close()

        events = EventAccumulator(str(log_dir)).Reload()
        recorded = {}
        for name in components:
            tag = f"agent_0/Rewards/{name.capitalize()}_Mean"
            (event,) = events.Tensors(tag)
            assert event.tensor_proto.dtype == DT_DOUBLE
            recorded[name] = make_ndarray(event.tensor_proto).item()
        assert sum(recorded.values()) == 1.0

    def test_episode_container_has_transition_keys(self, reward_parent):
        episode = reward_parent.population._new_episode_container()
        assert {
            "observations",
            "actions",
            "dones",
            "rewards",
        } <= episode.keys()
