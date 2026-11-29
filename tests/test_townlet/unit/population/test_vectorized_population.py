"""Tests for VectorizedPopulation Double DQN configuration."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from tests.test_townlet.integration.test_intrinsic_exploration import make_intrinsic_parent, wait_steps
from tests.test_townlet.regressions.fixtures.episode_lanes import resumed_scheduled_parents
from townlet.config.brain_config import (
    ArchitectureConfig,
    BrainConfig,
    FeedforwardConfig,
    LossConfig,
    OptimizerConfig,
    QLearningConfig,
    ReplayConfig,
    ScheduleConfig,
)
from townlet.config.exploration_policy import build_exploration
from townlet.environment.vectorized_env import WorldReceiptIssuer
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.state import RewardTensor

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
    "meter_count",
    "meter_names",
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
        "train_frequency": 1,
        "batch_size": 32,
        "sequence_length": 1,
        "max_grad_norm": 10.0,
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
    policy = env.universe.effective_run.exploration
    descriptor = WorldCuriosityDescriptor.from_policy(
        policy,
        world_ids=env.world_ids,
        observation_dim=env.observation_dim,
        action_dim=env.action_dim,
        training_seed=env.level.training.seed,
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


class TestDoubleDQNConfiguration:
    """Test Double DQN parameter plumbing."""

    def test_population_accepts_use_double_dqn_parameter(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """VectorizedPopulation should read use_double_dqn from brain_config."""
        # Create brain_config with use_double_dqn=True
        brain_config = BrainConfig(
            version="1.0",
            description="Test Double DQN",
            architecture=ArchitectureConfig(
                type="feedforward",
                feedforward=FeedforwardConfig(
                    hidden_layers=[128, 64],
                    activation="relu",
                    dropout=0.0,
                    layer_norm=False,
                ),
            ),
            optimizer=OptimizerConfig(
                type="adam",
                learning_rate=0.001,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_eps=1e-8,
                weight_decay=0.0,
                schedule=ScheduleConfig(type="constant"),
            ),
            loss=LossConfig(type="mse"),
            q_learning=QLearningConfig(
                gamma=0.99,
                target_update_frequency=100,
                use_double_dqn=True,  # Double DQN enabled
            ),
            replay=ReplayConfig(
                capacity=10000,
                prioritized=False,
            ),
        )

        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config,
        )

        assert population.use_double_dqn is True

    def test_population_defaults_to_vanilla_dqn_when_false(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """VectorizedPopulation with use_double_dqn=False in brain_config uses vanilla DQN."""
        # minimal_brain_config has use_double_dqn: false
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )

        assert population.use_double_dqn is False

    def test_population_stores_use_double_dqn_attribute(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
        cpu_env_factory,
    ):
        """use_double_dqn should be stored as instance attribute from brain_config."""
        # Create brain_config with use_double_dqn=False
        brain_config_vanilla = BrainConfig(
            version="1.0",
            description="Test Vanilla DQN",
            architecture=ArchitectureConfig(
                type="feedforward",
                feedforward=FeedforwardConfig(
                    hidden_layers=[128, 64],
                    activation="relu",
                    dropout=0.0,
                    layer_norm=False,
                ),
            ),
            optimizer=OptimizerConfig(
                type="adam",
                learning_rate=0.001,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_eps=1e-8,
                weight_decay=0.0,
                schedule=ScheduleConfig(type="constant"),
            ),
            loss=LossConfig(type="mse"),
            q_learning=QLearningConfig(
                gamma=0.99,
                target_update_frequency=100,
                use_double_dqn=False,  # Vanilla DQN
            ),
            replay=ReplayConfig(
                capacity=10000,
                prioritized=False,
            ),
        )

        # Create brain_config with use_double_dqn=True
        brain_config_double = BrainConfig(
            version="1.0",
            description="Test Double DQN",
            architecture=ArchitectureConfig(
                type="feedforward",
                feedforward=FeedforwardConfig(
                    hidden_layers=[128, 64],
                    activation="relu",
                    dropout=0.0,
                    layer_norm=False,
                ),
            ),
            optimizer=OptimizerConfig(
                type="adam",
                learning_rate=0.001,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_eps=1e-8,
                weight_decay=0.0,
                schedule=ScheduleConfig(type="constant"),
            ),
            loss=LossConfig(type="mse"),
            q_learning=QLearningConfig(
                gamma=0.99,
                target_update_frequency=100,
                use_double_dqn=True,  # Double DQN
            ),
            replay=ReplayConfig(
                capacity=10000,
                prioritized=False,
            ),
        )

        pop_vanilla = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config_vanilla,
        )

        pop_double = _make_authored_population(
            env=cpu_env_factory(),
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config_double,
        )

        assert pop_vanilla.use_double_dqn is False
        assert pop_double.use_double_dqn is True


@pytest.fixture
def simple_brain_config():
    """Create a simple BrainConfig for testing."""
    return BrainConfig(
        version="1.0",
        description="Test brain config",
        architecture=ArchitectureConfig(
            type="feedforward",
            feedforward=FeedforwardConfig(
                hidden_layers=[128, 64],
                activation="relu",
                dropout=0.0,
                layer_norm=False,
            ),
        ),
        optimizer=OptimizerConfig(
            type="adam",
            learning_rate=0.001,
            adam_beta1=0.9,
            adam_beta2=0.999,
            adam_eps=1e-8,
            weight_decay=0.0,
            schedule=ScheduleConfig(type="constant"),
        ),
        loss=LossConfig(type="mse"),
        q_learning=QLearningConfig(
            gamma=0.99,
            target_update_frequency=100,
            use_double_dqn=False,
        ),
        replay=ReplayConfig(
            capacity=10000,
            prioritized=False,
        ),
    )


class TestBrainConfigIntegration:
    """Test BrainConfig parameter plumbing."""

    def test_population_accepts_brain_config_parameter(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        simple_brain_config,
    ):
        """VectorizedPopulation should accept brain_config parameter."""
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=simple_brain_config,
        )

        assert population.brain_config is simple_brain_config

    def test_population_builds_network_from_brain_config(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        simple_brain_config,
    ):
        """VectorizedPopulation should build Q-network from brain_config."""
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=simple_brain_config,
        )

        # Network should be built from config (not hardcoded)
        # Verify network architecture matches brain_config.architecture.feedforward
        import torch.nn as nn

        assert isinstance(population.q_network, nn.Sequential)
        # Config has hidden_layers=[128, 64], so we expect:
        # Linear(obs_dim -> 128), ReLU, Linear(128 -> 64), ReLU, Linear(64 -> action_dim)
        # Total: 5 layers (2 linear + 2 activation + 1 output linear)
        assert len(population.q_network) == 5

    def test_population_builds_optimizer_from_brain_config(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        simple_brain_config,
    ):
        """VectorizedPopulation should build optimizer from brain_config."""
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=simple_brain_config,
        )

        # Optimizer should be Adam with config parameters
        import torch.optim as optim

        assert isinstance(population.optimizer, optim.Adam)
        # Verify learning rate matches config
        assert population.optimizer.param_groups[0]["lr"] == 0.001

    def test_brain_config_sets_q_learning_parameters(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """brain_config q_learning fields should be used for Q-learning parameters."""
        # Create brain_config with specific q_learning values
        brain_config = BrainConfig(
            version="1.0",
            description="Test Q-learning parameters",
            architecture=ArchitectureConfig(
                type="feedforward",
                feedforward=FeedforwardConfig(
                    hidden_layers=[128],
                    activation="relu",
                    dropout=0.0,
                    layer_norm=False,
                ),
            ),
            optimizer=OptimizerConfig(
                type="adam",
                learning_rate=0.001,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_eps=1e-8,
                weight_decay=0.0,
                schedule=ScheduleConfig(type="constant"),
            ),
            loss=LossConfig(type="mse"),
            q_learning=QLearningConfig(
                gamma=0.90,
                target_update_frequency=250,
                use_double_dqn=True,
            ),
            replay=ReplayConfig(
                capacity=10000,
                prioritized=False,
            ),
        )

        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config,
        )

        # Verify brain_config values are used
        assert population.gamma == 0.90
        assert population.target_update_frequency == 250
        assert population.use_double_dqn is True

    def test_configured_loss_function_is_used(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """Configured loss function should be used in training."""
        import torch.nn as nn

        # Create brain_config with Huber loss
        brain_config = BrainConfig(
            version="1.0",
            description="Test Huber loss usage",
            architecture=ArchitectureConfig(
                type="feedforward",
                feedforward=FeedforwardConfig(
                    hidden_layers=[128],
                    activation="relu",
                    dropout=0.0,
                    layer_norm=False,
                ),
            ),
            optimizer=OptimizerConfig(
                type="adam",
                learning_rate=0.001,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_eps=1e-8,
                weight_decay=0.0,
                schedule=ScheduleConfig(type="constant"),
            ),
            loss=LossConfig(type="huber", huber_delta=2.0),  # Huber loss with delta=2.0
            q_learning=QLearningConfig(
                gamma=0.99,
                target_update_frequency=100,
                use_double_dqn=False,
            ),
            replay=ReplayConfig(
                capacity=10000,
                prioritized=False,
            ),
        )

        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config,
        )

        # Verify loss function is HuberLoss with correct delta
        assert isinstance(population.loss_fn, nn.HuberLoss)
        assert population.loss_fn.delta == 2.0


class TestSchedulerIntegration:
    """Test learning rate scheduler integration (Phase 2)."""

    def test_population_unpacks_scheduler_from_optimizer_factory(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """VectorizedPopulation should unpack (optimizer, scheduler) tuple."""
        from torch.optim.lr_scheduler import StepLR

        brain_config = BrainConfig(
            version="1.0",
            description="Test step decay schedule",
            architecture=ArchitectureConfig(
                type="feedforward",
                feedforward=FeedforwardConfig(
                    hidden_layers=[128],
                    activation="relu",
                    dropout=0.0,
                    layer_norm=False,
                ),
            ),
            optimizer=OptimizerConfig(
                type="adam",
                learning_rate=0.001,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_eps=1e-8,
                weight_decay=0.0,
                schedule=ScheduleConfig(
                    type="step_decay",
                    step_size=100,
                    gamma=0.1,
                ),
            ),
            loss=LossConfig(type="mse"),
            q_learning=QLearningConfig(
                gamma=0.99,
                target_update_frequency=100,
                use_double_dqn=False,
            ),
            replay=ReplayConfig(
                capacity=10000,
                prioritized=False,
            ),
        )

        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config,
        )

        # Should unpack scheduler from OptimizerFactory.build()
        assert hasattr(population, "scheduler")
        assert isinstance(population.scheduler, StepLR)

    def test_population_has_no_scheduler_for_constant_schedule(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """VectorizedPopulation should have scheduler=None for constant schedule."""
        brain_config = BrainConfig(
            version="1.0",
            description="Test constant schedule",
            architecture=ArchitectureConfig(
                type="feedforward",
                feedforward=FeedforwardConfig(
                    hidden_layers=[128],
                    activation="relu",
                    dropout=0.0,
                    layer_norm=False,
                ),
            ),
            optimizer=OptimizerConfig(
                type="adam",
                learning_rate=0.001,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_eps=1e-8,
                weight_decay=0.0,
                schedule=ScheduleConfig(type="constant"),
            ),
            loss=LossConfig(type="mse"),
            q_learning=QLearningConfig(
                gamma=0.99,
                target_update_frequency=100,
                use_double_dqn=False,
            ),
            replay=ReplayConfig(
                capacity=10000,
                prioritized=False,
            ),
        )

        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config,
        )

        # Constant schedule should result in scheduler=None
        assert hasattr(population, "scheduler")
        assert population.scheduler is None

    def test_exponential_scheduler_support(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        """VectorizedPopulation should support ExponentialLR scheduler."""
        from torch.optim.lr_scheduler import ExponentialLR

        brain_config = BrainConfig(
            version="1.0",
            description="Test exponential schedule",
            architecture=ArchitectureConfig(
                type="feedforward",
                feedforward=FeedforwardConfig(
                    hidden_layers=[128],
                    activation="relu",
                    dropout=0.0,
                    layer_norm=False,
                ),
            ),
            optimizer=OptimizerConfig(
                type="adam",
                learning_rate=0.001,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_eps=1e-8,
                weight_decay=0.0,
                schedule=ScheduleConfig(
                    type="exponential",
                    gamma=0.9999,
                ),
            ),
            loss=LossConfig(type="mse"),
            q_learning=QLearningConfig(
                gamma=0.99,
                target_update_frequency=100,
                use_double_dqn=False,
            ),
            replay=ReplayConfig(
                capacity=10000,
                prioritized=False,
            ),
        )

        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config,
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
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        observations = torch.zeros((2, basic_env.observation_dim), dtype=torch.float32, device=cpu_device)
        population.replay_buffer.push(
            observations,
            torch.zeros(2, dtype=torch.long, device=cpu_device),
            RewardTensor.from_dac(torch.zeros(2, dtype=torch.float32, device=cpu_device)),
            observations.clone(),
            torch.zeros(2, dtype=torch.bool, device=cpu_device),
        )
        return population

    def _scheduled_population(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ):
        optimizer = minimal_brain_config.optimizer.model_copy(
            update={"schedule": ScheduleConfig(type="step_decay", step_size=10, gamma=0.5)}
        )
        brain_config = minimal_brain_config.model_copy(update={"optimizer": optimizer})
        return self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            brain_config,
        )

    def test_immediately_previous_population_version_refuses_without_mutation(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["version"] = 8
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match=r"population checkpoint version.*8.*expected=9"):
            population.load_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    @pytest.mark.parametrize("invalid_version", (9.0, True))
    def test_population_version_requires_an_exact_integer_before_mutation(
        self,
        invalid_version,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["version"] = invalid_version
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="population checkpoint version"):
            population.load_checkpoint_state(checkpoint)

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
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._scheduled_population(
            basic_env,
            adversarial_curriculum,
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
            population.load_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_population_materializes_replay_restore_exactly_once(
        self,
        monkeypatch,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = deepcopy(population.get_checkpoint_state())
        validated = []
        installed = []
        buffer = population.replay_buffer
        buffer_type = type(buffer)
        validate = buffer_type.validate_serialized
        materialize = buffer_type.materialize_validated

        def record_validation(owner, *args, **kwargs):
            result = validate(owner, *args, **kwargs)
            validated.append((owner, result))
            return result

        def record_materialization(owner, data, **kwargs):
            installed.append((owner, data))
            return materialize(owner, data, **kwargs)

        monkeypatch.setattr(buffer_type, "validate_serialized", record_validation)
        monkeypatch.setattr(buffer_type, "materialize_validated", record_materialization)
        population.load_checkpoint_state(checkpoint)
        assert len(validated) == len(installed) == 1
        assert validated[0][0] is buffer
        assert installed[0][0] is population.replay_buffer and installed[0][0] is not buffer
        assert validated[0][1] is installed[0][1]

    @pytest.mark.parametrize(
        "invalid_case",
        ("replay-kind", "replay-version", "replay-width", "current-env-width"),
    )
    def test_nested_replay_and_runtime_width_refuse_before_any_population_mutation(
        self,
        invalid_case,
        monkeypatch,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        assert checkpoint["version"] == 9
        replay_state = checkpoint["replay_buffer"]
        assert replay_state["format_version"] == 5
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
            population.load_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_per_wrong_kind_refuses_before_any_population_mutation(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        replay_config = minimal_brain_config.replay.model_copy(
            update={
                "prioritized": True,
                "priority_alpha": 0.6,
                "priority_beta": 0.4,
                "priority_beta_annealing": True,
            }
        )
        brain_config = minimal_brain_config.model_copy(update={"replay": replay_config})
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        assert checkpoint["version"] == 9
        replay_state = checkpoint["replay_buffer"]
        assert replay_state["format_version"] == 6
        assert replay_state["replay_kind"] == "prioritized"
        replay_state["replay_kind"] = "standard"
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="replay_kind"):
            population.load_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_producer_emits_exact_current_key_sets(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )

        checkpoint = population.get_checkpoint_state()

        assert set(checkpoint) == POPULATION_CHECKPOINT_KEYS
        assert set(checkpoint["universe_metadata"]) == POPULATION_UNIVERSE_METADATA_KEYS

    def test_validator_is_public_non_mutating_and_refuses_network_shape_mismatch(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        before = {key: value.clone() for key, value in population.q_network.state_dict().items()}
        first_key = next(iter(checkpoint["q_network"]))
        checkpoint["q_network"][first_key] = checkpoint["q_network"][first_key][:-1]

        with pytest.raises(ValueError, match="q_network.*shape mismatch"):
            population.validate_checkpoint_state(checkpoint)

        after = population.q_network.state_dict()
        assert all(torch.equal(before[key], after[key]) for key in before)

    def test_loader_refuses_network_dtype_mismatch_before_any_population_mutation(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        first_key = next(iter(checkpoint["target_network"]))
        checkpoint["target_network"][first_key] = checkpoint["target_network"][first_key].to(torch.float64)
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="target_network.*dtype mismatch"):
            population.load_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_loader_refuses_invalid_optimizer_before_network_mutation(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = deepcopy(population.get_checkpoint_state())
        checkpoint["optimizer"]["param_groups"][0]["params"].pop()
        with torch.no_grad():
            next(population.q_network.parameters()).add_(1.0)
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="optimizer.*parameter count"):
            population.load_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_validator_refuses_boolean_optimizer_parameter_id(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = deepcopy(population.get_checkpoint_state())
        checkpoint["optimizer"]["state"][True] = {}
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="optimizer.state entries must map integer ids"):
            population.validate_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    def test_loader_refuses_exploration_configuration_mismatch_before_mutation(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["exploration_state"]["selector"]["epsilon_decay"] = 0.5
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match="selector schedule differs from policy"):
            population.load_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    @pytest.mark.parametrize("counter", ("total_steps", "training_step_counter"))
    def test_loader_refuses_invalid_counter_before_any_population_mutation(
        self,
        counter,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = self._standard_population(
            basic_env,
            adversarial_curriculum,
            cpu_device,
            minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint[counter] = -1
        before = _population_runtime_snapshot(population)

        with pytest.raises(ValueError, match=counter):
            population.load_checkpoint_state(checkpoint)

        _assert_recursive_state_equal(before, _population_runtime_snapshot(population))

    @pytest.mark.parametrize("missing_key", sorted(POPULATION_CHECKPOINT_KEYS))
    def test_loader_refuses_every_missing_top_level_key(
        self,
        missing_key,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint.pop(missing_key)

        expected_message = "population checkpoint version" if missing_key == "version" else "Population checkpoint key set mismatch"
        with pytest.raises(ValueError, match=expected_message):
            population.load_checkpoint_state(checkpoint)

    def test_loader_refuses_unknown_top_level_key(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["removed_field"] = 1

        with pytest.raises(ValueError, match="Population checkpoint key set mismatch"):
            population.load_checkpoint_state(checkpoint)

    @pytest.mark.parametrize("missing_key", sorted(POPULATION_UNIVERSE_METADATA_KEYS))
    def test_loader_refuses_every_missing_universe_metadata_key(
        self,
        missing_key,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["universe_metadata"].pop(missing_key)

        with pytest.raises(ValueError, match="Population universe_metadata key set mismatch"):
            population.load_checkpoint_state(checkpoint)

    def test_loader_refuses_unknown_universe_metadata_key(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["universe_metadata"]["removed_field"] = 1

        with pytest.raises(ValueError, match="Population universe_metadata key set mismatch"):
            population.load_checkpoint_state(checkpoint)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        (
            pytest.param("meter_names", ("wrong",), "meter names mismatch", id="meter-names"),
            pytest.param("version", "wrong", "bar config version mismatch", id="bar-version"),
        ),
    )
    def test_loader_validates_every_universe_metadata_value(
        self,
        field,
        value,
        message,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["universe_metadata"][field] = value

        with pytest.raises(ValueError, match=message):
            population.load_checkpoint_state(checkpoint)

    @pytest.mark.parametrize("state_key", ("target_network", "replay_buffer", "exploration_state"))
    def test_loader_refuses_null_mandatory_state(
        self,
        state_key,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint[state_key] = None

        with pytest.raises(ValueError, match=f"{state_key} must contain state"):
            population.load_checkpoint_state(checkpoint)

    def test_loader_refuses_scheduler_state_when_current_scheduler_is_absent(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=minimal_brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["scheduler"] = {"last_epoch": 7}

        with pytest.raises(ValueError, match="scheduler nullability mismatch"):
            population.load_checkpoint_state(checkpoint)

    def test_loader_refuses_null_scheduler_when_current_scheduler_exists(
        self,
        basic_env,
        adversarial_curriculum,
        cpu_device,
        minimal_brain_config,
    ) -> None:
        optimizer = minimal_brain_config.optimizer.model_copy(
            update={"schedule": ScheduleConfig(type="step_decay", step_size=10, gamma=0.5)}
        )
        brain_config = minimal_brain_config.model_copy(update={"optimizer": optimizer})
        population = _make_authored_population(
            env=basic_env,
            curriculum=adversarial_curriculum,
            device=cpu_device,
            brain_config=brain_config,
        )
        checkpoint = population.get_checkpoint_state()
        checkpoint["scheduler"] = None

        with pytest.raises(ValueError, match="scheduler nullability mismatch"):
            population.load_checkpoint_state(checkpoint)

    def test_loader_restores_counters_and_exploration_exactly(self, resumed_learning_pair):
        source, target = resumed_learning_pair
        assert target.total_steps == source.total_steps == 3
        assert target.training_step_counter == source.training_step_counter > 0
        assert target.clock_ledger == source.clock_ledger
        _assert_recursive_state_equal(source.exploration.checkpoint_state(), target.exploration.checkpoint_state())


def test_brain_config_none_raises_valueerror(basic_env, adversarial_curriculum, epsilon_greedy_exploration, cpu_device):
    """VectorizedPopulation should reject brain_config=None per WP-C2."""
    import pytest

    from townlet.population.vectorized import VectorizedPopulation

    with pytest.raises(ValueError, match="brain_config is required"):
        VectorizedPopulation(
            env=basic_env,
            curriculum=adversarial_curriculum,
            exploration=epsilon_greedy_exploration,
            agent_ids=["agent_0"],
            device=cpu_device,
            obs_dim=basic_env.observation_dim,
            action_dim=basic_env.action_dim,
            train_frequency=1,
            batch_size=32,
            sequence_length=1,
            max_grad_norm=10.0,
            brain_config=None,  # Should raise ValueError
        )


@pytest.mark.parametrize("missing", [False, True], ids=["null", "absent"])
def test_population_requires_compiled_token_spec(basic_env, adversarial_curriculum, cpu_device, minimal_brain_config, missing):
    if missing:
        del basic_env.token_spec
    else:
        basic_env.token_spec = None
    with pytest.raises(ValueError, match="token_spec is required"):
        _make_authored_population(env=basic_env, curriculum=adversarial_curriculum, device=cpu_device, brain_config=minimal_brain_config)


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
        torch.testing.assert_close(state.rewards, components["extrinsic"] + components["intrinsic"] + components["shaping"])
        torch.testing.assert_close(state.intrinsic_rewards, components["provider_intrinsic_raw"])
        assert components["intrinsic"].item() > 0

    def test_reward_tensor_created_with_components(self, reward_parent):
        (state,) = wait_steps(reward_parent, 1)
        buffer = reward_parent.population.replay_buffer
        assert buffer.retained_transitions == 1
        for name in ("extrinsic", "intrinsic", "shaping"):
            assert getattr(buffer, f"rewards_{name}_present")[0].item()
            torch.testing.assert_close(getattr(buffer, f"rewards_{name}")[:1], state.info["reward_components"][name])

    def test_tensorboard_logging_called_when_components_present(self, reward_parent, tmp_path, monkeypatch):
        from townlet.training.tensorboard_logger import TensorBoardLogger

        metrics = []
        logger = TensorBoardLogger(log_dir=tmp_path / "tb_logs")
        reward_parent.population.tb_logger = logger
        monkeypatch.setattr(logger, "log_custom_metric", lambda name, value, tick: metrics.append((name, value, tick)))
        try:
            (state,) = wait_steps(reward_parent, 1)
        finally:
            logger.close()
        for name in ("extrinsic", "intrinsic", "shaping"):
            value = state.info["reward_components"][name].mean().item()
            assert (f"Rewards/{name.capitalize()}_Mean", value, 0) in metrics

    def test_episode_container_has_component_keys(self, reward_parent):
        episode = reward_parent.population._new_episode_container()
        assert {
            "observations",
            "actions",
            "dones",
            "rewards",
            "rewards_extrinsic",
            "rewards_intrinsic",
            "rewards_shaping",
        } <= episode.keys()
