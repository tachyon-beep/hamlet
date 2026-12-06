"""Shared adaptive RND exploration through the current training boundary."""

import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule, copy_authored_config
from townlet.exploration.adaptive_intrinsic import AdaptiveIntrinsicExploration
from townlet.training.replay_contract import FlatReplayRequest, UniformReplayPolicy


def make_intrinsic_parent(tmp_path, *, weight, horizon, feature_dim, predictor_batch, strategy="adaptive_rnd", epsilon_start=1.0):
    config = copy_authored_config(tmp_path / "pack", lifespan=horizon, num_agents=1)
    training_path = config / "levels/L0_test/learner.yaml"
    data = yaml.safe_load(training_path.read_text())
    learner = data["learner"]
    drive_path = training_path.with_name("drive.yaml")
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"] = declare_intrinsic(
        strategy,
        scope="shared",
        initial_weight=weight,
        feature_dim=feature_dim,
        predictor_batch_size=predictor_batch,
        survival_window=50,
    ).model_dump()
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    learner["behaviour"]["start"] = epsilon_start
    learner["replay"].update(batch_size=predictor_batch, min_size=predictor_batch)
    training_path.write_text(yaml.safe_dump(data, sort_keys=False))
    parent = build_authored_parent(config, ("intrinsic-world",))
    parent.enter()
    return parent


def wait_steps(parent, count):
    with controlled_action_schedule(parent.runtime, parent.env, (("WAIT",),) * count):
        for _ in range(count):
            pop = parent.population
            # The caller owns the step cap: ENV ends a world only on a declared terminal.
            if bool(pop.episode_completed.all()) or int(pop.episode_step_counts.max()) == parent.horizon:
                parent.complete()
                parent.enter(parent.record.accepted.batch_episode + 1)
            yield parent.population.step_population(parent.env)


class TestRNDIntrinsicRewards:
    def test_rnd_computes_novelty_for_observations(self, tmp_path):
        parent = make_intrinsic_parent(tmp_path, weight=1.0, horizon=100, feature_dim=64, predictor_batch=16)
        rewards = torch.stack([step.intrinsic_rewards.clone() for step in wait_steps(parent, 10)])
        assert rewards.shape == (10, 1)
        assert torch.isfinite(rewards).all()
        assert (rewards >= 0).all()
        assert rewards.sum() > 0
        assert rewards.unique().numel() > 1

    def test_intrinsic_rewards_combined_with_extrinsic(self, tmp_path):
        parent = make_intrinsic_parent(tmp_path, weight=0.5, horizon=100, feature_dim=64, predictor_batch=16)
        (state,) = wait_steps(parent, 1)
        components = state.info["reward_components"]
        assert state.rewards.shape == state.intrinsic_rewards.shape == (1,)
        assert state.intrinsic_rewards.item() > 0
        assert torch.equal(state.intrinsic_rewards, components["provider_intrinsic_raw"])
        assert components["runtime_intrinsic_scale"].item() == 0.5
        assert components["intrinsic"].item() > 0
        torch.testing.assert_close(
            state.rewards.double(), sum(components[key] for key in ("extrinsic", "intrinsic", "shaping", "composition"))
        )

    def test_combined_reward_stored_in_replay_buffer(self, tmp_path):
        parent = make_intrinsic_parent(tmp_path, weight=0.5, horizon=100, feature_dim=64, predictor_batch=16)
        rewards = torch.cat([step.rewards.clone() for step in wait_steps(parent, 5)])
        buffer = parent.population.replay_buffer
        assert buffer.retained_transitions == 5
        request = FlatReplayRequest(5, 0, UniformReplayPolicy(type="uniform"))
        batch = buffer.sample_batch(request, lineage=None)
        assert batch.rewards.shape == (5,)
        assert torch.equal(torch.sort(batch.unit_ids).values, torch.arange(5))
        assert torch.equal(batch.rewards, rewards[batch.unit_ids])


class TestAdaptiveAnnealing:
    """Test adaptive annealing of intrinsic weight.

    Verifies intrinsic weight decreases when agent demonstrates consistent
    performance (low variance + high survival).
    """

    def test_intrinsic_weight_decreases_after_consistent_performance(self, cpu_device):
        """Verify intrinsic weight decreases when agent performs consistently well.

        This test validates the critical contract:
        - Weight should decrease when variance < threshold AND survival > 50
        - Weight should use exponential decay (weight *= decay_rate)
        - Weight should respect minimum floor

        Integration point: AdaptiveIntrinsicExploration annealing logic
        """

        # Create adaptive intrinsic exploration with fast annealing for testing
        exploration = AdaptiveIntrinsicExploration(
            cardinality=1,
            obs_dim=8,
            rng=None,
            service_clock_unit="vector_tick",
            embed_dim=64,
            initial_intrinsic_weight=1.0,
            min_intrinsic_weight=0.1,
            variance_threshold=100.0,
            survival_window=20,  # Small window for fast testing
            max_episode_length=200,  # Set so that 40% = 80 (matches test survival times)
            decay_rate=0.9,
            device=cpu_device,
        )

        # Record initial weight
        initial_weight = exploration.get_intrinsic_weight()
        assert abs(initial_weight - 1.0) < 1e-6, "Initial weight should be 1.0"

        # Simulate consistent performance (low variance, high survival)
        # Add 20 episodes with survival times around 80 steps (low variance)
        for i in range(20):
            survival_time = 80.0 + (i % 5)  # 80-84 steps (very low variance)
            exploration.update_on_episode_end(survival_time)

        # Verify weight decreased
        final_weight = exploration.get_intrinsic_weight()
        assert (
            final_weight < initial_weight
        ), f"Weight should decrease after consistent performance: initial={initial_weight}, final={final_weight}"

        # Verify weight followed exponential decay
        # After annealing: weight should be around 0.9 (one decay step)
        # Note: may anneal multiple times if conditions met repeatedly
        assert final_weight <= 0.9, f"Weight should have decayed to at most 0.9, got {final_weight}"

        # Verify weight respects minimum floor
        assert final_weight >= 0.1, f"Weight should not go below minimum (0.1), got {final_weight}"

    def test_annealing_requires_survival_above_50_steps(self, cpu_device):
        """Verify annealing requires mean survival > 50 steps (prevents premature annealing).

        This test validates the critical fix for the "consistent failure" bug:
        - Low variance + LOW survival = "consistently failing" → NO annealing
        - Low variance + HIGH survival = "consistently succeeding" → YES annealing

        Integration point: AdaptiveIntrinsicExploration.update_on_episode_end() annealing decision
        """

        # Create exploration
        exploration = AdaptiveIntrinsicExploration(
            cardinality=1,
            obs_dim=8,
            rng=None,
            service_clock_unit="vector_tick",
            embed_dim=64,
            initial_intrinsic_weight=1.0,
            variance_threshold=100.0,
            survival_window=20,
            max_episode_length=200,  # Set so that 40% = 80 (matches test survival times)
            decay_rate=0.9,
            device=cpu_device,
        )

        # Simulate consistent FAILURE (low variance, low survival)
        # 20 episodes with 10 steps each (very consistent, but poor performance)
        for _ in range(20):
            exploration.update_on_episode_end(10.0)

        # Verify weight did NOT decrease (annealing should not trigger)
        weight = exploration.get_intrinsic_weight()
        assert abs(weight - 1.0) < 1e-6, f"Weight should NOT decrease for consistent failure: expected 1.0, got {weight}"

        # Now simulate consistent SUCCESS (low variance, high survival)
        for i in range(20):
            survival_time = 100.0 + (i % 5)  # 100-104 steps
            exploration.update_on_episode_end(survival_time)

        # Verify weight DID decrease (annealing should trigger)
        weight_after = exploration.get_intrinsic_weight()
        assert weight_after < 1.0, f"Weight should decrease for consistent success: expected < 1.0, got {weight_after}"

    def test_annealing_requires_low_variance(self, cpu_device):
        """Verify annealing requires variance < threshold (prevents annealing during exploration).

        This test validates the critical contract:
        - High variance = agent still exploring → NO annealing
        - Low variance = agent converged → YES annealing (if survival also high)

        Integration point: AdaptiveIntrinsicExploration variance calculation
        """

        # Create exploration with strict variance threshold
        exploration = AdaptiveIntrinsicExploration(
            cardinality=1,
            obs_dim=8,
            rng=None,
            service_clock_unit="vector_tick",
            embed_dim=64,
            initial_intrinsic_weight=1.0,
            variance_threshold=50.0,  # Lower threshold for stricter test
            survival_window=20,
            max_episode_length=200,  # Set so that 40% = 80 (matches test survival times)
            decay_rate=0.9,
            device=cpu_device,
        )

        # Simulate HIGH variance (agent still learning, erratic performance)
        # Survival times: 10, 60, 20, 80, 30, 90, ... (high variance)
        for i in range(20):
            survival_time = 10.0 + (i % 2) * 70.0  # Alternates 10, 80, 10, 80...
            exploration.update_on_episode_end(survival_time)

        # Verify weight did NOT decrease (high variance prevents annealing)
        weight_high_variance = exploration.get_intrinsic_weight()
        assert (
            abs(weight_high_variance - 1.0) < 1e-6
        ), f"Weight should NOT decrease with high variance: expected 1.0, got {weight_high_variance}"

        # Now simulate LOW variance (agent converged)
        # Add 20 more episodes with tight variance around 100
        for i in range(20):
            survival_time = 100.0 + (i % 3)  # 100, 101, 102 (low variance)
            exploration.update_on_episode_end(survival_time)

        # Verify weight DID decrease (low variance + high survival triggers annealing)
        weight_low_variance = exploration.get_intrinsic_weight()
        assert (
            weight_low_variance < 1.0
        ), f"Weight should decrease with low variance + high survival: expected < 1.0, got {weight_low_variance}"
