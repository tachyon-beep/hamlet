"""Integration tests for the live reward component ledger."""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.regressions.fixtures.episode_lanes import observe_environment_steps


class TestRewardComponentFlow:
    """Verify components reach environment telemetry."""

    @pytest.fixture
    def training_step(self, rnd_training_parent):
        rig = rnd_training_parent(num_agents=2, feature_dim=64, batch_size=32)
        before = rig.population.current_obs.clone()
        with observe_environment_steps(rig.env) as ticks:
            rig.population.step_population(rig.env)
        (tick,) = ticks
        return before, tick, rig.population.current_obs.clone()

    def test_dac_returns_components(self, training_step):
        """The compiled reward program's components reach the info dict."""
        _, tick, _ = training_step
        info = tick.info

        # Verify components in info dict
        assert "reward_components" in info, "info dict should contain reward_components"
        components = info["reward_components"]
        contributors = ("extrinsic", "intrinsic", "shaping", "composition")
        assert all(components[name].shape == (2,) and components[name].dtype == torch.float64 for name in contributors)
        torch.testing.assert_close(tick.rewards.double(), sum(components[name] for name in contributors))

    def test_components_in_info_dict(self, training_step):
        """step() returns components and intrinsic_weight in info dict."""
        _, tick, _ = training_step
        info = tick.info

        assert "reward_components" in info, "info should have reward_components"
        assert "intrinsic_weight" in info, "info should have intrinsic_weight"

        # Verify intrinsic_weight is a tensor
        assert isinstance(info["intrinsic_weight"], torch.Tensor), "intrinsic_weight should be tensor"
        assert info["intrinsic_weight"].shape == (2,), "intrinsic_weight should match num_agents"

    def test_intrinsic_raw_in_components(self, rnd_training_parent):
        """The compiled reward program exposes raw novelty for every live lane."""
        rig = rnd_training_parent(num_agents=2, feature_dim=64, batch_size=32)
        with observe_environment_steps(rig.env) as ticks:
            rig.population.step_population(rig.env)
        raw = ticks[0].info["reward_components"]["intrinsic_raw"]
        assert raw.shape == (2,) and torch.isfinite(raw).all() and (raw > 0).any()
