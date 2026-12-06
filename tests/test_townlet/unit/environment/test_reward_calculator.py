"""Tests for reward calculation delegation."""

import torch

from tests.test_townlet.integration.test_intrinsic_exploration import make_intrinsic_parent, wait_steps
from townlet.vfs.vtc import VTCRewardProgram


def test_reward_calculator_routes_reward_phase_through_vtc_program(tmp_path, monkeypatch):
    parent = make_intrinsic_parent(tmp_path, weight=0.5, horizon=10, feature_dim=4, predictor_batch=4, strategy="none")
    env = parent.env
    apply = VTCRewardProgram.apply
    calls = []

    def observe(program, **kwargs):
        assert program is env.vtc_reward_program
        assert kwargs["reward_backend"] is env.dac_engine
        for key in ("step_counts", "dones"):
            assert kwargs[key] is getattr(env, key)
        normalized = (env.meters - env.meter_bounds_min) / (env.meter_bounds_max - env.meter_bounds_min)
        torch.testing.assert_close(kwargs["meters"], normalized, rtol=0, atol=0)
        assert torch.count_nonzero(kwargs["intrinsic_raw"]) == 0
        if env.enable_temporal_mechanics:
            assert kwargs["reward_context"]["current_hour"].item() == env.time_of_day
        result = apply(program, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(VTCRewardProgram, "apply", observe)
    (state,) = wait_steps(parent, 1)
    ((rewards, weights, components),) = calls
    torch.testing.assert_close(state.rewards, rewards)
    torch.testing.assert_close(env.intrinsic_weights, weights)
    for name in ("extrinsic", "intrinsic", "intrinsic_raw", "shaping"):
        torch.testing.assert_close(env._last_reward_components[name], components[name])
