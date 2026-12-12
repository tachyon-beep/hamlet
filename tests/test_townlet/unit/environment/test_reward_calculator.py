"""Tests for reward calculation delegation."""

import torch

from tests.test_townlet.helpers.meter_variables import meter_columns
from tests.test_townlet.integration.test_intrinsic_exploration import make_intrinsic_parent, wait_steps
from townlet.universe.compilers.rewards import RewardRuntime


def test_reward_calculator_routes_reward_phase_through_the_compiled_program(tmp_path, monkeypatch):
    parent = make_intrinsic_parent(tmp_path, weight=0.5, horizon=10, feature_dim=4, predictor_batch=4, strategy="none")
    env = parent.env
    apply = RewardRuntime.apply
    calls = []

    def observe(runtime, context, **kwargs):
        assert runtime is env._reward_calculator._runtime
        assert runtime.program is env.level.reward_program
        assert kwargs["winner"] is env._terminal_winner
        # Every world enters the episode's first step live.
        assert kwargs["active"].tolist() == [True] * env.num_agents
        # The program reads the env's raw meter columns; normalisation is the program's own.
        meters = [symbol for symbol in runtime.program.reads if symbol.name in meter_columns(env)]
        assert meters
        for symbol in meters:
            assert torch.equal(
                context.reads[symbol.spelling][1], env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns[symbol.name]]
            )
        assert torch.count_nonzero(kwargs["intrinsic_raw"]) == 0
        result = apply(runtime, context, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(RewardRuntime, "apply", observe)
    (state,) = wait_steps(parent, 1)
    (step,) = calls
    torch.testing.assert_close(state.rewards, step.delivered)
    torch.testing.assert_close(env.intrinsic_weights, step.intrinsic_weight)
    for name in ("extrinsic", "intrinsic", "intrinsic_raw", "shaping"):
        torch.testing.assert_close(env._last_reward_components[name], step.components[name])
