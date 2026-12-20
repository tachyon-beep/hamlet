"""Integration tests for the compiled reward program in the current config pack."""

import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    controlled_action_schedule,
    observe_environment_steps,
)
from townlet.environment.vectorized_env import VectorizedHamletEnv

LEVEL_NAME = "L0_test"


def _wait_action_id(env: VectorizedHamletEnv) -> int:
    return env.action_space.get_action_by_name("WAIT").id


def _interact_action_id(env: VectorizedHamletEnv) -> int:
    return env.action_space.get_action_by_name("INTERACT").id


def test_reward_program_reward_calculation(compile_universe, test_config_pack_path, cpu_device):
    """Environment should serve the level's compiled reward program from the test pack."""
    universe = compile_universe(test_config_pack_path)
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=tuple(f"dac-{i}" for i in range(4)))

    wait_id = _wait_action_id(env)
    actions = torch.full((4,), wait_id, dtype=torch.long, device=cpu_device)
    rewards = step(actions).rewards

    assert rewards.shape == (4,)
    assert env._reward_calculator._runtime.program is env.level.reward_program
    assert env.level.reward_program == universe.get_level(LEVEL_NAME).reward_program
    assert not hasattr(env, "dac_engine")
    assert not hasattr(env, "reward_strategy")


def test_reward_program_compiles_all_levels(compile_universe, test_config_pack_path, cpu_device):
    """All available curriculum levels in the test pack should compile and run."""
    universe = compile_universe(test_config_pack_path)
    for level in universe.available_levels:
        env, step = start_vector_action_episode(universe, level=level, worlds=tuple(f"dac-{i}" for i in range(2)))
        wait_id = _wait_action_id(env)
        actions = torch.full((2,), wait_id, dtype=torch.long, device=cpu_device)
        rewards = step(actions).rewards
        assert rewards.shape == (2,)
        assert env._reward_calculator._runtime.program is env.level.reward_program
        assert env.level.reward_program == universe.get_level(level).reward_program


def test_intrinsic_rewards_integration(rnd_training_parent):
    """A real RND reward must propagate through the authored DAC on a WAIT step."""
    rig = rnd_training_parent(num_agents=4, feature_dim=128, batch_size=128)
    with controlled_action_schedule(rig.runtime, rig.env, [("WAIT",) * 4]), observe_environment_steps(rig.env) as ticks:
        state = rig.population.step_population(rig.env)
    components = ticks[0].info["reward_components"]
    assert torch.any(components["intrinsic_raw"] != 0.0)
    assert torch.any(components["intrinsic"] != 0.0)
    torch.testing.assert_close(components["provider_intrinsic_raw"], state.intrinsic_rewards)
    torch.testing.assert_close(components["runtime_intrinsic_scale"], torch.ones(4))
    # The model_config drive authors a 0.1 base weight for this level.
    torch.testing.assert_close(components["intrinsic"], (state.intrinsic_rewards * 0.1 * ticks[0].info["intrinsic_weight"]).double())
    torch.testing.assert_close(state.rewards.double(), sum(components[key] for key in ("extrinsic", "intrinsic", "shaping", "composition")))
