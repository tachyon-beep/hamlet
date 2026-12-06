"""Integration tests for DACEngine in the current v2.1 config pack."""

import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances, walk_to_positions
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    controlled_action_schedule,
    observe_environment_steps,
    start_pack_parent,
    step_named_actions,
    walk_training_lanes,
)
from townlet.environment.vectorized_env import VectorizedHamletEnv

LEVEL_NAME = "L0_test"


def _wait_action_id(env: VectorizedHamletEnv) -> int:
    return env.action_space.get_action_by_name("WAIT").id


def _interact_action_id(env: VectorizedHamletEnv) -> int:
    return env.action_space.get_action_by_name("INTERACT").id


def test_dac_engine_reward_calculation(compile_universe, test_config_pack_path, cpu_device):
    """Environment should wire DACEngine rewards using the v2.1 pack."""
    universe = compile_universe(test_config_pack_path)
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=tuple(f"dac-{i}" for i in range(4)))

    wait_id = _wait_action_id(env)
    actions = torch.full((4,), wait_id, dtype=torch.long, device=cpu_device)
    rewards = step(actions).rewards

    assert rewards.shape == (4,)
    assert hasattr(env, "dac_engine") and env.dac_engine is not None
    assert not hasattr(env, "reward_strategy")


def test_dac_engine_compiles_all_levels(compile_universe, test_config_pack_path, cpu_device):
    """All available curriculum levels in the test pack should compile and run."""
    universe = compile_universe(test_config_pack_path)
    for level in universe.available_levels:
        env, step = start_vector_action_episode(universe, level=level, worlds=tuple(f"dac-{i}" for i in range(2)))
        wait_id = _wait_action_id(env)
        actions = torch.full((2,), wait_id, dtype=torch.long, device=cpu_device)
        rewards = step(actions).rewards
        assert rewards.shape == (2,)
        assert hasattr(env, "dac_engine")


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


def test_affordance_history_tracking_last_action(compile_universe, test_config_pack_path, cpu_device):
    """_get_last_action_affordances should reflect last interact per agent."""
    universe = compile_universe(test_config_pack_path)
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=tuple(f"dac-{i}" for i in range(2)))

    interact_id = _interact_action_id(env)
    wait_id = _wait_action_id(env)

    sleep_pos = env.affordance_layout.get("SLEEP")
    assert sleep_pos is not None, "SLEEP affordance must exist in L0_test"
    targets = env.positions.clone()
    targets[0] = sleep_pos[0]
    walk_to_positions(env, step, targets)

    actions = torch.tensor([interact_id, wait_id], device=cpu_device)
    step(actions)

    last_affordances = env._get_last_action_affordances()
    assert last_affordances[0] == "SLEEP"
    assert last_affordances[1] is None


def test_affordance_history_tracking_streaks(compile_universe, test_config_pack_path, cpu_device):
    """Streak counters should increment on consecutive interactions with the same affordance."""
    universe = compile_universe(test_config_pack_path)
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=tuple(f"dac-{i}" for i in range(1)))

    interact_id = _interact_action_id(env)
    sleep_pos = env.affordance_layout.get("SLEEP")
    assert sleep_pos is not None
    targets = env.positions.clone()
    targets[0] = sleep_pos[0]
    walk_to_positions(env, step, targets)

    actions = torch.tensor([interact_id], device=cpu_device)
    step(actions)
    streaks = env._get_affordance_streaks()
    assert "SLEEP" in streaks
    assert streaks["SLEEP"][0] == 1

    step(actions)
    streaks = env._get_affordance_streaks()
    assert streaks["SLEEP"][0] == 2


def test_affordance_history_tracking_unique_count(compile_universe, test_config_pack_path, cpu_device):
    """Unique affordance counts should reflect distinct affordances used per agent."""
    universe = compile_universe(test_config_pack_path)
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=tuple(f"dac-{i}" for i in range(2)))

    interact_id = _interact_action_id(env)
    walk_to_affordances(env, step, ("SLEEP", "WORK"))
    actions = torch.tensor([interact_id, interact_id], device=cpu_device)
    step(actions)

    unique_counts = env._get_unique_affordances_used()
    assert unique_counts.shape[0] == 2
    assert unique_counts.tolist() == [1, 1]


def test_affordance_history_tracking_reset(tmp_path, test_config_pack_path):
    parent = start_pack_parent(test_config_pack_path, tmp_path / "history", LEVEL_NAME, ("sleep-history",))
    env = parent.env
    walk_training_lanes(parent, env.affordance_layout["SLEEP"].reshape(1, 2))
    step_named_actions(parent, ("INTERACT",))
    assert env._get_unique_affordances_used().tolist() == [1]
    parent.complete()
    parent.enter(batch=1)
    assert all(a is None for a in env._get_last_action_affordances())
    streaks = env._get_affordance_streaks()
    assert streaks.keys() == env.affordance_slots.keys()
    for counts in streaks.values():
        assert counts.shape == (env.num_agents,)
        assert torch.count_nonzero(counts).item() == 0
    assert torch.all(env._get_unique_affordances_used() == 0)


def test_timing_bonus_receives_time_of_day(compile_universe, test_config_pack_path, cpu_device):
    """DACEngine should receive time_of_day even when stepping with WAIT."""
    universe = compile_universe(test_config_pack_path)
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=tuple(f"dac-{i}" for i in range(2)))

    wait_id = _wait_action_id(env)
    step(torch.tensor([wait_id, wait_id], device=cpu_device))

    assert env.time_of_day is not None
