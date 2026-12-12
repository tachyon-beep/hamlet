"""Exercise Grid2D and Aspatial through actual episode transitions."""

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_manual_episode, walk_to_affordances
from tests.test_townlet.regressions.fixtures.episode_lanes import controlled_action_schedule
from tests.test_townlet.regressions.fixtures.training_parent import make_configured_parent


@pytest.mark.parametrize("substrate_fixture", ["grid2d_8x8_env", "aspatial_env"])
@pytest.mark.parametrize(("episode_count", "horizon"), [(2, 5), (3, 10)])
def test_episode_reset_and_observation_dimensions(substrate_fixture, request, episode_count, horizon):
    env = request.getfixturevalue(substrate_fixture)
    compiled = env.universe
    level = compiled.get_level(env.level_name)
    learner = level.learner
    loop = learner.update
    worlds = tuple(f"substrate-{i}" for i in range(level.run.identity.worlds))
    parent = make_configured_parent(
        compiled,
        worlds,
        compiled.exploration_policy_for_level(level.level_name),
        train_frequency=loop.train_frequency,
        batch_size=learner.replay.batch_size,
        sequence_length=1,
        max_grad_norm=loop.max_grad_norm,
        max_episodes=episode_count,
        horizon=horizon,
        min_transitions=learner.replay.min_size,
        level_name=level.level_name,
    )
    env = parent.env
    shape = (env.num_agents, env.observation_dim)
    for batch in range(episode_count):
        parent.enter(batch)
        assert parent.record.observation.shape == shape
        assert parent.record.accepted.batch_episode == batch
        with controlled_action_schedule(parent.runtime, env, (("WAIT",) * env.num_agents,) * horizon):
            for _ in range(horizon):
                parent.population.step_population(env)
                assert parent.population.current_obs.shape == shape
        assert len(parent.complete()) == len(worlds)


@pytest.mark.parametrize("substrate_fixture", ["grid2d_8x8_env", "aspatial_env"])
def test_affordance_interaction_multi_substrate(substrate_fixture, request):
    env = request.getfixturevalue(substrate_fixture)
    _, step = start_manual_episode(env)
    if env.substrate.position_dim:
        walk_to_affordances(env, step, ("SLEEP",))
    interact = env.action_ids["INTERACT"]
    assert env.get_action_masks()[0, interact]
    result = step(torch.tensor([interact], dtype=torch.long, device=env.device))
    assert result.observations.shape == (env.num_agents, env.observation_dim)


@pytest.mark.parametrize(("fixture", "dimension"), [("grid2d_8x8_env", 2), ("aspatial_env", 0)])
def test_substrate_position_tensor_shape(fixture, dimension, request):
    env = request.getfixturevalue(fixture)
    start_manual_episode(env)
    assert env.positions.shape == (env.num_agents, dimension)
