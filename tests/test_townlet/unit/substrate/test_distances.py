"""Exercise substrate-based distance checks through a physical interaction."""

from unittest.mock import patch

import torch

from tests.test_townlet.helpers.manual_episode import start_manual_episode, walk_to_affordances


def test_interaction_uses_substrate_distance(basic_env):
    env = basic_env
    _, step = start_manual_episode(env)
    walk_to_affordances(env, step, ("SLEEP",))
    with patch.object(env.substrate, "is_on_position", wraps=env.substrate.is_on_position) as distance_check:
        result = step(torch.tensor([env.action_ids["INTERACT"]], device=env.device))

    assert distance_check.called
    assert result.info["successful_interactions"] == {0: "SLEEP"}
