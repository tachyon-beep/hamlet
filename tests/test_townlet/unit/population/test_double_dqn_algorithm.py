"""Check the bootstrap actually used in feedforward and recurrent optimizer updates."""

from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.regressions.fixtures.episode_lanes import step_named_actions
from tests.test_townlet.regressions.test_episode_lane_population import make_lane_population
from townlet.training.q_targets import legal_td_target


def _opposed_action_values(network, action_dim, *, descending):
    """Give the two real networks opposite action preferences at the first update."""
    output = [layer for layer in network.modules() if isinstance(layer, torch.nn.Linear)][-1]
    assert output.out_features == action_dim
    with torch.no_grad():
        values = torch.arange(action_dim, dtype=output.bias.dtype)
        output.weight.zero_()
        output.bias.copy_(values.flip((0,)) if descending else values)


@pytest.mark.parametrize("architecture", ["feedforward", "recurrent"])
@pytest.mark.parametrize("use_double", [False, True], ids=["target-selects", "online-selects"])
def test_optimizer_uses_the_configured_legal_bootstrap(tmp_path, architecture, use_double):
    parent = make_lane_population(
        tmp_path / "pack",
        mode=architecture,
        num_agents=2,
        lifespan=10,
        batch_size=2,
        sequence_length=2,
        rnd_batch_size=16,
        double_dqn=use_double,
    )
    pop = parent.population
    width = parent.env.action_dim
    _opposed_action_values(pop.q_network, width, descending=True)
    _opposed_action_values(pop.target_network, width, descending=False)
    distinct_choices = []
    checked = []

    def check_target(rewards, dones, q_online, q_target, legal, *, gamma, double_dqn):
        assert gamma == pop.learner_config.algorithm.gamma and double_dqn is use_double
        assert (q_online is not None) is use_double
        actual = legal_td_target(rewards, dones, q_online, q_target, legal, gamma=gamma, double_dqn=double_dqn)
        expected = rewards.clone()
        for row in range(len(rewards)):
            if dones[row]:
                continue
            allowed = legal[row].nonzero().flatten()
            assert allowed.numel() > 0
            selector = q_online if use_double else q_target
            chosen = allowed[selector[row, allowed].argmax()]
            expected[row] += gamma * q_target[row, chosen]
            if len(allowed) > 1:
                distinct_choices.append(chosen != allowed[q_target[row, allowed].argmax()] if use_double else chosen != allowed.min())
        torch.testing.assert_close(actual, expected)
        checked.append(len(rewards))
        return actual

    with patch("townlet.training.dqn_learner.legal_td_target", side_effect=check_target):
        for batch in range(3):
            if batch:
                parent.enter(batch)
            for _ in range(4):
                step_named_actions(parent, ("WAIT", "WAIT"))
            parent.complete()
    assert pop.training_step_counter > 0 and sum(checked) >= pop.training_step_counter
    assert any(distinct_choices)
