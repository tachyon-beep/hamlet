"""Population inference applies the real predecessor mask to eligible Q values."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, copy_authored_config, walk_training_lanes
from tests.test_townlet.regressions.fixtures.replay_config import author_recurrent_pack
from townlet.exploration.action_selection import world_selection_draws


def _build_parent(tmp_path, architecture, destinations):
    worlds = tuple(f"selection-{lane}" for lane in range(len(destinations)))
    config = copy_authored_config(tmp_path / "pack", lifespan=50, num_agents=len(worlds))
    path = config / "brain.yaml"
    brain = yaml.safe_load(path.read_text())
    family = Path(__file__).resolve().parents[4] / "configs/test/bac_remediation" / architecture / "brain.yaml"
    brain["brain"].update(yaml.safe_load(family.read_text())["brain"])
    path.write_text(yaml.safe_dump(brain, sort_keys=False))
    if architecture == "recurrent":
        author_recurrent_pack(config, length=8, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    parent = build_authored_parent(config, worlds)
    parent.enter()
    walk_training_lanes(parent, torch.tensor(destinations, device=parent.env.device))
    return parent


@pytest.fixture(params=("feedforward", "recurrent"))
def selection_parent(tmp_path, request):
    return _build_parent(tmp_path, request.param, [(0, 0), (2, 2)])


def test_greedy_uses_highest_legal_q_per_lane(selection_parent):
    env, pop = selection_parent.env, selection_parent.population
    masks = env.get_action_masks()
    moves = [env.action_ids[name] for name in ("UP", "LEFT", "DOWN", "RIGHT")]
    assert not masks[0, moves[:2]].any() and masks[1, moves].all()
    for _ in range(3):
        actions = pop.select_greedy_actions(env)
        assert actions.shape == (2,)
        values = pop.last_selected_q_values
        expected = values.masked_fill(~masks, -torch.inf).argmax(dim=1)
        assert torch.equal(actions, expected)
        assert masks.gather(1, actions[:, None]).all()


@pytest.mark.parametrize("epsilon", [0.0, 0.5, 1.0])
def test_epsilon_greedy_selection(selection_parent, epsilon):
    env, pop = selection_parent.env, selection_parent.population
    masks = env.get_action_masks()
    expected = []
    actions = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(714)
        ambient = torch.get_rng_state()
        for decision in range(64):
            # Noise is keyed on each world's decision index, not on a stream: the same decision repeats exactly.
            def at_decision(*, context, decision_indices, decision=decision):
                return world_selection_draws(context=context, decision_indices=torch.full_like(decision_indices, decision))

            with patch("townlet.population.vectorized.world_selection_draws", new=at_decision):
                # A recurrent selection advances rollout memory, so the repeat starts from the same memory.
                memory = None if pop.rollout_hidden is None else tuple(t.clone() for t in pop.rollout_hidden)
                actions.append(pop.select_epsilon_greedy_actions(env, epsilon=epsilon))
                advanced = pop.rollout_hidden
                pop.rollout_hidden = memory
                assert torch.equal(actions[-1], pop.select_epsilon_greedy_actions(env, epsilon=epsilon))
                if memory is not None:
                    assert advanced is not None and all(torch.equal(a, b) for a, b in zip(advanced, pop.rollout_hidden))
            expected.append(pop.last_selected_q_values.masked_fill(~masks, -torch.inf).argmax(dim=1))
        assert torch.equal(ambient, torch.get_rng_state())
    selected = torch.stack(actions)
    assert selected.shape == (64, 2)
    assert masks[torch.arange(2), selected].all()
    greedy = selected == torch.stack(expected)
    if epsilon == 0:
        assert greedy.all()
    else:
        assert not greedy.all()
        assert selected[:, 0].unique().numel() > 1
        if epsilon == 0.5:
            assert greedy.any()


def test_single_agent_corner_respects_actual_boundary(tmp_path):
    parent = _build_parent(tmp_path, "feedforward", [(0, 0)])
    action = parent.population.select_greedy_actions(parent.env)
    assert action.shape == (1,)
    assert action.item() not in (parent.env.action_ids["UP"], parent.env.action_ids["LEFT"])
    assert parent.env.get_action_masks()[0, action.item()]
