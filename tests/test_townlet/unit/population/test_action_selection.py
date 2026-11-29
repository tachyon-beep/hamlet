"""Population inference applies the real predecessor mask to eligible Q values."""

from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, copy_authored_config, walk_training_lanes


def _build_parent(tmp_path, architecture, destinations):
    worlds = tuple(f"selection-{lane}" for lane in range(len(destinations)))
    config = copy_authored_config(tmp_path / "pack", lifespan=50, num_agents=len(worlds))
    path = config / "brain.yaml"
    brain = yaml.safe_load(path.read_text())
    family = Path(__file__).resolve().parents[4] / "configs/test/bac_remediation" / architecture / "brain.yaml"
    brain["architecture"] = yaml.safe_load(family.read_text())["architecture"]
    path.write_text(yaml.safe_dump(brain, sort_keys=False))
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
        for _ in range(64):
            actions.append(pop.select_epsilon_greedy_actions(env, epsilon=epsilon))
            expected.append(pop.last_selected_q_values.masked_fill(~masks, -torch.inf).argmax(dim=1))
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
