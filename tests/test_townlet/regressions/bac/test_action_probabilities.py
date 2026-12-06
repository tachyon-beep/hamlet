"""Inspect selection mass and the producer-owned eligibility boundary.

Selection owns no randomness: each row maps its own two uniforms to an action,
so the mass of every action is read off the draw grid exactly.
"""

import pytest
import torch

from townlet.exploration import action_selection as selection
from townlet.vfs.random_draws import VFSWorldContext

GRID = torch.arange(64, dtype=torch.float32) / 64


def _grid(rows: int) -> torch.Tensor:
    """Every (explore, choice) pair of the grid for each of ``rows`` rows: [cells, rows, 2]."""
    pairs = torch.cartesian_prod(GRID, GRID)
    return pairs[:, None, :].expand(-1, rows, -1)


@pytest.mark.parametrize("strict", [False, True])
def test_disabled_mass_exact_zero(strict):
    q = torch.tensor([[100.0, 1.0]])
    masks = torch.tensor([[False, True]])
    before = torch.get_rng_state()
    for epsilon in (1.0, 0.5, 0.0):
        for draws in _grid(1):
            if strict:
                actions = selection.epsilon_greedy_action_selection_eligible(
                    q, torch.tensor([epsilon]), masks, eligible=torch.tensor([True]), draws=draws
                )
            else:
                actions = selection.epsilon_greedy_action_selection(q, torch.tensor([epsilon]), masks, draws=draws)
            assert actions.tolist() == [1]
    assert torch.equal(torch.get_rng_state(), before)


def test_live_empty_mask_diagnoses():
    for epsilon in (0.0, 1.0):
        with pytest.raises(ValueError, match="eligible.*no legal actions"):
            selection.epsilon_greedy_action_selection_eligible(
                torch.tensor([[100.0, 1.0]]),
                torch.tensor([epsilon]),
                torch.zeros(1, 2, dtype=torch.bool),
                eligible=torch.tensor([True]),
                draws=torch.zeros(1, 2),
            )


@pytest.mark.parametrize("strict", [False, True])
def test_mixed_epsilons_dead_transport_and_exact_mass(strict):
    q = torch.tensor([[100.0, 1.0, 2.0], [3.0, 100.0, 2.0], [100.0, 1.0, 2.0], [1.0, 2.0, 100.0]])
    masks = torch.tensor([[False, True, True], [True, False, True], [False, True, True], [False, False, False]])
    eps = torch.tensor([0.0, 0.5, 1.0, 1.0])
    counts = torch.zeros(4, 3, dtype=torch.int64)
    grid = _grid(4)
    for draws in grid:
        if strict:
            actions = selection.epsilon_greedy_action_selection_eligible(
                q, eps, masks, eligible=torch.tensor([True, True, True, False]), draws=draws
            )
        else:
            actions = selection.epsilon_greedy_action_selection(q, eps, masks, draws=draws)
        counts[torch.arange(4), actions] += 1
    cells = len(grid)
    # Greedy row; half-explore row (greedy 0, uniform over {0, 2}); uniform over the two legal; dead transport.
    assert counts.tolist() == [[0, 0, cells], [3 * cells // 4, 0, cells // 4], [0, cells // 2, cells // 2], [0, 0, cells]]


@pytest.mark.parametrize("unmasked", [False, True])
def test_explicit_inactive_rows_ignore_their_draws(unmasked):
    q = torch.tensor([[1.0, 5.0]])
    masks = None if unmasked else torch.ones(1, 2, dtype=torch.bool)
    for draws in _grid(1):
        actions = selection.epsilon_greedy_action_selection_eligible(q, torch.ones(1), masks, eligible=torch.tensor([False]), draws=draws)
        assert actions.tolist() == [1]


def test_a_row_is_selected_from_its_own_draw_whichever_rows_are_eligible():
    q = torch.zeros(3, 5)
    masks = torch.tensor([[True] * 5, [True, False, True, False, True], [False, True, True, True, False]])
    context = VFSWorldContext(training_seed=7, world_ids=("a", "b", "c"), world_episode_seqs=(0, 3, 1))
    for tick in range(32):
        draws = selection.world_selection_draws(context=context, decision_indices=torch.full((3,), tick))
        every = selection.epsilon_greedy_action_selection_eligible(
            q, torch.ones(3), masks, eligible=torch.ones(3, dtype=torch.bool), draws=draws
        )
        without_first = selection.epsilon_greedy_action_selection_eligible(
            q, torch.ones(3), masks, eligible=torch.tensor([False, True, True]), draws=draws
        )
        assert torch.equal(every[1:], without_first[1:])
        assert masks.gather(1, every[:, None]).all()


def test_world_draws_are_a_function_of_that_world_identity_and_decision_alone():
    left = VFSWorldContext(training_seed=7, world_ids=("a", "b", "c"), world_episode_seqs=(0, 3, 1))
    # World "b" in another lane, beside other worlds at other decision indices.
    right = VFSWorldContext(training_seed=7, world_ids=("b", "z"), world_episode_seqs=(3, 9))
    first = selection.world_selection_draws(context=left, decision_indices=torch.tensor([4, 5, 6]))
    second = selection.world_selection_draws(context=right, decision_indices=torch.tensor([5, 0]))
    assert first.shape == (3, 2) and first.dtype == torch.float32
    assert bool(((first >= 0) & (first < 1)).all())
    assert torch.equal(first[1], second[0])
    moved = selection.world_selection_draws(context=left, decision_indices=torch.tensor([4, 6, 6]))
    assert torch.equal(moved[[0, 2]], first[[0, 2]]) and not torch.equal(moved[1], first[1])
    reseeded = VFSWorldContext(training_seed=8, world_ids=left.world_ids, world_episode_seqs=left.world_episode_seqs)
    assert not torch.equal(selection.world_selection_draws(context=reseeded, decision_indices=torch.tensor([4, 5, 6])), first)


def test_explicit_unmasked_selection():
    q = torch.tensor([[1.0, 5.0], [5.0, 1.0]])
    actions = selection.epsilon_greedy_action_selection_eligible(
        q, torch.zeros(2), None, eligible=torch.ones(2, dtype=torch.bool), draws=torch.zeros(2, 2)
    )
    assert actions.tolist() == [1, 0]


@pytest.mark.parametrize("eligible", [torch.tensor([1]), torch.tensor([[True]]), torch.tensor([True, False])])
def test_eligibility_shape_and_dtype(eligible):
    with pytest.raises(ValueError, match="eligible"):
        selection.epsilon_greedy_action_selection_eligible(
            torch.ones(1, 2), torch.ones(1), None, eligible=eligible, draws=torch.zeros(1, 2)
        )
