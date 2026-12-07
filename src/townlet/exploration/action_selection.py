"""
Shared action selection utilities for exploration strategies.

This module contains common action selection logic used across multiple
exploration strategies to avoid duplication.
"""

import torch

from townlet.environment.action_mask_builder import NoLegalActionError
from townlet.vfs.random_draws import VFSWorldContext, counter_uniforms

SELECTION_DRAW_DOMAIN = "townlet.learner.action-selection.world-draw.v1"
"""Rollout selection noise: its own versioned domain, disjoint from the simulator's VFS draws."""


def world_selection_draws(*, context: VFSWorldContext, decision_indices: torch.Tensor) -> torch.Tensor:
    """``[worlds, 2]`` selection noise, one row per world whether or not it is live.

    Row ``w`` is a pure function of the run seed, world ``w``'s ID, its episode sequence
    and its own decision index, so no other world's liveness, action or lane position
    can move it, and a resumed run re-derives it from state ENV already checkpoints.
    """
    return counter_uniforms(domain=SELECTION_DRAW_DOMAIN, context=context, counters=decision_indices, draws=2)


def epsilon_greedy_action_selection(
    q_values: torch.Tensor,  # [batch, num_actions]
    epsilons: torch.Tensor,  # [batch] per-agent epsilon values
    action_masks: torch.Tensor | None = None,  # [batch, num_actions] bool
    *,
    draws: torch.Tensor,  # [batch, 2] uniforms in [0, 1): explore, choice
) -> torch.Tensor:
    """
    Select actions using epsilon-greedy strategy with action masking.

    Legacy transport adapter: empty mask rows retain unmasked greedy output.
    This API has no producer eligibility and cannot diagnose live-empty rows.
    Producers with eligibility must use epsilon_greedy_action_selection_eligible.

    The function owns no randomness. Row ``i`` explores when ``draws[i, 0] <
    epsilons[i]`` and then takes the ``floor(draws[i, 1] * legal_count)``-th legal
    action, so a row's action depends on that row's inputs alone and an illegal
    action has exactly zero probability.

    Args:
        q_values: Q-values for each action [batch, num_actions]
        epsilons: Per-agent exploration rates [batch] (0.0 = greedy, 1.0 = random)
        action_masks: Optional validity masks [batch, num_actions] bool (True = valid)
        draws: Per-row uniforms [batch, 2] in [0, 1)

    Returns:
        actions: [batch] selected action indices (long)
    """
    batch_size, num_actions = q_values.shape
    if (
        not isinstance(draws, torch.Tensor)
        or draws.shape != (batch_size, 2)
        or not draws.is_floating_point()
        or draws.device != q_values.device
        or bool(((draws < 0) | (draws >= 1)).any())
    ):
        raise ValueError("selection draws must be [batch, 2] uniforms in [0, 1) on the Q device")

    if action_masks is None:
        legal = torch.ones_like(q_values, dtype=torch.bool)
    else:
        legal = action_masks
    counts = legal.sum(dim=1)
    # Empty legacy rows are transport only: unmasked greedy, never sampled (BUG-23).
    all_invalid = counts == 0
    greedy_actions = torch.argmax(q_values.masked_fill(~legal, float("-inf")), dim=1)
    greedy_actions = torch.where(all_invalid, torch.argmax(q_values, dim=1), greedy_actions)

    # The k-th legal action, k = floor(u * legal_count): exact in float64, and u < 1 keeps k in range.
    rank = (draws[:, 1].to(torch.float64) * counts).floor().to(torch.int64)
    rank = torch.minimum(rank, (counts - 1).clamp(min=0))
    chosen = legal & (legal.cumsum(dim=1) == (rank + 1).unsqueeze(1))
    random_actions = torch.where(all_invalid, greedy_actions, chosen.to(torch.int64).argmax(dim=1))

    # Epsilon mask: True = explore (random), False = exploit (greedy)
    explore_mask = draws[:, 0] < epsilons
    return torch.where(explore_mask, random_actions, greedy_actions)


def epsilon_greedy_action_selection_eligible(
    q_values: torch.Tensor,
    epsilons: torch.Tensor,
    action_masks: torch.Tensor | None,
    *,
    eligible: torch.Tensor,
    draws: torch.Tensor,
) -> torch.Tensor:
    """Select only producer-declared eligible rows, rejecting live-empty legality.

    ``eligible`` is actual active membership, never inferred from mask contents.
    Inactive rows return unmasked greedy indices solely for transport. ``draws`` is
    full width: an eligible row reads its own row whichever other rows are eligible.
    Explicit ``action_masks=None`` permits all actions.
    """
    if not isinstance(eligible, torch.Tensor) or eligible.dtype != torch.bool:
        raise ValueError("eligible must be a bool tensor")
    if eligible.shape != q_values.shape[:1] or eligible.device != q_values.device:
        raise ValueError("eligible shape/device must match q_values rows")
    if action_masks is not None:
        if action_masks.dtype != torch.bool or action_masks.shape != q_values.shape or action_masks.device != q_values.device:
            raise ValueError("action_masks must be bool with q_values shape/device")
        if (eligible & ~action_masks.any(dim=1)).any():
            raise NoLegalActionError("eligible rows have no legal actions")
    if not isinstance(draws, torch.Tensor) or draws.shape != (q_values.shape[0], 2):
        raise ValueError("selection draws must cover every row, eligible or not")
    actions = q_values.argmax(dim=1)
    if eligible.any():
        if action_masks is None:
            masks = None
        else:
            masks = action_masks[eligible]
        actions[eligible] = epsilon_greedy_action_selection(q_values[eligible], epsilons[eligible], masks, draws=draws[eligible])
    return actions
