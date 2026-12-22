"""The single-cell steps of a grid move longer than one cell.

A path follows the straight line of its vector. Along that line, step ``j`` of an axis
that covers ``n`` cells falls due at the fraction ``(2j + 1) / 2n`` of the way, and a
tie goes to the lower axis. With ``diagonals`` the first two axes share their steps:
the longer one moves every time and the shorter one joins in whenever its next cell
falls due. Every step therefore uses a connection the topology has.
"""

import torch

# Stands for an axis that never returns to where it was. It exceeds every accepted move.
NO_PERIOD = 2**62


def step_counts(cells: torch.Tensor, diagonals: bool) -> torch.Tensor:
    """Steps each mover takes to cover ``cells``. The shared square axes are one mover."""
    if not diagonals:
        return cells
    return torch.cat([cells[:, :2].amax(-1, keepdim=True), cells[:, 2:]], dim=-1)


def next_mover(taken: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """The mover whose next step falls due first, the lower one in a tie.

    Counts stay below 2**24, so unequal fractions differ by at least 2**-50 and a
    float64 quotient orders them exactly. A finished mover sorts after the others.
    """
    return ((2 * taken + 1).double() / (2 * steps).double()).argmin(-1, keepdim=True)


def cells_covered(taken: torch.Tensor, cells: torch.Tensor, diagonals: bool) -> torch.Tensor:
    """Cells passed on each axis once every mover has taken its steps."""
    if not diagonals:
        return taken
    square = cells[:, :2]
    longer = square.amax(-1, keepdim=True).clamp_min(1)
    # Nearest cell to the line. The lower axis rounds a half up and the other down.
    halves = 2 * taken[:, :1] * square + longer - taken.new_tensor([0, 1])
    return torch.cat([halves // (2 * longer), taken[:, 1:]], dim=-1)


def distinct_steps(cells: torch.Tensor, steps: torch.Tensor, periods: torch.Tensor) -> torch.Tensor:
    """Steps until the path starts to retrace itself, or all of them if it never does.

    A vector with a common factor repeats one block of steps. Enough blocks bring every
    axis back to its first cell and direction, and nothing after that is new.
    """
    common = cells[:, 0]
    for axis in range(1, cells.shape[1]):
        common = torch.gcd(common, cells[:, axis])
    common = common.clamp_min(1)
    repeats = torch.ones_like(common)
    for axis in range(cells.shape[1]):
        turns = periods[axis] // torch.gcd(cells[:, axis] // common, periods[axis])
        growth = turns // torch.gcd(repeats, turns)
        # Compare before multiplying: the common multiple can exceed int64.
        repeats = torch.where(growth > common // repeats, common, repeats * growth)
    return steps.sum(-1) // common * repeats


def drop_laps(cells: torch.Tensor, periods: torch.Tensor, laps_kept: int) -> torch.Tensor:
    """Shorten a path by whole laps in proportion, so its end and direction stay."""
    laps = cells // periods
    kept = laps * laps_kept // laps.amax(-1, keepdim=True).clamp_min(1)
    return cells - (laps - kept) * periods
