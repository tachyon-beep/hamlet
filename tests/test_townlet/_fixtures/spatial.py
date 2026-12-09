"""The spatial inputs a command-running component is built with, for tests that run no position function."""

from typing import Any

import torch

from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.world.affordance_layout import AffordanceLayout


def no_position_reads(num_worlds: int) -> dict[str, Any]:
    """Agents at the origin of an 8x8 grid with no affordance laid out.

    A position function evaluated against these raises naming the affordance it asked for,
    so a test that needs real geometry cannot pass on these by accident.
    """
    positions = torch.zeros((num_worlds, 2), dtype=torch.long)
    layout = AffordanceLayout(torch.zeros((num_worlds, 0, 2), dtype=torch.long), {})
    return {
        "agent_positions": lambda: positions,
        "affordance_layout": lambda: layout,
        "substrate": Grid2DSubstrate(8, 8, ("clamp", "clamp"), "manhattan", "square", False, blocked=()),
    }
