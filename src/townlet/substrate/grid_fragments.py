"""Connected components of the visible subgraph of sparse grid walls."""

from typing import Literal

import torch

from townlet.config.arena_config import Boundary, GridCell, wall_neighbors


def reduce_cells(dest: torch.Tensor, slots: torch.Tensor, values: torch.Tensor, operation: Literal["amin", "amax", "sum"]) -> torch.Tensor:
    """Reduce integer coordinates, IDs or cell counts. The order of CUDA atomics cannot change them."""
    if dest.dtype != torch.long or slots.dtype != torch.long or values.dtype != torch.long:
        raise TypeError("Grid reductions require integer (int64) cells, slots and output")
    return dest.scatter_reduce_(1, slots, values, operation)


class VisibleFragments:
    """Compile orthogonal edges once. Reduce visible edges per observer on device.

    Each Borůvka round joins every non-isolated component to a neighbour by
    its lowest numbered edge. Edge numbers are unique, so the only directed
    cycles are mutual pairs. Breaking each pair then doubling pointers finds
    every new root. Each round at least halves the number still needing a join.
    No convergence test, world loop, dense adjacency matrix or host readback.
    """

    def __init__(self, cells: tuple[GridCell, ...], sizes: tuple[int, ...], boundaries: tuple[Boundary, ...], device: torch.device) -> None:
        indices = {cell: i for i, cell in enumerate(cells)}
        edges = [
            (i, indices[neighbor])
            for i, cell in enumerate(cells)
            for neighbor in sorted(set(wall_neighbors(cell, sizes, boundaries)))
            if cell < neighbor and neighbor in indices
        ]
        self._ids = torch.arange(len(cells), device=device)
        self._edges = torch.arange(len(edges), device=device)
        self._left = torch.tensor([i for i, _ in edges], device=device, dtype=torch.long)
        self._right = torch.tensor([j for _, j in edges], device=device, dtype=torch.long)
        self._rounds = min(len(edges), len(cells) - 1).bit_length()

    def slots(self, visible: torch.Tensor) -> torch.Tensor:
        """Map each visible cell to its component's rank by first visible cell."""
        roots = self._ids.expand_as(visible)
        sentinel = self._edges.numel()
        if sentinel:
            both = visible.index_select(1, self._left) & visible.index_select(1, self._right)
            for _ in range(self._rounds):
                left = roots.index_select(1, self._left)
                right = roots.index_select(1, self._right)
                candidates = torch.where(both & (left != right), self._edges, sentinel)
                first = torch.full_like(roots, sentinel)
                reduce_cells(first, left, candidates, "amin")
                reduce_cells(first, right, candidates, "amin")
                edge = first.clamp_max(sentinel - 1)
                a, b = left.gather(1, edge), right.gather(1, edge)
                target = torch.where(first == sentinel, roots, torch.where(a == roots, b, a))
                paired = target.gather(1, target) == self._ids
                roots = torch.where(paired, torch.minimum(target, roots), target)
                for _ in range(self._rounds):
                    roots = roots.gather(1, roots)
            first_cell = self._ids.expand_as(visible).clone()
            reduce_cells(first_cell, roots, self._ids.expand_as(visible), "amin")
            roots = first_cell.gather(1, roots)
        ordinals = (visible & (roots == self._ids)).cumsum(1) - 1
        return torch.where(visible, ordinals.gather(1, roots), 0)
