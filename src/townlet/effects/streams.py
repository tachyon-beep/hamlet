"""Each world's random stream for command pipelines (S1).

A command pipeline (an affordance's, an item's, a custom action's or an effect's) is bound to
one world and draws from that world's stream: the ``sample`` command and every drawing function
in its expressions. The stream belongs to the environment, not to the effect system, so a pack
that declares no effects still draws.

World ``w``'s stream is derived from the run seed, its world ID and its accepted episode
sequence, so a restored run draws exactly what an uninterrupted run would and no world's draws
depend on another's. ``"effects"`` is the derivation's domain tag; it separates these streams
from every other per-world stream derived from the same run seed.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import torch

from townlet.config.world_roster import canonical_bytes, exact_integer, exact_world_ids

if TYPE_CHECKING:
    from townlet.vfs.random_draws import VFSWorldContext


class CommandStreams:
    """One lazily seeded generator per world, re-derived at every episode boundary."""

    def __init__(self, *, world_ids: tuple[str, ...], training_seed: int) -> None:
        self.world_ids = exact_world_ids(world_ids)
        self.run_seed = exact_integer(training_seed, 0, "training seed")
        # Accepted episode sequence per world row; streams are keyed by it, never by a process-local reset count.
        self.episode_seqs: tuple[int, ...] = (0,) * len(self.world_ids)
        self.world_rngs: dict[int, torch.Generator] = {}

    def world_rng(self, world: int, device: torch.device) -> torch.Generator:
        """World ``world``'s stream for this episode."""
        if type(world) is not int or not 0 <= world < len(self.world_ids):
            raise ValueError("a command stream requires a bound world row")
        generator = self.world_rngs.get(world)
        if generator is None:
            digest = hashlib.blake2b(
                canonical_bytes(("effects", self.run_seed, self.episode_seqs[world], self.world_ids[world])), digest_size=8
            ).digest()
            generator = torch.Generator(device=device)
            generator.manual_seed(int.from_bytes(digest, "little") & ((1 << 63) - 1))
            self.world_rngs[world] = generator
        return generator

    def reset(self, world_context: VFSWorldContext) -> None:
        """Bind the incoming episode's sequences; every world's stream restarts on first use."""
        if world_context.training_seed != self.run_seed or world_context.world_ids != self.world_ids:
            raise ValueError("Command stream world binding must match the incoming episode's world context")
        self.episode_seqs = world_context.world_episode_seqs
        self.world_rngs.clear()
