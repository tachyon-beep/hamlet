"""World-owned command randomness for interactions and effects.

Keep one scratch generator per drawing world. Reseed it for each executed operand.
Only ordered calls within that operand share a cursor. Ordinals distinguish repeated
executions of the same site on the same subject during one tick.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from townlet.config.world_roster import canonical_bytes, exact_integer, exact_world_ids

if TYPE_CHECKING:
    from townlet.vfs.random_draws import VFSWorldContext

COMMAND_DRAW_DOMAIN = "townlet.simulator.command-draw.v2"


@dataclass
class CommandCursors:
    tick: int
    counts: Counter[tuple[str, tuple[object, ...]]]

    def copy(self) -> CommandCursors:
        return CommandCursors(self.tick, self.counts.copy())


class CommandStreams:
    """An episode binding and the current tick's invocation counts for each world."""

    def __init__(self, *, world_ids: tuple[str, ...], training_seed: int) -> None:
        self.world_ids = exact_world_ids(world_ids)
        self.run_seed = exact_integer(training_seed, 0, "training seed")
        # Accepted episode sequence per world row; streams are keyed by it, never by a process-local reset count.
        self.episode_seqs: tuple[int, ...] = (0,) * len(self.world_ids)
        self.world_rngs: dict[int, torch.Generator] = {}
        self.cursors: dict[int, CommandCursors] = {}

    def _seed(self, world: int, event: tuple[object, ...]) -> int:
        key = (COMMAND_DRAW_DOMAIN, self.run_seed, self.world_ids[world], self.episode_seqs[world], event)
        return int.from_bytes(hashlib.blake2b(canonical_bytes(key), digest_size=8).digest(), "little")

    def world_rng(self, world: int, device: torch.device) -> torch.Generator:
        """Get the world's scratch generator without advancing any invocation."""
        if type(world) is not int or not 0 <= world < len(self.world_ids):
            raise ValueError("a command stream requires a bound world row")
        generator = self.world_rngs.get(world)
        if generator is None:
            generator = torch.Generator(device=device).manual_seed(self._seed(world, ()))
            self.world_rngs[world] = generator
        return generator

    def next_ordinal(self, world: int, tick: int, site: str, subject: tuple[object, ...]) -> int:
        """Allocate one occurrence, bounded by this tick's work in this world."""
        if type(world) is not int or not 0 <= world < len(self.world_ids):
            raise ValueError("a command stream requires a bound world row")
        cursor = self.cursors.get(world)
        if cursor is None or cursor.tick != tick:
            cursor = self.cursors[world] = CommandCursors(tick, Counter())
        key = (site, subject)
        ordinal = cursor.counts[key]
        cursor.counts[key] += 1
        return ordinal

    def draw(self, world: int, device: torch.device, *, tick: int, site: str, subject: tuple[object, ...]) -> torch.Generator:
        """Use immediately, before another operand is evaluated in this world."""
        generator = self.world_rng(world, device)
        ordinal = self.next_ordinal(world, tick, site, subject)
        return generator.manual_seed(self._seed(world, (tick, site, subject, ordinal)))

    def withdraw(self, world: int, *, site: str, subject: tuple[object, ...]) -> None:
        """Give back the latest ordinal of a draw whose command failed and stored nothing."""
        counts = self.cursors[world].counts
        key = (site, subject)
        counts[key] -= 1
        if not counts[key]:
            del counts[key]

    def reset(self, world_context: VFSWorldContext) -> None:
        """Bind the incoming episode's sequences; every world's stream restarts on first use."""
        if world_context.training_seed != self.run_seed or world_context.world_ids != self.world_ids:
            raise ValueError("Command stream world binding must match the incoming episode's world context")
        self.episode_seqs = world_context.world_episode_seqs
        self.world_rngs.clear()
        self.cursors.clear()
