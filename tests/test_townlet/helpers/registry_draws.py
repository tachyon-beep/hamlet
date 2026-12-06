"""World-identity draws for tests that drive a bare `VariableRegistry`."""

import torch

from townlet.vfs.random_draws import DrawInstant, VFSRandomness, VFSWorldContext
from townlet.vfs.registry import VariableRegistry


def registry_draws(registry: VariableRegistry, *, seed: int = 0, sequence: int = 0, tick: int = 0) -> DrawInstant:
    """The draws an owner would hand `registry` at `tick` of every world's episode `sequence`."""
    worlds = registry.num_worlds
    context = VFSWorldContext(
        training_seed=seed, world_ids=tuple(f"world-{index}" for index in range(worlds)), world_episode_seqs=(sequence,) * worlds
    )
    return VFSRandomness(context=context).instant(tick=tick, device=torch.device(registry.device))
