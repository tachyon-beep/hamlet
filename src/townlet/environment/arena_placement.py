"""Counter-based arena sampling, independent of batch size and lane order."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from random import Random

import torch

from townlet.config.arena_config import SPARSE_GRID_DOMAIN, ContinuousArena, FixedPlacement, GridArena, GridCell, RandomSpawn
from townlet.substrate.grid_sampling import draw_ordered, placement_regions
from townlet.vfs.random_draws import VFSWorldContext, counter_uniforms

_EPISODE_DOMAIN = "townlet.env.episode-placement.v1"
_WORLD_DOMAIN = "townlet.env.world-placement.v1"


def _uniforms(context: VFSWorldContext, *, draws: int, device: torch.device, world_lifetime: bool, counter: int) -> torch.Tensor:
    """``counter`` separates streams that share a domain within one reset, so no draw reuses another's uniforms."""
    domain = _EPISODE_DOMAIN
    if world_lifetime:
        domain = _WORLD_DOMAIN
        context = replace(context, world_episode_seqs=(0,) * len(context.world_ids))
    counters = torch.full((len(context.world_ids),), counter, device=device, dtype=torch.int64)
    return counter_uniforms(domain=domain, context=context, counters=counters, draws=draws)


def _rank_cells(context: VFSWorldContext, *, capacity: int, device: torch.device, world_lifetime: bool) -> torch.Tensor:
    # Stable ties use the flat cell index, independent of world count and backend.
    return _uniforms(context, draws=capacity, device=device, world_lifetime=world_lifetime, counter=0).argsort(dim=1, stable=True)


def _flat_cells(cells: tuple[GridCell, ...], strides: torch.Tensor) -> torch.Tensor:
    return (torch.tensor(cells, device=strides.device, dtype=torch.long).reshape(-1, strides.numel()) * strides).sum(dim=1)


def _take_ranked_cells(
    arena: GridArena,
    ranked: torch.Tensor,
    zones: list[str | None],
    occupied: torch.Tensor,
    strides: torch.Tensor,
) -> torch.Tensor:
    """Select in slot order and reserve each cell before selecting the next."""
    if not zones:
        return ranked[:, :0]
    if all(zone is None for zone in zones) and occupied.shape[1] == 0:
        return ranked[:, : len(zones)]
    available = torch.ones_like(ranked, dtype=torch.bool)
    available.scatter_(1, occupied.expand(ranked.shape[0], -1), False)
    free = available.gather(1, ranked)
    selected = []
    zone_masks: dict[str, torch.Tensor] = {}
    for zone in zones:
        candidates = free
        if zone is not None:
            if zone not in zone_masks:
                zone_mask = torch.zeros(ranked.shape[1], device=ranked.device, dtype=torch.bool)
                zone_mask[_flat_cells(tuple(arena.zone_cells(zone)), strides)] = True
                zone_masks[zone] = zone_mask
            candidates = free & zone_masks[zone][ranked]
        # Compile-time capacity ensures at least one candidate in every row.
        first = candidates.to(torch.uint8).argmax(dim=1, keepdim=True)
        selected.append(ranked.gather(1, first))
        free.scatter_(1, first, False)
    return torch.cat(selected, dim=1)


def _spawn_without_reservation(arena: GridArena, zone: str | None, uniforms: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    if zone is None and not arena.blocked:
        return (uniforms.double() * sizes).to(torch.long)
    cells = sorted(arena.zone_cells(zone))
    limits = [(min(axis), max(axis)) for axis in zip(*cells, strict=True)]
    extent = [high - low + 1 for low, high in limits]
    # A full rectangle uses the per-axis mapping, independent of whether the
    # cells came from a box or a map. A sparse set uses its canonical cell order.
    if math.prod(extent) == len(cells):
        low = sizes.new_tensor([lo for lo, _ in limits])
        return low + (uniforms.double() * sizes.new_tensor(extent)).to(torch.long)
    return sizes.new_tensor(cells)[(uniforms[:, 0].double() * len(cells)).to(torch.long)]


def _order(seed: int, world: str, site: str, sequence: int) -> Random:
    # Variable length integer draws cannot advance another draw site or world.
    return Random(json.dumps([SPARSE_GRID_DOMAIN, seed, world, site, sequence], separators=(",", ":")))


def _draw_sparse(
    arena: GridArena,
    context: VFSWorldContext,
    zones: list[str | None],
    fixed_cells: tuple[GridCell, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    spawn = arena.spawn
    lifetime = arena.placement.resample == "never"
    avoid = isinstance(spawn, RandomSpawn) and spawn.avoid_affordances
    together = avoid and not lifetime
    shared = list(zones)
    if isinstance(spawn, RandomSpawn) and together:
        shared.append(spawn.zone)
    if isinstance(spawn, RandomSpawn) and not together:
        spawn_regions = placement_regions(arena, [spawn.zone])
    else:
        spawn_regions = ()
    regions = placement_regions(arena, shared)
    fixed = set(fixed_cells)
    layouts, starts = [], []
    for world, episode in zip(context.world_ids, context.world_episode_seqs, strict=True):
        if lifetime:
            order = _order(context.training_seed, world, "world", 0)
        else:
            order = _order(context.training_seed, world, "episode", episode)
        choices = draw_ordered(regions, shared, fixed, order)
        if together:
            starts.append(choices.pop())
        elif isinstance(spawn, RandomSpawn):
            reserved: set[GridCell] = set()
            if avoid:
                reserved.update(fixed, choices)
            starts.extend(draw_ordered(spawn_regions, [spawn.zone], reserved, _order(context.training_seed, world, "spawn", episode)))
        else:
            starts.append(tuple(int(c) for c in spawn.at))
        layouts.append(choices)
    positions = torch.tensor(layouts, dtype=torch.long, device=device).reshape(len(layouts), len(zones), len(arena.axes))
    return positions, torch.tensor(starts, dtype=torch.long, device=device)


def draw_grid_positions(
    arena: GridArena,
    context: VFSWorldContext,
    *,
    zones: list[str | None],
    fixed_cells: tuple[GridCell, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if arena.sparse_placement:
        return _draw_sparse(arena, context, zones, fixed_cells, device)
    axes = arena.sizes
    rank, capacity = len(axes), math.prod(axes)
    sizes = torch.tensor(axes, device=device)
    spawn = arena.spawn
    if not zones and (isinstance(spawn, FixedPlacement) or not (spawn.avoid_affordances and fixed_cells)):
        worlds = len(context.world_ids)
        if isinstance(spawn, FixedPlacement):
            positions = sizes.new_tensor(spawn.at).expand(worlds, -1)
        else:
            uniforms = _uniforms(context, draws=rank, device=device, world_lifetime=False, counter=0)
            positions = _spawn_without_reservation(arena, spawn.zone, uniforms, sizes)
        return sizes.new_empty((worlds, 0, rank)), positions.contiguous()
    strides = torch.tensor([math.prod(axes[i + 1 :]) for i in range(rank)], device=device)
    avoid = isinstance(spawn, RandomSpawn) and spawn.avoid_affordances and bool(zones or fixed_cells)
    lifetime = arena.placement.resample == "never" and bool(zones)
    share_ranking = avoid and not lifetime

    occupied = _flat_cells((*fixed_cells, *arena.blocked), strides).unsqueeze(0)
    draw_zones = zones
    if share_ranking and isinstance(spawn, RandomSpawn):
        draw_zones = [*zones, spawn.zone]
    if draw_zones:
        ranked = _rank_cells(context, capacity=capacity, device=device, world_lifetime=lifetime)
        cells = _take_ranked_cells(arena, ranked, draw_zones, occupied, strides)
    else:
        cells = torch.empty((len(context.world_ids), 0), device=device, dtype=torch.long)

    if share_ranking:
        affordances, spawn_cells = cells[:, :-1], cells[:, -1]
        spawn_positions = (spawn_cells.unsqueeze(-1) // strides) % sizes
    else:
        affordances = cells
        if isinstance(spawn, FixedPlacement):
            spawn_positions = torch.tensor(spawn.at, device=device, dtype=torch.long).expand(len(context.world_ids), -1)
        elif avoid:
            ranked = _rank_cells(context, capacity=capacity, device=device, world_lifetime=False)
            all_occupied = torch.cat((occupied.expand(len(context.world_ids), -1), affordances), dim=1)
            spawn_cells = _take_ranked_cells(arena, ranked, [spawn.zone], all_occupied, strides)[:, 0]
            spawn_positions = (spawn_cells.unsqueeze(-1) // strides) % sizes
        else:
            # Reuse neither the uniforms that ranked layout cells nor their
            # occupancy. With no episode ranking, spawn uses counter zero.
            ranked_this_episode = bool(draw_zones) and not lifetime
            uniforms = _uniforms(context, draws=rank, device=device, world_lifetime=False, counter=int(ranked_this_episode))
            spawn_positions = _spawn_without_reservation(arena, spawn.zone, uniforms, sizes)

    positions = (affordances.unsqueeze(-1) // strides) % sizes
    return positions, spawn_positions.contiguous()


def draw_continuous_positions(
    arena: ContinuousArena, context: VFSWorldContext, *, count: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    spawn = arena.spawn
    worlds, rank = len(context.world_ids), len(arena.bounds)
    low, high = torch.tensor(arena.bounds, device=device, dtype=torch.float64).unbind(dim=1)
    lifetime = arena.placement.resample == "never"
    # Keep spawn after random affordances in the episode stream, as in the joint draw.
    episode_count = count + isinstance(spawn, RandomSpawn)
    if episode_count and (not lifetime or isinstance(spawn, RandomSpawn)):
        episode = _uniforms(context, draws=episode_count * rank, device=device, world_lifetime=False, counter=0).reshape(
            worlds, episode_count, rank
        )
    else:
        episode = torch.empty((worlds, 0, rank), device=device)
    if lifetime and count:
        layout = _uniforms(context, draws=count * rank, device=device, world_lifetime=True, counter=0).reshape(worlds, count, rank)
    else:
        layout = episode[:, :count]
    positions = low + layout.double() * (high - low)
    if isinstance(spawn, FixedPlacement):
        spawn_positions = torch.tensor(spawn.at, device=device, dtype=torch.float64).expand(worlds, -1)
    else:
        spawn_positions = low + episode[:, -1].double() * (high - low)
    return positions, spawn_positions.contiguous()
