"""Add up the memory a level declares and refuse a launch its device cannot hold.

One list serves the compiler's resource estimate and the launch check, so they cannot disagree.
It holds the tensors whose size follows from a declaration. Temporary results, training batches
and the allocator's own overhead come on top, so passing the check does not promise a run fits.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from townlet.config.brain_config import BrainConfig, FlatMLPConfig, QHeadConfig
from townlet.config.exploration_policy import ResolvedExplorationPolicy
from townlet.config.learner_config import OptimizerConfig
from townlet.exploration.scoped_curiosity import predictor_bytes
from townlet.training.reward_evidence import RewardLayout
from townlet.universe.dto.token_spec import TokenSpec, identity_table_keys, published_trait_names
from townlet.universe.source_map import variable_location_key
from townlet.vfs.collections import CollectionLayout, CollectionSpec
from townlet.vfs.history import expression_history
from townlet.vfs.schema import VariableScope, variable_element_shape
from townlet.vfs.storage_dtype import storage_dtype

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse

_MEMINFO = Path("/proc/meminfo")


@dataclass(frozen=True)
class Storage:
    """One tensor, or several of one shape held together as ``width`` bytes an element."""

    what: str
    shape: tuple[int, ...]
    width: int
    field: str
    """The declaration that sets the size, as an author writes it."""
    key: str
    """The same declaration in the source map."""

    @property
    def bytes(self) -> int:
        return math.prod(self.shape) * self.width


class StorageRefusalError(ValueError):
    """The device has less memory free than the declared tensors need. Nothing was allocated."""


def world_storage(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata, *, worlds: int) -> tuple[Storage, ...]:
    """What an environment of ``worlds`` worlds holds between steps."""
    prefix = f"levels/{level.level_name}"
    actions = len(level.runtime_action_space.actions)
    rank, position = level.substrate.position_dim, level.substrate.position_dtype.itemsize
    table = level.group_table
    offers = table.rows("affordance")
    needs = [
        Storage("Movement table", (actions, rank), position, "stratum.substrate", "stratum"),
        Storage("Legal action masks", (worlds, actions), 1, "stratum.substrate", "stratum"),
        Storage("Affordance positions", (worlds, offers, rank), position, "groups", "groups"),
        Storage("Observations", (worlds, level.token_spec.total_dims), 4, "groups", "groups"),
    ]
    dtypes = {}
    for variable in level.vfs_variables:
        width = dtypes[f"vfs.{variable.id}"] = storage_dtype(variable.type).itemsize
        shape = (worlds, *variable_element_shape(variable))
        if variable.scope == VariableScope.AFFORDANCE:
            shape = (worlds, offers, *variable_element_shape(variable))
        needs.append(Storage(f"State of {variable.id}", shape, width, variable.id, variable_location_key(None, variable.id)))
    for name, depth in (universe.vfs_history_spec or {}).items():
        spelling, reader = name.removeprefix("vfs."), _deepest_reader(universe, name)
        needs.append(
            Storage(f"History of {spelling}", (worlds, depth), dtypes[name], f"{reader}.expression", variable_location_key(None, reader))
        )
    if table.rosters:
        columns = max(len(roster.members) for roster in table.rosters)
        needs.append(
            Storage("Item state", (worlds, table.arena_rows, columns), 4, "items.arena_capacity", "items:arena_capacity"),
        )
    if table.collections:
        layout = CollectionLayout(
            table.collections, capacities={group.name: group.capacity for group in table.of_kind("item")}, arena_capacity=table.arena_rows
        )
        largest = max(table.collections, key=lambda spec: spec.capacity)
        field = f"{largest.owner}.{largest.name}.capacity"
        needs.append(Storage("Collection references", layout.shape(worlds=worlds), 8, field, _member_key(universe, largest)))
    if level.brain.memory.type == "lstm":
        memory = level.brain.memory
        shape = (2, memory.num_layers, worlds, memory.hidden_size)
        needs.append(Storage("Recurrent state", shape, 4, "brain.memory", f"{prefix}/brain:memory"))
    return tuple(needs)


def _deepest_reader(universe: CompiledUniverse, name: str) -> str:
    """The variable whose expression makes the history of ``name`` as deep as it is."""
    profiles = universe.compiled_vfs_profiles
    assert profiles is not None
    depths = {
        variable.name: expression_history(variable.ast)[name]
        for profile in (profiles.global_profile, profiles.agent_profile)
        if profile is not None
        for variable in profile.variables
        if variable.ast is not None and name in expression_history(variable.ast)
    }
    return max(depths, key=depths.__getitem__)


def _member_key(universe: CompiledUniverse, spec: CollectionSpec) -> str:
    for index, group in enumerate(universe.groups.groups):
        if group.name == spec.owner:
            for position, member in enumerate(group.members):
                if member.id == spec.name:
                    return f"groups:groups[{index}].members[{position}].capacity"
    return "groups"


def replay_row_bytes(level: CompiledUniverse.LevelMetadata) -> int:
    """One stored transition: two observations, the successor mask, the reward evidence, the
    action, reward and stage, and the two flags."""
    observations = 2 * 4 * level.token_spec.total_dims
    evidence = 4 * RewardLayout.compile(level.reward_program).width
    return observations + len(level.runtime_action_space.actions) + evidence + 8 + 4 + 4 + 2


def learner_storage(
    level: CompiledUniverse.LevelMetadata, policy: ResolvedExplorationPolicy, *, worlds: int, transitions: int, device: torch.device
) -> tuple[Storage, ...]:
    """What training holds beside the worlds, for a run that collects at most ``transitions``."""
    prefix = f"levels/{level.level_name}"
    replay = level.learner.replay
    rows = replay.capacity
    # Sequential replay keeps only what it stored. Flat replay reserves its whole capacity at the
    # first write. A host fills those pages as rows arrive, but refuses to reserve one tensor larger
    # than all its memory.
    reservable = 4 * rows * level.token_spec.total_dims <= _host_memory("MemTotal", "SwapTotal")
    if replay.type in ("sequential_uniform", "sequential_prioritized") or (device.type == "cpu" and reservable):
        rows = min(rows, transitions)
    actions = len(level.runtime_action_space.actions)
    parameters = parameter_count(level.brain, level.token_spec, actions)
    predictor = sum(predictor_bytes(policy, observation_dim=level.token_spec.total_dims, action_dim=actions))
    predictors = 1
    if policy.curiosity_scope == "per_world":
        predictors = worlds
    return (
        Storage("Replay", (rows,), replay_row_bytes(level), "learner.replay.capacity", f"{prefix}/learner:replay.capacity"),
        # The network, its target copy, one gradient and what the optimiser keeps.
        Storage("Network parameters", (3 + _optimizer_copies(level.learner.optimizer), parameters), 4, "brain", f"{prefix}/brain:memory"),
        Storage("Curiosity predictors", (predictors, predictor), 1, "learner.intrinsic", f"{prefix}/learner:intrinsic"),
    )


def _optimizer_copies(optimizer: OptimizerConfig) -> int:
    match optimizer.type:
        case "adam" | "adamw":
            return 2
        case "rmsprop":
            return 1
        case "sgd":
            return int(optimizer.sgd_momentum > 0)


def parameter_count(brain: BrainConfig, spec: TokenSpec, actions: int) -> int:
    """Trainable values of the network ``QNetwork`` builds, without building it."""

    def layers(width: int, hidden: Sequence[int], *, norm: bool) -> tuple[int, int]:
        total = 0
        for size in hidden:
            total += (width + 1) * size + (2 * size if norm else 0)
            width = size
        return total, width

    encoder, head = brain.encoder, brain.head
    if encoder.type == "flat_mlp":
        total, width = 0, spec.flat_input_dims
        if isinstance(encoder, FlatMLPConfig):
            total, width = layers(width, encoder.hidden, norm=encoder.layer_norm)
    else:
        width = encoder.token_embed_dim
        inner = []
        injected = width
        if encoder.row_encoder.mode == "interaction_mlp":
            injected = encoder.row_encoder.hidden_width
            inner = [injected]
        total = 0
        for schema in spec.types:
            if schema.capacity:
                total += layers(schema.payload_width, [*inner, width], norm=False)[0] + width
        if encoder.slot_identity == "learned":
            total += injected * sum(len(keys) for keys in identity_table_keys(spec).values())
        total += injected * sum(len(names) for names in published_trait_names(spec).values())
        if encoder.aggregator.type == "attention":
            total += 4 * (width + 1) * width
    if brain.memory.type == "lstm":
        size = brain.memory.hidden_size
        total += 4 * size * (width + size + 2) + (brain.memory.num_layers - 1) * 4 * size * (2 * size + 2)
        width = size
    if head.type == "q":
        if isinstance(head, QHeadConfig):
            total += layers(width, head.hidden, norm=head.layer_norm)[0]
        return total + _output(width, head.hidden, actions)
    for stream, outputs in ((head.value_stream, 1), (head.advantage_stream, actions)):
        total += layers(width, stream.hidden, norm=head.layer_norm)[0] + _output(width, stream.hidden, outputs)
    return total


def _output(width: int, hidden: Sequence[int], outputs: int) -> int:
    return ((hidden[-1] if hidden else width) + 1) * outputs


def _host_memory(*fields: str) -> float:
    """Bytes the system reports for ``fields`` together, or infinity where it reports none."""
    if not _MEMINFO.exists():
        return math.inf
    report = dict(line.split(":", 1) for line in _MEMINFO.read_text().splitlines())
    return sum(int(report[field].split()[0]) * 1024 for field in fields)


def available_bytes(device: torch.device) -> float:
    """Memory a new allocation on ``device`` can use now. Infinite where the system does not say."""
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        # What this process has cached and is not using serves the next allocation too.
        return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if device.type == "cpu":
        return _host_memory("MemAvailable")
    return math.inf


def require_storage(universe: CompiledUniverse, level_name: str, needs: Iterable[Storage], device: torch.device) -> None:
    """Refuse before anything is allocated when ``needs`` together exceed what ``device`` has free."""
    ordered = sorted(needs, key=lambda need: need.bytes, reverse=True)
    total = sum(need.bytes for need in ordered)
    available = available_bytes(device)
    if total <= available:
        return
    largest = []
    for need in ordered[:3]:
        if need.bytes * 100 >= total:
            shape = " × ".join(map(str, need.shape))
            where = universe.source_map.lookup(need.key)
            place = ", ".join(filter(None, (need.field, where)))
            largest.append(f"{need.what} {shape} × {need.width} bytes = {need.bytes} bytes ({place})")
    raise StorageRefusalError(
        f"Level {level_name!r} declares {total} bytes of storage and {device} has {available} bytes available. "
        f"The largest: {'; '.join(largest)}. Reduce these declarations or the number of worlds."
    )
