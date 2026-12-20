"""Variable registry for VFS runtime storage.

The VariableRegistry manages runtime storage of VFS variables with access control
and scope semantics. It handles these scope patterns:

- global: World state, one row per world (shape [num_worlds] or [num_worlds, dims])
- agent: Per-agent values (shape [num_agents] or [num_agents, dims])
- affordance: Per-affordance values in each world (shape [num_worlds, num_affordances, ...])

The batch is N independent single-agent worlds (S1), so
``num_worlds == num_agents`` and world ``i`` is agent ``i``'s world. The world axis is
engine-internal. A world variable in ``variables.declarations`` has one value per
world. A member shared by the affordance groups has one row per affordance in
that world. Every scope with registry storage leads with the batch axis.
No reader or writer reduces across worlds.

Item-scope state lives in the item arena (``item_vfs``), not in ordinary storage.
"""

from __future__ import annotations

import math
import os
import threading
import weakref
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch

from townlet.vfs.access_policy import validate_static_access
from townlet.vfs.bounds import clamp_where, world_cells
from townlet.vfs.limits import MAX_TENSOR_ELEMENTS
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.schema import VariableDef, VariableScope, agent_state_roster
from townlet.vfs.schema_hashes import compute_variable_schema_hash
from townlet.vfs.storage_dtype import BATCH_ROW_REFERENCE_TYPES, storage_dtype
from townlet.world.expression.evaluator import BoundLiterals

__all__ = [
    "VariableRegistry",
    "ScopeArena",
    "item_row_world",
]


@dataclass(frozen=True)
class StaticAccessPolicy:
    """The immutable role authority for one runtime variable."""

    readable_by: tuple[str, ...]
    writable_by: tuple[str, ...]
    exposed_to: tuple[str, ...]


def _snapshot_access_policy(identifier: str, declaration: Any) -> StaticAccessPolicy:
    validate_static_access(identifier, declaration.readable_by, declaration.writable_by, declaration.exposed_to)
    return StaticAccessPolicy(tuple(declaration.readable_by), tuple(declaration.writable_by), tuple(declaration.exposed_to))


@dataclass(frozen=True)
class ScopeArena:
    """One per-scope storage arena (the item_vfs shape).

    ``tensor`` is ``[rows, elements]`` float32 or int64 — ``num_worlds`` rows for the global
    scope, ``num_agents`` for the agent scope (equal under S1: one agent per world); ``index`` maps each backed variable id to its
    ``(offset, element_count)`` column span. Backed variables' registry storage tensors
    are VIEWS into this arena, so every write path (set / set_engine_value / lifetime
    reset) lands here with no sync step, and the token registry publisher reads one slab
    per scope — batched fills, never per-variable Python loops.
    """

    tensor: torch.Tensor
    index: dict[str, tuple[int, int]]


class PreparedNativePersistentState:
    """Owner-issued data, not a portable or independently usable permission."""

    __slots__ = ("__weakref__",)

    def __new__(cls) -> Any:
        raise TypeError("Native persistent state must be prepared by its receiving registry")

    def __reduce__(self) -> Any:
        raise TypeError("Native persistent state cannot be copied or serialized")


def item_row_world(row: int, items_per_world: int) -> int:
    """The world a flat item-arena row belongs to: row = world * items_per_world + slot.

    The one definition of the row -> world fact (items are per world, S1); the registry
    and the item manager both ask it.
    """
    return row // items_per_world


class ItemRowProfiles(dict[int, str]):
    """The item arena's row -> profile map, with a version that every mutation advances.

    ``clamp_item_state`` keys its precomputed row indices on the version, so rows are gathered
    once per spawn, despawn or restore rather than every step.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.version = 0

    def __reduce__(self) -> tuple[type[ItemRowProfiles], tuple[dict[int, str]]]:
        # Rebuild through __init__ (a copy or unpickle starts a fresh version), never by setting
        # items on an instance that has no version yet.
        return (type(self), (dict(self),))

    def __setitem__(self, key: int, value: str) -> None:
        super().__setitem__(key, value)
        self.version += 1

    def __delitem__(self, key: int) -> None:
        super().__delitem__(key)
        self.version += 1

    def pop(self, *args: Any) -> Any:  # type: ignore[override]
        self.version += 1
        return super().pop(*args)

    def clear(self) -> None:
        super().clear()
        self.version += 1

    def update(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        super().update(*args, **kwargs)
        self.version += 1

    def popitem(self) -> tuple[int, str]:
        self.version += 1
        return super().popitem()

    def setdefault(self, key: int, value: str) -> str:  # type: ignore[override]
        if key not in self:
            self[key] = value
        return self[key]


class VariableRegistry:
    """Runtime storage for VFS variables with access control.

    Examples:
        # Create registry with variables
        registry = VariableRegistry(
            variables=[
                VariableDef(id="energy", scope="agent", type="scalar", ...),
                VariableDef(id="position", scope="agent", type="vecNf", dims=2, ...),
            ],
            num_agents=4,
            device=torch.device("cpu"),
        )

        # Read variable (with access control)
        energy = registry.get("energy", reader="agent")

        # Write variable (with access control)
        registry.set("energy", new_values, writer="engine")
    """

    def __init__(
        self,
        variables: list[VariableDef],
        num_agents: int,
        device: torch.device,
        items_per_world: int = 0,
        item_profiles: dict[str, Any] | None = None,
        num_affordances: int = 0,
        *,
        day_length: int | None = None,
    ):
        """Initialize variable registry.

        Args:
            variables: List of variable definitions
            num_agents: Number of agents in the environment
            device: PyTorch device (cpu or cuda)
            items_per_world: Item-arena rows per world (the group table's `arena_rows`)
            item_profiles: Compiled item profiles (profile_name → CompiledItemProfile)
            day_length: Resolved period of the active level clock, in ticks, or None without a clock
            num_affordances: Affordances per world (affordance-scope storage is [num_worlds, num_affordances, ...])
        """
        self.num_agents = num_agents
        # S1 (2026-10-25): the batch is independent single-agent worlds, so the global
        # scope's world axis has one row per agent. Agents-per-world > 1 is a future
        # declared parameter, not a reinterpretation of this axis.
        self.num_worlds = num_agents
        # Items are per world too: the item arena is flat, `[num_worlds * items_per_world,
        # V]`, with row = world * items_per_world + slot. Rows are globally unique, so an
        # effect or expression keyed by item row needs no world beside it; `item_world`
        # is the one place the row -> world fact lives.
        if items_per_world < 0:
            raise ValueError(f"items_per_world must be >= 0, got {items_per_world}")
        self.items_per_world = items_per_world
        self.max_items = self.num_worlds * items_per_world
        self.num_affordances = num_affordances
        self.day_length = day_length
        self.device = device
        # Shared by the runtime programs bound to this registry. No live reads are cached.
        self.program_literals = BoundLiterals((), device=device)
        self.item_profiles: dict[str, Any] = item_profiles or {}  # Store compiled profiles
        # Guardrail for tensor allocations
        self._max_tensor_elements = MAX_TENSOR_ELEMENTS

        # Store variable definitions by ID, guarding against duplicate IDs
        self._definitions: dict[str, VariableDef] = {}
        self._access_policies: dict[str, StaticAccessPolicy] = {}
        self._item_access_policies: dict[tuple[str, str], StaticAccessPolicy] = {}
        for var in variables:
            if var.id in self._definitions:
                raise ValueError(f"Duplicate variable id '{var.id}' in registry initialization")
            # A manual world or evaluation can have a different batch width
            # from training. Check it before allocating the shared backing slab.
            if var.shape or var.dims is not None:
                shape = self._compute_shape(var)
                if math.prod(shape) > self._max_tensor_elements:
                    raise ValueError(
                        f"Tensor variable '{var.id}' shape {list(shape)} exceeds max supported elements ({self._max_tensor_elements})."
                    )
            self._access_policies[var.id] = _snapshot_access_policy(var.id, var)
            self._definitions[var.id] = var

        for profile_name, profile in self.item_profiles.items():
            for variable in profile.variables:
                key = (profile_name, variable.name)
                if key in self._item_access_policies:
                    raise ValueError(f"Duplicate item variable {key!r}")
                self._item_access_policies[key] = _snapshot_access_policy(f"{profile_name}.{variable.name}", variable)

        # Hash the same sealed policies used by checked access and publishers.
        self._identity_item_profiles = deepcopy(self.item_profiles)
        for profile_name, profile in self._identity_item_profiles.items():
            for variable in profile.variables:
                policy = self._item_access_policies[(profile_name, variable.name)]
                variable.readable_by = policy.readable_by
                variable.writable_by = policy.writable_by
                variable.exposed_to = policy.exposed_to

        # Initialize storage tensors. Per-scope arenas are allocated FIRST so that
        # float32-typed global/agent variables can be stored as views into them
        # (see ScopeArena).
        self._storage: dict[str, torch.Tensor] = {}
        self._expected_shapes: dict[str, torch.Size] = {}
        self._expected_dtypes: dict[str, torch.dtype] = {}
        self._scope_arenas: dict[str, ScopeArena] = {}
        self._arena_backed: dict[str, str] = {}  # variable id -> arena scope key
        # The agent state roster: every stored agent-scope scalar, in declaration order.
        # It leads the agent arena, so its stacked [num_agents, K] view is one slice.
        self.agent_state_names: tuple[str, ...] = agent_state_roster(self._definitions.values())
        #: Each roster variable's column in ``agent_state()``.
        self.agent_state_columns: dict[str, int] = {name: column for column, name in enumerate(self.agent_state_names)}
        self._initialize_scope_arenas()
        self._initialize_storage()
        unbounded = (-math.inf, math.inf)
        roster_bounds = [self._definitions[name].bounds or unbounded for name in self.agent_state_names]
        # Each roster column's declared (low, high), as float32 tensors aligned with agent_state();
        # an unbounded column's are (-inf, inf), so a clamp leaves it as it is.
        self.agent_state_bounds: tuple[torch.Tensor, torch.Tensor] = (
            torch.tensor([bound[0] for bound in roster_bounds], dtype=torch.float32, device=self.device),
            torch.tensor([bound[1] for bound in roster_bounds], dtype=torch.float32, device=self.device),
        )

        # Initialize item-scoped storage
        self.item_vfs: torch.Tensor | None = None
        self.item_profile_map: dict[str, dict[str, int]] = {}  # {profile_name → {var_name → index}}
        self.item_profile_type_map: dict[str, dict[str, str]] = {}  # {profile_name → {var_name → type}}
        self.item_vfs_index_to_profile: dict[int, str] = ItemRowProfiles()  # {vfs_index → profile_name}
        # clamp_item_state's row index per bounded profile, rebuilt only when the row map changes.
        self._item_clamp_rows: tuple[tuple[int, int], dict[str, torch.Tensor]] | None = None
        self._initialize_item_storage_from_profiles()
        # Each bounded variable's declared (low, high), as float32 scalar tensors, by id: what
        # ``fraction(x)`` scales by. A roster variable's are the agent_state_bounds entries, so the
        # expression scales a value exactly as the clamp does.
        low, high = self.agent_state_bounds
        self.variable_bounds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
            name: (low[column], high[column])
            for name, column in self.agent_state_columns.items()
            if self._definitions[name].bounds is not None
        }
        # The other bounded registry variables: globals and affordance variables (a bounded
        # agent variable is a stored scalar, so it is in the roster).
        self._world_bounded: tuple[str, ...] = tuple(
            var_id for var_id, var_def in self._definitions.items() if var_def.bounds is not None and var_id not in self.agent_state_columns
        )
        for var_id in self._world_bounded:
            bound = self._definitions[var_id].bounds
            assert bound is not None
            self.variable_bounds[var_id] = (
                torch.tensor(bound[0], dtype=torch.float32, device=self.device),
                torch.tensor(bound[1], dtype=torch.float32, device=self.device),
            )
        # Each item profile's bounded state, {profile: {name: (low, high)}}, float32 scalar tensors.
        self.item_bounds: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {
            profile_name: {
                variable.name: (
                    torch.tensor(variable.bounds[0], dtype=torch.float32, device=self.device),
                    torch.tensor(variable.bounds[1], dtype=torch.float32, device=self.device),
                )
                for variable in profile.variables
                if variable.bounds is not None
            }
            for profile_name, profile in self.item_profiles.items()
        }
        self._native_persistent_states: weakref.WeakKeyDictionary[PreparedNativePersistentState, dict[str, Any]] = (
            weakref.WeakKeyDictionary()
        )
        self._native_persistent_participant: Any = None
        self._native_persistent_revision = 0

    @property
    def variables(self) -> dict[str, VariableDef]:
        """Get variable definitions dictionary.

        Returns:
            Dictionary mapping variable IDs to their definitions.

        Examples:
            # Check if variable exists
            if "energy" in registry.variables:
                var_def = registry.variables["energy"]
                print(f"Energy type: {var_def.type}")

            # Iterate over all variables
            for var_id, var_def in registry.variables.items():
                print(f"{var_id}: {var_def.scope}")
        """
        return self._definitions

    @property
    def variable_schema_hash(self) -> str:
        """Return the current variable schema hash for this registry."""
        definitions = [
            definition.model_copy(
                update={
                    "readable_by": list(self._access_policies[name].readable_by),
                    "writable_by": list(self._access_policies[name].writable_by),
                    "exposed_to": list(self._access_policies[name].exposed_to),
                }
            )
            for name, definition in self._definitions.items()
        ]
        return compute_variable_schema_hash(definitions, self._identity_item_profiles)

    @property
    def scope_arenas(self) -> dict[str, ScopeArena]:
        """The per-scope storage arenas (always both keys, `global` and `agent`).

        Consumed by the token registry publisher for batched per-scope fills.
        """
        return self._scope_arenas

    def _arena_scope_key(self, var_def: VariableDef) -> str | None:
        """Group float values and exposed int64 phases into separate typed slabs."""
        scope = VariableScope(var_def.scope)
        if scope == VariableScope.GLOBAL:
            key = "global"
        elif scope == VariableScope.AGENT:
            key = "agent"
        else:
            return None
        if var_def.type == "int" and var_def.exposed_to:
            return key + "_int"
        return key if self._storage_dtype(var_def) == torch.float32 else None

    @staticmethod
    def _storage_dtype(var_def: VariableDef) -> torch.dtype:
        """The dtype _build_storage_tensor will allocate, decided without building it."""
        return storage_dtype(var_def.type)

    def _arena_element_count(self, var_def: VariableDef) -> int:
        """Per-row element count: the declared shape with the scope prefix stripped."""
        full_shape = self._compute_shape(var_def)
        prefix_len = len(self._scope_prefix_shape(var_def))
        count = 1
        for dim in full_shape[prefix_len:]:
            count *= dim
        return count

    def _initialize_scope_arenas(self) -> None:
        """Allocate the global/agent arenas from the declarations."""
        layouts: dict[str, dict[str, tuple[int, int]]] = {"global": {}, "agent": {}}
        offsets = {"global": 0, "agent": 0}
        roster = set(self.agent_state_names)
        ordered = [*self.agent_state_names, *(var_id for var_id in self._definitions if var_id not in roster)]
        for var_id in ordered:
            var_def = self._definitions[var_id]
            scope_key = self._arena_scope_key(var_def)
            if scope_key is None:
                continue
            count = self._arena_element_count(var_def)
            if scope_key not in layouts:
                layouts[scope_key] = {}
                offsets[scope_key] = 0
            layouts[scope_key][var_id] = (offsets[scope_key], count)
            offsets[scope_key] += count
            self._arena_backed[var_id] = scope_key
        rows = {"global": self.num_worlds, "agent": self.num_agents}
        for scope_key in layouts:
            self._scope_arenas[scope_key] = ScopeArena(
                tensor=torch.zeros(
                    (rows[scope_key.removesuffix("_int")], offsets[scope_key]),
                    dtype=torch.long if scope_key.endswith("_int") else torch.float32,
                    device=self.device,
                ),
                index=layouts[scope_key],
            )

    def agent_state(self) -> torch.Tensor:
        """The agent state roster stacked, ``[num_agents, len(agent_state_names)]``: a live VIEW.

        Column ``k`` is ``agent_state_names[k]``. Reads see the registry's current values and an
        in-place write lands in the registry, as a write through ``set_engine_value`` would.
        """
        return self._scope_arenas["agent"].tensor[:, : len(self.agent_state_names)]

    def clamp_world_rows(self, worlds: torch.Tensor) -> None:
        """Hold every bounded global and affordance variable to its declared bounds in the ``worlds`` rows.

        The counterpart, for the other scopes, of clamping an interacting agent's state roster at
        once: a pipeline's writes to a bounded variable are held to its bounds
        when the pipeline ends, in the worlds that ran it only (S1).
        """
        for var_id in self._world_bounded:
            low, high = self.variable_bounds[var_id]
            storage = self._storage[var_id]
            self._write_storage(var_id, clamp_where(storage, world_cells(worlds, storage), low, high))

    def commit_worlds(self, worlds: torch.Tensor) -> None:
        """Hold every bounded variable to its declared bounds in the ``worlds`` rows: the commit
        that closes one engine step's command lists (an interaction, an item or custom-action
        list, the effects tick).

        The agent state roster, every bounded global and affordance variable, and every bounded
        item row the worlds own are clamped once, after the lists have run, never per command.
        Only those worlds are touched: a world that ran nothing keeps its values (S1).
        """
        roster = self.agent_state()
        roster.copy_(clamp_where(roster, world_cells(worlds, roster), *self.agent_state_bounds))
        self.clamp_world_rows(worlds)
        self._clamp_item_rows(worlds)

    def clamp_item_state(self) -> None:
        """Hold every bounded item variable to its profile's declared bounds, in every item row of that profile.

        Run at ``clamp_and_validate``, where every bounded registry variable is clamped: item state
        is written only by item and effect pipelines, whose registry writes meet their bounds there too.
        """
        if self.item_vfs is None:
            return
        for profile_name, index in self._bounded_item_rows().items():
            for name, (low, high) in self.item_bounds[profile_name].items():
                column = self.item_profile_map[profile_name][name]
                current = self.item_vfs[index, column]
                self.item_vfs[index, column] = torch.clamp(current, min=low, max=high).to(dtype=current.dtype)

    def _clamp_item_rows(self, worlds: torch.Tensor) -> None:
        """Hold the bounded item rows of the ``worlds`` to their profiles' declared bounds."""
        if self.item_vfs is None or self.items_per_world == 0:
            return
        selected = worlds.to(device=self.item_vfs.device, dtype=torch.bool)
        for profile_name, index in self._bounded_item_rows().items():
            owned = selected[torch.div(index, self.items_per_world, rounding_mode="floor")]
            for name, (low, high) in self.item_bounds[profile_name].items():
                column = self.item_profile_map[profile_name][name]
                current = self.item_vfs[index, column]
                clamped = torch.clamp(current, min=low, max=high).to(dtype=current.dtype)
                self.item_vfs[index, column] = torch.where(owned, clamped, current)

    def _bounded_item_rows(self) -> dict[str, torch.Tensor]:
        """Each bounded profile's registered item rows, ascending, as a device index: built once per row-map change."""
        assert self.item_vfs is not None
        rows_map = self.item_vfs_index_to_profile
        # The map object and its version: a map swapped in whole (a restore) is a new key too.
        assert isinstance(rows_map, ItemRowProfiles), type(rows_map)
        key = (id(rows_map), rows_map.version)
        if self._item_clamp_rows is None or self._item_clamp_rows[0] != key:
            built: dict[str, torch.Tensor] = {}
            for profile_name, bounded in self.item_bounds.items():
                rows = sorted(row for row, profile in rows_map.items() if profile == profile_name)
                if bounded and rows:
                    built[profile_name] = torch.tensor(rows, dtype=torch.long, device=self.item_vfs.device)
            self._item_clamp_rows = (key, built)
        return self._item_clamp_rows[1]

    def _arena_storage_view(self, var_id: str, shape: torch.Size) -> torch.Tensor:
        """The arena-backed storage tensor for one variable: a VIEW, never a copy.

        `.view()` raises on copy by contract (spec §6 implementation constraint) — a
        silent `.reshape()` here would detach storage from the arena.
        """
        scope_key = self._arena_backed[var_id]
        arena = self._scope_arenas[scope_key]
        offset, count = arena.index[var_id]
        sliced = arena.tensor[:, offset : offset + count]
        if len(shape) == 1:
            return sliced.squeeze(1)
        return sliced.view(tuple(shape))

    def _write_storage(self, variable_id: str, value: torch.Tensor) -> None:
        """Commit a validated write: in place for arena-backed variables (the storage IS
        the arena view), defensive rebind-with-clone for everything else."""
        if variable_id in self._arena_backed:
            self._storage[variable_id].copy_(value)
        else:
            self._storage[variable_id] = value.clone()

    def _initialize_storage(self) -> None:
        """Initialize storage tensors with default values for all variables.

        A random initial mode holds zeros here: construction knows no world identity.
        The owner seeds it with `draw_initial_values` before anything reads it.
        """
        for var_id, var_def in self._definitions.items():
            tensor = self._build_storage_tensor(var_def, None)
            # A reference's declared initial value is broadcast to every world; the
            # compiler refuses one that names an entity, so this holds by construction.
            self._validate_world_refs(var_id, tensor)
            if var_id in self._arena_backed:
                view = self._arena_storage_view(var_id, tensor.shape)
                view.copy_(tensor)
                tensor = view
            self._storage[var_id] = tensor
            self._expected_shapes[var_id] = tensor.shape
            self._expected_dtypes[var_id] = tensor.dtype

    def _build_storage_tensor(self, var_def: VariableDef, draws: DrawInstant | None) -> torch.Tensor:
        """Build the initialized storage tensor for one variable definition."""
        shape = self._compute_shape(var_def)

        if var_def.type == "scalar":
            if isinstance(var_def.default, list):
                return self._per_affordance_rows(var_def, shape)
            return torch.full(shape, var_def.default, device=self.device, dtype=torch.float32)
        if var_def.type in ("agent_ref", "item_ref", "affordance_ref", "effect_ref"):
            default_value = -1 if var_def.default is None else var_def.default
            return torch.full(shape, default_value, device=self.device, dtype=torch.long)
        if var_def.type in ("tensor1d", "tensor2d", "tensor3d", "tensorNd"):
            return self._initialize_tensor(var_def, draws)
        if var_def.type in ("vecNi", "vecNf", "vec2i", "vec3i", "vec2f", "vec3f"):
            base_default = self._build_vector_default(var_def)
            if len(shape) == 1:
                return base_default.clone()
            prefix_shape = shape[:-1]
            return base_default.reshape((1,) * len(prefix_shape) + (base_default.shape[0],)).expand(shape).clone()
        if var_def.type in ("bool", "int"):
            return torch.full(shape, var_def.default, device=self.device, dtype=self._storage_dtype(var_def))
        raise ValueError(f"Unsupported variable type: {var_def.type}")

    def _per_affordance_rows(self, var_def: VariableDef, shape: tuple[int, ...]) -> torch.Tensor:
        """A per-affordance initial value, lowered by the compiler to one value per affordance slot:
        every world's row k starts at the declared value of affordance k."""
        rows = var_def.default
        assert isinstance(rows, list)
        if VariableScope(var_def.scope) != VariableScope.AFFORDANCE:
            raise ValueError(f"Variable '{var_def.id}' has one initial value per affordance but is not affordance scope")
        if len(rows) != self.num_affordances:
            raise ValueError(
                f"Variable '{var_def.id}' declares {len(rows)} per-affordance initial values for {self.num_affordances} affordances"
            )
        values = torch.tensor(rows, device=self.device, dtype=torch.float32)
        return values.unsqueeze(0).expand(shape).clone()

    def _compute_shape(self, var_def: VariableDef) -> tuple[int, ...]:
        """Compute tensor shape for a variable definition.

        Args:
            var_def: Variable definition

        Returns:
            Tuple representing tensor shape

        Examples:
            global scalar: (num_worlds,)
            global vector (dims=2): (num_worlds, 2)
            agent scalar: (num_agents,)
            agent vector (dims=2): (num_agents, 2)
            affordance scalar: (num_worlds, num_affordances)
        """
        prefix_shape = self._scope_prefix_shape(var_def)
        if var_def.type in ("scalar", "int", "bool", "agent_ref", "item_ref", "affordance_ref", "effect_ref"):
            return prefix_shape
        if var_def.type in ("tensor1d", "tensor2d", "tensor3d", "tensorNd"):
            if not var_def.shape:
                raise ValueError(f"Tensor variable '{var_def.id}' requires a shape")
            return (*prefix_shape, *tuple(var_def.shape))

        elif var_def.type in {"vec2i", "vec2f"}:
            dims = 2
        elif var_def.type in {"vec3i", "vec3f"}:
            dims = 3
        elif var_def.type in ("vecNi", "vecNf"):
            if var_def.dims is None:
                raise ValueError(f"{var_def.type} variable '{var_def.id}' must have dims field defined")
            dims = var_def.dims
        else:
            raise ValueError(f"Unsupported variable type: {var_def.type}")

        return (*prefix_shape, dims)

    def _scope_prefix_shape(self, var_def: VariableDef) -> tuple[int, ...]:
        """Return the leading tensor dimensions implied by a variable scope."""
        scope = VariableScope(var_def.scope)
        if scope == VariableScope.GLOBAL:
            return (self.num_worlds,)
        if scope == VariableScope.AGENT:
            return (self.num_agents,)
        if scope == VariableScope.AFFORDANCE:
            # Affordance state is per world too (S1): world w's affordance k is row [w, k],
            # so one world's occupancy claim or rule write never reaches another world.
            if self.num_affordances <= 0:
                raise ValueError(f"Variable '{var_def.id}' uses affordance scope but num_affordances must be positive")
            return (self.num_worlds, self.num_affordances)
        if scope == VariableScope.ITEM:
            raise ValueError(
                "Item-scoped state requires an item arena and a declared item profile; it cannot enter ordinary registry storage."
            )
        raise ValueError(f"Unsupported variable scope: {var_def.scope}")

    def read_world_scalar(self, variable_id: str, *, world: int, reader: str) -> float:
        """Read one final sample without copying a full vector for each closing world."""
        self.authorize_read(variable_id, reader=reader)
        if type(world) is not int or not 0 <= world < self.num_worlds:
            raise ValueError(f"Invalid world row {world!r}")
        tensor = self._storage[variable_id]
        if tensor.shape != (self.num_worlds,) or tensor.dtype != torch.float32:
            raise ValueError(f"Variable {variable_id!r} must hold one float32 scalar per world")
        return float(tensor[world].item())

    def get(self, variable_id: str, reader: str) -> torch.Tensor:
        """Get variable value with access control.

        Args:
            variable_id: ID of the variable to read
            reader: Explicit engine or agent role

        Returns:
            Tensor containing the variable value

        Raises:
            KeyError: If variable_id doesn't exist
            PermissionError: If reader not allowed to read this variable

        Examples:
            # Read energy (agent scope)
            energy = registry.get("energy", reader="agent")
            # Returns: tensor([1.0, 1.0, 1.0, 1.0])  # shape [num_agents]

            # Read global time_sin: one value per world
            time_sin = registry.get("time_sin", reader="agent")
            # Returns: tensor([0.0, 0.0, 0.0, 0.0])  # shape [num_worlds]
        """
        self._validate_actor(reader, "read", variable_id)
        if variable_id not in self._definitions:
            raise KeyError(f"Variable '{variable_id}' not found in registry")

        self.authorize_read(variable_id, reader=reader)
        value = self._storage[variable_id]

        return value.clone()

    def set(self, variable_id: str, value: torch.Tensor, writer: str) -> None:
        """Set variable value with access control.

        Args:
            variable_id: ID of the variable to write
            value: New tensor value
            writer: Explicit role; only engine writes may be declared

        Raises:
            KeyError: If variable_id doesn't exist
            PermissionError: If writer not allowed to write this variable

        Examples:
            # Update energy for all agents
            new_energy = torch.tensor([0.9, 0.8, 0.7, 0.6])
            registry.set("energy", new_energy, writer="engine")

            # Update global time_sin in every world
            registry.set("time_sin", torch.full((registry.num_worlds,), 0.707), writer="engine")
        """
        self._validate_actor(writer, "write", variable_id)
        if variable_id not in self._definitions:
            raise KeyError(f"Variable '{variable_id}' not found in registry")

        self.authorize_write(variable_id, writer=writer)
        self._validate_write(variable_id, value)
        self._write_storage(variable_id, value.to(self.device))

    def set_engine_value(self, variable_id: str, value: torch.Tensor) -> None:
        """Write evaluator/VTC output as the engine under the same checks as ``set``.

        Public, permission-checked write-back path for VTC commits and profile
        expression write-backs. It validates the declared shape and dtype exactly as
        ``set`` does — it neither bypasses the declared shape (a global scalar holds
        exactly one value per world, ``[num_worlds]``) nor coerces dtype (a float into a
        bool target is refused, not truncated). Callers produce storage-typed values; the one admitted
        conversion, integer widening into float32, lives in ``to_storage_dtype``.
        """
        if variable_id not in self._definitions:
            raise KeyError(f"Variable '{variable_id}' not found in registry")

        self.authorize_write(variable_id, writer="engine")
        self._validate_write(variable_id, value)
        self._write_storage(variable_id, value.to(self.device))

    def _validate_write(self, variable_id: str, value: torch.Tensor) -> None:
        """The one shape-and-dtype check every registry write passes through."""
        expected_shape = self._expected_shapes[variable_id]
        expected_dtype = self._expected_dtypes[variable_id]
        if value.shape != expected_shape:
            raise ValueError(f"Value for '{variable_id}' has shape {tuple(value.shape)}, expected {tuple(expected_shape)}")
        if value.dtype != expected_dtype:
            raise ValueError(f"Value for '{variable_id}' has dtype {value.dtype}, expected {expected_dtype}")
        self._validate_world_refs(variable_id, value)

    def _validate_world_refs(self, variable_id: str, value: torch.Tensor) -> None:
        """A reference written in world w names an entity of world w, or is null (-1).

        Every registry scope leads with the batch axis and row w is world w's (S1), so a
        reference into another world would be a cross-world read waiting to happen. An
        ``agent_ref`` in world w can only be w's own agent (row w) or null; an ``item_ref``
        an item row of world w or null. Every writer (effects, VTC, profiles, restore)
        passes through here; the compiler refuses the constructs that could only produce
        a cross-world reference, so reaching a refusal is an engine defect.
        """
        var_type = self._definitions[variable_id].type
        if var_type not in BATCH_ROW_REFERENCE_TYPES:
            return
        refs = value.to(torch.long)
        rows = torch.arange(refs.shape[0], device=refs.device).view(-1, *([1] * (refs.dim() - 1)))
        if var_type == "agent_ref":
            in_world = refs == rows
        else:
            in_world = (refs >= rows * self.items_per_world) & (refs < (rows + 1) * self.items_per_world)
        bad = ~((refs == -1) | in_world)
        if not bool(bad.any()):
            return
        position = tuple(int(axis[0]) for axis in torch.nonzero(bad, as_tuple=True))
        world, ref = position[0], int(refs[position])
        if var_type == "agent_ref":
            named, owned = f"agent {ref}", f"world {world}'s agent ({world})"
        else:
            named = f"item row {ref}"
            owned = f"a row of world {world} ([{world * self.items_per_world}, {(world + 1) * self.items_per_world}))"
        raise RuntimeError(
            f"Engine defect: {var_type} '{variable_id}' in world {world} names {named}, which is not {owned} "
            "and not null (-1); worlds are independent"
        )

    def draw_initial_values(self, draws: DrawInstant) -> None:
        """Seed every random-mode variable, of any lifetime, from the owner's world identities."""
        for var_id, var_def in self._definitions.items():
            if var_def.initial_value_mode in ("random_normal", "random_uniform"):
                self._write_storage(var_id, self._build_storage_tensor(var_def, draws))

    def reset_tick_scoped(self, draws: DrawInstant, *, live: torch.Tensor) -> None:
        """Re-initialize tick state only in worlds taking this step."""
        self._reset_lifetimes({"tick"}, draws, live)

    def reset_episode_scoped(self, draws: DrawInstant) -> None:
        """Re-initialize tick- and episode-lifetime variables; persistent state is kept."""
        self._reset_lifetimes({"tick", "episode"}, draws, None)

    def _reset_lifetimes(self, lifetimes: AbstractSet[str], draws: DrawInstant, live: torch.Tensor | None) -> None:
        """A reset IS re-initialization: the declared initializer runs again.

        A literal or deterministic mode (zeros/ones/eye) therefore restores the same
        value; a random mode (random_normal/random_uniform) draws afresh from `draws`,
        the instant's identity-keyed VFS draws: world w's value is a function of the run
        seed, its world ID, its episode sequence, the tick and the variable, and of
        nothing torch's global stream or another world does.
        """
        for var_id, var_def in self._definitions.items():
            if str(var_def.lifetime) in lifetimes:
                value = self._build_storage_tensor(var_def, draws)
                if live is not None:
                    value = torch.where(world_cells(live, value), value, self._storage[var_id])
                self._write_storage(var_id, value)

    def _persistent_ids(self) -> tuple[str, ...]:
        return tuple(var_id for var_id, var_def in self._definitions.items() if str(var_def.lifetime) == "persistent")

    def persistent_state(self) -> dict[str, torch.Tensor]:
        """Capture exactly the persistent-lifetime storage, for checkpoint resume.

        Tick and episode lifetimes are re-initialized by every reset, so a resume never
        needs them and they are not captured. Item variables are episode lifetime by
        declaration, so the item arena is never persistent. Values are detached CPU
        copies: the snapshot never aliases live storage and loads on any device.
        """
        return {var_id: self._storage[var_id].detach().to("cpu").clone() for var_id in self._persistent_ids()}

    def validate_persistent_state(self, state: Mapping[str, torch.Tensor]) -> None:
        """Refuse a snapshot whose ids, shapes or dtypes differ from this registry.

        The checkpoint identity gate compares ``vfs_hash`` and ``variables_hash`` before
        any restore, so a mismatch here is unreachable for a checkpoint of this universe:
        reaching it is an engine defect, and it raises rather than restoring a subset.
        """
        expected = set(self._persistent_ids())
        actual = set(state)
        if actual != expected:
            raise RuntimeError(
                "Engine defect: persistent VFS state does not match the compiled registry "
                f"(missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}); "
                "the checkpoint identity gate should have refused it."
            )
        for var_id in sorted(expected):
            value = state[var_id]
            if not isinstance(value, torch.Tensor):
                raise RuntimeError(f"Engine defect: persistent VFS state '{var_id}' is {type(value).__name__}, not a tensor.")
            if value.shape != self._expected_shapes[var_id] or value.dtype != self._expected_dtypes[var_id]:
                raise RuntimeError(
                    f"Engine defect: persistent VFS state '{var_id}' has shape {tuple(value.shape)} dtype {value.dtype}, "
                    f"expected {tuple(self._expected_shapes[var_id])} dtype {self._expected_dtypes[var_id]}; "
                    "the checkpoint identity gate should have refused it."
                )

    def project_persistent_rows(self, state: Mapping[str, torch.Tensor], *, producer_rows: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Project a producer's world rows and its row-local references into receiving lane order."""
        if sorted(producer_rows) != list(range(self.num_worlds)) or any(type(row) is not int for row in producer_rows):
            raise ValueError("Persistent row projection requires an exact permutation of world lanes")
        self.validate_persistent_state(state)
        projected = {}
        for name, value in state.items():
            self._validate_world_refs(name, value)
            rows = torch.tensor(producer_rows, dtype=torch.long, device=value.device)
            reordered = value.index_select(0, rows)
            kind = self._definitions[name].type
            if kind in BATCH_ROW_REFERENCE_TYPES:
                delta = torch.arange(self.num_worlds, device=value.device) - rows
                if kind == "item_ref":
                    delta = delta * self.items_per_world
                offset = delta.reshape((self.num_worlds,) + (1,) * (value.ndim - 1))
                reordered = torch.where(reordered == -1, reordered, reordered + offset)
            projected[name] = reordered
        return projected

    def restore_persistent_state(self, state: Mapping[str, torch.Tensor]) -> None:
        """Restore a ``persistent_state`` snapshot onto this registry's device.

        Every entry is validated before any is written, so a refusal applies nothing.
        Writes go through the arena-aware storage commit, never a rebind.
        """
        self.validate_persistent_state(state)
        for var_id in self._persistent_ids():
            self._validate_world_refs(var_id, state[var_id])
        for var_id in self._persistent_ids():
            self._write_storage(var_id, state[var_id].to(self.device))

    def prepare_native_persistent_state(
        self, state: Mapping[str, torch.Tensor], *, env: Any, parent_plan: Any, producer_rows: tuple[int, ...]
    ) -> PreparedNativePersistentState:
        """Own complete target-device payloads before native child installation."""
        from townlet.exploration.rng_custody import process_rng_domain
        from townlet.population.vectorized import validate_native_population_data

        validate_native_population_data(plan=parent_plan, owner=env)
        if env.vfs_registry is not self:
            raise ValueError("Native persistent state requires this receiving ENV's registry")
        if type(state) is not dict or any(type(key) is not str for key in state):
            raise ValueError("Native persistent state requires ordinary exact string keys")
        if any(type(value) is not torch.Tensor or bool(value.__dict__) or value.layout != torch.strided for value in state.values()):
            raise ValueError("Native persistent state requires ordinary strided tensor transport without instance overrides")
        domain = process_rng_domain()
        with domain.admission(lineage=None) as gate:
            device_objects = [self.device, *(value.device for value in state.values()), *(value.device for value in self._storage.values())]
            devices = tuple(sorted({gate.resolve_cuda(device) for device in device_objects if device.type == "cuda"}))
            if self._native_persistent_participant is None:
                self._native_persistent_participant = domain.register(
                    owner=self, cuda_devices=devices, entrypoints=frozenset({"prepare", "install"})
                )
            else:
                gate.enroll(participant=self._native_persistent_participant, cuda_devices=devices)
            with domain.device_invocation(
                participant=self._native_persistent_participant, operation_kind="prepare", lineage=None, cuda_devices=devices
            ):
                validate_native_population_data(plan=parent_plan, owner=env)
                projected = self.project_persistent_rows(state, producer_rows=producer_rows)
                # Projection owns fresh storage even when the producer and receiver share a device.
                owned = {name: value.detach().to(self.device) for name, value in projected.items()}
                prepared = object.__new__(PreparedNativePersistentState)
                self._native_persistent_states[prepared] = {
                    "env": weakref.ref(env),
                    "plan": weakref.ref(parent_plan),
                    "pid": os.getpid(),
                    "thread": threading.current_thread(),
                    "revision": self._native_persistent_revision,
                    "schema": self.variable_schema_hash,
                    "storage": tuple((name, value, value._version) for name, value in self._storage.items()),
                    "arenas": tuple(self._scope_arenas.items()),
                    "backed": tuple(self._arena_backed.items()),
                    "state": owned,
                    "devices": devices,
                    "consumed": False,
                }
                self._native_persistent_record(prepared, env, parent_plan)
        return prepared

    def _native_persistent_record(self, prepared: PreparedNativePersistentState, env: Any, parent_plan: Any) -> dict[str, Any]:
        from townlet.population.vectorized import validate_native_population_data

        if type(prepared) is PreparedNativePersistentState:
            record = self._native_persistent_states.get(prepared)
        else:
            record = None
        if (
            record is None
            or record["consumed"]
            or record["env"]() is not env
            or record["plan"]() is not parent_plan
            or record["pid"] != os.getpid()
            or record["thread"] is not threading.current_thread()
        ):
            raise ValueError("Foreign, consumed or cross-execution native persistent preparation")
        validate_native_population_data(plan=parent_plan, owner=env)
        if env.vfs_registry is not self or record["revision"] != self._native_persistent_revision:
            raise ValueError("Native persistent receiver changed")
        if (
            record["schema"] != self.variable_schema_hash
            or len(record["storage"]) != len(self._storage)
            or any(self._storage.get(name) is not value or value._version != version for name, value, version in record["storage"])
            or tuple(self._arena_backed.items()) != record["backed"]
            or len(self._scope_arenas) != len(record["arenas"])
            or any(self._scope_arenas.get(name) is not arena for name, arena in record["arenas"])
        ):
            raise ValueError("Native persistent preparation is stale")
        return record

    def install_native_persistent_state(
        self, *, prepared: PreparedNativePersistentState, env: Any, parent_plan: Any, attempt: Any, restored: Any
    ) -> None:
        """Publish preallocated storage through this actual ENV's finalizer."""
        from townlet.environment.restore_attempt import validate_restore_finalizer
        from townlet.exploration.rng_custody import process_rng_domain

        record = self._native_persistent_record(prepared, env, parent_plan)
        validate_restore_finalizer(attempt=attempt, owner=env, restored=restored)
        domain = process_rng_domain()
        with domain.admission(lineage=None):
            record = self._native_persistent_record(prepared, env, parent_plan)
            with domain.device_invocation(
                participant=self._native_persistent_participant, operation_kind="install", lineage=None, cuda_devices=record["devices"]
            ) as operation:
                record = self._native_persistent_record(prepared, env, parent_plan)
                validate_restore_finalizer(attempt=attempt, owner=env, restored=restored)
                record["consumed"] = True
                self._native_persistent_revision += 1
                try:
                    for name, value in record["state"].items():
                        if name in self._arena_backed:
                            self._storage[name].copy_(value)
                        else:
                            self._storage[name] = value
                except BaseException as error:
                    domain.poison(operation=operation, error=error)
                    raise

    def _get_vector_dims(self, var_def: VariableDef) -> int:
        """Return expected dimensionality for vector variables."""
        if var_def.type in {"vec2i", "vec2f"}:
            return 2
        if var_def.type in {"vec3i", "vec3f"}:
            return 3
        if var_def.type in ("vecNi", "vecNf"):
            if var_def.dims is None:
                raise ValueError(f"Variable '{var_def.id}' missing 'dims' for type '{var_def.type}'")
            return var_def.dims
        default_list = var_def.default
        if isinstance(default_list, list):
            return len(default_list)
        raise ValueError(f"Variable '{var_def.id}' must provide default list for type '{var_def.type}'")

    def _build_vector_default(self, var_def: VariableDef) -> torch.Tensor:
        """Build default tensor for vector variables, padding if necessary."""
        dims = self._get_vector_dims(var_def)
        dtype = torch.long if var_def.type in ("vecNi", "vec2i", "vec3i") else torch.float32
        tensor = torch.zeros(dims, device=self.device, dtype=dtype)

        default_values = var_def.default
        if isinstance(default_values, list) and default_values:
            copy_len = min(len(default_values), dims)
            default_tensor = torch.tensor(default_values[:copy_len], device=self.device, dtype=dtype)
            tensor[:copy_len] = default_tensor
        return tensor

    def _random_initial(self, var_def: VariableDef, full_shape: tuple[int, ...], kind: str, draws: DrawInstant | None) -> torch.Tensor:
        """Standard draws of `full_shape` from the variable's own site; zeros before the owner seeds."""
        if draws is None:
            return torch.zeros(full_shape, device=self.device, dtype=torch.float32)
        if draws.worlds != self.num_worlds or not full_shape or full_shape[0] % self.num_worlds:
            raise RuntimeError(f"Engine defect: random initial value of '{var_def.id}' has shape {full_shape}, not led by its worlds")
        # Flat item rows are world * items_per_world + slot, so the world-led shape reshapes onto them.
        world_led = (self.num_worlds, full_shape[0] // self.num_worlds, *full_shape[1:])
        stream = draws.stream(f"registry-initial-value:{var_def.id}", world_led)
        like = torch.zeros((), device=self.device)
        if kind == "normal":
            return stream.normal(kind, like).reshape(full_shape)
        return stream.uniform(kind, like).reshape(full_shape)

    def _initialize_tensor(self, var_def: VariableDef, draws: DrawInstant | None) -> torch.Tensor:
        """Initialize tensor variables (tensor1d/2d/3d/Nd) with optional modes."""
        if not var_def.shape:
            raise ValueError(f"Tensor variable '{var_def.id}' is missing required shape")

        payload_shape = tuple(var_def.shape)
        full_shape = self._compute_shape(var_def)
        prefix_shape = full_shape[: len(full_shape) - len(payload_shape)]
        mode = var_def.initial_value_mode or "zeros"
        params = var_def.initial_value_params or {}

        if mode == "zeros":
            base = torch.zeros(full_shape, device=self.device, dtype=torch.float32)
        elif mode == "ones":
            base = torch.ones(full_shape, device=self.device, dtype=torch.float32)
        elif mode == "eye":
            if len(payload_shape) != 2 or payload_shape[0] != payload_shape[1]:
                raise ValueError(f"initial_value_mode 'eye' requires square 2D shape; got {list(payload_shape)}")
            base = torch.eye(payload_shape[0], device=self.device, dtype=torch.float32)
            if prefix_shape:
                base = base.reshape((1,) * len(prefix_shape) + payload_shape).expand(full_shape).clone()
        elif mode == "random_normal":
            mean = float(params.get("mean", 0.0))
            std = float(params.get("std", 1.0))
            base = self._random_initial(var_def, full_shape, "normal", draws) * std + mean
        elif mode == "random_uniform":
            low = float(params.get("low", 0.0))
            high = float(params.get("high", 1.0))
            base = self._random_initial(var_def, full_shape, "uniform", draws) * (high - low) + low
        else:
            raise ValueError(f"Unknown initial_value_mode '{mode}' for tensor variable '{var_def.id}'")

        if var_def.default is not None:
            # Allow explicit default override if provided; broadcast if necessary.
            explicit = torch.tensor(var_def.default, device=self.device, dtype=torch.float32)
            if prefix_shape:
                if explicit.dim() == len(payload_shape):
                    explicit = explicit.reshape((1,) * len(prefix_shape) + tuple(explicit.shape))
                elif explicit.dim() == len(payload_shape) + len(prefix_shape):
                    leading_shape = explicit.shape[: len(prefix_shape)]
                    invalid_dims = [
                        (actual, expected)
                        for actual, expected in zip(leading_shape, prefix_shape, strict=True)
                        if actual not in {1, expected}
                    ]
                    if invalid_dims:
                        raise ValueError(
                            f"Default for tensor variable '{var_def.id}' must have leading scope dims "
                            f"broadcastable to {tuple(prefix_shape)}, got {tuple(leading_shape)}"
                        )

            if explicit.shape == torch.Size(full_shape):
                pass
            else:
                try:
                    explicit = explicit.expand(full_shape)
                except RuntimeError as exc:
                    raise ValueError(
                        f"Cannot broadcast default for tensor variable '{var_def.id}' from shape {tuple(explicit.shape)} "
                        f"to {tuple(full_shape)}"
                    ) from exc
            base = explicit.clone()

        return base

    def _initialize_item_storage_from_profiles(self) -> None:
        """Initialize item VFS storage from compiled profiles.

        Creates:
        - item_vfs: [num_worlds * items_per_world, max_profile_vars] tensor
        - item_profile_map: {profile_name → {var_name → tensor_index}}

        Item storage is profile-agnostic: all profiles share the same tensor layout
        using max_profile_vars across all profiles. Unused slots are masked.
        """
        item_vars = [v for v in self._definitions.values() if v.scope == VariableScope.ITEM]
        if item_vars:
            raise ValueError(
                "Item-scoped state requires an item arena and a declared item profile; it cannot enter ordinary registry storage."
            )

        if self.max_items > 0 and not self.item_profiles:
            raise ValueError("Item VFS requested (max_items>0) but no item_profiles were provided.")

        if not self.item_profiles or self.max_items == 0:
            self.item_vfs = None
            self.item_profile_map = {}
            return

        max_vars = 0
        for profile in self.item_profiles.values():
            max_vars = max(max_vars, len(profile.variables))

        # The arena is one row per item slot of every world: N * C * V elements. It grows
        # with the batch, so it shares the tensor-variable allocation guardrail.
        arena_elements = self.max_items * max_vars
        if arena_elements > self._max_tensor_elements:
            raise ValueError(
                f"Item arena [{self.num_worlds} worlds x {self.items_per_world} item slots, {max_vars} profile variables] "
                f"needs {arena_elements} elements, which exceeds max supported elements ({self._max_tensor_elements}). "
                "Reduce the world batch size, items.arena_capacity or the number of variables in the largest item group."
            )

        self.item_vfs = torch.zeros(
            (self.max_items, max_vars),
            dtype=torch.float32,
            device=self.device,
        )

        for profile_name, profile in self.item_profiles.items():
            var_map = {}
            type_map = {}
            for idx, var in enumerate(profile.variables):
                var_map[var.name] = idx
                type_map[var.name] = getattr(var, "type", "scalar")
            self.item_profile_map[profile_name] = var_map
            self.item_profile_type_map[profile_name] = type_map

    def get_access_policy(self, variable_id: str) -> StaticAccessPolicy:
        """Return the validated runtime policy, independent of mutable DTO lists."""
        return self._access_policies[variable_id]

    def get_item_access_policy(self, profile_name: str, variable_id: str) -> StaticAccessPolicy:
        """Return the qualified policy; shared arena columns are not variable identity."""
        return self._item_access_policies[(profile_name, variable_id)]

    @staticmethod
    def _validate_actor(actor: str, operation: str, identifier: str) -> None:
        if not isinstance(actor, str) or actor not in ("engine", "agent"):
            raise PermissionError(
                f"Unknown actor '{actor}' for {operation} of variable '{identifier}'; supported roles are engine and agent"
            )

    def authorize_read(self, variable_id: str, *, reader: str) -> None:
        """Authorize an ordinary read without touching storage."""
        self._validate_actor(reader, "read", variable_id)
        policy = self.get_access_policy(variable_id)
        if reader not in policy.readable_by:
            raise PermissionError(
                f"Actor '{reader}' is not allowed to read {self._definitions[variable_id].scope} variable '{variable_id}'"
            )

    def authorize_write(self, variable_id: str, *, writer: str) -> None:
        """Authorize an attempted ordinary write, even if its value is unchanged."""
        self._validate_actor(writer, "write", variable_id)
        if writer not in self.get_access_policy(variable_id).writable_by:
            raise PermissionError(f"Actor '{writer}' is not allowed to write variable '{variable_id}'")

    def authorize_item_read(self, profile_name: str, variable_id: str, *, reader: str) -> None:
        """Authorize a qualified item read without accessing the arena."""
        self._validate_actor(reader, "read", f"{profile_name}.{variable_id}")
        if reader not in self.get_item_access_policy(profile_name, variable_id).readable_by:
            raise PermissionError(f"Actor '{reader}' is not allowed to read item variable '{profile_name}.{variable_id}'")

    def authorize_item_write(self, profile_name: str, variable_id: str, *, writer: str) -> None:
        """Authorize a qualified item write before arena mutation."""
        self._validate_actor(writer, "write", f"{profile_name}.{variable_id}")
        if writer not in self.get_item_access_policy(profile_name, variable_id).writable_by:
            raise PermissionError(f"Actor '{writer}' is not allowed to write item variable '{profile_name}.{variable_id}'")

    def _validate_item_row(self, profile_name: str, vfs_index: int) -> None:
        if not 0 <= vfs_index < self.max_items:
            raise IndexError(f"Item row {vfs_index} is outside the declared arena")
        actual = self.item_vfs_index_to_profile.get(vfs_index)
        if actual != profile_name:
            raise PermissionError(f"Item row {vfs_index} has profile '{actual}', not '{profile_name}'")

    def _initialize_item_row(self, profile_name: str, vfs_index: int) -> None:
        """Trusted allocation lifecycle; authored overrides use checked write_item."""
        if self.item_vfs is None:
            raise RuntimeError("Item VFS storage not allocated")
        self.item_vfs[vfs_index].zero_()
        profile = self.item_profiles[profile_name]
        for variable in profile.variables:
            if variable.initial_value is not None:
                self.item_vfs[vfs_index, self.item_profile_map[profile_name][variable.name]] = float(variable.initial_value)

    def write_item(self, profile_name: str, var_name: str, value: float | torch.Tensor, vfs_index: int, *, writer: str) -> None:
        """Write item variable value.

        Args:
            profile_name: Compiled profile name matching the item group (e.g., "medkit", "apple")
            var_name: Variable name
            value: New value
            vfs_index: Item VFS index (row in item_vfs tensor)

        Raises:
            RuntimeError: If item storage not allocated
            KeyError: If profile or variable not found
        """
        self.authorize_item_write(profile_name, var_name, writer=writer)
        self._validate_item_row(profile_name, vfs_index)
        if self.item_vfs is None:
            raise RuntimeError("Item VFS storage not allocated")
        if profile_name not in self.item_profile_map:
            raise KeyError(f"Item profile '{profile_name}' not found. Available: {list(self.item_profile_map.keys())}")
        profile_vars = self.item_profile_map[profile_name]
        if var_name not in profile_vars:
            raise KeyError(f"Variable '{var_name}' not found in profile '{profile_name}'. Available: {list(profile_vars.keys())}")
        var_idx = profile_vars[var_name]
        var_type = self.get_item_variable_type(profile_name, var_name)
        if var_type in BATCH_ROW_REFERENCE_TYPES:
            ref = int(value.item() if isinstance(value, torch.Tensor) else value)
            world = self.item_world(vfs_index)
            if var_type == "agent_ref":
                in_world, named, owned = ref == world, f"agent {ref}", f"world {world}'s agent ({world})"
            else:
                in_world = world * self.items_per_world <= ref < (world + 1) * self.items_per_world
                named, owned = f"item row {ref}", f"a row of world {world}"
            if ref != -1 and not in_world:
                raise RuntimeError(
                    f"Engine defect: {var_type} '{profile_name}.{var_name}' on item row {vfs_index} (world {world}) names "
                    f"{named}, which is not {owned} and not null (-1); worlds are independent"
                )
        self.item_vfs[vfs_index, var_idx] = value

    def read_item(self, profile_name: str, var_name: str, vfs_index: int, *, reader: str) -> float:
        """Read item variable value.

        Args:
            profile_name: Compiled profile name matching the item group (e.g., "medkit", "apple")
            var_name: Variable name
            vfs_index: Item VFS index (row in item_vfs tensor)

        Returns:
            Variable value as Python float

        Raises:
            RuntimeError: If item storage not allocated
            KeyError: If profile or variable not found
        """
        self.authorize_item_read(profile_name, var_name, reader=reader)
        self._validate_item_row(profile_name, vfs_index)
        if self.item_vfs is None:
            raise RuntimeError("Item VFS storage not allocated")
        if profile_name not in self.item_profile_map:
            raise KeyError(f"Item profile '{profile_name}' not found. Available: {list(self.item_profile_map.keys())}")
        profile_vars = self.item_profile_map[profile_name]
        if var_name not in profile_vars:
            raise KeyError(f"Variable '{var_name}' not found in profile '{profile_name}'. Available: {list(profile_vars.keys())}")
        var_idx = profile_vars[var_name]
        return self.item_vfs[vfs_index, var_idx].item()

    def read_item_rows(self, var_name: str, rows: Sequence[tuple[str, int]], *, reader: str) -> torch.Tensor:
        """Gather a shared member by (profile, arena row) in the caller's order.

        Each profile can put the same member in a different column. Check every
        binding before touching storage, then restore the declared storage dtype.
        """
        if not rows or len(rows) > self._max_tensor_elements:
            raise ValueError(f"Invalid item read batch size {len(rows)}")
        columns: dict[str, int] = {}
        for profile, index in rows:
            if profile not in columns:
                self.authorize_item_read(profile, var_name, reader=reader)
                columns[profile] = self.item_profile_map[profile][var_name]
            self._validate_item_row(profile, index)
        if self.item_vfs is None:
            raise RuntimeError("Item VFS storage not allocated")
        types = {self.item_profile_type_map[profile][var_name] for profile in columns}
        if len(types) != 1:
            raise ValueError(f"Item member {var_name!r} must have one type across all selected profiles")
        indices = torch.tensor([index for _, index in rows], dtype=torch.long, device=self.device)
        if len(columns) == 1:
            values = self.item_vfs[:, columns[rows[0][0]]].index_select(0, indices)
        else:
            offsets = torch.tensor([columns[profile] for profile, _ in rows], dtype=torch.long, device=self.device)
            values = self.item_vfs[indices, offsets]
        return values.to(dtype=storage_dtype(types.pop()))

    def register_item_instance(self, vfs_index: int, profile_name: str) -> None:
        """Register mapping from vfs_index to profile for an item instance.

        Args:
            vfs_index: Item VFS index
            profile_name: Item profile name

        Raises:
            ValueError: If profile not found
        """
        if profile_name not in self.item_profile_map:
            raise ValueError(f"Profile '{profile_name}' not found. Available: {list(self.item_profile_map.keys())}")
        self.item_vfs_index_to_profile[vfs_index] = profile_name

    def unregister_item_instance(self, vfs_index: int) -> None:
        """Unregister item instance when despawned.

        Args:
            vfs_index: Item VFS index
        """
        self.item_vfs_index_to_profile.pop(vfs_index, None)

    def get_item_variable_type(self, profile_name: str, variable_id: str) -> str | None:
        """Return declared type for an item-scoped variable."""
        return self.item_profile_type_map.get(profile_name, {}).get(variable_id)

    def item_world(self, vfs_index: int) -> int:
        """The world an item-arena row belongs to (row = world * items_per_world + slot)."""
        if not 0 <= vfs_index < self.max_items:
            raise IndexError(f"Item row {vfs_index} is outside the declared arena [0, {self.max_items})")
        return item_row_world(vfs_index, self.items_per_world)

    def get_item_profile_for_index(self, vfs_index: int) -> str | None:
        """Return profile name for a given item VFS index (if registered)."""
        return self.item_vfs_index_to_profile.get(vfs_index)
