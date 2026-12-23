"""ItemManager for spawning/despawning items and managing lifecycle."""

from __future__ import annotations

import hashlib
import logging
import math
import os
from collections import Counter
from collections.abc import Iterable, Iterator, Set
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal

import torch

if TYPE_CHECKING:
    from townlet.config.items_config import ItemAppearanceRuleConfig, ItemsAppearanceConfig
    from townlet.effects.scheduler import Scheduler
    from townlet.substrate.base import SpatialSubstrate
    from townlet.vfs.random_draws import VFSWorldContext
    from townlet.vfs.registry import VariableRegistry

from townlet.config.items_config import (
    FixedItemPlacement,
    GridItemPlacement,
    NormalSchedule,
    PeriodicSchedule,
    PoissonSchedule,
    RandomItemPlacement,
    ScriptedItemPlacement,
    ScriptedSpawnEvent,
    TimeWindowSchedule,
)
from townlet.config.world_roster import canonical_bytes
from townlet.effects.programs import ItemCatalogProgram
from townlet.items.instance import ItemInstance, SpatialParent, SpawnPosition
from townlet.substrate.grid_geometry import DiscreteGridSubstrate
from townlet.vfs.collections import CollectionStore
from townlet.vfs.namespace import SPAWN_PREDICATE, Namespace, bind_reads
from townlet.vfs.registry import item_row_world
from townlet.vfs.schema import VariableDef, VariableScope
from townlet.world.expression.context import ExecutionContext as ExprExecutionContext
from townlet.world.expression.domain import Typed
from townlet.world.expression.evaluator import FoldedEvaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.references import ENTITY_NAMES

__all__ = ["ItemManager", "SpawnChecks", "SpawnPredicateReads", "WorldItemState"]


class SpawnPredicateReads:
    """What an item spawn predicate (`when:`) may read, and the runtime values behind it.

    One resolver owns both sides: `namespace()` is the compiler's
    symbol table, read in the `SPAWN_PREDICATE` context, and `context()` serves exactly
    the registry scopes that context admits, through the same reference grammar. A
    predicate reads a global- or agent-scope variable (a meter among them) by its bare
    id, and the engine clock as `tick`; every other spelling refuses at compile with
    the canonical one named.

    Global and agent reads both yield one value per world (S1: one agent per world),
    and items are per world too, so the predicate is evaluated per world
    (`SpawnChecks` keeps one row per world): each world decides its own spawn. There is
    no reduction across worlds.
    """

    CONTEXT = SPAWN_PREDICATE

    @staticmethod
    def namespace(*, variables: Iterable[VariableDef]) -> Namespace:
        """The compile-time symbol table over the same registry roster the runtime registry holds."""
        return Namespace.of_registry(variables, item_profiles={})

    @classmethod
    def context(
        cls,
        *,
        frame: Frame,
        registry: VariableRegistry,
        device: torch.device,
    ) -> ExprExecutionContext:
        """The runtime evaluation context: every variable of an admitted scope, by bare id."""
        values: dict[str, torch.Tensor] = {}
        for variable_id, variable in registry.variables.items():
            if VariableScope(variable.scope) in cls.CONTEXT.variable_scopes:
                values[variable_id] = registry.get(variable_id, reader="engine")
        ns = cls.namespace(variables=registry.variables.values())
        return ExprExecutionContext(
            frame,
            bind_reads(frame, ns.entries(cls.CONTEXT), values),
            device,
            None,
            None,
            None,
            None,
            None,
            substrate=None,
            variable_bounds=registry.variable_bounds,
            day_length=registry.day_length,
            interactions=None,
            collection_read=None,
        )


class SpawnChecks:
    """One tick's spawn predicates, each evaluated once for the batch and judged row by row.

    The first world to consult a rule evaluates it for every world, and the values and
    their validity reach the host in one transfer. A row outside its domain raises only
    when its own world consults the rule, so a world that is waiting, exhausted, refused
    by its schedule or already stopped cannot fail another. Creating an object writes no
    variable a predicate can read, so every world consults the state it would read alone.
    """

    def __init__(self, manager: ItemManager, current_tick: int) -> None:
        self._manager = manager
        self._tick = current_tick
        self._rules: dict[str, tuple[FoldedEvaluator, Typed, list[bool], list[bool]]] = {}

    def admits(self, rule: ItemAppearanceRuleConfig, world: int) -> bool:
        """Whether `rule`'s predicate holds in `world`. Call it only when the world is making the attempt."""
        if rule.when_ast is None:
            if rule.when is not None:
                raise RuntimeError("Spawn condition provided without compiled AST. Run UniverseCompiler before using spawn conditions.")
            return True
        if rule.item_type not in self._rules:
            self._rules[rule.item_type] = self._evaluate(rule)
        evaluator, result, holds, invalid = self._rules[rule.item_type]
        if invalid[world]:
            consulting = torch.arange(len(invalid), device=self._manager.device) == world
            site = f"spawn predicate for {rule.item_type} at tick {self._tick}"
            evaluator.check_live(result, site=site, live=consulting, world_offset=0)
        return holds[world]

    def _evaluate(self, rule: ItemAppearanceRuleConfig) -> tuple[FoldedEvaluator, Typed, list[bool], list[bool]]:
        manager = self._manager
        assert rule.when_ast is not None
        if manager.vfs_registry is None:
            raise RuntimeError("Spawn conditions read registry state; this item manager has no VFS registry")
        frame = Frame(manager.num_worlds, ())
        context = SpawnPredicateReads.context(frame=frame, registry=manager.vfs_registry, device=manager.device)
        evaluator = FoldedEvaluator(frame, context, manager.vfs_registry.program_literals)
        result = evaluator.evaluate(rule.when_ast)
        assert isinstance(result.value, torch.Tensor)
        values = frame.settle(result.value, result.rank)
        if result.poison is None:
            return evaluator, result, values.tolist(), [False] * manager.num_worlds
        holds, invalid = torch.stack((values, frame.settle(result.poison, 0))).tolist()
        return evaluator, result, holds, invalid


class FreeRows(Set[int]):
    """One world's unoccupied arena rows, lowest first. A row never used costs nothing to hold."""

    def __init__(self, start: int, stop: int) -> None:
        self._next, self._stop = start, stop  # Every row from _next on has never been taken.
        self._returned: list[int] = []

    def __contains__(self, row: object) -> bool:
        return isinstance(row, int) and (self._next <= row < self._stop or row in self._returned)

    def __iter__(self) -> Iterator[int]:
        return chain(sorted(self._returned), range(self._next, self._stop))

    def __len__(self) -> int:
        return len(self._returned) + self._stop - self._next

    def add(self, row: int) -> None:
        heappush(self._returned, row)

    def take_lowest(self) -> int:
        if self._returned:
            return heappop(self._returned)
        self._next += 1
        return self._next - 1

    def copy(self) -> FreeRows:
        copied = FreeRows(self._next, self._stop)
        copied._returned = self._returned.copy()
        return copied


@dataclass
class WorldItemState:
    """One world's item lifecycle (S1: the batch is independent single-agent worlds).

    Every field is per world: occupancy, the world's arena rows, cooldowns, respawn
    timers, rule spawn counts and script cursors. `free_rows` holds FLAT item-arena
    rows of this world (`world * items_per_world + slot`), so an allocated row is
    globally unique and effect/expression row keys stay valid without a world beside them.
    """

    free_rows: FreeRows
    next_instance_ordinal: int
    capacity_refusals: Counter[str]
    by_row: dict[int, ItemInstance]  # every live instance, including unplaced objects
    #: The same instances counted by item type, so comparing by_row already compares this.
    live: Counter[str] = field(metadata={"runtime": True})
    attachments: dict[int, SpatialParent]  # child instance ID to its current spatial parent
    active: dict[int, ItemInstance] = field(default_factory=dict)  # placed, by instance id in placement order
    position_index: dict[tuple[int, ...] | tuple[float, ...], set[int]] = field(default_factory=dict)
    cooldown_until: dict[str, int] = field(default_factory=dict)
    respawn_timers: dict[str, int] = field(default_factory=dict)
    pending_initial_rules: set[int] = field(default_factory=set)
    rule_spawn_counts: dict[str, int] = field(default_factory=dict)
    # Per scripted rule (by rule key): index of its first event not yet due, into the
    # rule's tick-ordered script (`ItemManager._scripts`).
    script_cursor: dict[str, int] = field(default_factory=dict)


class ItemManager:
    """Manages every world's items: one compiled catalog, per-world lifecycle state.

    Items are per world (S1, 2026-10-25): world `w` owns arena rows
    `[w * items_per_world, (w + 1) * items_per_world)` and its own `WorldItemState`.
    Placement and collection membership are independent. Each live object owns a
    row until despawn. References use its unique episode instance id, so they
    cannot follow that row into its next occupant.
    """

    def __init__(
        self,
        catalog: ItemCatalogProgram,
        *,
        items_per_world: int,
        world_context: VFSWorldContext,
        substrate: SpatialSubstrate,
        device: torch.device | str,
        vfs_registry: VariableRegistry | None = None,
        effect_manager: Any | None = None,
        scheduler: Scheduler,
    ) -> None:
        """Initialize ItemManager.

        Args:
            catalog: Lowered item catalog with device-independent interaction programs
            items_per_world: Arena rows per world (the group table's `arena_rows`)
            world_context: Environment-owned training seed, lane binding and episode sequences
            substrate: The world's substrate; placement and co-location ask it
            device: PyTorch device
            vfs_registry: VFS registry for item state storage
            scheduler: The environment's delayed-work scheduler; an item's pending blocks
                are cancelled when it despawns

        Despawning an instance clears incoming references and its own collection
        members before its row is released.
        """
        if items_per_world < 0:
            raise ValueError(f"items_per_world must be >= 0, got {items_per_world}")
        if items_per_world != catalog.arena_capacity:
            raise ValueError(f"ItemManager arena size {items_per_world} disagrees with catalog capacity {catalog.arena_capacity}")
        num_worlds = len(world_context.world_ids)
        if vfs_registry is not None and (vfs_registry.items_per_world, vfs_registry.num_worlds) != (items_per_world, num_worlds):
            raise ValueError(
                f"ItemManager arena ({num_worlds} worlds x {items_per_world} rows) disagrees with the registry's "
                f"({vfs_registry.num_worlds} x {vfs_registry.items_per_world})"
            )
        self.catalog = catalog
        self.items_per_world = items_per_world
        self.num_worlds = num_worlds
        self.substrate = substrate
        self.device = torch.device(device) if isinstance(device, str) else device
        self.vfs_registry = vfs_registry  # Store VFS registry
        self.effect_manager = effect_manager
        self.scheduler = scheduler
        self._debug_items = os.getenv("HAMLET_DEBUG_ITEMS", "").strip().lower() in {"1", "true", "yes", "on"}
        self._logger = logging.getLogger("hamlet.items")

        self.compiled_item_types = catalog.item_types
        # Every live instance in this episode, across worlds, by unique id.
        self.live_items: dict[int, ItemInstance] = {}
        self.worlds: list[WorldItemState] = [self._fresh_world(world) for world in range(num_worlds)]
        self.collections = CollectionStore(self, catalog.collections, world_context)
        if catalog.projection is not None and self.collections.spec(0, catalog.projection, owner=None).kind != "agent":
            raise ValueError("An item projection requires an agent collection")
        self.world_rngs = self._world_generators(world_context)

        # Appearance config for periodic respawning (shared rules; state is per world).
        self.appearance_config: ItemsAppearanceConfig | None = None
        self._rule_keys: dict[int, str] = {}
        # Each scripted rule's events in tick order (stable: authored order within a tick).
        self._scripts: dict[str, list[ScriptedSpawnEvent]] = {}

    def _world_generators(self, context: VFSWorldContext) -> list[torch.Generator]:
        """Bind independent item streams to the episode identities in current lane order."""
        if len(context.world_ids) != self.num_worlds:
            raise ValueError("Item RNG world binding must match the item arena size")
        generators = []
        for world_id, sequence in zip(context.world_ids, context.world_episode_seqs, strict=True):
            material = canonical_bytes(("items", context.training_seed, sequence, world_id))
            digest = hashlib.blake2b(material, digest_size=8).digest()
            seed = int.from_bytes(digest, "little") & ((1 << 63) - 1)
            generators.append(torch.Generator(device=self.device).manual_seed(seed))
        return generators

    def _fresh_world(self, world: int) -> WorldItemState:
        base = world * self.items_per_world
        return WorldItemState(
            free_rows=FreeRows(base, base + self.items_per_world),
            next_instance_ordinal=0,
            capacity_refusals=Counter(),
            by_row={},
            live=Counter(),
            attachments={},
        )

    def _log_items(self, message: str, **kwargs: Any) -> None:
        """Emit debug logs when HAMLET_DEBUG_ITEMS is enabled."""
        if not self._debug_items:
            return
        self._logger.debug("%s %s", message, " ".join(f"{name}={value}" for name, value in kwargs.items()))

    # -- worlds -----------------------------------------------------------------------

    @staticmethod
    def world_of_agent(agent_idx: int) -> int:
        """The world agent `agent_idx` lives in. S1: one agent per world, world i = agent i."""
        return agent_idx

    def world_of(self, item: ItemInstance) -> int:
        """The world an item instance lives in, from its flat arena row."""
        return item_row_world(item.vfs_index, self.items_per_world)

    def world_state(self, world: int) -> WorldItemState:
        if not 0 <= world < self.num_worlds:
            raise IndexError(f"World {world} is outside the batch [0, {self.num_worlds})")
        return self.worlds[world]

    def items_in_world(self, world: int) -> list[ItemInstance]:
        """Every live item of `world`, placed or unplaced, in arena-row order."""
        by_row = self.world_state(world).by_row
        return [by_row[row] for row in sorted(by_row)]

    def capacity_refusals(self) -> Counter[tuple[int, str]]:
        """Episode telemetry, including spawns refused during level initialization."""
        return Counter(
            {(world, group): count for world, state in enumerate(self.worlds) for group, count in state.capacity_refusals.items()}
        )

    def item_at_row(self, vfs_index: int) -> ItemInstance | None:
        """The live instance holding arena row `vfs_index`, if any."""
        if not 0 <= vfs_index < self.num_worlds * self.items_per_world:
            raise IndexError(f"Item row {vfs_index} is outside the arena")
        return self.world_state(item_row_world(vfs_index, self.items_per_world)).by_row.get(vfs_index)

    def is_placed(self, item: ItemInstance) -> bool:
        """Whether this exact instance participates in spatial selection."""
        return self.world_state(self.world_of(item)).active.get(item.instance_id) is item

    def projected_slot(self, item: ItemInstance) -> int | None:
        """The slot exposed for this instance by the declared agent collection."""
        projection = self.catalog.projection
        if projection is None:
            return None
        return self.collections.slot_of(self.world_of(item), projection, item, owner=None)

    def _spatial_root(self, world: int, item: ItemInstance, *, child: ItemInstance | None) -> ItemInstance | int | None:
        """Return a live root, including a detached one. Reject cycles and foreign links."""
        state = self.worlds[world]
        # A valid path visits at most one more object than there are attachment edges.
        for _ in range(len(state.attachments) + 1):
            if item is child or state.by_row.get(item.vfs_index) is not item or self.live_items.get(item.instance_id) is not item:
                return None
            parent = state.attachments.get(item.instance_id)
            if parent is None:
                return item
            if parent.kind == "agent":
                return world if parent.identifier == world else None
            ancestor = self.live_items.get(parent.identifier)
            if ancestor is None:
                return None
            item = ancestor
        return None

    def spatial_origin(self, item: ItemInstance) -> tuple[int, ...] | tuple[float, ...] | int | None:
        """Resolve current coordinates, the moving agent's row, or no spatial origin."""
        if self.live_items.get(item.instance_id) is not item:
            return None
        root = self._spatial_root(self.world_of(item), item, child=None)
        if isinstance(root, ItemInstance):
            return root.position if self.is_placed(root) else None
        return root

    def items_at(self, world: int, position: torch.Tensor) -> list[ItemInstance]:
        """Placed items of `world` co-located with `position`, in placement order.

        Co-location is the substrate's own predicate (`is_on_position`): exact on a grid,
        within the interaction radius on a continuous space, always on aspatial.
        """
        active = list(self.world_state(world).active.values())
        if not active:
            return []
        dtype = self.substrate.position_dtype
        item_positions = torch.tensor([list(item.position) for item in active], dtype=dtype, device=position.device)
        item_positions = item_positions.reshape(len(active), self.substrate.position_dim)
        here = self.substrate.is_on_position(item_positions, position.to(dtype=dtype))
        return [item for item, on in zip(active, here.tolist(), strict=True) if on]

    def reset_state(self, world_context: VFSWorldContext) -> None:
        """Clear item state and start the streams for the incoming episode."""
        self.world_rngs = self._world_generators(world_context)
        self.live_items.clear()
        self.collections.reset(world_context)
        self.worlds = [self._fresh_world(world) for world in range(self.num_worlds)]
        self.appearance_config = None
        self._rule_keys.clear()
        self._scripts.clear()

        if self.vfs_registry is not None:
            self.vfs_registry.item_vfs_index_to_profile.clear()
            if self.vfs_registry.item_vfs is not None:
                self.vfs_registry.item_vfs.zero_()

    # -- positions --------------------------------------------------------------------

    def _position_key(self, position: Iterable[Any] | torch.Tensor) -> tuple[int, ...] | tuple[float, ...]:
        """A position in the substrate's own dtype: integer cells, or float coordinates."""
        values = position.tolist() if isinstance(position, torch.Tensor) else list(position)
        if self.substrate.position_dtype.is_floating_point:
            return tuple(float(x) for x in values)
        return tuple(int(round(float(x))) for x in values)

    def _position_occupied(self, world: int, position: tuple[int, ...] | tuple[float, ...]) -> bool:
        """Check whether a position is occupied by an active item of `world` (O(1) lookup)."""
        return bool(self.world_state(world).position_index.get(position))

    def _index_position(self, state: WorldItemState, item: ItemInstance) -> None:
        state.position_index.setdefault(self._position_key(item.position), set()).add(item.instance_id)

    def _unindex_position(self, state: WorldItemState, item: ItemInstance) -> None:
        key = self._position_key(item.position)
        ids = state.position_index.get(key)
        if ids is not None:
            ids.discard(item.instance_id)
            if not ids:
                del state.position_index[key]

    def find_spawn_location(
        self,
        world: int,
        strategy: str,
        origin: tuple[int, ...] | tuple[float, ...] | None = None,
        explicit: tuple[int, ...] | tuple[float, ...] | None = None,
        retries: int = 3,
    ) -> tuple[int, ...] | tuple[float, ...]:
        """Resolve a spawn position in `world`; fail fast on unsupported inputs."""
        if strategy in ENTITY_NAMES:
            if origin is None:
                raise RuntimeError(f"Origin required for strategy '{strategy}'")
            return self._position_key(origin)

        if strategy == "explicit":
            if explicit is None:
                raise RuntimeError("Explicit coordinates required for strategy 'explicit'")
            return self._position_key(explicit)

        if strategy == "random":
            if origin is None:
                raise RuntimeError("Origin required for strategy 'random'")
            dim = self.substrate.position_dim
            dtype = self.substrate.position_dtype
            base = torch.tensor([list(self._position_key(origin))], dtype=dtype, device=self.device).reshape(1, dim)
            occupied = self.world_state(world).position_index
            generator = self.world_rngs[world]
            before = generator.get_state()
            for _ in range(retries):
                # A unit step per axis, through the substrate's own boundary rule.
                step = torch.randint(-1, 2, (1, dim), device=self.device, generator=generator).to(dtype=dtype)
                candidate = self._position_key(self.substrate.apply_movement(base.clone(), step)[0])
                if not occupied.get(candidate):
                    return candidate
            generator.set_state(before)
            raise RuntimeError("Failed to find free position for random spawn_item after retries")

        raise RuntimeError(f"Unsupported spawn strategy '{strategy}'")

    # -- lifecycle --------------------------------------------------------------------

    def _authorize_spawn_state(self, item_type: str, initial_state: dict[str, float] | None) -> dict[str, float]:
        """Resolve and authorize complete overrides without allocating an item."""
        item_def = next((item for item in self.catalog.item_types if item.id == item_type), None)
        if item_def is None:
            raise KeyError(f"Unknown item type: {item_type}")
        overrides: dict[str, float] = {}
        if self.vfs_registry is not None and item_def.item_profile:
            profile_name = item_def.item_profile
            if profile_name not in self.vfs_registry.item_profile_map:
                raise ValueError(f"VFS profile '{profile_name}' not found in registry")
            if self.vfs_registry.item_vfs is None:
                raise ValueError("Item VFS storage not allocated in registry")
            for var_name, value in (initial_state or {}).items():
                self.vfs_registry.authorize_item_write(profile_name, var_name, writer="engine")
                overrides[var_name] = float(value)
        elif initial_state:
            raise ValueError("Item initial_state requires a declared VFS profile and registry")

        return overrides

    def spawn_item(
        self,
        world: int,
        item_type: str,
        position: Iterable[Any] | torch.Tensor | SpawnPosition,
        current_tick: int,
        initial_state: dict[str, float] | None = None,
    ) -> ItemInstance | None:
        """Spawn a new item instance into `world`.

        Args:
            world: The world the item lives in
            item_type: Item type ID from catalog
            position: Spawn position (grid or continuous coords)
            current_tick: Current environment tick
            initial_state: Optional VFS state overrides (e.g., {"durability": 50.0})

        Returns:
            ItemInstance if spawned, None if the world is at capacity or on cooldown
        """
        state = self.world_state(world)
        item_def = next((t for t in self.catalog.item_types if t.id == item_type), None)
        if item_def is None:
            raise KeyError(f"Unknown item type: {item_type}")
        # One row per live object, however many references point to it.
        if state.live[item_type] >= item_def.capacity:
            state.capacity_refusals[item_type] += 1
            return None

        # Ground capacity is the declared max_items_in_world; the arena (free_rows,
        # checked below) also holds the world's unplaced items.
        if len(state.active) >= self.catalog.max_items_in_world:
            return None

        # Check cooldown
        if item_type in state.cooldown_until and current_tick < state.cooldown_until[item_type]:
            return None  # Still on cooldown

        overrides = self._authorize_spawn_state(item_type, initial_state)

        # Allocate an arena row of this world
        if not state.free_rows:
            return None  # No VFS slots available
        if isinstance(position, SpawnPosition):
            coordinates = self.find_spawn_location(world, position.strategy, position.origin, position.explicit)
        else:
            coordinates = self._position_key(position)
        # Row selection depends only on available membership, which a refused
        # effect cascade can restore.
        vfs_index = state.free_rows.take_lowest()

        # Initialize item VFS state from profile defaults + initial_state overrides
        if self.vfs_registry is not None and item_def.item_profile:
            profile_name = item_def.item_profile

            self.vfs_registry._initialize_item_row(profile_name, vfs_index)
            self.vfs_registry.register_item_instance(vfs_index, profile_name)

            # Authored overrides are writes, including overrides equal to a default.
            for var_name, value in overrides.items():
                self.vfs_registry.write_item(profile_name, var_name, value, vfs_index, writer="engine")

        # Interleave the worlds' disjoint ID sequences. A spawn in another
        # world cannot change a collection reference or an attachment here.
        instance = ItemInstance(
            item_type=item_type,
            instance_id=state.next_instance_ordinal * self.num_worlds + world,
            position=coordinates,
            vfs_index=vfs_index,
            item_profile=item_def.item_profile,  # Assign VFS profile from item type
            name=item_def.name,
            icon=item_def.icon,
            spawn_tick=current_tick,
            duration_total=item_def.duration,
            duration_remaining=item_def.duration,
        )
        state.next_instance_ordinal += 1

        state.active[instance.instance_id] = instance
        state.by_row[instance.vfs_index] = instance
        state.live[item_type] += 1
        self.live_items[instance.instance_id] = instance
        self.collections.register(instance)
        self._index_position(state, instance)

        self._log_items(
            "spawn_item",
            instance_id=instance.instance_id,
            item_type=item_type,
            world=world,
            position=instance.position,
            vfs_index=vfs_index,
        )
        return instance

    def attach_item(self, instance_id: int, *, index: int, is_item: bool) -> ItemInstance | None:
        """Follow a live parent in this world. A rejected reparenting leaves the old origin intact."""
        item = self.live_items.get(instance_id)
        if item is None or type(index) is not int:
            return None
        world = self.world_of(item)
        state = self.worlds[world]
        if is_item:
            parent = state.by_row.get(index)
            if parent is None or self._spatial_root(world, parent, child=item) is None:
                return None
            link = SpatialParent("item", parent.instance_id)
        else:
            if index != world:
                return None
            link = SpatialParent("agent", index)
        self.unplace(instance_id)
        state.attachments[instance_id] = link
        return item

    def unplace(self, instance_id: int) -> ItemInstance | None:
        """Disconnect an object's origin without changing its lifetime or references."""
        item = self.live_items.get(instance_id)
        if item is None:
            return None
        state = self.worlds[self.world_of(item)]
        state.attachments.pop(instance_id, None)
        if state.active.pop(instance_id, None) is not None:
            self._unindex_position(state, item)
        return item

    def place_item(
        self,
        instance_id: int,
        position: Iterable[Any] | torch.Tensor,
    ) -> ItemInstance | None:
        """Place or reposition an existing instance. Spawn limits apply only to creation."""
        item = self.live_items.get(instance_id)
        if item is None:
            return None
        state = self.worlds[self.world_of(item)]
        destination = self._position_key(position)
        state.attachments.pop(instance_id, None)
        if instance_id in state.active:
            self._unindex_position(state, item)
        state.active[instance_id] = item
        item.position = destination
        self._index_position(state, item)
        return item

    def despawn_item(self, instance_id: int, current_tick: int) -> None:
        """Despawn an item from its world (placed or unplaced).

        Args:
            instance_id: Item instance ID to despawn
            current_tick: Current tick (for cooldown tracking)
        """
        item = self.live_items.get(instance_id)
        if item is None:
            return  # Item not found
        world = self.world_of(item)
        state = self.worlds[world]
        self.collections.purge(item)
        self.unplace(instance_id)
        for child, parent in tuple(state.attachments.items()):
            if parent.kind == "item" and parent.identifier == instance_id:
                del state.attachments[child]
        del self.live_items[instance_id]
        del state.by_row[item.vfs_index]
        state.live[item.item_type] -= 1

        # Unregister item instance from VFS registry
        if self.vfs_registry is not None:
            self.vfs_registry.unregister_item_instance(item.vfs_index)

        # Discard the item's live effects and delayed work before its row is freed: an
        # effect or a delayed block outliving its item would read an unregistered row (and
        # kill the batch).
        if self.effect_manager is not None:
            self.effect_manager.discard_item_effects(item.vfs_index)
        self.scheduler.cancel(scope="item", entity_id=item.vfs_index)

        state.free_rows.add(item.vfs_index)

        # Set cooldown if configured
        item_def = next(t for t in self.catalog.item_types if t.id == item.item_type)
        if item_def.cooldown is not None:
            state.cooldown_until[item.item_type] = current_tick + item_def.cooldown

        # Set respawn timer if configured in appearance config
        # Note: Timer is per (world, item_type), not per instance. If multiple items
        # of the same type despawn, only the most recent despawn triggers respawn.
        if self.appearance_config is not None:
            rule = next(
                (r for r in self.appearance_config.items if r.item_type == item.item_type),
                None,
            )
            if rule is not None:
                self._arm_respawn_timer(world, rule, current_tick)

        self._log_items(
            "despawn_item",
            instance_id=instance_id,
            item_type=item.item_type,
            world=world,
            vfs_index=item.vfs_index,
            current_tick=current_tick,
        )

    def _successes_left(self, world: int, rule: ItemAppearanceRuleConfig) -> int | None:
        """How many more objects `rule` may place in `world`, or None without a cumulative limit."""
        if rule.max_total is None:
            return None
        return rule.max_total - self.worlds[world].rule_spawn_counts[self._rule_keys[id(rule)]]

    def _arm_respawn_timer(self, world: int, rule: ItemAppearanceRuleConfig, current_tick: int) -> None:
        """Set the deadline of the rule's one pending replacement in `world` from its declared schedule.

        Called when an item despawns, when a level-start batch is refused by its `when:`
        and when a due replacement is refused for any reason. Every deadline is relative to
        `current_tick`, so a refused periodic replacement waits a whole period. A rule
        without a schedule queues nothing, and neither does a scripted rule: its script is
        its whole spawn list (`_fire_script`). A rule that has spent `max_total` queues
        nothing and draws no delay.
        """
        if self._successes_left(world, rule) == 0:
            return
        timers = self.worlds[world].respawn_timers
        schedule = rule.schedule
        if isinstance(schedule, PeriodicSchedule):
            timers[rule.item_type] = current_tick + schedule.period
        elif isinstance(schedule, NormalSchedule):
            timers[rule.item_type] = current_tick + self._normal_delay(world, schedule)
        elif isinstance(schedule, PoissonSchedule):
            timers[rule.item_type] = current_tick + 1
        elif isinstance(schedule, TimeWindowSchedule):
            timers[rule.item_type] = max(current_tick + 1, schedule.start_tick)

    def _normal_delay(self, world: int, schedule: NormalSchedule) -> int:
        """One respawn delay drawn from `world`'s stream: the rounded sample, at least one tick."""
        sample = torch.normal(
            mean=torch.tensor([float(schedule.mean)], device=self.device),
            std=torch.tensor([float(schedule.std_dev)], device=self.device),
            generator=self.world_rngs[world],
        ).item()
        return max(1, round(sample))

    def tick(self, current_tick: int, *, live: torch.Tensor) -> None:
        """Advance the item lifecycles of every live world by one tick.

        Args:
            current_tick: Current environment tick
            live: `[num_worlds]` bool, the worlds whose agent is live this tick. A done
                world is frozen (S1, as effects and VTC rules are): its items neither age
                nor expire.
        """
        live_worlds = self._live_worlds(live)
        # Placed and unplaced items both expire (collected BEFORE ticking).
        expired = [instance_id for instance_id, item in self.live_items.items() if self.world_of(item) in live_worlds and item.is_expired()]
        for instance_id in expired:
            self.despawn_item(instance_id, current_tick)

        # Tick all remaining items (AFTER despawning)
        for item in self.live_items.values():
            if self.world_of(item) in live_worlds:
                item.tick()

    def _live_worlds(self, live: torch.Tensor) -> frozenset[int]:
        if tuple(live.shape) != (self.num_worlds,):
            raise ValueError(f"live mask has shape {tuple(live.shape)}, expected ({self.num_worlds},)")
        return frozenset(int(world) for world in torch.nonzero(live, as_tuple=False).flatten().tolist())

    # -- spawn rules ------------------------------------------------------------------

    def _placement_mode(self, rule: Any) -> str:
        return str(rule.placement.mode)

    def _placement_positions(
        self,
        world: int,
        rule: Any,
        *,
        current_tick: int,
        count: int,
    ) -> list[tuple[int, ...] | tuple[float, ...]]:
        """Up to `count` positions in `world` for one spawn event of `rule`.

        random: the substrate's own position initialization (every substrate, any rank).
        Each position is one candidate, drawn whether or not a spawn there succeeds.
        fixed / grid: the first free cells of a discrete grid, in order and without a draw.
        Every authored fixed cell is checked against the grid at compile
        ([ITEM-PLACEMENT-SUBSTRATE]). Scripted rules place through `_fire_script`, never here.
        """
        mode = self._placement_mode(rule)
        placement = rule.placement
        positions: list[tuple[int, ...] | tuple[float, ...]] = []

        if mode == "random":
            if count <= 0:
                return positions
            drawn = self.substrate.initialize_positions(count, self.device, generator=self.world_rngs[world])
            return [self._position_key(row) for row in drawn.reshape(count, self.substrate.position_dim)]

        if isinstance(placement, FixedItemPlacement):
            for raw in placement.fixed_positions:
                if len(positions) >= count:
                    break
                cell = tuple(int(c) for c in raw)
                if not self._position_occupied(world, cell):
                    positions.append(cell)
            return positions

        if isinstance(placement, GridItemPlacement):
            if not isinstance(self.substrate, DiscreteGridSubstrate):
                raise RuntimeError("Grid item placement requires a discrete grid substrate")
            if count <= 0:
                return positions
            for cell in self.substrate.lattice(placement.grid_spacing):
                if not self._position_occupied(world, cell):
                    positions.append(cell)
                    if len(positions) == count:
                        break
            return positions

        raise RuntimeError(f"Unknown item placement mode {mode!r}")

    def _schedule_allows_spawn(self, world: int, rule: ItemAppearanceRuleConfig, current_tick: int) -> bool:
        """Whether the schedule admits a spawn in `world` at `current_tick`.

        time_window admits ticks inside its window. periodic and normal admit every tick:
        their timing is the respawn timer itself (`_arm_respawn_timer`).

        poisson always spends one draw u in [0, 1) from `world`'s stream and admits when
        u < 1 - exp(-rate). `expm1` keeps the probability of a small rate, which the
        subtraction would round away, and the comparison is in double precision. A double
        draw is a multiple of 2**-53 on the CPU. Measured on CUDA, it is an odd multiple of
        2**-54 below one half and a multiple of 2**-52 from there up. So a probability is
        realised to about 2**-53, and one that rounds to 1 (a rate above about 37) admits
        every draw.
        """
        schedule = rule.schedule
        if isinstance(schedule, TimeWindowSchedule):
            return schedule.contains(current_tick)
        if isinstance(schedule, PoissonSchedule):
            draw = torch.rand((), dtype=torch.float64, device=self.device, generator=self.world_rngs[world]).item()
            return draw < -math.expm1(-schedule.rate)
        return True

    def spawn_initial_items(
        self,
        appearance_config: ItemsAppearanceConfig,
        current_tick: int,
    ) -> None:
        """Spawn every world's level-start items from the level's spawn rules.

        Args:
            appearance_config: Level-specific item spawn rules
            current_tick: Current environment tick
        """
        # Store config for periodic respawning
        self.set_appearance_config(appearance_config)

        checks = SpawnChecks(self, current_tick)
        for index, rule in enumerate(appearance_config.items):
            if isinstance(rule.placement, ScriptedItemPlacement):
                for world in range(self.num_worlds):
                    self._fire_script(world, rule, current_tick, checks=checks)
                continue
            if rule.spawn_count == 0:
                continue  # No batch to check, defer or retry. A later departure can still arm a replacement.
            # The level-start batch spawns now in every world the predicate admits. A
            # schedule governs respawns, except that a time window holds the batch back
            # until it opens (and drops it once it has closed).
            schedule = rule.schedule
            if isinstance(schedule, TimeWindowSchedule):
                if schedule.closed_by(current_tick):
                    continue
                if current_tick < schedule.start_tick:
                    for state in self.worlds:
                        state.pending_initial_rules.add(index)
                    continue
            for world in range(self.num_worlds):
                if checks.admits(rule, world):
                    self._spawn_initial_batch(world, rule, current_tick)
                else:
                    self._arm_respawn_timer(world, rule, current_tick)

    def _spawn_initial_batch(self, world: int, rule: ItemAppearanceRuleConfig, current_tick: int) -> None:
        """Try the rule's `spawn_count` candidates in `world`, stopping once `max_total` is spent.

        Random candidates are drawn no further ahead than the successes left, so a batch
        that spends the limit leaves the stream where a batch of just that size would.
        """
        counts = self.worlds[world].rule_spawn_counts
        remaining = rule.spawn_count
        while remaining:
            left = self._successes_left(world, rule)
            if left == 0:
                return
            count = remaining
            if left is not None and isinstance(rule.placement, RandomItemPlacement):
                count = min(remaining, left)
            remaining -= count
            for position in self._placement_positions(world, rule, current_tick=current_tick, count=count):
                if self._successes_left(world, rule) == 0:
                    return
                if self.spawn_item(world, rule.item_type, position, current_tick) is not None:
                    counts[self._rule_keys[id(rule)]] += 1

    def set_appearance_config(self, appearance_config: ItemsAppearanceConfig) -> None:
        """Store the level's spawn rules for respawning; reset every world's counters.

        Respawn timers are keyed by item type, so the rules must name distinct types; the
        compiler refuses a second rule for one type at its source location.
        """
        types = [rule.item_type for rule in appearance_config.items]
        if len(types) != len(set(types)):
            raise ValueError(f"Appearance rules must name distinct item types (one rule per type); got {types}")
        catalog_ids = {item.id for item in self.compiled_item_types}
        for item_type in types:
            if item_type not in catalog_ids:
                raise ValueError(f"Appearance rule names item type {item_type!r} absent from the compiled catalog")
        self.appearance_config = appearance_config
        self._rule_keys = {id(rule): f"rule_{idx}_{rule.item_type}" for idx, rule in enumerate(appearance_config.items)}
        self._scripts = {
            self._rule_keys[id(rule)]: sorted(rule.placement.script, key=lambda event: event.tick)
            for rule in appearance_config.items
            if isinstance(rule.placement, ScriptedItemPlacement)
        }
        for state in self.worlds:
            state.pending_initial_rules.clear()
            state.script_cursor.clear()
            state.rule_spawn_counts = dict.fromkeys(self._rule_keys.values(), 0)

    def _fire_script(
        self,
        world: int,
        rule: ItemAppearanceRuleConfig,
        current_tick: int,
        *,
        checks: SpawnChecks,
    ) -> None:
        """Fire `rule`'s script events due at `current_tick` in `world`.

        The script is the rule's only spawn list and timing (the rule declares
        `spawn_count: 0` and `schedule: null`). Every due event places one item at its
        cell when the rule's `when:` holds in this world. An event refused by `when:`, an
        occupied cell, capacity or `max_total` is dropped, not retried, and a rule that has
        spent `max_total` drops its later events without checking `when:`. Events are
        consumed in tick order, and an event whose tick has passed (the world started
        after it) never fires.
        """
        key = self._rule_keys[id(rule)]
        events = self._scripts[key]
        state = self.worlds[world]
        cursor = state.script_cursor.get(key, 0)
        while cursor < len(events) and events[cursor].tick < current_tick:
            cursor += 1
        due: list[ScriptedSpawnEvent] = []
        while cursor < len(events) and events[cursor].tick == current_tick:
            due.append(events[cursor])
            cursor += 1
        state.script_cursor[key] = cursor
        if not due or self._successes_left(world, rule) == 0 or not checks.admits(rule, world):
            return
        for event in due:
            if self._successes_left(world, rule) == 0:
                break
            cell = tuple(int(c) for c in event.position)
            if self._position_occupied(world, cell):
                continue
            if self.spawn_item(world, rule.item_type, cell, current_tick) is not None:
                state.rule_spawn_counts[key] += 1

    def process_respawns(
        self,
        current_tick: int,
        *,
        live: torch.Tensor,
    ) -> None:
        """Process every live world's item respawns from its own timers.

        Args:
            current_tick: Current environment tick
            live: `[num_worlds]` bool; a done world's timers do not fire (it is frozen, S1)
        """
        if self.appearance_config is None:
            return  # No appearance config, no respawning

        live_worlds = self._live_worlds(live)
        checks = SpawnChecks(self, current_tick)
        for world in range(self.num_worlds):
            if world in live_worlds:
                self._process_world_respawns(world, current_tick, checks)

    def _process_world_respawns(self, world: int, current_tick: int, checks: SpawnChecks) -> None:
        assert self.appearance_config is not None
        state = self.worlds[world]
        timers = state.respawn_timers
        for index in sorted(state.pending_initial_rules):
            initial_rule = self.appearance_config.items[index]
            schedule = initial_rule.schedule
            assert isinstance(schedule, TimeWindowSchedule)
            if current_tick < schedule.start_tick:
                continue
            if schedule.closed_by(current_tick):
                state.pending_initial_rules.remove(index)
                continue
            if checks.admits(initial_rule, world):
                self._spawn_initial_batch(world, initial_rule, current_tick)
                state.pending_initial_rules.remove(index)

        for scripted_rule in self.appearance_config.items:
            if isinstance(scripted_rule.placement, ScriptedItemPlacement):
                self._fire_script(world, scripted_rule, current_tick, checks=checks)

        expired_types = [item_type for item_type, respawn_tick in timers.items() if current_tick >= respawn_tick]

        for item_type in expired_types:
            rule = next((r for r in self.appearance_config.items if r.item_type == item_type), None)
            if rule is None:
                # Rule removed from config, clear timer
                del timers[item_type]
                continue
            schedule = rule.schedule
            if self._successes_left(world, rule) == 0 or (isinstance(schedule, TimeWindowSchedule) and schedule.closed_by(current_tick)):
                del timers[item_type]
                continue
            refusal = self._attempt_replacement(world, rule, current_tick, checks)
            if refusal is None:
                del timers[item_type]
            else:
                # The attempt is spent whatever refused it. The schedule alone sets the next deadline.
                self._log_items("replacement_refused", item_type=item_type, world=world, reason=refusal, current_tick=current_tick)
                self._arm_respawn_timer(world, rule, current_tick)

    def _attempt_replacement(
        self, world: int, rule: ItemAppearanceRuleConfig, current_tick: int, checks: SpawnChecks
    ) -> Literal["schedule", "predicate", "placement", "spawn"] | None:
        """Try to place one object of `rule` in `world`: None on success, else the check that refused it.

        The request is for one object whatever the rule's `spawn_count`. Random placement
        draws one candidate. Fixed and grid placement search on for one free cell.
        """
        if not self._schedule_allows_spawn(world, rule, current_tick):
            return "schedule"
        if not checks.admits(rule, world):
            return "predicate"
        positions = self._placement_positions(world, rule, current_tick=current_tick, count=1)
        if not positions:
            return "placement"
        if self.spawn_item(world, rule.item_type, positions[0], current_tick) is None:
            return "spawn"  # Capacity or cooldown.
        self.worlds[world].rule_spawn_counts[self._rule_keys[id(rule)]] += 1
        return None
