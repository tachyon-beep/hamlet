"""Runtime effect lifecycle management."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

if TYPE_CHECKING:
    from townlet.effects.catalog import EffectCatalog
    from townlet.effects.context import ExecutionContext
    from townlet.effects.executor import CommandExecutor
    from townlet.effects.streams import CommandStreams
    from townlet.substrate.base import SpatialSubstrate
    from townlet.vfs.random_draws import VFSWorldContext

from townlet.config.effects_config import EffectScope
from townlet.effects.admission import EffectAdmissionError, EffectAdmissionSnapshot
from townlet.effects.collections import COLLECTION_RESOLVERS
from townlet.effects.scheduler import UNDELAYED, EffectInstanceId, Scheduler, SchedulingChain
from townlet.effects.schema import CommandNode, CommandType
from townlet.numeric import require_float32
from townlet.world.affordance_layout import AffordanceLayout

__all__ = [
    "ActiveEffect",
    "EffectManager",
    "SpawnRefusal",
]

MAX_ELAPSED_TICKS = (1 << 63) - 1
"""The highest count an int64 expression operand can hold."""

TICK_ORDER = (EffectScope.GLOBAL, EffectScope.AGENT, EffectScope.ITEM, EffectScope.AFFORDANCE)
"""The order in which scopes tick. It is part of what an author can rely on."""


class NullItemManager:
    """Fallback ItemManager to satisfy ExecutionContext when items are disabled."""

    def spawn_item(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("ItemManager is not configured; spawn_item is unavailable")

    find_spawn_location = spawn_item

    @property
    def num_worlds(self) -> int:
        raise RuntimeError("ItemManager is not configured; spawn_item is unavailable")

    def tick(self, *args: Any, **kwargs: Any) -> None:
        return None

    def process_respawns(self, *args: Any, **kwargs: Any) -> None:
        return None


@dataclass
class ActiveEffect:
    """Runtime instance of an effect attached to an entity.

    Tracks lifecycle state (duration, intensity, elapsed time) and
    references the compiled effect definition from the catalog.
    """

    effect_id: str  # Reference to catalog definition
    instance_id: EffectInstanceId
    target_entity_id: int  # What it's attached to (agent/item/affordance index)
    item_instance_id: int | None  # A live item's generation. A raw engine row has no generation.
    scope: EffectScope  # Where it lives (global/agent/item/affordance)
    # The one world it lives in (S1: the batch is independent single-agent worlds). It
    # reads and writes only this world; see EffectManager.spawn_effect for the rule.
    world: int

    # Lifecycle state
    intensity: float  # Current intensity multiplier
    duration_total: int  # Total ticks settled at spawn or the latest renewal
    duration_remaining: int  # Ticks until despawn
    elapsed_ticks: int  # How long active
    spawn_step: int  # When it was created
    observable: bool  # Whether the effect is exposed in observations
    effect_index: int = -1  # Stable integer ID for observation encoding
    # Independent of the global allocation order of other effect types in this world.
    draw_instance: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        self.intensity = require_float32(self.intensity, field=f"active effect {self.effect_id!r} intensity")


@dataclass(frozen=True)
class SpawnRefusal:
    """One spawn the manager did not admit: its scope entity was at the declared budget.

    `max_active_effects.<scope>` is the number of effect instances one scope entity (a
    world's agent, an item row, a world's affordance, the world itself) may carry at once.
    A spawn that would add an instance beyond it is not admitted, in that world only; the
    refusal is recorded here instead of overflowing the effect token block at publish.
    """

    world: int
    effect_id: str
    scope: EffectScope
    key: Any
    budget: int
    live: int
    step: int

    def to_dict(self) -> dict[str, Any]:
        """Export the per-world refusal as portable step telemetry."""
        return {
            "world": self.world,
            "effect_id": self.effect_id,
            "scope": self.scope.value,
            "key": self.key,
            "budget": self.budget,
            "live": self.live,
            "step": self.step,
        }


@dataclass(frozen=True)
class _SpawnTarget:
    """The target and incoming intensity before an instance has lifecycle counters."""

    scope: EffectScope
    target_entity_id: int
    world: int
    intensity: float
    draw_instance: tuple[int, int] | None = None


@dataclass(frozen=True)
class _Spatial:
    """The spatial state one spawn or tick hands every lifecycle context it builds."""

    agent_positions: torch.Tensor | None
    affordance_layout: AffordanceLayout | None
    substrate: SpatialSubstrate | None


class EffectManager:
    """Manages all active effects across all entities."""

    def __init__(
        self,
        catalog: EffectCatalog,
        device: str = "cpu",
        command_executor: CommandExecutor | None = None,
        *,
        scheduler: Scheduler,
        streams: CommandStreams,
    ) -> None:
        """Initialize effect manager with compiled catalog.

        Args:
            catalog: Compiled EffectCatalog from world compiler
            device: PyTorch device for tensor operations
            command_executor: CommandExecutor for running effect commands (optional)
            streams: The environment's per-world command streams, which effect pipelines draw from
        """
        self.catalog = catalog
        self.device = device
        self.command_executor = command_executor
        # The environment's delayed-work scheduler: effect hooks schedule into it and cancel
        # their own work; the environment runs what falls due (``DelayedCommands``).
        self.scheduler = scheduler
        self.current_step = 0  # Track environment step
        self._admission_transaction_active = False
        self._interrupting: set[EffectInstanceId] = set()
        # The immediate lifecycle hooks whose spawn or interrupt is running, outermost first.
        self._spawn_chain: list[str] = []
        self.streams = streams
        self.world_ids = streams.world_ids
        self.next_instance_ids = [0] * len(self.world_ids)
        # Spawns refused at the declared per-entity budget this episode (telemetry).
        self.spawn_refusals: list[SpawnRefusal] = []

        # Scoped storage. Every effect lives in one world (S1); a store's key carries it:
        # an agent row and an item-arena row each belong to exactly one world, and the
        # global and affordance stores are keyed by world explicitly.
        self.global_effects: dict[int, list[ActiveEffect]] = {}  # world -> effects
        self.agent_effects: dict[int, list[ActiveEffect]] = {}  # agent row -> effects
        self.item_effects: dict[int, list[ActiveEffect]] = {}  # item-arena row -> effects
        self.affordance_effects: dict[tuple[int, int], list[ActiveEffect]] = {}  # (world, entity) -> effects
        # The same live effects by world, oldest first, for ticking. Instance numbers only grow
        # and a dict keeps insertion order, so no tick has to sort. A world keeps its place here
        # after its effects end.
        self._by_age: dict[EffectScope, dict[int, dict[EffectInstanceId, ActiveEffect]]] = {scope: {} for scope in TICK_ORDER}

    def spawn_effect(
        self,
        effect_id: str,
        target_entity_id: int,
        intensity: float,
        current_step: int,
        vfs_registry: Any | None = None,
        spawn_depth: int = 0,
        scheduled_by: SchedulingChain = UNDELAYED,
        agent_positions: torch.Tensor | None = None,
        item_manager: Any | None = None,
        affordance_layout: AffordanceLayout | None = None,
        substrate: SpatialSubstrate | None = None,
        world: int | None = None,
    ) -> ActiveEffect | None:
        """Spawn new effect instance, handling reapply policies.

        Every effect lives in exactly one world (S1: the batch is independent
        single-agent worlds). An agent-scoped effect lives in its agent's world and an
        item-scoped one in its item's world; `world`, when given, must agree. A global- or
        affordance-scoped effect has no entity that names a world, so `world` (the world
        whose event spawned it) is required. A spawner bound to no world spawns one
        instance per world: `CommandExecutor` loops; this method never broadcasts.

        Args:
            effect_id: Effect definition ID from catalog
            target_entity_id: Entity to attach effect to (agent/item/affordance index)
            intensity: Effect intensity multiplier
            current_step: Current environment step
            vfs_registry: VFS registry (for on_spawn command execution)
            spawn_depth: Current cascade depth (for on_spawn command execution)
            scheduled_by: The delays that led to this spawn
            agent_positions: Agent positions [num_agents, position_dim] (spatial reads, spawn_item origins)
            item_manager: ItemManager for spawn_item commands
            affordance_layout: Compiled affordance layout (affordance-spatial functions)
            substrate: Substrate whose declared metric measures distance
            world: The world the spawning event happened in

        Returns:
            The live ActiveEffect (new, renewed, merged or replacing), or None when the
            spawn was not admitted: the scope entity already carries
            `max_active_effects.<scope>` instances and this spawn would add one (a new
            effect, or a `stack` reapplication). The refusal is appended to
            `spawn_refusals`; no other world is affected.
        """
        effect_def = self.catalog.effects[effect_id]
        scope = EffectScope(effect_def.scope)
        world = self.effect_world(scope, target_entity_id, world=world, vfs_registry=vfs_registry)
        self._check_world(world)
        key = self._scope_key(scope, target_entity_id, world)
        existing = self._find_existing(effect_id, key, scope)
        pipelines = []
        if existing is None or effect_def.reapply_policy == "stack":
            # `renew` and `merge` add no instance; `replace` removes one and adds one.
            # Only this path grows the entity's instance count, so only it is budgeted.
            store = self._store(scope)
            live = len(store[key]) if key in store else 0
            budget = self.scope_budget(scope)
            if live >= budget:
                self.spawn_refusals.append(
                    SpawnRefusal(world=world, effect_id=effect_id, scope=scope, key=key, budget=budget, live=live, step=current_step)
                )
                return None
            pipelines.append(effect_def.on_spawn)
        elif effect_def.reapply_policy in {"merge", "replace"}:
            pipelines.append(effect_def.on_interrupt)
            if effect_def.reapply_policy == "replace":
                pipelines.append(effect_def.on_spawn)
        with self._admission(pipelines, vfs_registry, item_manager):
            return self._spawn_effect(
                effect_id,
                target_entity_id,
                world,
                intensity,
                current_step,
                vfs_registry,
                spawn_depth,
                scheduled_by,
                item_manager,
                _Spatial(agent_positions, affordance_layout, substrate),
            )

    @contextmanager
    def _admission(self, pipelines: Sequence[Sequence[CommandNode]], vfs_registry: Any | None, item_manager: Any | None) -> Iterator[None]:
        """Stage at most one rollback snapshot per cascade when preflight alone cannot decide it."""
        owns_transaction = (
            not self._admission_transaction_active
            and self.command_executor is not None
            and any(self._needs_admission_snapshot(pipeline) for pipeline in pipelines)
        )
        snapshot = None
        if owns_transaction:
            from townlet.effects.context import _NullItemManager as ContextNullItemManager
            from townlet.environment.null_managers import NullItemManager as EnvironmentNullItemManager

            snapshot_item_manager = item_manager
            if isinstance(item_manager, (NullItemManager, ContextNullItemManager, EnvironmentNullItemManager)):
                snapshot_item_manager = None
            snapshot = EffectAdmissionSnapshot.capture(
                manager=self,
                registry=vfs_registry,
                item_manager=snapshot_item_manager,
            )
            self._admission_transaction_active = True
        try:
            yield
        except PermissionError, EffectAdmissionError:
            if snapshot is not None:
                snapshot.restore()
            raise
        finally:
            if owns_transaction:
                self._admission_transaction_active = False

    @classmethod
    def _needs_admission_snapshot(cls, commands: Sequence[CommandNode]) -> bool:
        """Find writes whose actual targets may be unknown during initial preflight.

        A sibling can populate an empty collection, or a successful creation
        can bind a fresh instance. Delayed blocks have their own execution time.
        """
        for command in commands:
            if command.type in (CommandType.SPAWN_EFFECT, CommandType.INTERRUPT_EFFECT, CommandType.INSERT, CommandType.DISCARD):
                return True
            if command.type == CommandType.SPAWN_ITEM and command.body:
                return True
            if command.type == CommandType.FOR_EACH and command.collection and command.collection not in COLLECTION_RESOLVERS:
                return True
            branches = [command.then_commands, command.else_commands, command.body, command.parallel_commands, command.default_commands]
            branches.extend(commands for _, commands in command.case_asts or [])
            if any(cls._needs_admission_snapshot(branch) for branch in branches if branch):
                return True
        return False

    @staticmethod
    def effect_world(scope: EffectScope, target_entity_id: int, *, world: int | None, vfs_registry: Any | None) -> int:
        """The one world an effect of `scope` attached to `target_entity_id` lives in.

        An agent's world is its row (S1: world i is agent i's); an item's world is its
        arena row's; a global or affordance effect's is the spawning world. A spawn
        that names an entity outside the spawning world would write another world's
        state, so it is refused.
        """
        if scope is EffectScope.AGENT:
            entity_world = int(target_entity_id)
        elif scope is EffectScope.ITEM:
            if vfs_registry is None:
                if target_entity_id < 0:
                    raise EffectAdmissionError(f"Item row {target_entity_id} is outside the arena")
                if world is None:
                    raise ValueError("An item-scoped effect needs the VFS registry (or world=) to find its item's world")
                return int(world)
            entity_world = vfs_registry.item_world(int(target_entity_id))
        else:
            if scope is EffectScope.AFFORDANCE:
                if target_entity_id < 0:
                    raise EffectAdmissionError(f"Affordance row {target_entity_id} is outside the world's roster")
                if vfs_registry is not None and target_entity_id >= vfs_registry.num_affordances:
                    raise EffectAdmissionError(
                        f"Affordance row {target_entity_id} is outside the declared roster [0, {vfs_registry.num_affordances})"
                    )
            if world is None:
                raise ValueError(
                    f"A {scope.value}-scoped effect lives in the world whose event spawned it; spawn it with world= "
                    "(a spawner bound to no world spawns one instance per world)"
                )
            return int(world)
        if world is not None and int(world) != entity_world:
            raise ValueError(
                f"Cannot spawn a {scope.value}-scoped effect on {scope.value} {target_entity_id} (world {entity_world}) "
                f"from world {world}: worlds are independent, an event writes only its own world"
            )
        return entity_world

    def scope_budget(self, scope: EffectScope) -> int:
        """`max_active_effects.<scope>`: instances one scope entity may carry at once."""
        budget = self.catalog.max_active_effects
        assert budget is not None, "an EffectCatalog with effects declares max_active_effects"
        return int(budget[scope.value])

    @staticmethod
    def _scope_key(scope: EffectScope, target_entity_id: int, world: int) -> Any:
        """The key of an effect in its scope's store (agent row, item row, world, or (world, entity))."""
        if scope is EffectScope.GLOBAL:
            return world
        if scope is EffectScope.AFFORDANCE:
            return (world, int(target_entity_id))
        return int(target_entity_id)

    def _check_world(self, world: int) -> None:
        if type(world) is not int or not 0 <= world < len(self.world_ids):
            raise ValueError("effect requires a bound world row")

    def _store(self, scope: EffectScope) -> dict[Any, list[ActiveEffect]]:
        if scope is EffectScope.GLOBAL:
            return self.global_effects
        if scope is EffectScope.AGENT:
            return self.agent_effects
        if scope is EffectScope.ITEM:
            return self.item_effects
        return self.affordance_effects

    @staticmethod
    def _item_generation(scope: EffectScope, target: int, world: int, manager: Any | None) -> int | None:
        if scope == EffectScope.ITEM:
            from townlet.items.manager import ItemManager

            if isinstance(manager, ItemManager):
                item = manager.item_at_row(target)
                if item is None or manager.world_of(item) != world:
                    raise ValueError(f"Expected a live item at row {target} in world {world}")
                return item.instance_id
        return None

    def interrupt_effect(
        self,
        effect_id: str,
        target: int,
        *,
        context: ExecutionContext,
        which: Literal["oldest", "newest", "all"],
        if_absent: Literal["ignore", "error"],
    ) -> None:
        """Select once in creation order. Retire every selected instance before calling its hooks."""
        definition = self.catalog.effects[effect_id]
        scope = EffectScope(definition.scope)
        world = self.effect_world(scope, target, world=context.world_row(), vfs_registry=context.vfs_registry)
        self._check_world(world)
        key = self._scope_key(scope, target, world)
        generation = self._item_generation(scope, target, world, context.item_manager)
        occupants = self._store(scope).get(key)
        selected = []
        if occupants:
            selected = [
                effect
                for effect in occupants
                if effect.effect_id == effect_id
                and effect.item_instance_id == generation
                and effect.duration_remaining > 0
                and effect.instance_id not in self._interrupting
            ]
        if not selected:
            if if_absent == "error":
                raise EffectAdmissionError(f"interrupt_effect {effect_id!r} found no live instance on {scope.value} {key} in world {world}")
            return
        if which == "oldest":
            selected = selected[:1]
        elif which == "newest":
            selected = selected[-1:]

        hooks = definition.on_interrupt
        contexts = []
        if hooks:
            if self.command_executor is None:
                raise RuntimeError("interrupt_effect requires a command executor for on_interrupt")
            spatial = _Spatial(context.agent_positions, context.affordance_layout, context.substrate)
            for effect in selected:
                hook = self._lifecycle_context(
                    effect,
                    vfs_registry=context.vfs_registry,
                    item_manager=context.item_manager,
                    spawn_depth=context.spawn_depth + 1,
                    scheduled_by=context.scheduled_by,
                    current_tick=context.current_tick,
                    spatial=spatial,
                    interrupt_reason="interrupt_effect",
                    effect_ending=True,
                    write_mask=context.write_mask,
                )
                self.command_executor.preflight_commands(hooks, hook)
                contexts.append(hook)
        with self._admission((hooks,), context.vfs_registry, context.item_manager):
            assert occupants is not None
            instances = frozenset(effect.instance_id for effect in selected)
            occupants[:] = [effect for effect in occupants if effect.instance_id not in instances]
            for effect in selected:
                del self._by_age[scope][world][effect.instance_id]
            self.scheduler.cancel_effect_instances(instances)
            for hook in contexts:
                assert self.command_executor is not None
                if hook.bound_item_is_live():
                    self._run_cascade_hook(effect_id, hooks, hook)

    def _spawn_effect(
        self,
        effect_id: str,
        target_entity_id: int,
        world: int,
        intensity: float,
        current_step: int,
        vfs_registry: Any | None,
        spawn_depth: int,
        scheduled_by: SchedulingChain,
        item_manager: Any | None,
        spatial: _Spatial,
    ) -> ActiveEffect | None:
        # Get compiled effect definition (validates effect_id exists)
        effect_def = self.catalog.effects[effect_id]
        scope = EffectScope(effect_def.scope)
        intensity = require_float32(intensity, field=f"effect {effect_id!r} intensity")
        effect_index = self.catalog.get_effect_index(effect_id)
        observable = effect_def.observable
        item_instance_id = self._item_generation(scope, target_entity_id, world, item_manager)

        # Check for existing effect on same target (in the same world)
        existing = self._find_existing(effect_id, self._scope_key(scope, target_entity_id, world), scope)
        if existing is not None and existing.item_instance_id != item_instance_id:
            raise ValueError(f"Effect {effect_id!r} cannot transfer to a replacement at item row {target_entity_id}")

        merging = existing is not None and effect_def.reapply_policy == "merge"
        renewing = existing is not None and effect_def.reapply_policy == "renew"
        replacing = existing is not None and effect_def.reapply_policy == "replace"
        merged_intensity = (
            require_float32(existing.intensity + intensity, field=f"merged effect intensity for {effect_id!r}")
            if merging and existing is not None
            else intensity
        )
        # Authorize both hooks against the attached row before even drawing a duration.
        # The target is already known, but the new instance has no counters yet.
        interrupt_context = None
        spawn_context = None
        if self.command_executor is not None and (merging or replacing) and existing is not None and effect_def.on_interrupt:
            interrupt_context = self._lifecycle_context(
                existing,
                vfs_registry=vfs_registry,
                item_manager=item_manager,
                spawn_depth=spawn_depth + 1,
                scheduled_by=scheduled_by,
                spatial=spatial,
                interrupt_reason="merged_by_effect" if merging else "replaced_by_effect",
                # A merge can also be requested inside the expiring owner's final hook.
                effect_ending=replacing or existing.duration_remaining <= 0,
                current_tick=current_step,
            )
            self.command_executor.preflight_commands(effect_def.on_interrupt, interrupt_context)
        if not merging and (isinstance(effect_def.duration, str) or (not renewing and effect_def.on_spawn)):
            spawn_context = self._lifecycle_context(
                _SpawnTarget(scope, target_entity_id, world, intensity),
                effect_ending=False,
                vfs_registry=vfs_registry,
                item_manager=item_manager,
                spawn_depth=spawn_depth + 1,
                scheduled_by=scheduled_by,
                spatial=spatial,
                current_tick=current_step,
            )
            if not renewing and effect_def.on_spawn and self.command_executor is not None:
                self.command_executor.preflight_commands(effect_def.on_spawn, spawn_context)

        if merging and existing is not None:
            duration = existing.duration_total
        elif isinstance(effect_def.duration, int):
            duration = effect_def.duration
        else:
            from townlet.effects.executor import CommandExecutor

            assert spawn_context is not None
            if effect_def.duration_program is None:
                raise RuntimeError(f"Effect {effect_id!r} duration expression was not lowered")
            duration = CommandExecutor.evaluate_duration(effect_def.duration_program, spawn_context)

        if renewing and existing is not None:
            existing.duration_total = duration
            existing.duration_remaining = duration
            return existing

        active = (
            existing
            if merging
            else ActiveEffect(
                effect_id=effect_id,
                instance_id=(self.world_ids[world], self.next_instance_ids[world]),
                target_entity_id=target_entity_id,
                item_instance_id=item_instance_id,
                scope=scope,
                world=world,
                intensity=intensity,
                duration_total=duration,
                duration_remaining=duration,
                elapsed_ticks=0,
                spawn_step=current_step,
                observable=observable,
                effect_index=effect_index,
            )
        )
        assert active is not None

        if merging:
            active.intensity = merged_intensity
        elif replacing and existing is not None:
            self._cancel_scheduled_for_effect(existing)

        if interrupt_context is not None and self.command_executor is not None:
            assert existing is not None
            # A terminating conditional reapplication can nest on this same
            # instance. Only its outermost hook releases the interrupt guard.
            outermost = existing.instance_id not in self._interrupting
            self._interrupting.add(existing.instance_id)
            try:
                self._run_cascade_hook(effect_id, effect_def.on_interrupt, interrupt_context)
            finally:
                if outermost:
                    self._interrupting.discard(existing.instance_id)
            if not interrupt_context.bound_item_is_live():
                return None
        if merging:
            return active
        if replacing and existing is not None:
            self._remove_from_scope(existing)

        # Interrupt hooks can themselves spawn effects. Allocate the final ID only
        # after they execute, preserving the successful path's allocation order.
        active.instance_id = (self.world_ids[world], self.next_instance_ids[world])
        subject: tuple[int, ...]
        if scope == EffectScope.ITEM:
            # Engine-owned items can be addressed directly within an explicit
            # world. The VFS instead interleaves worlds in one flat item arena.
            subject = (target_entity_id if vfs_registry is None else target_entity_id % vfs_registry.items_per_world,)
        elif scope == EffectScope.AFFORDANCE:
            subject = (target_entity_id,)
        else:
            subject = ()
        active.draw_instance = (current_step, self.streams.next_ordinal(world, current_step, f"effect:{effect_id}", subject))
        self.next_instance_ids[world] += 1
        self._add_to_scope(active)
        if spawn_context is not None and effect_def.on_spawn and self.command_executor is not None:
            spawn_context.effect = active
            self._run_cascade_hook(effect_id, effect_def.on_spawn, spawn_context)
            if not spawn_context.bound_item_is_live():
                return None

        return active

    def _run_cascade_hook(self, effect_id: str, commands: list[CommandNode], context: ExecutionContext) -> None:
        assert self.command_executor is not None
        self._spawn_chain.append(effect_id)
        try:
            self.command_executor.execute_commands(commands, context)
        finally:
            self._spawn_chain.pop()

    def spawn_chain(self) -> tuple[str, ...]:
        """Immediate spawn and interrupt hooks, outermost first."""
        return tuple(self._spawn_chain)

    def _lifecycle_context(
        self,
        effect: ActiveEffect | _SpawnTarget,
        *,
        effect_ending: bool,
        vfs_registry: Any | None,
        item_manager: Any | None,
        spawn_depth: int,
        current_tick: int,
        spatial: _Spatial,
        scheduled_by: SchedulingChain = UNDELAYED,
        interrupt_reason: str | None = None,
        write_mask: torch.Tensor | None = None,
    ) -> ExecutionContext:
        """Build one scope-authoritative context for every effect lifecycle hook.

        An agent- or item-scoped effect's `self` and `target` are its entity. A global-
        or affordance-scoped effect has no agent: it addresses its world's agents with
        `for_each: all_agents`, never through a vestigial entity index.
        """
        from townlet.effects.context import ExecutionContext

        scope = EffectScope(effect.scope)
        entity_id: int | None = None
        if scope in {EffectScope.AGENT, EffectScope.ITEM}:
            entity_id = effect.target_entity_id
        is_item = scope == EffectScope.ITEM
        return ExecutionContext(
            vfs_registry=vfs_registry,
            self_index=entity_id,
            target_index=entity_id,
            effect=effect,
            effect_ending=effect_ending,
            write_mask=write_mask,
            self_is_item=is_item,
            target_is_item=is_item,
            effect_manager=self,
            streams=self.streams,
            item_manager=item_manager or NullItemManager(),
            spawn_depth=spawn_depth,
            scheduled_by=scheduled_by,
            agent_positions=spatial.agent_positions,
            affordance_layout=spatial.affordance_layout,
            substrate=spatial.substrate,
            interrupt_reason=interrupt_reason,
            current_tick=current_tick,
            scheduler=self.scheduler,
        )

    def _add_to_scope(self, effect: ActiveEffect) -> None:
        """Add effect to its scope's store, under its world-carrying key."""
        key = self._scope_key(effect.scope, effect.target_entity_id, effect.world)
        store = self._store(effect.scope)
        if key not in store:
            store[key] = []
        store[key].append(effect)
        by_world = self._by_age[effect.scope]
        if effect.world not in by_world:
            by_world[effect.world] = {}
        by_world[effect.world][effect.instance_id] = effect

    def _find_existing(self, effect_id: str, key: Any, scope: EffectScope) -> ActiveEffect | None:
        """The live instance of `effect_id` under scope-store `key`, if any."""
        store = self._store(scope)
        if key not in store:
            return None
        for effect in store[key]:
            if effect.effect_id == effect_id:
                return effect
        return None

    def _remove_from_scope(self, effect: ActiveEffect) -> None:
        """Remove effect from its scope's store."""
        key = self._scope_key(effect.scope, effect.target_entity_id, effect.world)
        collection = self._store(effect.scope).get(key)
        if collection is not None and effect in collection:
            collection.remove(effect)
            del self._by_age[effect.scope][effect.world][effect.instance_id]

    def world_order(self) -> dict[EffectScope, tuple[int, ...]]:
        """The order in which each scope visits its worlds. Pass it to ``rebuild_age_order``."""
        return {scope: tuple(worlds) for scope, worlds in self._by_age.items()}

    def rebuild_age_order(self, world_order: dict[EffectScope, tuple[int, ...]]) -> None:
        """Follow the scope stores again after a rollback or a copy has replaced their contents."""
        for scope, worlds in world_order.items():
            by_world: dict[int, dict[EffectInstanceId, ActiveEffect]] = {world: {} for world in worlds}
            attached = (effect for effects in self._store(scope).values() for effect in effects)
            for effect in sorted(attached, key=lambda effect: effect.instance_id[1]):
                by_world[effect.world][effect.instance_id] = effect
            self._by_age[scope] = by_world

    @classmethod
    def schedule_key(cls, effect: ActiveEffect) -> tuple[str, Any]:
        """The scheduler (scope, entity) key of delayed work an effect schedules.

        One key per effect entity in its world, so cancelling one world's global effect
        never cancels another world's delayed work.
        """
        scope = EffectScope(effect.scope)
        return scope.value, cls._scope_key(scope, effect.target_entity_id, effect.world)

    def _cancel_scheduled_for_effect(self, effect: ActiveEffect) -> None:
        """Cancel the delayed work this effect instance scheduled, and no other effect's."""
        self.scheduler.cancel_effect_instance(effect.instance_id)

    def discard_item_effects(self, item_row: int) -> None:
        """Drop every effect on item row `item_row`, and their delayed work, as the item leaves.

        The item's own delayed work is cancelled by the item manager, effects or not.

        A hard clear (no on_interrupt / on_despawn): the item's state row is being
        unregistered, so a hook would read a row that no longer has a profile. The
        same hard-clear rule as an episode reset, scoped to one item.
        """
        for effect in self.item_effects.pop(item_row, []):
            del self._by_age[effect.scope][effect.world][effect.instance_id]
            self._cancel_scheduled_for_effect(effect)

    def reset(self, world_context: VFSWorldContext) -> None:
        """Discard every effect and all delayed work at an episode boundary.

        ``world_context`` is the incoming episode's world identity, checked against the
        manager's worlds. The per-world command streams are the environment's and are reset
        by it (``CommandStreams.reset``), whether or not the pack declares effects.

        Effects are episode-scoped. ``reset()`` empties the global, agent, item and
        affordance stores, clears the scheduler and rewinds its clock to tick 0, and
        resets the per-world ID counters and ``current_step`` to 0, so per-instance
        counters (``elapsed_ticks``, ``duration_remaining``, ``intensity``) cannot
        survive into the next episode.

        It is a hard clear: no ``on_despawn`` or ``on_interrupt`` hook runs. The
        environment has already re-initialised meters and episode-scoped VFS state
        when it calls this, so a hook write would land in the new episode, which is
        the carry-over this method exists to prevent.

        A legitimately re-spawned effect is one that a spawn path re-creates after
        ``reset()`` returns: an interaction, a cascade, or a delayed command
        scheduled in the new episode. Such an instance starts fresh
        (new instance id, full duration, zero elapsed ticks). There is no
        ``on_reset`` hook; an effect that should be live at tick 0 would need one
        declared, never a surviving instance.
        """
        if world_context.training_seed != self.streams.run_seed or world_context.world_ids != self.world_ids:
            raise ValueError("Effect world binding must match the incoming episode's world context")
        self.global_effects.clear()
        self.agent_effects.clear()
        self.item_effects.clear()
        self.affordance_effects.clear()
        for by_world in self._by_age.values():
            by_world.clear()
        self.next_instance_ids = [0] * len(self.world_ids)
        self.current_step = 0
        self._admission_transaction_active = False
        self.spawn_refusals.clear()

    def tick(
        self,
        vfs_registry: Any | None,
        current_step: int,
        item_manager: Any | None = None,
        agent_positions: torch.Tensor | None = None,
        affordance_layout: AffordanceLayout | None = None,
        substrate: SpatialSubstrate | None = None,
        live: torch.Tensor | None = None,
    ) -> None:
        """Execute all active effects for one timestep.

        Updates lifecycle counters (elapsed_ticks, duration_remaining) and
        removes expired effects. Executes on_tick and on_despawn commands
        if command_executor is configured.

        Scopes tick in ``TICK_ORDER``. Within a scope, a world's effects tick oldest first,
        whichever subjects they are attached to. An effect created while its own scope ticks
        waits for the next tick. One created for a scope still to come ticks in this one.

        Args:
            vfs_registry: VFS registry
            current_step: Current environment step
            item_manager: ItemManager for spawn_item commands (optional)
            agent_positions: Agent positions [num_agents, position_dim] this tick
            affordance_layout: Compiled affordance layout this tick
            substrate: Substrate whose declared metric measures distance
            live: `[num_worlds]` bool, the worlds whose agent is live this tick (None: all).
                Every hook and delayed block runs under it as a write mask, so an effect in
                a world whose agent is done writes nothing (dead agents freeze, as VTC
                rules do), and a persistent global carries no posthumous advance.

        Every lifecycle hook and delayed block run by this tick sees the same spatial
        state, so position reads (`distance_to_affordance`, `in_range`, `direction_to_affordance`)
        evaluate inside effects. Without it those reads refuse at runtime.
        """

        self.current_step = current_step
        if not any(self._by_age.values()):
            return
        item_manager = item_manager or NullItemManager()
        spatial = _Spatial(agent_positions, affordance_layout, substrate)
        live_rows = None
        if live is not None:
            live_rows = live.tolist()
        for scope in TICK_ORDER:
            for world, effects in list(self._by_age[scope].items()):
                # Skip hooks, timers and random draws together when the world has ended.
                if not effects or (live_rows is not None and not live_rows[world]):
                    continue
                self._tick_world(effects, vfs_registry, item_manager, spatial, live)

    def _tick_world(
        self,
        effects: dict[EffectInstanceId, ActiveEffect],
        vfs_registry: Any | None,
        item_manager: Any | None,
        spatial: _Spatial,
        live: torch.Tensor | None,
    ) -> None:
        """Tick and naturally despawn one world's effects of one scope, oldest first.

        The walk covers the instances present at its start. A hook can end any of them.
        """
        for effect in list(effects.values()):
            if not self.is_active(effect):
                continue
            self._run_tick_hook(effect, vfs_registry, item_manager, spatial, live)
            if not self.is_active(effect):
                # A hook can replace its own instance. It cannot expire twice.
                continue
            if effect.elapsed_ticks >= MAX_ELAPSED_TICKS:
                # Renewals can outlast the count. Refuse before changing either counter, whether or not a hook reads it.
                raise OverflowError(
                    f"Effect {effect.effect_id!r} in world {effect.world} cannot advance at tick {self.current_step}: "
                    f"it has already been active for {effect.elapsed_ticks} ticks, the most `elapsed_ticks` can count"
                )
            effect.duration_remaining -= 1
            effect.elapsed_ticks += 1
            if effect.duration_remaining <= 0:
                self._despawn_effect(effect, vfs_registry, item_manager, spatial, interrupt_reason=None, write_mask=live)

    def is_active(self, effect: ActiveEffect) -> bool:
        """Check the exact instance after a sibling may have replaced it or removed its item."""
        by_world = self._by_age[effect.scope].get(effect.world)
        return by_world is not None and by_world.get(effect.instance_id) is effect

    def _run_tick_hook(
        self,
        effect: ActiveEffect,
        vfs_registry: Any | None,
        item_manager: Any | None,
        spatial: _Spatial,
        live: torch.Tensor | None,
    ) -> None:
        """Run this effect's commands before settling its lifecycle counters."""
        if effect.effect_id in self.catalog.effects:
            compiled = self.catalog.effects[effect.effect_id]

            if compiled.on_tick and self.command_executor:
                context = self._lifecycle_context(
                    effect,
                    effect_ending=False,
                    vfs_registry=vfs_registry,
                    item_manager=item_manager,
                    spawn_depth=0,  # Reset depth for top-level tick
                    current_tick=self.current_step,
                    spatial=spatial,
                    write_mask=live,
                )

                self.command_executor.execute_commands(compiled.on_tick, context)

    def _despawn_effect(
        self,
        effect: ActiveEffect,
        vfs_registry: Any | None,
        item_manager: Any | None,
        spatial: _Spatial,
        interrupt_reason: str | None = None,
        write_mask: torch.Tensor | None = None,
    ) -> None:
        """Despawn effect and execute on_despawn commands."""
        if effect.effect_id in self.catalog.effects:
            compiled = self.catalog.effects[effect.effect_id]

            # Cancel any scheduled work before running on_despawn to avoid orphaned commands
            self._cancel_scheduled_for_effect(effect)

            if compiled.on_despawn and self.command_executor:
                context = self._lifecycle_context(
                    effect,
                    effect_ending=True,
                    vfs_registry=vfs_registry,
                    item_manager=item_manager,
                    spawn_depth=0,
                    interrupt_reason=interrupt_reason,
                    current_tick=self.current_step,
                    spatial=spatial,
                    write_mask=write_mask,
                )

                self.command_executor.execute_commands(compiled.on_despawn, context)

        self._remove_from_scope(effect)

    def get_all_active_effects(self) -> list[ActiveEffect]:
        """Get all active effects across all scopes (for testing).

        Returns:
            List of all active effects
        """
        result: list[ActiveEffect] = []
        for store in (self.global_effects, self.agent_effects, self.item_effects, self.affordance_effects):
            for effects in store.values():
                result.extend(effects)
        return result

    def effects_in_world(self, world: int) -> list[ActiveEffect]:
        """Every active effect living in `world`, any scope."""
        return [effect for effect in self.get_all_active_effects() if effect.world == world]
