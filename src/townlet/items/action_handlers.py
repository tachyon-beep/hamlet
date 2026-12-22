"""Select a live object for an authored action and run its named command list."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import batched
from math import prod
from typing import TYPE_CHECKING, Any

import torch

from townlet.config.items_config import GroundSource
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.vfs.collection_reads import CandidateCollectionReads
from townlet.vfs.history import walk
from townlet.vfs.namespace import SymbolKind, bind_reads
from townlet.vfs.schema import VariableScope, variable_element_shape
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.ast_nodes import Constant, FunctionCall
from townlet.world.expression.context import ExecutionContext as ExprExecutionContext
from townlet.world.expression.domain import ExpressionDomainError, index_details
from townlet.world.expression.evaluator import FoldedEvaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import (
    FUNCTION_SPECS,
    REQUIRES_COLLECTIONS,
    REQUIRES_DAY_LENGTH,
    REQUIRES_POSITIONS,
    REQUIRES_VARIABLE_BOUNDS,
    number_literal,
)

if TYPE_CHECKING:
    from townlet.effects.programs import CompiledObjectAction
    from townlet.effects.scheduler import Scheduler
    from townlet.effects.streams import CommandStreams
    from townlet.items.instance import ItemInstance
    from townlet.items.manager import ItemManager
    from townlet.substrate.base import SpatialSubstrate
    from townlet.vfs.namespace import Symbol
    from townlet.vfs.registry import VariableRegistry
    from townlet.world.expression.checked import Expr

__all__ = ["ItemActionHandler", "ObjectSelection"]

# Bound temporary evaluator rows independently of the arena and world batch.
_CANDIDATE_BATCH_SIZE = 4096
# A wide predicate evaluates fewer rows at once. The split never changes a choice.
_CANDIDATE_BATCH_ELEMENTS = 1_000_000
type _Candidates = dict[int, ItemInstance | ExpressionDomainError]


@dataclass(frozen=True, slots=True)
class _PredicateBatch:
    """Which checked inputs can be gathered as independent, draw-free candidate rows."""

    world: tuple[Symbol, ...]
    item: tuple[Symbol, ...]
    positions: bool
    bounds: bool
    limit: int

    @classmethod
    def plan(cls, expression: Expr, registry: VariableRegistry, position_dim: int) -> _PredicateBatch | None:
        # Even a scalar predicate can build wide intermediate tensors. Reductions
        # stack their arguments and one_hot creates a new literal-width axis.
        width = 1
        requirements: set[str] = set()
        for node in walk(expression.ast):
            if not isinstance(node, FunctionCall):
                continue
            requirements.update(FUNCTION_SPECS[node.function_name].requires)
            width = max(width, len(node.arguments))
            if node.function_name == "one_hot":
                classes = number_literal(node.arguments[1])
                assert type(classes) is int  # proved by the expression checker
                width = max(width, classes)
        if not expression.reads and REQUIRES_COLLECTIONS not in requirements:
            return None
        if requirements - {REQUIRES_COLLECTIONS, REQUIRES_DAY_LENGTH, REQUIRES_VARIABLE_BOUNDS, REQUIRES_POSITIONS}:
            return None
        positions = REQUIRES_POSITIONS in requirements
        if positions:
            width = max(width, position_dim, position_dim * registry.num_affordances)
        # Element axes align from the right. For example, [n, 1] and [1, m]
        # can yield [n, m] even though neither input has n*m elements.
        axes: list[int] = []
        world, item = [], []
        for symbol in sorted(expression.reads, key=lambda s: s.spelling):
            if symbol.kind == SymbolKind.ITEM_STATE and symbol.element_rank == 0:
                item.append(symbol)
            elif symbol.stored and symbol.scope in (VariableScope.AGENT, VariableScope.GLOBAL):
                world.append(symbol)
                if symbol.element_rank:
                    shape = variable_element_shape(registry.variables[symbol.name])
                    for axis, size in enumerate(reversed(shape)):
                        if axis == len(axes):
                            axes.append(size)
                        else:
                            axes[axis] = max(axes[axis], size)
            else:
                return None
        width = max(width, prod(axes))
        return cls(
            tuple(world), tuple(item), positions, REQUIRES_VARIABLE_BOUNDS in requirements, max(1, _CANDIDATE_BATCH_ELEMENTS // width)
        )


@dataclass(frozen=True, slots=True)
class ObjectSelection:
    """An entry-state choice, valid only while that same instance is live."""

    action: CompiledObjectAction
    world: int
    item: ItemInstance


class ItemActionHandler:
    """The mask and dispatch use the same candidate order and predicate."""

    def __init__(
        self,
        manager: ItemManager,
        command_executor: CommandExecutor,
        vfs_registry: VariableRegistry,
        effect_manager: Any | None,
        *,
        enabled: frozenset[str],
        streams: CommandStreams,
        scheduler: Scheduler,
        agent_positions: Callable[[], torch.Tensor],
        affordance_layout: Callable[[], AffordanceLayout],
        substrate: SpatialSubstrate,
    ) -> None:
        self.manager = manager
        self.command_executor = command_executor
        self.vfs_registry = vfs_registry
        self.effect_manager = effect_manager
        self.streams = streams
        self.scheduler = scheduler
        self.agent_positions = agent_positions
        self.affordance_layout = affordance_layout
        self.substrate = substrate
        self.actions = {action.name: action for action in manager.catalog.actions if action.name in enabled}
        self.programs = {group.id: group.programs for group in manager.catalog.item_types}
        self._batched = {
            name: plan
            for name, action in self.actions.items()
            if (plan := _PredicateBatch.plan(action.where, vfs_registry, substrate.position_dim)) is not None
        }
        self._source_paths = frozenset(action.source.path for action in self.actions.values() if action.source.type == "collection")

    def _context(self, world: int, item: ItemInstance, *, tick: int, streams: CommandStreams | None) -> ExecutionContext:
        return ExecutionContext(
            vfs_registry=self.vfs_registry,
            self_index=item.vfs_index,
            target_index=world,
            self_is_item=True,
            effect_manager=self.effect_manager,
            streams=streams,
            item_manager=self.manager,
            scheduler=self.scheduler,
            current_tick=tick,
            agent_positions=self.agent_positions(),
            affordance_layout=self.affordance_layout(),
            substrate=self.substrate,
        )

    def _candidates(self, action: CompiledObjectAction, world: int, slots: Mapping[str, list[list[int]]] | None) -> Iterable[ItemInstance]:
        source = action.source
        if isinstance(source, GroundSource):
            if source.at == "here":
                return self.manager.items_at(world, self.agent_positions()[world])
            return self.manager.world_state(world).active.values()
        if slots is not None:
            row = slots[source.path][world]
            if source.slot is not None:
                row = [row[source.slot]]
            return (self.manager.live_items[instance] for instance in row if instance >= 0)
        store = self.manager.collections
        if source.slot is None:
            return store.items(world, source.path, owner=None)
        item = store.get(world=world, path=source.path, slot=source.slot, owner=None)
        return () if item is None else (item,)

    def _candidate_context(
        self, plan: _PredicateBatch, group: tuple[tuple[int, ItemInstance], ...], reads: CandidateCollectionReads
    ) -> ExprExecutionContext:
        """Use world rows for registry values and geometry, and the bound arena rows for item state."""
        frame = Frame(len(group), ())
        registry = self.vfs_registry
        indices = None
        if plan.world or plan.positions:
            indices = torch.tensor([world for world, _ in group], dtype=torch.long, device=registry.device)
        collection_read = reads.bind(group, indices)
        positions = None
        layout = None
        if plan.positions:
            assert indices is not None
            positions = self.agent_positions().index_select(0, indices)
            current = self.affordance_layout()
            layout = AffordanceLayout(current.positions.index_select(0, indices), current.slots)
        values = {}
        for symbol in plan.world:
            assert indices is not None
            values[symbol.spelling] = reads.world_values(registry, symbol.name, indices)
        bounds = registry.variable_bounds
        if plan.item:
            rows = [(item.item_profile, item.vfs_index) for _, item in group]
            for symbol in plan.item:
                values[symbol.spelling] = registry.read_item_rows(symbol.name, rows, reader="engine")
            if plan.bounds:
                bounds = dict(bounds)
                for symbol in plan.item:
                    if all(symbol.name in registry.item_bounds[profile] for profile, _ in rows):
                        pairs = [registry.item_bounds[profile][symbol.name] for profile, _ in rows]
                        low, high = zip(*pairs, strict=True)
                        bounds[symbol.spelling] = torch.stack(low), torch.stack(high)
        symbols = {symbol.spelling: symbol for symbol in (*plan.world, *plan.item)}
        return ExprExecutionContext(
            frame,
            bind_reads(frame, symbols, values),
            registry.device,
            positions,
            layout,
            None,
            None,
            None,
            substrate=self.substrate,
            variable_bounds=bounds,
            interactions=None,
            day_length=registry.day_length,
            collection_read=collection_read,
        )

    def _batch_select(self, action: CompiledObjectAction, worlds: Iterable[int], reads: CandidateCollectionReads) -> _Candidates:
        """Evaluate provider rows together. Only the first match or domain error in each world counts."""
        selected: _Candidates = {}
        candidates = (
            (world, item)
            for world in worlds
            for item in self._candidates(action, world, reads.source_slots)
            if world not in selected and action.run in self.programs[item.item_type]
        )
        plan = self._batched[action.name]
        for group in batched(candidates, min(_CANDIDATE_BATCH_SIZE, plan.limit)):
            context = self._candidate_context(plan, group, reads)
            frame = context.frame
            result = FoldedEvaluator(frame, context, self.vfs_registry.program_literals).evaluate(action.where.ast)
            assert isinstance(result.value, torch.Tensor)
            allowed = frame.settle(result.value, 0).tolist()
            invalid = None
            if result.poison is not None:
                invalid = frame.settle(result.poison, 0).tolist()
            for index, (world, item) in enumerate(group):
                if world in selected:
                    continue
                if invalid is not None and invalid[index]:
                    # Deliver at the original (world, action) in request order.
                    site = f"items action {action.name!r} where"
                    details = index_details(result.trace, site=site, row=(index,), shape=frame.shape, world=world)
                    selected[world] = ExpressionDomainError(site, (world,), *details)
                elif allowed[index]:
                    selected[world] = item
        return selected

    def _select(
        self,
        action: CompiledObjectAction,
        world: int,
        slots: Mapping[str, list[list[int]]] | None,
        batches: Mapping[str, _Candidates],
    ) -> ItemInstance | None:
        if action.name in self._batched:
            batch = batches.get(action.name)
            if batch is None:
                batch = self._batch_select(action, (world,), CandidateCollectionReads(self.manager, slots))
            result = batch.get(world)
            if isinstance(result, ExpressionDomainError):
                raise result
            return result
        predicate = action.where.ast
        for item in self._candidates(action, world, slots):
            if action.run not in self.programs[item.item_type]:
                continue
            if isinstance(predicate, Constant):
                if predicate.value:
                    return item
                continue
            context = self._context(world, item, tick=0, streams=None)
            if self.command_executor.matches(predicate, context, site=f"items action {action.name!r} where"):
                return item
        return None

    def mask(self, action_ids: Mapping[str, int], masks: torch.Tensor, dones: torch.Tensor | None) -> None:
        """Read each requested member once for the whole batch, keeping fixed-slot masks cheap."""
        if not self.actions:
            return
        rows = {path: self.manager.collections.slots(path, owner_group=None).tolist() for path in self._source_paths}
        columns = [action_ids[name] for name in self.actions]
        allowed = masks[:, columns]
        if dones is not None:
            allowed = allowed & ~dones[:, None]
        base_rows = allowed.tolist()
        reads = CandidateCollectionReads(self.manager, rows)
        batches = {
            action.name: self._batch_select(action, (world for world, row in enumerate(base_rows) if row[column]), reads)
            for column, action in enumerate(self.actions.values())
            if action.name in self._batched
        }
        selected = [
            [
                enabled and self._select(action, world, rows, batches) is not None
                for enabled, action in zip(base, self.actions.values(), strict=True)
            ]
            for world, base in enumerate(base_rows)
        ]
        masks[:, columns] = torch.tensor(selected, device=masks.device, dtype=torch.bool).reshape_as(allowed)

    def bind_actions(self, choices: torch.Tensor, action_ids: Mapping[str, int], dones: torch.Tensor) -> tuple[ObjectSelection, ...]:
        """Bind the chosen actions once, before any per-tick resets or phase writes."""
        if not self.actions:
            return ()
        by_id = {action_ids[name]: action for name, action in self.actions.items()}
        requests = []
        worlds: dict[str, list[int]] = defaultdict(list)
        for world, action_id in enumerate(choices.masked_fill(dones, -1).tolist()):
            action = by_id.get(action_id)
            if action is not None:
                requests.append((world, action))
                if action.name in self._batched:
                    worlds[action.name].append(world)
        batches = {}
        if worlds:
            reads = CandidateCollectionReads(self.manager, None)
            batches = {name: self._batch_select(self.actions[name], rows, reads) for name, rows in worlds.items()}
        selected = []
        for world, action in requests:
            item = self._select(action, world, None, batches)
            if item is not None:
                selected.append(ObjectSelection(action, world, item))
        return tuple(selected)

    def execute(self, name: str, *, world: int, current_tick: int) -> bool:
        """Evaluate from live state, then run the provider's ordinary command list."""
        action = self.actions.get(name)
        if action is None:
            return False
        item = self._select(action, world, None, {})
        if item is None:
            return False
        return self.execute_bound(ObjectSelection(action, world, item), current_tick=current_tick)

    def execute_bound(self, choice: ObjectSelection, *, current_tick: int) -> bool:
        """Execute the selected program without rerunning a predicate against a later state."""
        item = choice.item
        if not self.manager.collections.is_live(choice.world, item):
            return False
        commands = self.programs[item.item_type][choice.action.run]
        context = self._context(choice.world, item, tick=current_tick, streams=self.streams)
        self.command_executor.preflight_commands(commands, context)
        self.command_executor.execute_commands(commands, context)
        return True
