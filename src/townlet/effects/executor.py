"""Command executor for effect pipelines."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch

from townlet.config.effects_config import EffectScope
from townlet.effects.admission import EffectAdmissionError
from townlet.effects.branch_reads import BranchReads, active_branches, bind_branch_reads, remember_before_write
from townlet.effects.catalog import DurationProgram
from townlet.effects.collections import COLLECTION_RESOLVERS
from townlet.effects.context import DepartedCollectionOwnerError, ExecutionContext
from townlet.effects.limits import DeclaredLimit
from townlet.effects.scheduler import EffectInstanceId
from townlet.effects.schema import OBJECT_WRITES, CommandNode, CommandType
from townlet.vfs.namespace import (
    AFFORDANCE_PIPELINE,
    EFFECT_DURATION,
    EFFECT_PIPELINE,
    INTERACTION_PIPELINE,
    ItemBinding,
    Namespace,
    ReadContext,
    bind_reads,
)
from townlet.vfs.schema import VariableScope
from townlet.vfs.storage_dtype import storage_dtype
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.ast_nodes import ASTNode
from townlet.world.expression.context import ExecutionContext as ExprExecutionContext
from townlet.world.expression.domain import ExpressionDomainError, Typed
from townlet.world.expression.evaluator import Evaluator, FoldedEvaluator
from townlet.world.expression.frame import Frame

# NOTE: No ExpressionParser import - ASTs are pre-compiled by CommandCompiler!

__all__ = ["CommandExecutor"]


def _as_condition(value: torch.Tensor, keyword: str) -> torch.Tensor:
    """Command conditions are scalar after crossing the single-world boundary."""
    if value.ndim != 0:
        raise ValueError(f"'{keyword}' condition must be a scalar, got shape {tuple(value.shape)}")
    return value.to(torch.bool)


def _restrict(parent: torch.Tensor | None, condition: torch.Tensor) -> tuple[bool, torch.Tensor | None]:
    """Narrow the live set `parent` (None: every agent) by `condition`.

    Returns (any agent live, mask). A scalar condition keeps the parent mask: it is
    the degenerate per-agent mask that holds for everyone or for no one.
    """
    return bool(condition.item()), parent


def _evaluator(context: ExecutionContext, row: ExprExecutionContext) -> Evaluator:
    """A fresh evaluation for this command, sharing only device-bound constants."""
    if context.vfs_registry is None:
        return Evaluator(row.frame, row)
    return FoldedEvaluator(row.frame, row, context.vfs_registry.program_literals)


def _check_operand(evaluator: Evaluator, result: Typed, context: ExecutionContext, site: str) -> None:
    """Refuse a value outside its domain in a live world. An operand of a hook, or of work it delayed, names its effect."""
    if result.poison is None:
        return
    world = context.world_row()
    if not context.row_is_live(world):
        return
    try:
        evaluator.check_live(result, site=site, live=None, world_offset=world)
    except ExpressionDomainError as error:
        if context.effect is None:
            raise
        raise ExpressionDomainError(f"effect {context.effect.effect_id!r} {site}", error.worlds, *error.details) from None


def _row_operand(evaluator: Evaluator, node: ASTNode, context: ExecutionContext, site: str) -> Any:
    result = evaluator.evaluate(node)
    _check_operand(evaluator, result, context, site)
    return result.value if isinstance(result.value, str) else result.value[0]


def _switch_operand(value: Any, device: torch.device) -> torch.Tensor | str:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (int, float, bool)):
        return torch.tensor(value, device=device)
    if isinstance(value, str):
        return value
    raise ValueError(f"Unsupported switch value type: {type(value).__name__}")


def _cascade_depth_message(context: ExecutionContext, effect_id: str | None, limit: DeclaredLimit) -> str:
    """Name the spawn chain that reached the cascade depth limit, its cycle, and the world."""
    from townlet.effects.manager import ActiveEffect, EffectManager

    chain: tuple[str, ...] = ()
    if isinstance(context.effect_manager, EffectManager):
        chain = context.effect_manager.spawn_chain()
    if not chain and isinstance(context.effect, ActiveEffect):
        # Delivery resumes the owner after the synchronous call stack has unwound.
        chain = (context.effect.effect_id,)
    spawned = str(effect_id)
    path = (*chain, spawned)
    rendered = " -> ".join(f"`{name}`" for name in path)
    message = (
        f"Effect cascade depth limit exceeded in world {context.world_row()} at tick {context.current_tick}. "
        f"Effect `{spawned}` at depth {context.spawn_depth} reached {limit}. Lifecycle chain {rendered}."
    )
    if spawned in chain:
        start = len(chain) - 1 - chain[::-1].index(spawned)
        cycle = " -> ".join(f"`{name}`" for name in (*chain[start:], spawned))
        message += f" The cycle {cycle} needs a terminating condition or a policy that stops reapplication."
    if scheduled := context.scheduled_by.steps():
        message += f" Command chain: {' -> '.join(scheduled)}."
    return message


class CommandExecutor:
    """Execute effect commands against runtime context.

    IMPORTANT: Commands contain pre-compiled ASTs (from CommandCompiler).
    This executor NEVER parses expressions - it only evaluates pre-compiled ASTs.
    """

    def __init__(self) -> None:
        # The let bindings of each command list being run, innermost last: a list sees its own
        # and its enclosing lists' (the compiler refuses any other read). Each value is
        # (expression type, [1] tensor).
        self._scopes: list[dict[str, tuple[str, torch.Tensor]]] = []
        self._active_commands: list[CommandNode] = []

    def execute(self, command: CommandNode, context: ExecutionContext) -> None:
        """Execute single command, as a list of one.

        Raises:
            NotImplementedError: For unimplemented command types
        """
        self.execute_commands([command], context)

    def execute_commands(self, commands: Sequence[CommandNode], context: ExecutionContext) -> None:
        """Execute one command list in order, in a scope of its own: a ``let`` binds its name for the
        commands after it in this list and the lists nested in them, and the binding ends with the list."""
        self._run_list(commands, context, {})

    def _run_list(self, commands: Sequence[CommandNode], context: ExecutionContext, scope: dict[str, tuple[str, torch.Tensor]]) -> None:
        self._scopes.append(scope)
        try:
            for command in commands:
                if not context.bound_item_is_live():
                    break
                self._active_commands.append(command)
                try:
                    if context.scheduler is not None:
                        context.scheduler.charge(
                            context.world_row(), context.current_tick, "dispatch", self._active_commands, context.scheduled_by
                        )
                    self._preflight_command(command, context)
                    self._dispatch(command, context)
                finally:
                    self._active_commands.pop()
        except DepartedCollectionOwnerError:
            # A sibling iteration removed self. End just the list that needs
            # its collection. Other live elements still get their own turn.
            return
        finally:
            self._scopes.pop()

    def _run_nested(self, commands: Sequence[CommandNode], context: ExecutionContext) -> None:
        """A list nested in the running one: it reads the enclosing bindings; its own end with it."""
        self._run_list(commands, context, dict(self._scopes[-1]))

    def _dispatch(self, command: CommandNode, context: ExecutionContext) -> None:
        if command.type == CommandType.MODIFY:
            self._execute_modify(command, context)
        elif command.type == CommandType.LET:
            self._execute_let(command, context)
        elif command.type in (CommandType.SPAWN_EFFECT, CommandType.INTERRUPT_EFFECT):
            if command.target_ast is not None:
                from townlet.effects.admission import permission_denial_rng

                with permission_denial_rng(context):
                    self._execute_effect_command(command, context)
            else:
                self._execute_effect_command(command, context)
        elif command.type == CommandType.SPAWN_ITEM:
            self._execute_spawn_item(command, context)
        elif command.type in OBJECT_WRITES:
            if context.row_is_live(context.world_row()):
                self._execute_object_write(command, context)
        elif command.type == CommandType.SAMPLE:
            self._execute_sample(command, context)
        elif command.type == CommandType.IF:
            self._execute_if(command, context)
        elif command.type == CommandType.FOR_EACH:
            self._execute_for_each(command, context)
        elif command.type == CommandType.SWITCH:
            self._execute_switch(command, context)
        elif command.type == CommandType.PARALLEL:
            self._execute_parallel(command, context)
        elif command.type == CommandType.DELAY:
            self._execute_delay(command, context)
        else:
            raise NotImplementedError(f"Command type {command.type} not implemented")

    def preflight_commands(self, commands: Sequence[CommandNode], context: ExecutionContext) -> None:
        """Authorize a lifecycle pipeline without evaluating expressions or mutating state."""
        for command in commands:
            self._preflight_command(command, context)

    def _preflight_command(self, command: CommandNode, context: ExecutionContext) -> None:
        """Authorize compound command targets before this command mutates state.

        Constructed conditional branches are conservatively checked just like
        authored branches. Delayed work is checked when it executes, against its
        then-current target. This does not roll back earlier independent commands.
        """
        path = None
        if command.type == CommandType.MODIFY:
            path = command.path
        elif command.type == CommandType.SAMPLE:
            path = command.sample_store_path
        if path is not None:
            context.authorize_write_path(path)
        if command.type in OBJECT_WRITES:
            context.object_target(command.type.value)
        if command.type == CommandType.SPAWN_ITEM and command.initial_state:
            if command.item_type is None:
                raise ValueError("spawn_item overrides require a declared item type")
            if context.item_manager is None:
                raise ValueError("spawn_item overrides require an item manager")
            context.item_manager._authorize_spawn_state(command.item_type, command.initial_state)
        if command.type == CommandType.FOR_EACH:
            if command.collection is not None and command.collection not in COLLECTION_RESOLVERS:
                if context.owner_departed(command.collection):
                    return
                children = self._for_each_contexts(command, context)
            else:
                # Ordinary agent roles are independent of the selected row.
                # Do not evaluate a collection expression or resolver while
                # scanning a compound command's possible write policies.
                # The item and world stay bound when the agent target changes.
                # Bare writes can be denied even before a row is selected.
                children = [context]
            for child in children:
                for nested in command.body or []:
                    self._preflight_command(nested, child)
        elif command.type == CommandType.PARALLEL:
            for nested in command.parallel_commands or []:
                self._preflight_command(nested, context)
        elif command.type == CommandType.IF:
            for nested in [*(command.then_commands or []), *(command.else_commands or [])]:
                self._preflight_command(nested, context)
        elif command.type == CommandType.SWITCH:
            for _, branch in command.case_asts or []:
                for nested in branch:
                    self._preflight_command(nested, context)
            for nested in command.default_commands or []:
                self._preflight_command(nested, context)

    def _execute_let(self, command: CommandNode, context: ExecutionContext) -> None:
        """Evaluate the value once, where the command stands, and bind it for the rest of the list."""
        assert command.path is not None and command.value_ast is not None
        eval_ctx = self._make_eval_context(context, effect=context.effect, draw_site=command.draw_sites.get("value"))
        evaluator = _evaluator(context, eval_ctx)
        result = evaluator.evaluate(command.value_ast)
        _check_operand(evaluator, result, context, f"let {command.path}")
        assert isinstance(result.value, torch.Tensor)
        self._scopes[-1][command.path] = (result.kind, eval_ctx.frame.settle(result.value, result.rank))

    def _execute_modify(self, command: CommandNode, context: ExecutionContext) -> None:
        """Execute modify command.

        Args:
            command: Modify command node with pre-compiled value_ast
            context: Execution context
        """
        # ✅ PERF FIX: Use pre-compiled AST directly (NO parsing at runtime!)
        value_ast = command.value_ast
        assert command.path is not None, "MODIFY command must have path"

        # Create evaluation context from execution context
        eval_ctx = self._make_eval_context(context, effect=context.effect, draw_site=command.draw_sites.get("value"))

        # Create evaluator with context and evaluate pre-compiled expression
        evaluator = _evaluator(context, eval_ctx)
        assert value_ast is not None
        result = _row_operand(evaluator, value_ast, context, "modify")

        # Get the original value to check shape
        original = context.get_path(command.path)

        if result.shape != original.shape:
            raise ValueError(f"MODIFY value shape {tuple(result.shape)} does not match target {tuple(original.shape)}")

        remember_before_write(context, command.path, original)
        context.set_path(command.path, result)

    def _execute_effect_command(self, command: CommandNode, context: ExecutionContext) -> None:
        """Resolve spawn and interruption targets with the same binding and world checks."""
        operation = command.type.value
        if context.effect_manager is None:
            raise ValueError(f"effect_manager not set for {operation}")
        scheduler = context.effect_manager.scheduler
        limit = scheduler.limits.max_cascade_depth
        if context.spawn_depth >= limit.value:
            scheduler.abort(f"{_cascade_depth_message(context, command.effect_id, limit)} Attempted {operation}.")

        # Resolve target index (evaluate expression if needed)
        target_value: str | int | None = command.target
        if target_value is None and command.target_ast is not None:
            eval_ctx = self._make_eval_context(context, effect=context.effect, draw_site=command.draw_sites.get("target"))
            evaluator = _evaluator(context, eval_ctx)
            evaluated = _row_operand(evaluator, command.target_ast, context, f"{operation} target")
            if evaluated.numel() != 1:
                raise ValueError(f"{operation} target expression must resolve to a scalar index")
            target_value = int(evaluated.item())

        if target_value == "self":
            if not context.self_item_is_live():
                return
            if context.self_index is None:
                raise ValueError("self_index not set - cannot use 'self' target")
            target_idx = context.self_index
        elif target_value == "target":
            if context.target_index is None:
                raise ValueError("target_index not set - cannot use 'target' target")
            target_idx = context.target_index
        elif isinstance(target_value, int):
            target_idx = target_value
        else:
            raise ValueError(f"Invalid target: {target_value}")

        if command.effect_id is None:
            raise ValueError(f"{operation} command requires 'effect_id'")
        definition = context.effect_manager.catalog.get(command.effect_id)
        scope = EffectScope(definition.scope)
        world = context.world_row()
        if scope is EffectScope.AGENT or (scope is EffectScope.ITEM and context.vfs_registry is not None):
            from townlet.effects.manager import EffectManager

            entity_world = EffectManager.effect_world(scope, target_idx, world=None, vfs_registry=context.vfs_registry)
            context.require_same_world(f"{operation} '{command.effect_id}' target {scope.value} {target_idx}", entity_world)
            world = entity_world
        if not context.row_is_live(world):
            return
        if scope is EffectScope.ITEM and context.vfs_registry is not None:
            if context.vfs_registry.get_item_profile_for_index(target_idx) is None:
                raise ValueError(f"{operation} {command.effect_id!r} requires a live item at row {target_idx} in world {world}")
        if command.type == CommandType.INTERRUPT_EFFECT:
            assert command.which is not None and command.if_absent is not None
            context.effect_manager.interrupt_effect(
                command.effect_id,
                target_idx,
                context=context,
                which=command.which,
                if_absent=command.if_absent,
            )
            return
        if command.intensity is None:
            raise ValueError("spawn_effect command requires intensity")
        context.effect_manager.spawn_effect(
            effect_id=command.effect_id,
            target_entity_id=target_idx,
            intensity=command.intensity,
            # Actions and due work can spawn before the manager advances to this tick.
            current_step=context.current_tick,
            vfs_registry=context.vfs_registry,
            spawn_depth=context.spawn_depth,
            scheduled_by=context.scheduled_by,
            agent_positions=context.agent_positions,
            item_manager=context.item_manager,
            affordance_layout=context.affordance_layout,
            substrate=context.substrate,
            world=world,
        )

    def _execute_object_write(self, command: CommandNode, context: ExecutionContext) -> None:
        """Each primitive changes one reference, spatial placement, or object lifetime."""
        manager = context.item_manager
        assert manager is not None
        item = context.object_target(command.type.value)
        world = context.world_row()
        if command.type == CommandType.ATTACH:
            if command.target == "self":
                if not context.self_item_is_live():
                    return
                index, is_item = context.self_index, context.self_is_item
            else:
                index, is_item = context.target_index, context.target_is_item
            if index is None or manager.attach_item(item.instance_id, index=index, is_item=is_item) is None:
                raise ValueError(f"World {world}: invalid attachment of instance {item.instance_id} to {command.target!r}")
        elif command.type == CommandType.UNPLACE:
            manager.unplace(item.instance_id)
        elif command.type == CommandType.PLACE:
            if not context.self_item_is_live() and command.position in ("self", "random"):
                return
            strategy, origin, explicit = self._position_source(command, context)
            manager.place_item(item.instance_id, manager.find_spawn_location(world, strategy=strategy, origin=origin, explicit=explicit))
        elif command.type == CommandType.REMOVE_ITEM:
            manager.despawn_item(item.instance_id, context.current_tick)
        else:
            assert command.collection is not None
            path, owner = context.collection_address(command.collection)
            if command.type == CommandType.INSERT:
                changed = manager.collections.add(world, path, item, slot=command.slot, owner=owner)
            else:
                changed = manager.collections.remove(world, path, item, owner=owner)
            if not changed:
                raise EffectAdmissionError(
                    f"World {world}: cannot {command.type.value} {item.item_type!r} instance {item.instance_id} "
                    f"at {command.collection!r}. Check membership and available slots in the action predicate or an if."
                )

    @staticmethod
    def _position_source(command: CommandNode, context: ExecutionContext) -> tuple[str, tuple[Any, ...] | None, tuple[Any, ...] | None]:
        """A spatial selector has the same meaning for newly created and existing objects."""
        raw = command.position
        if raw in ("self", "random"):
            if context.self_index is None:
                raise ValueError(f"self_index required for position '{raw}'")
            return raw, CommandExecutor._entity_position(context, context.self_index, is_item=context.self_is_item), None
        if raw == "target":
            if context.target_index is None:
                raise ValueError("target_index required for position 'target'")
            return raw, CommandExecutor._entity_position(context, context.target_index, is_item=context.target_is_item), None
        if isinstance(raw, (list, tuple)):
            return "explicit", None, tuple(raw)
        raise ValueError(f"Invalid position: {raw}")

    def _execute_spawn_item(self, command: CommandNode, context: ExecutionContext) -> None:
        """Execute spawn_item command.

        Items are per world (S1). A context bound to one world (an agent, an item, any
        effect) spawns into that world when its row is live under the write mask.

        Args:
            command: Spawn item command node
            context: Execution context

        Raises:
            ValueError: If item_manager not available or invalid position
        """
        from townlet.items.instance import SpawnPosition

        if context.item_manager is None:
            raise ValueError("item_manager not set in context - cannot spawn items")

        item_type = command.item_type
        if item_type is None:
            raise ValueError("spawn_item command requires 'item_type'")
        if command.quantity is None:
            raise ValueError(f"spawn_item '{item_type}' requires a declared quantity")

        for target_world in context.live_worlds():
            for attempt in range(command.quantity):
                # Each success body can move or remove its creator before
                # the next attempt, including through another collection.
                if not context.bound_item_is_live():
                    return
                if not context.self_item_is_live() and command.position in ("self", "random"):
                    return
                # Dispatch paid for the first attempt. A full arena may refuse
                # every subsequent attempt without entering a success body.
                if attempt and context.scheduler is not None:
                    context.scheduler.charge(
                        target_world, context.current_tick, "spawn attempt", self._active_commands, context.scheduled_by
                    )
                position = SpawnPosition(*self._position_source(command, context))
                created = context.item_manager.spawn_item(
                    target_world,
                    item_type=item_type,
                    position=position,
                    current_tick=context.current_tick,
                    initial_state=command.initial_state,
                )
                if created is not None and command.body:
                    child = context.copy(target_index=created.vfs_index, target_is_item=True, enclosing_item_row=None)
                    self._run_nested(command.body, child)

    @staticmethod
    def _entity_position(context: ExecutionContext, index: int, *, is_item: bool) -> tuple[Any, ...]:
        """The position of the context's self/target entity: an agent, or an item row.

        Resolve explicit attachments independently of an observer’s projection.
        """
        if is_item:
            assert context.item_manager is not None
            item = context.item_manager.item_at_row(index)
            if item is None:
                raise ValueError(f"No live item holds arena row {index}; it has no position to spawn at")
            origin = context.item_manager.spatial_origin(item)
            if origin is None:
                raise ValueError(f"Unplaced item {item.instance_id} has no spatial position")
            if isinstance(origin, tuple):
                return origin
            index = origin
        if context.agent_positions is None:
            raise ValueError("agent_positions required to spawn at an agent's position")
        return tuple(context.agent_positions[index].tolist())

    def _execute_sample(self, command: CommandNode, context: ExecutionContext) -> None:
        """Sample from a distribution and store the result."""
        if command.sample_store_path is None:
            raise ValueError("sample command missing store path")
        dist = (command.sample_distribution or "").lower()
        if not dist:
            raise ValueError("sample command missing distribution")
        param_asts = command.sample_param_asts
        if not param_asts:
            raise ValueError("sample command requires compiled sample parameters")

        eval_ctx = self._make_eval_context(context, effect=context.effect, draw_site=None)
        evaluator = _evaluator(context, eval_ctx)

        def result_stream() -> torch.Generator:
            # Each parameter can draw independently. Bind the distribution only after
            # they finish, as all these operands reuse the world's scratch generator.
            generator = self._random_stream(context, eval_ctx.device, command.draw_sites.get("result"))
            if generator is None:
                raise RuntimeError("Engine defect: sample command executed in a context bound to no world stream")
            return generator

        def _eval_param(value: Any) -> torch.Tensor:
            if isinstance(value, torch.Tensor):
                return value.to(eval_ctx.device)
            if isinstance(value, (int, float, bool)):
                return torch.tensor(value, device=eval_ctx.device)
            raise ValueError(f"Unsupported param value type: {type(value).__name__}")

        def _eval_ast(name: str, ast: Any) -> torch.Tensor:
            eval_ctx.rng = self._random_stream(context, eval_ctx.device, command.draw_sites.get(name))
            val = _row_operand(evaluator, ast, context, "sample parameter")
            return _eval_param(val)

        target_tensor = context.get_path(command.sample_store_path)
        shape = tuple(target_tensor.shape)

        if dist == "uniform":
            min_val = _eval_ast("min", param_asts["min"])
            max_val = _eval_ast("max", param_asts["max"])
            rand = torch.rand(shape or (), device=eval_ctx.device, generator=result_stream())
            result = min_val + rand * (max_val - min_val)
        elif dist == "normal":
            mean = _eval_ast("mean", param_asts["mean"])
            std = _eval_ast("std", param_asts["std"])
            noise = torch.randn(shape or (), device=eval_ctx.device, generator=result_stream())
            result = mean + std * noise
        elif dist == "lognormal":
            mean = _eval_ast("mean", param_asts["mean"])
            std = _eval_ast("std", param_asts["std"])
            noise = torch.randn(shape or (), device=eval_ctx.device, generator=result_stream())
            result = torch.exp(mean + std * noise)
        elif dist == "exponential":
            rate = _eval_ast("rate", param_asts["rate"])
            # Clamp rate to avoid divide-by-zero
            rate = torch.clamp(rate, min=1e-8)
            rand = torch.rand(shape or (), device=eval_ctx.device, generator=result_stream())
            result = -torch.log(torch.clamp(rand, min=1e-8)) / rate
        elif dist == "bernoulli":
            p_val = _eval_ast("p", param_asts["p"])
            rand = torch.rand(shape or (), device=eval_ctx.device, generator=result_stream())
            result = (rand < p_val).to(dtype=target_tensor.dtype if target_tensor.is_floating_point() else torch.bool)
        elif dist == "categorical":
            ast_list = param_asts.get("probs")
            if ast_list is None:
                raise ValueError("categorical sample requires 'probs'")
            prob_tensors = [_eval_ast(f"probs[{index}]", ast) for index, ast in enumerate(ast_list)]
            probs_tensor = torch.stack(prob_tensors).to(eval_ctx.device)
            probs_sum = probs_tensor.sum()
            if probs_sum <= 0:
                raise ValueError("categorical probs must sum to > 0")
            probs_tensor = probs_tensor / probs_sum
            sample_count = int(torch.tensor(shape).prod().item()) if shape else 1
            sampled = torch.multinomial(probs_tensor, num_samples=sample_count, replacement=True, generator=result_stream())
            result = sampled.reshape(shape) if shape else sampled[0]
            result = result.to(dtype=target_tensor.dtype, device=eval_ctx.device)
        else:
            raise ValueError(f"Unsupported sample distribution '{dist}'")

        # Broadcast scalar results to target shape if needed
        if not shape and target_tensor.dim() > 0:
            result = result.expand_as(target_tensor)

        remember_before_write(context, command.sample_store_path, target_tensor)
        context.set_path(command.sample_store_path, result)
        return

    def _execute_if(self, command: CommandNode, context: ExecutionContext) -> None:
        """Execute if command.

        Args:
            command: If command node with pre-compiled condition_ast
            context: Execution context
        """
        # ✅ PERF FIX: Use pre-compiled AST directly (NO parsing at runtime!)
        cond_ast = command.condition_ast
        eval_ctx = self._make_eval_context(context, effect=context.effect, draw_site=command.draw_sites.get("condition"))

        # Create evaluator with context and evaluate pre-compiled condition
        evaluator = _evaluator(context, eval_ctx)
        assert cond_ast is not None
        condition = _as_condition(_row_operand(evaluator, cond_ast, context, "if condition"), "if")

        # Select one branch for the pipeline's world, preserving its enclosing mask.
        self._run_branch(command.then_commands or [], context, *_restrict(context.write_mask, condition))
        self._run_branch(command.else_commands or [], context, *_restrict(context.write_mask, ~condition))

    def _run_branch(self, commands: Sequence[CommandNode], context: ExecutionContext, live: bool, mask: torch.Tensor | None) -> None:
        """Run `commands` under `mask`; a branch no agent is live for is skipped.

        The skip is an optimisation, not semantics: every write under an all-false mask
        is a no-op, and spawns gate on the same mask.
        """
        if not live:
            return
        branch_context = context if mask is context.write_mask else context.copy(write_mask=mask)
        self._run_nested(commands, branch_context)

    def _execute_for_each(self, command: CommandNode, context: ExecutionContext) -> None:
        """Execute a preauthorized body for each resolved target."""
        children = self._for_each_contexts(command, context)
        # Resolve only when this loop executes, after earlier sibling writes.
        # Authorize all selected bodies before mutating the first selected row.
        for child_context in children:
            for body_cmd in command.body or []:
                self._preflight_command(body_cmd, child_context)
        for child_context in children:
            self._run_nested(command.body or [], child_context)

    def _for_each_contexts(self, command: CommandNode, context: ExecutionContext) -> list[ExecutionContext]:
        """Resolve the complete target set without mutating any target."""
        from townlet.effects.collections import resolve_collection

        # Resolve collection to list of indices (resolver or expression)
        indices = []
        collection_type = command.collection
        if collection_type and collection_type not in COLLECTION_RESOLVERS:
            assert context.item_manager is not None
            path, owner = context.collection_address(collection_type)
            members = context.item_manager.collections.items(context.world_row(), path, owner=owner)
            return [context.copy(target_index=item.vfs_index, target_is_item=True, enclosing_item_row=None) for item in members]
        if collection_type:
            indices = resolve_collection(
                collection_type=collection_type,
                context=context,
            )
        elif command.collection_ast is not None:
            eval_ctx = self._make_eval_context(context, effect=context.effect, draw_site=command.draw_sites.get("collection"))
            evaluator = _evaluator(context, eval_ctx)
            element = _row_operand(evaluator, command.collection_ast, context, "for_each collection")
            assert element.ndim == 0 and element.dtype == storage_dtype("agent_ref")
            row = element.item()
            if row != -1:  # A null reference selects nobody.
                indices = [row]
        else:
            raise ValueError("for_each command missing collection field (resolver or expression required)")

        contexts: list[ExecutionContext] = []
        for idx in indices:
            context.require_same_world(f"for_each element agent {idx}", idx)
            contexts.append(self._agent_child(context, idx))
        return contexts

    @staticmethod
    def _agent_child(context: ExecutionContext, index: int) -> ExecutionContext:
        """Selecting an agent preserves the enclosing item."""
        enclosing = context.enclosing_item_row
        if context.target_is_item:
            enclosing = context.target_index
        return context.copy(target_index=index, target_is_item=False, enclosing_item_row=enclosing)

    def _execute_switch(self, command: CommandNode, context: ExecutionContext) -> None:
        """Execute switch/case (equality-based, first-match wins)."""
        if command.switch_ast is None:
            raise ValueError("SWITCH command missing compiled switch_ast")

        eval_ctx = self._make_eval_context(context, effect=context.effect, draw_site=command.draw_sites.get("selector"))
        evaluator = _evaluator(context, eval_ctx)

        switch_eval = _switch_operand(_row_operand(evaluator, command.switch_ast, context, "switch selector"), eval_ctx.device)

        # Masked first-match per agent: a case runs for the agents it matches that no
        # earlier case took; the default runs for the agents no case took. A scalar
        # selector is the degenerate mask.
        remaining_live, remaining = True, context.write_mask
        for index, (when_ast, body) in enumerate(command.case_asts or []):
            if not remaining_live:
                break
            eval_ctx.rng = self._random_stream(context, eval_ctx.device, command.draw_sites.get(f"case[{index}]"))
            when_eval = _switch_operand(_row_operand(evaluator, when_ast, context, "switch case"), eval_ctx.device)
            if isinstance(switch_eval, str) or isinstance(when_eval, str):
                matches = torch.tensor(switch_eval == when_eval, device=eval_ctx.device)
            else:
                matches = _as_condition(switch_eval == when_eval, "switch")
            self._run_branch(body, context, *_restrict(remaining, matches))
            remaining_live, remaining = _restrict(remaining, ~matches)
        self._run_branch(command.default_commands or [], context, remaining_live, remaining)

    def _execute_parallel(self, command: CommandNode, context: ExecutionContext) -> None:
        """Disjoint writers can commit directly. Save only cells that siblings can observe."""
        branches = command.parallel_commands
        if len(command.parallel_reads) != len(branches):
            raise ValueError("Parallel commands require a compiled read plan for each branch")
        if not any(command.parallel_reads):
            for branch in branches:
                self._run_nested([branch], context)
            return
        watched = frozenset(path for paths in command.parallel_reads for path in paths)
        parents = active_branches.get(())
        saved: dict[tuple[str, int, int | None], torch.Tensor] = {}
        for branch, reads in zip(branches, command.parallel_reads, strict=True):
            with active_branches.set((*parents, BranchReads(watched, reads, saved))):
                self._run_nested([branch], context)

    def _execute_delay(self, command: CommandNode, context: ExecutionContext) -> None:
        """Enqueue delayed commands via scheduler (if available)."""
        # A previous iteration may have removed a bound owner or enclosing item.
        if not context.all_items_are_live():
            return
        if context.effect is not None:
            # A final hook cannot outlive its owner. A running command list
            # can also replace its own effect before reaching this delay.
            # Neither case should draw a tick count or consume queue capacity.
            if context.effect_ending:
                return
            assert context.effect_manager is not None
            if not context.effect_manager.is_active(context.effect, index=None):
                return
        if command.delay_ticks_ast is None:
            raise ValueError("delay command missing compiled ticks AST")

        scheduler = context.scheduler
        if scheduler is None:
            raise RuntimeError("delay command cannot run without scheduler")
        eval_ctx = self._make_eval_context(context, effect=context.effect, draw_site=command.draw_sites.get("ticks"))
        evaluator = _evaluator(context, eval_ctx)
        ticks_val = _row_operand(evaluator, command.delay_ticks_ast, context, "delay ticks")

        if isinstance(ticks_val, torch.Tensor):
            if ticks_val.numel() != 1:
                raise ValueError("delay ticks expression must resolve to scalar")
            delay_ticks = int(ticks_val.item())
        else:
            delay_ticks = int(ticks_val)

        context_overrides = {
            "self_index": context.self_index,
            "target_index": context.target_index,
            "self_is_item": context.self_is_item,
            "target_is_item": context.target_is_item,
            "enclosing_item_row": context.enclosing_item_row,
            "item_bindings": context.item_bindings(),
            "spawn_depth": context.spawn_depth,
            "effect": context.effect,
            # A delayed block runs under the mask that was live when it was scheduled,
            # so an `if` branch that schedules a delay stays per-agent.
            "write_mask": context.write_mask,
            # ... and reads the affordance row of the pipeline that scheduled it.
            "affordance_row": context.affordance_row,
            "scheduled_at": (*context.scheduled_at, context.current_tick),
            "scheduled_by": context.scheduled_by.then(command.delay_site or "an unlocated delay", context.current_tick),
        }

        # Delayed work is keyed by the entity that owns it (so an agent's death or an
        # item's despawn cancels it) and, when an effect scheduled it, by that effect
        # instance (so cancelling one effect cancels its own work only).
        scope: str | None = None
        entity_id: Any = context.self_index
        effect_instance: EffectInstanceId | None = None
        if context.effect is not None:
            from townlet.effects.manager import EffectManager

            scope, entity_id = EffectManager.schedule_key(context.effect)
            effect_instance = context.effect.instance_id
        elif context.self_index is not None:
            scope = "item" if context.self_is_item else "agent"

        scheduler.schedule(
            world=context.world_row(),
            commands=command.delay_commands or [],
            delay_ticks=delay_ticks,
            scope=scope,
            entity_id=entity_id,
            context_overrides=context_overrides,
            base_tick=None if context.current_tick is None else context.current_tick,
            effect_instance=effect_instance,
        )

    @staticmethod
    def _random_stream(context: ExecutionContext, device: torch.device, site: str | None) -> torch.Generator | None:
        """An explicit engine sequence, or this operand's own event in its bound world."""
        if context.rng is not None:
            return context.rng
        if site is None or context.streams is None:
            return None
        return context.streams.draw(context.world_row(), device, site=site, tick=context.current_tick, subject=context.draw_subject())

    @staticmethod
    def evaluate_duration(program: DurationProgram, context: ExecutionContext) -> int:
        """Settle once in the admitted target's world, without the caller's lets or lifecycle counters."""
        assert context.effect is not None
        row = CommandExecutor._bind_eval_context(context, EFFECT_DURATION, {"intensity": context.effect.intensity}, {}, program.draw_site)
        evaluator = _evaluator(context, row)
        result = evaluator.evaluate(program.ast)
        world = context.world_row()
        evaluator.check_live(result, site=program.site, live=None, world_offset=world)
        if result.kind not in {"int", "float"} or result.rank != 0 or not isinstance(result.value, torch.Tensor):
            raise ExpressionDomainError(program.site, (world,))
        ticks = result.value.item()
        if not 0 < ticks < (1 << 63) or (isinstance(ticks, float) and (not math.isfinite(ticks) or not ticks.is_integer())):
            raise ExpressionDomainError(program.site, (world,))
        return int(ticks)

    def matches(self, node: ASTNode, context: ExecutionContext, *, site: str) -> bool:
        """Resolve a checked, draw-free candidate predicate in the selected object's world."""
        from townlet.world.expression.ast_nodes import Constant

        if isinstance(node, Constant):
            return bool(node.value)
        row = self._bind_eval_context(context, INTERACTION_PIPELINE, {}, {}, None)
        return bool(_as_condition(_row_operand(_evaluator(context, row), node, context, site), site).item())

    def _make_eval_context(self, context: ExecutionContext, effect: Any | None, *, draw_site: str | None) -> ExprExecutionContext:
        read_context: ReadContext
        counters: dict[str, int | float] = {}
        if effect is not None:
            read_context = EFFECT_PIPELINE
            counters.update(intensity=effect.intensity, elapsed_ticks=effect.elapsed_ticks, duration_remaining=effect.duration_remaining)
        elif context.affordance_row is not None:
            read_context = AFFORDANCE_PIPELINE
        else:
            read_context = INTERACTION_PIPELINE
        return self._bind_eval_context(context, read_context, counters, self._scopes[-1] if self._scopes else {}, draw_site)

    @staticmethod
    def _bind_eval_context(
        context: ExecutionContext,
        read_context: ReadContext,
        counters: dict[str, int | float],
        lets: dict[str, tuple[str, torch.Tensor]],
        draw_site: str | None,
    ) -> ExprExecutionContext:
        """Bind and place the pipeline's one world, preserving its leading axis."""
        world = context.world_row()
        selection = slice(world, world + 1)
        frame = Frame(1, ())
        registry = context.vfs_registry
        device = torch.device("cpu") if registry is None else registry.device
        namespace = Namespace.of_registry(
            () if registry is None else registry.variables.values(),
            item_profiles={} if registry is None else registry.item_profiles,
        )
        item = context.bound_item()
        values: dict[str, torch.Tensor] = {}
        # Every bounded variable's declared bounds, for fraction(): the registry's, and the bound
        # item's state under its own profile's (``item.<name>``).
        bounds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if registry is not None:
            bounds.update(registry.variable_bounds)
            for name, variable in registry.variables.items():
                if variable.scope in read_context.variable_scopes:
                    value = registry.get(name, reader="engine")[selection]
                    if variable.scope == VariableScope.AFFORDANCE:
                        # This affordance's own row, one value per world.
                        assert context.affordance_row is not None
                        value = value[:, context.affordance_row]
                    values[name] = value
            if item is not None:
                profile = registry.get_item_profile_for_index(item)
                if profile is None:
                    raise KeyError(f"No item profile registered for vfs_index {item}")
                read_context = read_context.with_item(ItemBinding.of_profile(profile))
                values.update({f"item.{name}": value.unsqueeze(0) for name, value in context.read_item_state(item).items()})
                bounds.update({f"item.{name}": bound for name, bound in registry.item_bounds[profile].items()})
        bind_branch_reads(context, values)
        for name, counter in counters.items():
            values[name] = torch.tensor([counter], device=device, dtype=storage_dtype(read_context.locals[name]))
        if lets:
            read_context = replace(read_context, locals={**read_context.locals, **{name: kind for name, (kind, _) in lets.items()}})
            values.update({name: value for name, (_, value) in lets.items()})
        layout = context.affordance_layout
        positions = context.agent_positions
        reads = bind_reads(frame, namespace.entries(read_context), values)
        return ExprExecutionContext(
            frame,
            reads,
            device,
            None if positions is None else positions[selection].to(device=device),
            None if layout is None else AffordanceLayout(layout.positions[selection].to(device=device), layout.slots),
            None,
            CommandExecutor._random_stream(context, device, draw_site),
            None,
            substrate=context.substrate,
            variable_bounds=bounds,
            day_length=None if registry is None else registry.day_length,
            interactions=None,
            collection_read=context.collection_read(),
        )
