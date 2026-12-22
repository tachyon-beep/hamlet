"""Delayed command work: the scheduler and the runner that executes what falls due (S1).

A ``delay`` command in any command pipeline (an affordance's, an item's, a custom action's or
an effect's) schedules its block here. The environment owns this, not the effect system, so a
pack that declares no effects can still delay. Each tick the environment runs the work due at
that tick before effects tick, and drains the zero-delay work those ticks schedule after.

Delayed work is episode-scoped: ``reset`` clears it at every episode start. A checkpoint is taken
only at a completed episode boundary, so pending work never crosses one.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any, cast

import torch

from townlet.effects.scheduler import UNDELAYED, ScheduledItem, Scheduler

if TYPE_CHECKING:
    from townlet.effects.executor import CommandExecutor
    from townlet.effects.streams import CommandStreams
    from townlet.substrate.base import SpatialSubstrate
    from townlet.world.affordance_layout import AffordanceLayout


class DelayedCommands:
    """The scheduler of delayed blocks and their runner."""

    def __init__(self, *, scheduler: Scheduler, command_executor: CommandExecutor, streams: CommandStreams) -> None:
        self.scheduler = scheduler
        self.command_executor = command_executor
        self.streams = streams

    def reset(self) -> None:
        """Discard every pending block and rewind the clock at an episode boundary (no block runs)."""
        self.scheduler.reset(current_tick=0)

    def advance(
        self,
        current_tick: int,
        *,
        vfs_registry: Any,
        effect_manager: Any | None,
        item_manager: Any | None,
        agent_positions: torch.Tensor | None,
        affordance_layout: AffordanceLayout | None,
        substrate: SpatialSubstrate | None,
        live: torch.Tensor | None,
    ) -> bool:
        """Move the clock to ``current_tick`` and run the work due then; whether any ran."""
        due = self.scheduler.advance(current_tick)
        self._run(due, vfs_registry, effect_manager, item_manager, agent_positions, affordance_layout, substrate, live)
        return bool(due)

    def drain(
        self,
        *,
        vfs_registry: Any,
        effect_manager: Any | None,
        item_manager: Any | None,
        agent_positions: torch.Tensor | None,
        affordance_layout: AffordanceLayout | None,
        substrate: SpatialSubstrate | None,
        live: torch.Tensor | None,
    ) -> bool:
        """Run the zero-delay work scheduled during this tick until none is left; whether any ran."""
        ran = False
        while True:
            pending = self.scheduler.drain_due()
            if not pending:
                return ran
            ran = True
            self._run(pending, vfs_registry, effect_manager, item_manager, agent_positions, affordance_layout, substrate, live)

    def _run(
        self,
        scheduled_items: list[ScheduledItem],
        vfs_registry: Any,
        effect_manager: Any | None,
        item_manager: Any | None,
        agent_positions: torch.Tensor | None,
        affordance_layout: AffordanceLayout | None,
        substrate: SpatialSubstrate | None,
        live: torch.Tensor | None,
    ) -> None:
        """Execute delayed blocks under the current tick's spatial state.

        A delayed block keeps the mask that was live when it was scheduled, narrowed by
        this tick's live worlds, and the context it was scheduled in.
        """
        from townlet.effects.context import ExecutionContext
        from townlet.effects.manager import NullItemManager

        def bind(item: ScheduledItem) -> ExecutionContext:
            overrides = dict(item.context_overrides)
            self_index = overrides.pop("self_index", None)
            target_index = overrides.pop("target_index", None)
            self_is_item = overrides.pop("self_is_item", False)
            target_is_item = overrides.pop("target_is_item", False)
            spawn_depth = overrides.pop("spawn_depth", 0)
            effect_override = overrides.pop("effect", None)
            write_mask = overrides.pop("write_mask", None)
            affordance_row = overrides.pop("affordance_row", None)
            if live is not None and write_mask is None:
                write_mask = live
            elif live is not None:
                write_mask = write_mask & live

            # Derive defaults from scope/entity when not explicitly provided: agent- and
            # item-scoped work is keyed by its integer row.
            if item.scope == "agent" and self_index is None and item.entity_id is not None:
                self_index = int(cast(int, item.entity_id))
                if target_index is None:
                    target_index = self_index
            if item.scope == "item" and self_index is None and item.entity_id is not None:
                self_index = int(cast(int, item.entity_id))
                self_is_item = True

            return ExecutionContext(
                vfs_registry=vfs_registry,
                self_index=self_index,
                target_index=target_index,
                effect=effect_override,
                write_mask=write_mask,
                self_is_item=self_is_item,
                target_is_item=target_is_item,
                enclosing_item_row=overrides.pop("enclosing_item_row", None),
                effect_manager=effect_manager,
                streams=self.streams,
                item_manager=item_manager or NullItemManager(),
                spawn_depth=spawn_depth,
                agent_positions=agent_positions,
                affordance_layout=affordance_layout,
                substrate=substrate,
                current_tick=self.scheduler.current_tick,
                scheduled_at=overrides.pop("scheduled_at", ()),
                scheduled_by=overrides.pop("scheduled_by", UNDELAYED),
                scheduler=self.scheduler,
                affordance_row=affordance_row,
            )

        # Capture all item identities before any job in this batch frees a row.
        # The scheduler can cancel pending jobs, but this batch has already drained.
        queue = deque((item, bind(item)) for item in scheduled_items)
        while queue:
            item, ctx = queue.popleft()
            # The pending scheduler no longer owns this batch. A previous
            # job can still replace a sibling's effect before its turn.
            if not ctx.row_is_live(item.world):
                continue
            # Commands scheduled with live subjects keep their generations even
            # when the scheduler has already handed the batch to the dispatcher.
            bindings = item.context_overrides.get("item_bindings")
            if bindings and ctx.item_bindings() != bindings:
                continue
            if item.effect_instance is not None:
                assert effect_manager is not None and ctx.effect is not None
                if not effect_manager.is_active(ctx.effect, index=None):
                    continue
            # A previous job can remove the owner of a delay that addressed
            # a different, still-live item inside a collection loop.
            if ctx.all_items_are_live():
                self.command_executor.execute_commands(item.commands, ctx)
            queue.extend((extra, bind(extra)) for extra in self.scheduler.drain_due())
