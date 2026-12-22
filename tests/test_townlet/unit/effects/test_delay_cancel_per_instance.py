"""Replacing an effect cancels only the old instance's delayed work."""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet._fixtures.delayed_ticks import tick_with_delays
from tests.test_townlet.helpers.execution_limits import declared_limits
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.executor import CommandExecutor
from townlet.effects.manager import EffectManager
from townlet.effects.scheduler import Scheduler
from townlet.effects.schema import CommandNode, CommandType
from townlet.effects.streams import CommandStreams
from townlet.vfs.registry import VariableRegistry

SCHEMA = {"a": "float", "b": "float"}


def _delayed_set(bar: str) -> CommandNode:
    return command_compiler(SCHEMA).compile_command(
        CommandNode(
            type=CommandType.DELAY,
            delay_ticks_expr="2",
            delay_commands=[CommandNode(type=CommandType.MODIFY, path=bar, value_expr="5.0")],
        )
    )


def _global(effect_id: str, bar: str, *, on_interrupt: list[CommandNode]) -> CompiledEffect:
    return CompiledEffect(
        id=effect_id,
        scope="global",
        duration=50,
        reapply_policy="replace",
        observable=False,
        subject_disclosure=None,
        on_spawn=[_delayed_set(bar)],
        on_tick=[],
        on_despawn=[],
        on_interrupt=on_interrupt,
    )


def _manager(*, interrupt: bool, pending: int = 10_000) -> tuple[EffectManager, VariableRegistry, dict[str, torch.Tensor]]:
    noop = [command_compiler(SCHEMA).compile_command(CommandNode(type=CommandType.MODIFY, path="b", value_expr="b"))]
    on_interrupt = noop if interrupt else []
    catalog = EffectCatalog(
        effects={"first": _global("first", "a", on_interrupt=on_interrupt), "second": _global("second", "b", on_interrupt=on_interrupt)},
        max_active_effects={"global": 4, "agent": 0, "item": 0, "affordance": 0},
    )
    manager = EffectManager(
        catalog=catalog,
        command_executor=CommandExecutor(),
        scheduler=Scheduler(time_enabled=True, limits=declared_limits(max_pending_per_world=pending)),
        streams=CommandStreams(world_ids=("first", "second"), training_seed=16),
    )
    store, bars = meter_registry({"a": torch.zeros(2), "b": torch.zeros(2)})
    return manager, store, bars


def test_delayed_capacity_is_per_world_even_for_global_effects():
    manager, store, bars = _manager(interrupt=False, pending=1)
    first = manager.spawn_effect("first", 0, 1.0, 0, vfs_registry=store, world=0)
    peer = manager.spawn_effect("second", 1, 1.0, 0, vfs_registry=store, world=1)
    assert [entry.effect_instance for entry in manager.scheduler.pending[2]] == [first.instance_id, peer.instance_id]
    with pytest.raises(RuntimeError, match="max_pending_per_world"):
        manager.scheduler.schedule([], 5, scope="agent", entity_id=0, world=0)
    for step in range(3):
        tick_with_delays(manager, vfs_registry=store, current_step=step)
    assert bars["a"].tolist() == [5.0, 0.0]
    assert bars["b"].tolist() == [0.0, 5.0]
    assert manager.spawn_effect("second", 0, 1.0, 3, vfs_registry=store, world=0) is not None


@pytest.mark.parametrize("interrupt", [True, False])
@pytest.mark.parametrize("peer_world", [0, 1], ids=["same-world", "other-world"])
def test_replacing_one_global_effect_only_cancels_its_own_delayed_write(interrupt, peer_world):
    manager, store, bars = _manager(interrupt=interrupt)
    original = manager.spawn_effect("first", 0, 1.0, 0, vfs_registry=store, world=0)
    peer = manager.spawn_effect("second", peer_world, 1.0, 0, vfs_registry=store, world=peer_world)
    assert peer.instance_id == (manager.world_ids[peer_world], 0 if peer_world else 1)
    tick_with_delays(manager, vfs_registry=store, current_step=0)

    replacement = manager.spawn_effect("first", 0, 1.0, 1, vfs_registry=store, world=0)
    assert replacement.instance_id != original.instance_id
    for step in (1, 2):
        tick_with_delays(manager, vfs_registry=store, current_step=step)
    assert bars["a"].tolist() == [0.0, 0.0]
    assert bars["b"].tolist() == ([0.0, 5.0] if peer_world else [5.0, 0.0])

    tick_with_delays(manager, vfs_registry=store, current_step=3)
    assert bars["a"].tolist() == [5.0, 0.0]
