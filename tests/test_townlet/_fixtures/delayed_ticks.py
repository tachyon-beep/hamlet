"""Tick an effect manager the way the environment does: delayed work due at the tick runs
before effects tick, and the zero-delay work they schedule drains after."""

from __future__ import annotations

from typing import Any

from townlet.effects.delayed import DelayedCommands
from townlet.effects.manager import EffectManager


def delayed_for(manager: EffectManager) -> DelayedCommands:
    """The runner over the manager's scheduler, executor and streams."""
    assert manager.command_executor is not None
    return DelayedCommands(scheduler=manager.scheduler, command_executor=manager.command_executor, streams=manager.streams)


def tick_with_delays(manager: EffectManager, *, vfs_registry: Any, current_step: int, **spatial: Any) -> None:
    """One environment tick of delayed work and effects (``spatial``: item_manager, positions, layout, substrate, live)."""
    inputs = {
        "item_manager": None,
        "agent_positions": None,
        "affordance_layout": None,
        "substrate": None,
        "live": None,
        **spatial,
    }
    delayed = delayed_for(manager)
    delayed.advance(current_step, vfs_registry=vfs_registry, effect_manager=manager, **inputs)
    manager.tick(vfs_registry=vfs_registry, current_step=current_step, **inputs)
    delayed.drain(vfs_registry=vfs_registry, effect_manager=manager, **inputs)
