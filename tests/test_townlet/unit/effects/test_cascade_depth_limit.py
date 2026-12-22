"""Tests for effect cascade depth limiting."""

import pytest

from tests.test_townlet.helpers.execution_limits import declared_limits
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.scheduler import Scheduler
from townlet.effects.schema import CommandNode, CommandType

DEPTH = 4


class _StubEffectManager:
    def __init__(self, catalog: EffectCatalog):
        self.catalog = catalog
        self.spawn_calls: list[tuple] = []
        self.current_step = 0
        self.scheduler = Scheduler(time_enabled=True, limits=declared_limits(max_cascade_depth=DEPTH))

    def spawn_effect(self, **kwargs):
        self.spawn_calls.append(kwargs)


def _make_context(spawn_depth: int, manager: _StubEffectManager) -> ExecutionContext:
    return ExecutionContext(
        effect_manager=manager,
        self_index=0,
        target_index=0,
        spawn_depth=spawn_depth,
    )


def _make_catalog(effect_id: str = "shield") -> EffectCatalog:
    compiled = CompiledEffect(
        id=effect_id,
        scope="agent",
        duration=5,
        reapply_policy="stack",
        observable=True,
        subject_disclosure=None,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )
    return EffectCatalog(
        effects={effect_id: compiled},
        max_active_effects={"global": 8, "agent": 8, "item": 8, "affordance": 8},
    )


def _spawn_command(effect_id: str = "shield") -> CommandNode:
    return CommandNode(
        type=CommandType.SPAWN_EFFECT,
        effect_id=effect_id,
        target=0,  # explicit index to avoid self/target resolution
        intensity=1.0,
    )


def test_cascade_depth_limit_triggers_error():
    """spawn_effect should hard-fail once cascade depth limit is reached."""
    catalog = _make_catalog()
    manager = _StubEffectManager(catalog)
    executor = CommandExecutor()
    context = _make_context(spawn_depth=DEPTH, manager=manager)
    cmd = _spawn_command()

    with pytest.raises(
        RuntimeError, match=r"depth limit exceeded in world 0 .*`execution_limits.max_cascade_depth` 4 declared at effects.yaml:1"
    ):
        executor.execute(cmd, context)

    # Ensure no spawn was attempted once limit tripped
    assert not manager.spawn_calls


def test_cascade_depth_within_limit_spawns():
    """spawn_effect should succeed when under the cascade depth cap."""
    catalog = _make_catalog()
    manager = _StubEffectManager(catalog)
    executor = CommandExecutor()
    context = _make_context(spawn_depth=DEPTH - 1, manager=manager)
    cmd = _spawn_command()

    executor.execute(cmd, context)

    assert len(manager.spawn_calls) == 1
    call_kwargs = manager.spawn_calls[0]
    assert call_kwargs["effect_id"] == "shield"
    assert call_kwargs["target_entity_id"] == 0
