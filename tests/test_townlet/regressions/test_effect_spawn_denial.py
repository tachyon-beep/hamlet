"""Rejected lifecycle writes must precede any effect admission/reapplication state."""

from copy import deepcopy
from dataclasses import asdict

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.manager import EffectManager
from townlet.effects.scheduler import Scheduler
from townlet.effects.schema import CommandNode, CommandType
from townlet.effects.streams import CommandStreams
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.registry import VariableRegistry
from townlet.world.expression import ExpressionParser


def _setup(policy: str) -> tuple[EffectManager, VariableRegistry, dict[str, torch.Tensor]]:
    profiles = {
        profile: CompiledItemProfile(
            profile_name=profile,
            variables=[
                CompiledVariable(
                    bounds=None,
                    name="charge",
                    type="float",
                    exposed_to=(),
                    lifetime="episode",
                    readable_by=("engine",),
                    writable_by=writers,
                    initial_value=2.0,
                )
            ],
        )
        for profile, writers in [("writable", ("engine",)), ("sealed", ())]
    }
    # Each world's agent carries an energy meter as registry state; `bars` holds its live view.
    registry, bars = meter_registry({"energy": torch.full((2,), 3.0)}, items_per_world=2, item_profiles=profiles)
    for index, profile in enumerate(profiles):
        registry._initialize_item_row(profile, index)
        registry.register_item_instance(index, profile)
    effect = CompiledEffect(
        id="charging",
        scope="item",
        duration=5,
        reapply_policy=policy,
        observable=True,
        on_spawn=[],
        on_tick=[_write("energy", "energy + 1.0")],
        on_despawn=[],
        on_interrupt=[],
    )
    # item: 3 — one item carries two stacked `charging` plus the `child` these cascades
    # spawn; the budget is enforced at admission, and a refused child would never reach
    # the sealed write whose denial these tests exercise.
    manager = EffectManager(
        catalog=EffectCatalog(effects={effect.id: effect}, max_active_effects={"global": 0, "agent": 0, "item": 3, "affordance": 0}),
        command_executor=CommandExecutor(),
        streams=CommandStreams(world_ids=("first", "second"), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    return manager, registry, bars


def _authored_write(path: str, value: str) -> CommandNode:
    return CommandNode(type=CommandType.MODIFY, path=path, value_expr=value)


def _write(path: str, value: str) -> CommandNode:
    return command_compiler({"item.charge": "float", "energy": "float"}, item=True).compile_command(_authored_write(path, value))


def _pipeline_with_denial() -> list[CommandNode]:
    """Earlier mutation, RNG and scheduling expose a late authorization failure."""
    compiler = command_compiler({"item.charge": "float", "energy": "float"}, item=True)
    return compiler.compile_commands(
        [
            CommandNode(type=CommandType.MODIFY, path="energy", value_expr="9.0"),
            CommandNode(
                type=CommandType.SAMPLE,
                sample_store_path="energy",
                sample_distribution="uniform",
                sample_params={"min": 0.0, "max": 1.0},
            ),
            CommandNode(type=CommandType.DELAY, delay_ticks_expr="2", delay_commands=[_authored_write("energy", "7.0")]),
            CommandNode(type=CommandType.MODIFY, path="item.charge", value_expr="2.0"),
        ]
    )


@pytest.mark.parametrize("entry", ["manager", "command"])
def test_denied_item_spawn_cannot_leave_a_live_effect(entry: str) -> None:
    manager, registry, bars = _setup("stack")
    manager.catalog.effects["charging"].on_spawn = [_write("item.charge", "2.0")]
    with pytest.raises(PermissionError, match="sealed"):
        if entry == "manager":
            manager.spawn_effect("charging", 1, 1.0, 0, vfs_registry=registry)
        else:
            command = _engine_spawn("charging", "1 + 0")
            context = ExecutionContext(vfs_registry=registry, effect_manager=manager, self_index=registry.item_world(1))
            CommandExecutor().execute(command, context)
    # A later tick must not execute the rejected effect's otherwise permitted hook.
    manager.tick(registry, current_step=1)
    assert torch.equal(bars["energy"], torch.full((2,), 3.0))
    assert manager.get_all_active_effects() == []
    assert manager.item_effects == {}
    assert manager.next_instance_ids == [0, 0]


@pytest.mark.parametrize("hook", ["on_spawn", "on_interrupt"])
def test_denied_replacement_never_draws_a_duration(hook: str) -> None:
    manager, registry, _ = _setup("replace")
    original = manager.spawn_effect("charging", 1, 1.0, 0, vfs_registry=registry)
    assert original is not None
    definition = manager.catalog.effects["charging"]
    definition.duration = "where(uniform() < 0.5, 2, 3)"
    definition.duration_program = command_compiler({"item.charge": "float"}, item=True).compile_duration(
        definition.duration, "duration", definition.id
    )
    setattr(definition, hook, [_write("item.charge", "4.0")])
    rng = manager.streams.world_rng(0, torch.device("cpu"))
    before = rng.get_state()
    with pytest.raises(PermissionError, match="sealed"):
        manager.spawn_effect("charging", 1, 1.0, 1, vfs_registry=registry)
    assert torch.equal(rng.get_state(), before)
    assert manager.get_all_active_effects() == [original]


@pytest.mark.parametrize(
    "policy, denied_hook", [("stack", "on_spawn"), ("merge", "on_interrupt"), ("replace", "on_interrupt"), ("replace", "on_spawn")]
)
def test_denied_reapplication_preserves_existing_effect_and_all_state(policy: str, denied_hook: str) -> None:
    manager, registry, bars = _setup(policy)
    existing = manager.spawn_effect("charging", 1, 1.0, 0, vfs_registry=registry)
    assert existing is not None
    existing.duration_remaining = 3
    existing.elapsed_ticks = 2
    manager.scheduler.schedule([_write("energy", "5.0")], 4, scope="item", entity_id=1)
    effect = manager.catalog.effects["charging"]
    setattr(effect, denied_hook, _pipeline_with_denial())
    if policy == "replace" and denied_hook == "on_spawn":
        effect.on_interrupt = [_write("energy", "6.0")]
    before_effect = asdict(existing)
    before_pending = deepcopy(manager.scheduler.pending)
    before_rng = torch.get_rng_state().clone()
    assert registry.item_vfs is not None
    before_vfs = registry.item_vfs.clone()
    with pytest.raises(PermissionError, match="sealed"):
        manager.spawn_effect("charging", 1, 0.5, 2, vfs_registry=registry)
    assert torch.equal(bars["energy"], torch.full((2,), 3.0))
    assert torch.equal(registry.item_vfs, before_vfs)
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert manager.scheduler.pending == before_pending
    assert asdict(existing) == before_effect
    assert manager.get_all_active_effects() == [existing]
    assert manager.next_instance_ids == [1, 0]


def test_item_spawn_authorizes_the_resolved_profile() -> None:
    manager, registry, bars = _setup("stack")
    manager.catalog.effects["charging"].on_spawn = [_write("item.charge", "4.0")]
    manager.spawn_effect("charging", 0, 1.0, 0, vfs_registry=registry)
    assert registry.read_item("writable", "charge", 0, reader="engine") == 4.0
    with pytest.raises(PermissionError, match="sealed"):
        manager.spawn_effect("charging", 1, 1.0, 0, vfs_registry=registry)
    assert len(manager.get_all_active_effects()) == 1
    assert registry.read_item("sealed", "charge", 1, reader="engine") == 2.0


@pytest.mark.parametrize("policy", ["renew", "merge"])
def test_reapplication_does_not_authorize_unused_spawn_hook(policy: str) -> None:
    manager, registry, bars = _setup(policy)
    existing = manager.spawn_effect("charging", 1, 1.0, 0, vfs_registry=registry)
    assert existing is not None
    existing.duration_remaining = 2
    manager.catalog.effects["charging"].on_spawn = [_write("item.charge", "9.0")]
    reapplied = manager.spawn_effect("charging", 1, 0.5, 1, vfs_registry=registry)
    assert reapplied is existing
    assert existing.duration_remaining == (5 if policy == "renew" else 2)
    assert existing.intensity == (1.0 if policy == "renew" else 1.5)
    assert manager.next_instance_ids == [1, 0]


def _engine_spawn(effect_id: str, target_expr: str) -> CommandNode:
    """An engine-built spawn on a fixed item row in the pipeline's world.

    An authored constant target is refused at compile (S1: a row is one world's entity), so
    the node is built with its target AST directly, as an engine caller would.
    """
    return CommandNode(
        type=CommandType.SPAWN_EFFECT,
        effect_id=effect_id,
        target_expr=target_expr,
        target_ast=ExpressionParser().parse(target_expr),
        intensity=1.0,
    )


def _child_spawn(target_expr: str) -> CommandNode:
    return _engine_spawn("child", target_expr)


def _add_child(manager: EffectManager) -> None:
    manager.catalog.effects["child"] = CompiledEffect(
        id="child",
        scope="item",
        duration=5,
        reapply_policy="stack",
        observable=True,
        on_spawn=[_write("item.charge", "4.0")],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )


@pytest.mark.parametrize("policy", ["stack", "merge", "replace"])
def test_descendant_denial_restores_parent_reapplication_and_aliases(policy: str) -> None:
    manager, registry, bars = _setup(policy)
    _add_child(manager)
    existing = manager.spawn_effect("charging", 1, 1.0, 0, vfs_registry=registry)
    assert existing is not None
    manager.scheduler.schedule([_write("energy", "5.0")], 4, scope="item", entity_id=1)
    pending_list = manager.scheduler.pending[4]
    scope_list = manager.item_effects[1]
    energy = bars["energy"]
    before_effect = asdict(existing)
    before_rng = torch.get_rng_state().clone()
    pipeline = [
        _write("energy", "9.0"),
        command_compiler({"energy": "float"}).compile_command(
            CommandNode(type=CommandType.DELAY, delay_ticks_expr="2", delay_commands=[_authored_write("energy", "7.0")])
        ),
        _child_spawn("where(uniform(0.0, 1.0) > -1.0, 1, 0)"),
    ]
    effect = manager.catalog.effects["charging"]
    if policy == "merge":
        effect.on_interrupt = pipeline
    else:
        effect.on_spawn = pipeline
    with pytest.raises(PermissionError, match="sealed"):
        manager.spawn_effect("charging", 1, 0.5, 2, vfs_registry=registry)
    # The rollback restores registry state in place: the meter view still aliases the live arena.
    assert registry.agent_state().untyped_storage().data_ptr() == energy.untyped_storage().data_ptr()
    assert torch.equal(energy, torch.full((2,), 3.0))
    assert manager.item_effects == {1: [existing]}
    assert manager.item_effects[1] is scope_list
    assert manager.scheduler.pending == {4: pending_list}
    assert manager.scheduler.pending[4] is pending_list
    assert asdict(existing) == before_effect
    assert manager.next_instance_ids == [1, 0]
    assert torch.equal(torch.get_rng_state(), before_rng)


def test_denied_top_level_dynamic_target_preserves_rng() -> None:
    manager, registry, bars = _setup("stack")
    _add_child(manager)
    before_rng = torch.get_rng_state().clone()
    with pytest.raises(PermissionError, match="sealed"):
        CommandExecutor().execute(
            _child_spawn("where(uniform(0.0, 1.0) > -1.0, 1, 0)"),
            ExecutionContext(
                vfs_registry=registry,
                effect_manager=manager,
                self_index=registry.item_world(1),
                rng=torch.Generator().manual_seed(0),
            ),
        )
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert manager.get_all_active_effects() == []


def test_successful_cascade_uses_prior_writes_and_samples_target_once() -> None:
    # The manager captures the run seed at construction, so seed before building it.
    torch.manual_seed(16)
    manager, registry, bars = _setup("stack")
    _add_child(manager)
    manager.catalog.effects["charging"].on_spawn = [
        _write("energy", "9.0"),
        _child_spawn("where(energy > 8.0 and uniform(0.0, 1.0) > -1.0, 0, 1)"),
    ]
    global_rng = torch.get_rng_state().clone()
    manager.spawn_effect("charging", 0, 1.0, 0, vfs_registry=registry)
    assert registry.read_item("writable", "charge", 0, reader="engine") == 4.0
    assert [effect.effect_id for effect in manager.get_all_active_effects()] == ["charging", "child"]
    # The target is sampled once, from the effect's world stream (S1), not the global one.
    assert torch.equal(torch.get_rng_state(), global_rng)
    world = manager.get_all_active_effects()[0].world
    reference = CommandStreams(world_ids=("first", "second"), training_seed=16).world_rng(world, torch.device("cpu"))
    torch.rand((), generator=reference)
    assert torch.equal(manager.streams.world_rngs[world].get_state(), reference.get_state())


@pytest.mark.parametrize("entry", ["context", "environment"])
def test_successful_cascade_with_disabled_item_service(entry: str) -> None:
    from townlet.environment.null_managers import NullItemManager

    manager, registry, bars = _setup("stack")
    _add_child(manager)
    manager.catalog.effects["charging"].on_spawn = [_child_spawn("0")]
    if entry == "context":
        command = CommandNode(type=CommandType.SPAWN_EFFECT, effect_id="charging", target=0, intensity=1.0)
        context = ExecutionContext(vfs_registry=registry, effect_manager=manager, self_index=registry.item_world(0))
        CommandExecutor().execute(command, context)
    else:
        manager.spawn_effect("charging", 0, 1.0, 0, vfs_registry=registry, item_manager=NullItemManager())
    assert registry.read_item("writable", "charge", 0, reader="engine") == 4.0


def test_compiled_switch_cascade_denial_preserves_parent_state() -> None:
    manager, registry, bars = _setup("stack")
    _add_child(manager)
    parse = ExpressionParser().parse
    # Execution consumes compiled branches (case_asts); there are no source cases.
    switch = CommandNode(
        type=CommandType.SWITCH, switch_expr="1", switch_ast=parse("1"), cases=[], case_asts=[(parse("1"), [_child_spawn("1")])]
    )
    manager.catalog.effects["charging"].on_spawn = [_write("energy", "9.0"), switch]
    with pytest.raises(PermissionError, match="sealed"):
        manager.spawn_effect("charging", 1, 1.0, 0, vfs_registry=registry)
    assert torch.equal(bars["energy"], torch.full((2,), 3.0))
    assert manager.get_all_active_effects() == []
    assert manager.next_instance_ids == [0, 0]
