"""Rejected lifecycle writes must precede any effect admission/reapplication state."""

from copy import deepcopy
from dataclasses import asdict

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.execution_limits import declared_limits
from tests.test_townlet.helpers.meter_registry import meter_registry
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import ItemAppearanceRuleConfig, ItemsAppearanceConfig
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.manager import EffectManager
from townlet.effects.programs import CompiledItemType, ItemCatalogProgram
from townlet.effects.scheduler import Scheduler
from townlet.effects.schema import CommandNode, CommandType
from townlet.effects.streams import CommandStreams
from townlet.items.manager import ItemManager
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.registry import VariableRegistry
from townlet.world.expression import ExpressionParser
from townlet.world.expression.functions import REQUIRES_RANDOM
from townlet.world.expression.proofs import calls_requiring


def _setup(
    policy: str, *, items_per_world: int = 2, pending: int = 10_000
) -> tuple[EffectManager, VariableRegistry, dict[str, torch.Tensor]]:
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
    registry, bars = meter_registry({"energy": torch.full((2,), 3.0)}, items_per_world=items_per_world, item_profiles=profiles)
    for index, profile in enumerate(profiles):
        registry._initialize_item_row(profile, index)
        registry.register_item_instance(index, profile)
    effect = CompiledEffect(
        id="charging",
        scope="item",
        duration=5,
        reapply_policy=policy,
        observable=True,
        subject_disclosure="hidden",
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
        scheduler=Scheduler(time_enabled=True, limits=declared_limits(max_pending_per_world=pending)),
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
    manager.scheduler.schedule([_write("energy", "5.0")], 4, scope="item", entity_id=1, world=0)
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
    ast = ExpressionParser().parse(target_expr)
    return CommandNode(
        type=CommandType.SPAWN_EFFECT,
        effect_id=effect_id,
        target_expr=target_expr,
        target_ast=ast,
        draw_sites={"target": f"engine:{effect_id}:target"} if calls_requiring(ast, REQUIRES_RANDOM) else {},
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
        subject_disclosure="hidden",
        on_spawn=[_write("item.charge", "4.0")],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )


def _with_items() -> tuple[EffectManager, ItemManager, VariableRegistry]:
    effects, registry, _ = _setup("stack", items_per_world=4)
    _add_child(effects)
    kinds = ("writable", "sealed")
    definitions = tuple(
        CompiledItemType(
            id=kind,
            item_profile=kind,
            name=kind,
            icon="*",
            duration=None,
            cooldown=None,
            capacity=2,
            programs={},
        )
        for kind in kinds
    )
    items = ItemManager(
        catalog=ItemCatalogProgram(
            item_types=definitions,
            max_items_in_world=3,
            arena_capacity=4,
            projection="tools",
            actions=(),
            collections=(
                CollectionSpec("agent", "agent", "tools", 1, kinds),
                CollectionSpec("agent", "agent", "watchlist", 2, kinds),
                CollectionSpec("writable", "item", "contents", 2, ("sealed",)),
                CollectionSpec("sealed", "item", "related", 1, ("writable",)),
            ),
        ),
        items_per_world=4,
        world_context=item_world_context(2),
        substrate=make_grid2d_substrate(),
        device="cpu",
        vfs_registry=registry,
        effect_manager=effects,
        scheduler=effects.scheduler,
    )
    for index, kind in enumerate(kinds):
        registry.unregister_item_instance(index)
        item = items.spawn_item(0, kind, (index, 0), current_tick=0)
        assert item is not None and item.vfs_index == index
    return effects, items, registry


def test_denied_cascade_releases_its_group_capacity_and_reuses_the_same_row_and_id(monkeypatch) -> None:
    effects, items, registry = _with_items()
    _, control, _ = _with_items()
    for manager in (items, control):
        assert manager.collections.add(0, "tools", manager.live_items[0], slot=None, owner=None)
        assert manager.unplace(0) is manager.live_items[0]
    expected = control.spawn_item(0, "writable", (2, 0), current_tick=3)
    assert expected is not None
    # One live writable item, capacity two. One spawn succeeds and one is refused
    # before the child attempts its forbidden write to the other group.
    effects.catalog.effects["charging"].on_spawn = [
        CommandNode(type=CommandType.SPAWN_ITEM, item_type="writable", quantity=2, position=[2, 0]),
        _child_spawn("1 + 0"),
    ]
    attempts = []
    spawn = items.spawn_item

    def observe(*args, **kwargs):
        result = spawn(*args, **kwargs)
        attempts.append(None if result is None else (result.vfs_index, result.instance_id))
        return result

    monkeypatch.setattr(items, "spawn_item", observe)
    with pytest.raises(PermissionError, match="sealed"):
        effects.spawn_effect("charging", 0, 1.0, 2, vfs_registry=registry, item_manager=items)
    expected_ids = (expected.vfs_index, expected.instance_id)
    assert attempts == [expected_ids, None]
    assert items.capacity_refusals() == {}
    actual = spawn(0, "writable", (2, 0), current_tick=3)
    assert actual is not None and (actual.vfs_index, actual.instance_id) == expected_ids


def test_denied_cascade_restores_a_removed_item_and_its_references_effects_and_timers(monkeypatch) -> None:
    effects, items, registry = _with_items()
    item = items.live_items[0]
    sealed = items.worlds[0].by_row[1]
    collections = items.collections
    assert collections.add(0, "tools", item, slot=0, owner=None)
    assert items.attach_item(0, index=0, is_item=False) is item
    assert items.attach_item(sealed.instance_id, index=item.vfs_index, is_item=True) is sealed
    assert collections.add(0, "watchlist", item, slot=1, owner=None)
    assert collections.add(0, "item.contents", sealed, slot=1, owner=item)
    assert collections.add(0, "item.related", item, slot=0, owner=sealed)
    items.catalog.item_types[0].cooldown = 3
    items.set_appearance_config(
        ItemsAppearanceConfig(
            version="1.0",
            items=[
                ItemAppearanceRuleConfig(
                    item_type=item.item_type,
                    spawn_count=1,
                    placement={"mode": "random"},
                    when=None,
                    max_total=None,
                    schedule={"type": "periodic", "period": 5},
                )
            ],
        )
    )
    world = items.worlds[0]
    world.cooldown_until["writable"] = 1
    world.respawn_timers["writable"] = 16
    by_row, live = world.by_row, items.live_items
    original_effect = effects.spawn_effect("charging", 0, 1.0, 0, vfs_registry=registry, item_manager=items)
    effects.scheduler.schedule([_write("energy", "4.0")], 4, scope="item", entity_id=0, world=0)
    delayed = effects.scheduler.pending[4]
    slots = collections.slots("tools", owner_group=None)
    before = registry.item_vfs.clone()
    # The parent runs on row 1, removes row 0, then a child on row 1 is denied.
    effects.catalog.effects["charging"].on_spawn = [
        CommandNode(type=CommandType.FOR_EACH, collection="tools", body=[CommandNode(type=CommandType.REMOVE_ITEM)]),
        _child_spawn("1 + 0"),
    ]
    removed = []
    despawn = items.despawn_item

    def observe(instance_id, current_tick):
        despawn(instance_id, current_tick)
        removed.append(instance_id)
        assert 0 not in by_row and 0 not in live and 0 in world.free_rows
        assert items.spatial_origin(item) is None and items.spatial_origin(sealed) is None
        assert collections.items(0, "watchlist", owner=None) == ()
        assert collections.items(0, "item.related", owner=sealed) == ()
        assert not effects.scheduler.pending and 0 not in effects.item_effects
        assert world.cooldown_until == {"writable": 5} and world.respawn_timers == {"writable": 7}

    monkeypatch.setattr(items, "despawn_item", observe)
    with pytest.raises(PermissionError, match="sealed"):
        effects.spawn_effect("charging", 1, 1.0, 2, vfs_registry=registry, item_manager=items)
    assert removed == [0]
    assert world.by_row is by_row and items.live_items is live and items.collections is collections
    assert live[0] is by_row[0] is item
    assert items.spatial_origin(item) == items.spatial_origin(sealed) == 0 and not items.is_placed(item)
    assert torch.equal(collections.slots("tools", owner_group=None), slots)
    assert collections.get(0, "watchlist", 1, owner=None) is item
    assert collections.get(0, "item.contents", 1, owner=item) is sealed
    assert collections.get(0, "item.related", 0, owner=sealed) is item
    assert world.free_rows == {2, 3}
    assert world.cooldown_until == {"writable": 1} and world.respawn_timers == {"writable": 16}
    assert effects.item_effects[0][0] is original_effect and effects.scheduler.pending[4] is delayed
    assert registry.get_item_profile_for_index(0) == "writable" and torch.equal(registry.item_vfs, before)


@pytest.mark.parametrize("policy", ["stack", "merge", "replace"])
def test_descendant_denial_restores_parent_reapplication_and_aliases(policy: str) -> None:
    manager, registry, bars = _setup(policy, pending=2)
    _add_child(manager)
    existing = manager.spawn_effect("charging", 1, 1.0, 0, vfs_registry=registry)
    assert existing is not None
    manager.scheduler.schedule([_write("energy", "5.0")], 4, scope="item", entity_id=1, world=0)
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
    # The denied descendant must return its one reservation, preserving
    # the original pending block and the other world's independent budget.
    manager.scheduler.schedule([], 3, world=0)
    with pytest.raises(RuntimeError, match="max_pending_per_world"):
        manager.scheduler.schedule([], 3, world=0)
    manager.scheduler.schedule([], 3, world=1)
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
    reference = torch.Generator().manual_seed(manager.streams.world_rngs[world].initial_seed())
    torch.rand((), generator=reference)
    assert torch.equal(manager.streams.world_rngs[world].get_state(), reference.get_state())


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_refusal_preserves_draw_membership_and_next_sample(warm, nested):
    def attempt(reject):
        manager, registry, bars = _setup("stack")
        _add_child(manager)
        executor = CommandExecutor()
        streams = manager.streams
        context = ExecutionContext(self_index=0, vfs_registry=registry, streams=streams, effect_manager=manager, current_tick=3)
        sample = _write("energy", "uniform()")
        if warm:
            executor.execute(sample, context)
        before = {row: rng.get_state() for row, rng in streams.world_rngs.items()}
        positions = deepcopy(streams.cursors)
        target = _child_spawn("where(uniform() > -1.0, 1, 0)")
        manager.catalog.effects["charging"].on_spawn = [sample, target]

        def run():
            if nested:
                manager.spawn_effect("charging", 0, 1.0, 3, vfs_registry=registry)
            else:
                executor.execute(target, context)

        if reject:
            with pytest.raises(PermissionError, match="sealed"):
                run()
            assert streams.world_rngs.keys() == before.keys()
            for row, saved in before.items():
                assert torch.equal(streams.world_rngs[row].get_state(), saved)
            assert streams.cursors == positions
        manager.catalog.effects["child"].on_spawn = [sample]
        run()
        return bars["energy"].clone(), streams.world_rngs[0].get_state(), streams.cursors

    expected, state, cursors = attempt(False)
    retried, retry_state, retry_cursors = attempt(True)
    assert torch.equal(expected, retried) and torch.equal(state, retry_state)
    assert cursors == retry_cursors


def test_draws_follow_bound_item_instances_through_reordering_and_reuse():
    def play(first):
        manager, items, registry = _with_items()
        executor = CommandExecutor()
        command = _write("energy", "uniform()")

        def draw(item):
            context = ExecutionContext(
                self_index=0,
                target_is_item=True,
                target_index=item.vfs_index,
                vfs_registry=registry,
                streams=manager.streams,
                current_tick=3,
                item_manager=items,
            )
            executor.execute(command, context)
            return registry.get("energy", reader="engine")[0].item()

        a, b = items.live_items[0], items.live_items[2]
        if first:
            peer = draw(b)
        once, twice = draw(a), draw(a)
        if not first:
            peer = draw(b)
        items.despawn_item(a.instance_id, 3)
        replacement = items.spawn_item(0, "writable", (0, 0), current_tick=3)
        assert replacement is not None and replacement.vfs_index == a.vfs_index
        current = draw(replacement)
        assert len(manager.streams.cursors[0].counts) == 3
        return once, twice, peer, current

    draws = play(True)
    assert len(set(draws)) == 4
    assert draws == play(False)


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
