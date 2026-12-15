from pathlib import Path

import pytest
import torch

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.helpers.meter_registry import meter_def, meter_registry
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import ItemAppearanceRuleConfig, ItemsAppearanceConfig, ItemsCatalogConfig
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef, VariableScope
from townlet.world.expression import ExpressionParser
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError


def _compile_when(rule: ItemAppearanceRuleConfig, schema: dict[str, str]) -> None:
    parser = ExpressionParser()
    checker = TypeChecker(schema=schema)
    ast = parser.parse(rule.when or "")
    assert checker.check(ast) == "bool"
    rule.when_ast = ast


class _NoItemState:
    """An item profile with no declared state."""

    variables: tuple = ()


def _appearance(items):
    return ItemsAppearanceConfig(version="1.0", items=items)


def test_spawn_initial_items_gated_by_bar_condition() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])

    appearance = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "energy > 0.5",
                "max_total": None,
                "schedule": None,
            }
        ]
    )

    rule = appearance.items[0]
    _compile_when(rule, {"energy": "float"})

    # Spawn predicates read the energy meter from registry state.
    registry, _ = meter_registry({"energy": torch.zeros(1)}, items_per_world=5, item_profiles={"food": _NoItemState()})
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )

    registry.set("energy", torch.tensor([0.25]), writer="engine")
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 0

    registry.set("energy", torch.tensor([0.75]), writer="engine")
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 1


def test_process_respawns_respects_condition() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])

    appearance = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "max_total": None,
                "schedule": {"type": "periodic", "period": 1},
                "placement": {"mode": "random"},
                "when": "energy > 0.5",
            }
        ]
    )

    rule = appearance.items[0]
    _compile_when(rule, {"energy": "float"})

    # Spawn predicates read the energy meter from registry state.
    registry, _ = meter_registry({"energy": torch.zeros(1)}, items_per_world=5, item_profiles={"food": _NoItemState()})
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )
    manager.set_appearance_config(appearance)

    manager.worlds[0].respawn_timers["apple"] = 0
    registry.set("energy", torch.tensor([0.1]), writer="engine")
    manager.process_respawns(current_tick=0, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 0

    manager.worlds[0].respawn_timers["apple"] = 0
    registry.set("energy", torch.tensor([1.0]), writer="engine")
    manager.process_respawns(current_tick=0, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 1


def test_vfs_condition_gates_spawn() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])

    appearance = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "is_raining",
                "max_total": None,
                "schedule": None,
            }
        ]
    )

    rule = appearance.items[0]
    _compile_when(rule, {"is_raining": "bool", "energy": "float"})

    class _DummyProfile:
        variables: tuple = ()

    registry = VariableRegistry(
        variables=[
            meter_def("energy"),
            VariableDef(
                computed=False,
                bounds=None,
                id="is_raining",
                scope=VariableScope.GLOBAL,
                type="bool",
                lifetime="episode",
                readable_by=["engine"],
                writable_by=["engine"],
                default=False,
            ),
        ],
        num_agents=2,
        device=torch.device("cpu"),
        items_per_world=5,
        item_profiles={"food": _DummyProfile()},
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(registry.num_worlds),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )
    registry.set("energy", torch.tensor([0.9, 0.9]), writer="engine")

    # False -> no spawn
    registry._storage["is_raining"] = torch.tensor([False] * registry.num_worlds)
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 0

    # True -> spawn
    registry._storage["is_raining"] = torch.tensor([True] * registry.num_worlds)
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 1


def test_engine_tick_condition_and_boolean_logic() -> None:
    """The engine clock is a global registry variable, read as `tick` like any other."""
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "is_raining and tick > 5",
                "max_total": None,
                "schedule": None,
            }
        ]
    )

    rule = appearance.items[0]
    _compile_when(rule, {"is_raining": "bool", "tick": "float", "energy": "float"})

    class _DummyProfile:
        variables: tuple = ()

    registry = VariableRegistry(
        variables=[
            meter_def("energy"),
            VariableDef(
                computed=False,
                bounds=None,
                id="is_raining",
                scope=VariableScope.GLOBAL,
                type="bool",
                lifetime="episode",
                readable_by=["engine"],
                writable_by=["engine"],
                default=False,
            ),
            VariableDef(
                computed=False,
                bounds=None,
                id="tick",
                scope=VariableScope.GLOBAL,
                type="scalar",
                lifetime="episode",
                readable_by=["engine"],
                writable_by=["engine"],
                default=0.0,
            ),
        ],
        num_agents=1,
        device=torch.device("cpu"),
        items_per_world=5,
        item_profiles={"food": _DummyProfile()},
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(registry.num_worlds),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )
    registry.set("energy", torch.tensor([1.0]), writer="engine")

    # tick low -> no spawn
    registry._storage["is_raining"] = torch.tensor([True] * registry.num_worlds)
    registry._storage["tick"] = torch.tensor([3.0])
    manager.spawn_initial_items(appearance, current_tick=3)
    assert len(manager.worlds[0].active) == 0

    # tick high and raining -> spawn
    registry._storage["tick"] = torch.tensor([6.0])
    manager.spawn_initial_items(appearance, current_tick=6)
    assert len(manager.worlds[0].active) == 1


def test_comparison_variants_evaluate_per_world() -> None:
    """A per-world predicate gates each world on its own value: no cross-world reduction (S1)."""
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "energy >= 0.5",
                "max_total": None,
                "schedule": None,
            }
        ]
    )

    rule = appearance.items[0]
    _compile_when(rule, {"energy": "float"})

    # Spawn predicates read the energy meter from registry state.
    registry, _ = meter_registry({"energy": torch.zeros(2)}, items_per_world=5, item_profiles={"food": _NoItemState()})
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(2),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )

    # Mixed batch: world 0 is below threshold, world 1 meets it (>= is inclusive).
    registry.set("energy", torch.tensor([0.4, 0.5]), writer="engine")
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 0
    assert len(manager.worlds[1].active) == 1


def test_unknown_symbol_rejected_at_compile_time() -> None:
    rule = ItemAppearanceRuleConfig(
        item_type="apple",
        spawn_count=1,
        placement={"mode": "random"},
        when="unknown_flag",
        max_total=None,
        schedule=None,
    )

    with pytest.raises(TypeCheckError):
        _compile_when(rule, {"energy": "float"})


def test_missing_ast_raises_runtime_error() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=1,
                placement={"mode": "random"},
                when="energy > 0.5",
                max_total=None,
                schedule=None,
            )
        ]
    )

    # Spawn predicates read the energy meter from registry state.
    registry, _ = meter_registry({"energy": torch.zeros(1)}, items_per_world=5, item_profiles={"food": _NoItemState()})
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )
    registry.set("energy", torch.tensor([0.9]), writer="engine")

    with pytest.raises(RuntimeError, match="compiled AST"):
        manager.spawn_initial_items(appearance, current_tick=0)


def test_equality_and_inequality_operators() -> None:
    """Test == and != comparison operators."""
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])

    # Test == operator
    appearance_eq = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "mode == 1",
                "max_total": None,
                "schedule": None,
            }
        ]
    )
    rule_eq = appearance_eq.items[0]
    _compile_when(rule_eq, {"mode": "float", "energy": "float"})

    class _DummyProfile:
        variables: tuple = ()

    registry = VariableRegistry(
        variables=[
            meter_def("energy"),
            VariableDef(
                computed=False,
                bounds=None,
                id="mode",
                scope=VariableScope.GLOBAL,
                type="scalar",
                lifetime="episode",
                readable_by=["engine"],
                writable_by=["engine"],
                default=0,
            ),
        ],
        num_agents=1,
        device=torch.device("cpu"),
        items_per_world=5,
        item_profiles={"food": _DummyProfile()},
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(registry.num_worlds),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )
    registry.set("energy", torch.tensor([1.0]), writer="engine")

    # mode=0 -> no spawn
    registry._storage["mode"] = torch.tensor([0])
    manager.spawn_initial_items(appearance_eq, current_tick=0)
    assert len(manager.worlds[0].active) == 0

    # mode=1 -> spawn
    registry._storage["mode"] = torch.tensor([1])
    manager.spawn_initial_items(appearance_eq, current_tick=0)
    assert len(manager.worlds[0].active) == 1

    # Test != operator
    manager.worlds[0].active.clear()
    appearance_neq = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "mode != 0",
                "max_total": None,
                "schedule": None,
            }
        ]
    )
    rule_neq = appearance_neq.items[0]
    _compile_when(rule_neq, {"mode": "float", "energy": "float"})

    # mode=0 -> no spawn
    registry._storage["mode"] = torch.tensor([0])
    manager.spawn_initial_items(appearance_neq, current_tick=0)
    assert len(manager.worlds[0].active) == 0

    # mode=2 -> spawn
    registry._storage["mode"] = torch.tensor([2])
    manager.spawn_initial_items(appearance_neq, current_tick=0)
    assert len(manager.worlds[0].active) == 1


def test_or_and_not_boolean_operators() -> None:
    """Test OR and NOT boolean logic."""
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])

    # Test OR operator
    appearance_or = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "is_day or is_special",
                "max_total": None,
                "schedule": None,
            }
        ]
    )
    rule_or = appearance_or.items[0]
    _compile_when(rule_or, {"is_day": "bool", "is_special": "bool", "energy": "float"})

    class _DummyProfile:
        variables: tuple = ()

    registry = VariableRegistry(
        variables=[
            meter_def("energy"),
            VariableDef(
                computed=False,
                bounds=None,
                id="is_day",
                scope=VariableScope.GLOBAL,
                type="bool",
                lifetime="episode",
                readable_by=["engine"],
                writable_by=["engine"],
                default=False,
            ),
            VariableDef(
                computed=False,
                bounds=None,
                id="is_special",
                scope=VariableScope.GLOBAL,
                type="bool",
                lifetime="episode",
                readable_by=["engine"],
                writable_by=["engine"],
                default=False,
            ),
        ],
        num_agents=1,
        device=torch.device("cpu"),
        items_per_world=5,
        item_profiles={"food": _DummyProfile()},
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(registry.num_worlds),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )
    registry.set("energy", torch.tensor([1.0]), writer="engine")

    # Both false -> no spawn
    registry._storage["is_day"] = torch.tensor([False])
    registry._storage["is_special"] = torch.tensor([False])
    manager.spawn_initial_items(appearance_or, current_tick=0)
    assert len(manager.worlds[0].active) == 0

    # One true -> spawn
    registry._storage["is_day"] = torch.tensor([True])
    manager.spawn_initial_items(appearance_or, current_tick=0)
    assert len(manager.worlds[0].active) == 1

    # Test NOT operator
    manager.worlds[0].active.clear()
    appearance_not = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "not is_day",
                "max_total": None,
                "schedule": None,
            }
        ]
    )
    rule_not = appearance_not.items[0]
    _compile_when(rule_not, {"is_day": "bool", "energy": "float"})

    # is_day=True -> no spawn (because NOT)
    registry._storage["is_day"] = torch.tensor([True])
    manager.spawn_initial_items(appearance_not, current_tick=0)
    assert len(manager.worlds[0].active) == 0

    # is_day=False -> spawn
    registry._storage["is_day"] = torch.tensor([False])
    manager.spawn_initial_items(appearance_not, current_tick=0)
    assert len(manager.worlds[0].active) == 1


def test_less_than_operators() -> None:
    """Test < and <= comparison operators."""
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])

    # Test < operator
    appearance_lt = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "energy < 0.3",
                "max_total": None,
                "schedule": None,
            }
        ]
    )
    rule_lt = appearance_lt.items[0]
    _compile_when(rule_lt, {"energy": "float"})

    # Spawn predicates read the energy meter from registry state.
    registry, _ = meter_registry({"energy": torch.zeros(1)}, items_per_world=5, item_profiles={"food": _NoItemState()})
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )

    # Above threshold -> no spawn
    registry.set("energy", torch.tensor([0.5]), writer="engine")
    manager.spawn_initial_items(appearance_lt, current_tick=0)
    assert len(manager.worlds[0].active) == 0

    # Below threshold -> spawn
    registry.set("energy", torch.tensor([0.2]), writer="engine")
    manager.spawn_initial_items(appearance_lt, current_tick=0)
    assert len(manager.worlds[0].active) == 1

    # Test <= operator
    manager.worlds[0].active.clear()
    appearance_lte = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "when": "energy <= 0.3",
                "max_total": None,
                "schedule": None,
            }
        ]
    )
    rule_lte = appearance_lte.items[0]
    _compile_when(rule_lte, {"energy": "float"})

    # Equal to threshold -> spawn
    registry.set("energy", torch.tensor([0.3]), writer="engine")
    manager.spawn_initial_items(appearance_lte, current_tick=0)
    assert len(manager.worlds[0].active) == 1


def test_unconditional_spawn_has_no_overhead() -> None:
    """Verify that spawns without conditions don't evaluate expressions."""
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])

    # Unconditional spawn rule (no when field)
    appearance = _appearance(
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                # No 'when' field,
                "max_total": None,
                "when": None,
                "schedule": None,
            }
        ]
    )

    # Spawn predicates read the energy meter from registry state.
    registry, _ = meter_registry({"energy": torch.zeros(1)}, items_per_world=5, item_profiles={"food": _NoItemState()})
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
        vfs_registry=registry,
    )
    registry.set("energy", torch.tensor([0.5]), writer="engine")

    # Should spawn without evaluating any conditions
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 1

    # Verify when and when_ast are None
    assert appearance.items[0].when is None
    assert appearance.items[0].when_ast is None
