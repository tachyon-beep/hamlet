"""Tests for Items + Effects System integration."""

from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.helpers.item_catalog import smoke_item_catalog
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.effects.schema import CommandType
from townlet.vfs.namespace import CommandSymbols, Namespace


def test_item_interactions_are_compiled():
    """ItemManager compiles interaction commands using CommandCompiler."""
    # Load items_smoke config
    catalog = smoke_item_catalog()

    # The namespace by item profile, as Namespace.of_registry builds it from the compiled roster
    namespace = Namespace(
        variables=[("has_food", "agent", "bool", ()), *((meter, "agent", "scalar", ()) for meter in ("energy", "health", "money"))],
        item_profiles={"apple": {"freshness": "scalar"}, "medkit": {"durability": "scalar"}, "coin": {}},
    ).with_collections(collections=catalog.collections, item_groups=tuple(item.id for item in catalog.item_types))

    # Create manager with schema
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=catalog.arena_capacity,
        device="cpu",
        symbols=CommandSymbols(namespace=namespace, expressions={}, time_enabled=True),
    )

    coin = next(t for t in manager.compiled_item_types if t.id == "coin")
    assert len(coin.programs["take"]) == 3
    command = coin.programs["take"][2]
    assert command.type == CommandType.MODIFY
    assert command.path == "money"
    assert command.value_ast is not None

    apple = next(t for t in manager.compiled_item_types if t.id == "apple")
    assert len(apple.programs["use"]) == 1
    assert apple.programs["use"][0].path == "energy"
    assert apple.programs["use"][0].value_ast is not None
