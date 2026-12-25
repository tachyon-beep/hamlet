import logging

from tests.test_townlet.helpers.execution_limits import declared_limits
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.effects.programs import ItemCatalogProgram
from townlet.effects.scheduler import Scheduler
from townlet.items.manager import ItemManager


def test_item_manager_debug_logging(monkeypatch, caplog):
    monkeypatch.setenv("HAMLET_DEBUG_ITEMS", "1")
    catalog = ItemCatalogProgram(item_types=(), max_items_in_world=1, arena_capacity=1, collections=(), projection=None, actions=())

    with caplog.at_level(logging.DEBUG):
        manager = ItemManager(
            catalog=catalog,
            world_context=item_world_context(1),
            substrate=make_grid2d_substrate(),
            items_per_world=1,
            device="cpu",
            scheduler=Scheduler(time_enabled=True, limits=declared_limits()),
        )
        manager._log_items("debug_spawn", instance_id=1, world=0)

    assert "debug_spawn instance_id=1 world=0" in [rec.message for rec in caplog.records]


def test_item_manager_debug_disabled_by_default(caplog):
    catalog = ItemCatalogProgram(item_types=(), max_items_in_world=1, arena_capacity=1, collections=(), projection=None, actions=())

    with caplog.at_level(logging.DEBUG):
        manager = ItemManager(
            catalog=catalog,
            world_context=item_world_context(1),
            substrate=make_grid2d_substrate(),
            items_per_world=1,
            device="cpu",
            scheduler=Scheduler(time_enabled=True, limits=declared_limits()),
        )
        manager._log_items("should_not_log", instance_id=2)

    assert not any("should_not_log" in rec.message for rec in caplog.records)
