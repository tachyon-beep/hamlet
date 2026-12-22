"""Typed collection fixtures and the real smoke-test catalog for isolated item tests."""

from pathlib import Path

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet.helpers.execution_limits import declared_limits
from townlet.config.groups_config import GroupsConfig
from townlet.config.items_config import AuthoredItemsConfig, ItemsCatalogConfig
from townlet.effects.programs import CompiledItemType, ItemCatalogProgram
from townlet.effects.scheduler import Scheduler
from townlet.items.manager import ItemManager
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.random_draws import VFSWorldContext


def smoke_item_catalog() -> ItemsCatalogConfig:
    pack = Path("configs/test/items_smoke")
    groups = GroupsConfig.model_validate(yaml_document(pack / "groups.yaml")["groups"])
    items = AuthoredItemsConfig.model_validate(yaml_document(pack / "items.yaml")["items"])
    catalog = groups.lower_items(items)
    assert catalog is not None
    return catalog


COLLECTION_WORLDS = VFSWorldContext(training_seed=42, world_ids=("west", "east"), world_episode_seqs=(0, 0))


def collection_manager(*, specs: tuple[CollectionSpec, ...], projection: str | None) -> ItemManager:
    """Two worlds sharing a catalog of passes, binders and boxes with no implicit actions."""
    catalog = ItemCatalogProgram(
        item_types=tuple(
            CompiledItemType(
                id=kind,
                item_profile=kind,
                capacity=4,
                duration=1 if kind == "pass" else None,
                cooldown=None,
                name=None,
                icon=None,
                programs={},
            )
            for kind in ("pass", "binder", "box")
        ),
        max_items_in_world=6,
        arena_capacity=8,
        collections=specs,
        projection=projection,
        actions=(),
    )
    return ItemManager(
        catalog=catalog,
        items_per_world=catalog.arena_capacity,
        world_context=COLLECTION_WORLDS,
        substrate=Grid2DSubstrate(8, 8, ("clamp", "clamp"), "manhattan", "square", True, blocked=()),
        device="cpu",
        scheduler=Scheduler(time_enabled=True, limits=declared_limits()),
    )
