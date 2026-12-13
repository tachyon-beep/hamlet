"""Tests for collection resolution in effects system."""

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from townlet.effects.collections import (
    COLLECTION_RESOLVERS,
    register_collection_resolver,
    resolve_collection,
)


@dataclass
class MockContext:
    """Minimal context for testing collection resolvers."""

    self_index: int | None = None
    agent_positions: torch.Tensor | None = None
    substrate: Any = None
    inventory: Any = None
    effect_manager: Any = None
    world: int | None = None

    def world_row(self) -> int:
        if self.world is None:
            raise ValueError("no bound world")
        return self.world


# --- all_agents resolver tests ---


def test_all_agents_is_the_agents_of_the_pipelines_world():
    """S1: a world holds one agent, so all_agents in world 3 is agent 3 and nothing else."""
    ctx = MockContext(world=3)

    assert resolve_collection("all_agents", ctx) == [3]


def test_all_agents_refuses_a_context_with_no_world():
    ctx = MockContext()

    with pytest.raises(ValueError, match="no bound world"):
        resolve_collection("all_agents", ctx)


def test_nearby_agents_is_not_a_collection():
    """Deleted under S1: another agent is never in an agent's world, so it was always empty."""
    assert "nearby_agents" not in COLLECTION_RESOLVERS
    with pytest.raises(ValueError, match="Unknown collection type"):
        resolve_collection("nearby_agents", MockContext(self_index=0, world=0))


# --- inventory_items resolver tests ---


def test_inventory_items_requires_inventory():
    """inventory_items raises if inventory is None."""
    ctx = MockContext(self_index=0, inventory=None)

    with pytest.raises(ValueError, match="inventory required"):
        resolve_collection("inventory_items", ctx)


def test_inventory_items_returns_non_negative_slots():
    """inventory_items returns indices of items in inventory slots."""
    mock_inventory = MagicMock()
    mock_inventory.slots = torch.tensor([[1, -1, 3], [2, 4, -1]])  # batch_size=2, max_items=3

    ctx = MockContext(self_index=0, inventory=mock_inventory)

    result = resolve_collection("inventory_items", ctx)

    # Agent 0 has items at indices 1 and 3 (slot values >= 0)
    assert result == [1, 3]


# --- active_effects is refused ---


def test_active_effects_is_not_a_resolvable_collection():
    """`active_effects` yielded the agent's own row once per effect; it has no resolver, and the
    effect compiler refuses it with the reason (`test_command_entity_bindings.py`)."""
    from townlet.effects.collections import COLLECTION_RESOLVERS, REFUSED_COLLECTIONS

    assert "active_effects" not in COLLECTION_RESOLVERS
    assert "once per active effect" in REFUSED_COLLECTIONS["active_effects"]
    with pytest.raises(ValueError, match="Unknown collection type: active_effects"):
        resolve_collection("active_effects", MockContext(self_index=0, effect_manager=MagicMock()))


# --- register_collection_resolver tests ---


def test_register_collection_resolver_adds_new_resolver():
    """register_collection_resolver adds a new resolver."""

    def custom_resolver(context: Any, **kwargs: Any) -> list[int]:
        return [42]

    register_collection_resolver("custom_test", custom_resolver)

    assert "custom_test" in COLLECTION_RESOLVERS
    assert COLLECTION_RESOLVERS["custom_test"] is custom_resolver

    # Cleanup
    del COLLECTION_RESOLVERS["custom_test"]


def test_register_collection_resolver_overwrites_existing():
    """register_collection_resolver overwrites existing resolver."""

    def new_all_agents(context: Any, **kwargs: Any) -> list[int]:
        return [999]

    original = COLLECTION_RESOLVERS["all_agents"]
    register_collection_resolver("all_agents", new_all_agents)

    assert COLLECTION_RESOLVERS["all_agents"] is new_all_agents

    # Restore original
    COLLECTION_RESOLVERS["all_agents"] = original


# --- resolve_collection edge cases ---


def test_resolve_collection_rejects_non_positive_max_count():
    """resolve_collection raises for max_count <= 0."""
    ctx = MockContext()

    with pytest.raises(ValueError, match="max_count must be positive"):
        resolve_collection("all_agents", ctx, max_count=0)


def test_resolve_collection_rejects_negative_max_count():
    """resolve_collection raises for negative max_count."""
    ctx = MockContext()

    with pytest.raises(ValueError, match="max_count must be positive"):
        resolve_collection("all_agents", ctx, max_count=-1)


def test_resolve_collection_raises_for_unknown_type():
    """resolve_collection raises for unknown collection type."""
    ctx = MockContext()

    with pytest.raises(ValueError, match="Unknown collection type"):
        resolve_collection("nonexistent_collection", ctx)


def test_resolve_collection_raises_for_exceeding_max_count():
    """resolve_collection raises when collection exceeds max_count."""
    ctx = MockContext()
    from unittest.mock import patch

    with patch.dict(COLLECTION_RESOLVERS, {"large": lambda **_: list(range(20))}):
        with pytest.raises(RuntimeError, match="exceeds cap"):
            resolve_collection("large", ctx, max_count=10)
