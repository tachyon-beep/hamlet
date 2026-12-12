"""Tests for action configuration schemas."""

import pytest

from townlet.environment.action_config import ActionConfig


def test_action_config_basic():
    """Basic action config should parse successfully."""
    action = ActionConfig(
        id=0,
        name="UP",
        type="movement",
        delta=[0, -1],
        enabled=True,
        description="Move up",
        icon=None,
        source="substrate",
        source_affordance=None,
    )

    assert action.id == 0
    assert action.name == "UP"
    assert action.type == "movement"
    assert action.delta == [0, -1]
    assert action.enabled is True


def test_action_config_disabled():
    """Disabled action should have enabled=False."""
    action = ActionConfig(
        id=1,
        name="REST",
        type="passive",
        delta=None,
        enabled=False,  # Disabled in L0, enabled in L1
        description="Rest",
        icon=None,
        source="custom",
        source_affordance=None,
    )

    assert action.enabled is False


def test_action_config_default_enabled():
    """Action with enabled=True should be enabled."""
    action = ActionConfig(
        id=0,
        name="UP",
        type="movement",
        delta=[0, -1],
        enabled=True,
        description="Move up",
        icon=None,
        source="substrate",
        source_affordance=None,
    )

    assert action.enabled is True


def test_movement_action_requires_delta():
    """Movement action must have delta."""
    # Valid: has delta
    ActionConfig(
        id=0,
        name="UP",
        type="movement",
        delta=[0, -1],
        enabled=True,
        description="Move up",
        icon=None,
        source="substrate",
        source_affordance=None,
    )

    # Invalid: missing delta
    with pytest.raises(ValueError, match="must define delta"):
        ActionConfig(
            id=2,
            name="INVALID",
            type="movement",
            delta=None,
            enabled=True,
            description="Invalid",
            icon=None,
            source="substrate",
            source_affordance=None,
        )


def test_non_movement_cannot_have_delta():
    """Non-movement actions cannot have delta."""
    with pytest.raises(ValueError, match="cannot have delta"):
        ActionConfig(
            id=0,
            name="INTERACT",
            type="interaction",
            delta=[0, 0],
            enabled=True,
            description="Interact",
            icon=None,
            source="substrate",
            source_affordance=None,
        )


def test_an_action_has_no_costs_or_effects_field():
    """A cost of acting is a rule on `acted(...)` or `acted_movement()`; the fields refuse."""
    for field in ("costs", "effects"):
        with pytest.raises(ValueError, match=field):
            ActionConfig(
                id=0,
                name="REST",
                type="passive",
                delta=None,
                enabled=True,
                description="Rest",
                icon=None,
                source="custom",
                source_affordance=None,
                **{field: {"energy": -0.002}},
            )
