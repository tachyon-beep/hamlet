"""An omitted behavior must be a located declaration error, even when empty or null is legal."""

import pytest
from pydantic import ValidationError

from townlet.config.actions_config import CustomActionConfig
from townlet.config.items_config import (
    ItemAppearanceRuleConfig,
    ItemCustomCommand,
    ItemInteractionsConfig,
    ItemsAppearanceConfig,
    ItemTypeConfig,
)
from townlet.config.rules_config import TransitionRuleConfig, TransitionRuleWriteConfig
from townlet.config.variables_config import VariableDeclaration
from townlet.vfs.schema import WriteSpec

_ACTION = {"name": "WAIT", "description": "Wait", "when": "true", "commands": [], "writes": [], "source_affordance": None}
_VERB = {"name": "EAT", "effects": [{"modify": "food", "value": "1.0"}]}
_HOOKS = {"on_pickup": [], "on_use": [], "on_drop": [], "local_commands": [], "inventory_commands": []}
_ITEM = {
    "id": "apple",
    "name": "Apple",
    "icon": "A",
    "exclusive": True,
    "vfs_profile": "food",
    "duration": None,
    "cooldown": None,
    "interactions": _HOOKS,
}
_SPAWN = {"item_type": "apple", "spawn_count": 1, "placement": {"mode": "random"}, "schedule": None, "max_total": None, "when": None}
_VARIABLE = {
    "id": "food",
    "scope": "agent",
    "type": "scalar",
    "lifetime": "episode",
    "semantic_type": "custom",
    "readable_by": ["engine"],
    "writable_by": ["engine"],
    "exposed_to": [],
    "initial_value": 0.0,
    "bounds": None,
    "expression": None,
}
_WRITE = {
    "variable_id": "food",
    "expression": "1.0",
    "composition": "overwrite",
    "condition": None,
    "clamp": None,
    "phase": None,
    "priority": None,
    "telemetry_label": None,
}
_RULE = {"id": "reset_food", "phase": "after_effects", "priority": None, "condition": None, "writes": [_WRITE]}


@pytest.mark.parametrize(
    "model,payload,key",
    [
        (CustomActionConfig, _ACTION, "source_affordance"),
        (CustomActionConfig, _ACTION, "writes"),
        (ItemCustomCommand, _VERB, "effects"),
        *((ItemInteractionsConfig, _HOOKS, name) for name in _HOOKS),
        (ItemTypeConfig, _ITEM, "duration"),
        (ItemTypeConfig, _ITEM, "cooldown"),
        (ItemAppearanceRuleConfig, _SPAWN, "when"),
        (ItemAppearanceRuleConfig, _SPAWN, "max_total"),
        (ItemsAppearanceConfig, {"version": "1.0", "items": []}, "items"),
        (VariableDeclaration, _VARIABLE, "expression"),
        (TransitionRuleConfig, _RULE, "priority"),
        (TransitionRuleWriteConfig, _WRITE, "phase"),
        (TransitionRuleWriteConfig, _WRITE, "priority"),
        (TransitionRuleWriteConfig, _WRITE, "telemetry_label"),
    ],
)
def test_declaration_requires_explicit_behavior(model, payload, key):
    model.model_validate(payload)
    with pytest.raises(ValidationError) as refused:
        model.model_validate({name: value for name, value in payload.items() if name != key})
    assert [(error["loc"], error["type"]) for error in refused.value.errors()] == [((key,), "missing")]


@pytest.mark.parametrize(
    "model,payload,key,value", [(ItemTypeConfig, _ITEM, "tags", ["food"]), (TransitionRuleWriteConfig, _WRITE, "effect", None)]
)
def test_deleted_fields_are_rejected(model, payload, key, value):
    with pytest.raises(ValidationError) as refused:
        model.model_validate({**payload, key: value})
    assert [(error["loc"], error["type"]) for error in refused.value.errors()] == [((key,), "extra_forbidden")]


@pytest.mark.parametrize("composition", ["clamp", "last_write_wins"])
@pytest.mark.parametrize("model", [WriteSpec, TransitionRuleWriteConfig])
def test_only_overwrite_spells_a_plain_store(model, composition):
    write = {**_WRITE, "phase": "after_effects", "priority": 0, "telemetry_label": "reset", "clamp": [0, 1]}
    assert model.model_validate(write).clamp == (0.0, 1.0)
    with pytest.raises(ValidationError, match="composition"):
        model.model_validate({**write, "composition": composition})
