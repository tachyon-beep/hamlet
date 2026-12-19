"""Item programs use the same validated command grammar as all other sites."""

import pytest
from pydantic import ValidationError

from townlet.config.items_config import ItemBehaviorConfig


def _behavior(command):
    return ItemBehaviorConfig.model_validate(
        dict(
            id="fruit",
            name="Fruit",
            icon="f",
            cooldown=None,
            duration=None,
            programs={"sample_fruit": [command]},
        )
    )


def test_nested_spawn_effect_mapping_refuses_at_parse():
    with pytest.raises(ValidationError, match="spawn_effect"):
        _behavior({"spawn_effect": {"effect_id": "ate_food", "target": "agent", "intensity": "item.calories"}})


def test_sibling_key_spawn_effect_is_accepted():
    cfg = _behavior({"spawn_effect": "ate_food", "target": "target", "intensity": 1.0})
    assert cfg.programs["sample_fruit"][0].spawn_effect == "ate_food"


def test_unknown_command_key_refuses():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _behavior({"modify": "energy", "value": "1.0", "bogus": 1})
