"""Known write targets refuse read-only policies even in unreachable branches."""

from dataclasses import replace
from pathlib import Path

import pytest

from townlet.config.effects_config import EffectsConfig
from townlet.config.variables_config import VariablesConfig
from townlet.universe.errors import CompilationError
from townlet.universe.raw_configs_v21 import RawConfigsV21


def _raw():
    raw = RawConfigsV21.from_experiment_dir(Path("configs/simple"))
    declarations = [
        dict(
            id="secret",
            scope="agent",
            type="scalar",
            lifetime="episode",
            expression=None,
            semantic_type="custom",
            bounds=None,
            initial_value=3.0,
            exposed_to=[],
            readable_by=["engine"],
            writable_by=[],
        )
    ]
    return replace(
        raw,
        family_values={
            **raw.family_values,
            "variables": VariablesConfig(version="1.0", traits={}, item_profiles=[], declarations=declarations),
        },
    )


@pytest.mark.parametrize(
    "command",
    [
        {"modify": "secret", "value": "3"},
        {"if": "false", "then": [{"modify": "secret", "value": "3"}], "else": []},
        {"parallel": [{"modify": "secret", "value": "3"}]},
        {"delay": "3", "do": [{"modify": "secret", "value": "3"}]},
        {"switch": "0", "cases": [{"when": "1", "do": [{"modify": "secret", "value": "3"}]}], "default": []},
        {"for_each": "all_agents", "do": [{"modify": "secret", "value": "3"}]},
        {"sample": "uniform", "params": {"min": "0", "max": "1"}, "store_in": "secret"},
    ],
)
def test_all_effect_command_write_forms_are_checked(command):
    from townlet.universe.validation.static_access import validate_static_write_targets

    raw = _raw()
    effects = EffectsConfig(
        version="1.0",
        traits={},
        effect_definitions=[
            dict(
                id="bad",
                scope="agent",
                duration=3,
                reapply_policy="stack",
                observable=False,
                on_spawn=[command],
                on_tick=[],
                on_despawn=[],
                on_interrupt=[],
            )
        ],
        max_active_effects={"global": 0, "agent": 1, "item": 0, "affordance": 0},
    )
    with pytest.raises(CompilationError, match="secret.*engine write"):
        validate_static_write_targets(replace(raw, family_values={**raw.family_values, "effects": effects}), raw.source_map, {})


def test_expression_output_requires_engine_writer():
    from townlet.universe.validation.static_access import validate_static_write_targets

    raw = _raw()
    raw.variables.declarations[0].expression = "tick"
    with pytest.raises(CompilationError, match="secret.*engine write"):
        validate_static_write_targets(raw, raw.source_map, {})


def test_conditional_action_and_social_writes_are_checked():
    from townlet.config.rules_config import RulesConfig
    from townlet.universe.validation.static_access import validate_static_write_targets
    from townlet.vfs.schema import WriteSpec

    raw = _raw()
    raw.actions.actions.custom_actions[0].writes = [
        WriteSpec(
            variable_id="secret",
            expression="secret",
            condition="false",
            composition="overwrite",
            phase="after_interactions",
            priority=0,
            clamp=None,
            telemetry_label="bad",
        )
    ]
    with pytest.raises(CompilationError, match="secret.*engine write"):
        validate_static_write_targets(raw, raw.source_map, {})
    raw.actions.actions.custom_actions[0].writes = []
    rules = RulesConfig.model_validate(
        {
            "version": "1.0",
            "rules": [
                {
                    "id": "bad",
                    "priority": None,
                    "phase": "after_effects",
                    "condition": "false",
                    "writes": [
                        {
                            "variable_id": "secret",
                            "expression": "secret",
                            "composition": "overwrite",
                            "condition": None,
                            "clamp": None,
                            "phase": None,
                            "priority": None,
                            "telemetry_label": None,
                        }
                    ],
                },
            ],
        }
    )
    levels = {name: replace(level, family_values={**level.family_values, "rules": rules}) for name, level in raw.levels.items()}
    with pytest.raises(CompilationError, match="secret.*engine write"):
        validate_static_write_targets(replace(raw, levels=levels), raw.source_map, {})


def test_affordance_and_qualified_item_hook_write_targets_refuse():
    from townlet.config.effects_config import CommandConfig
    from townlet.config.items_config import ItemsCatalogConfig
    from townlet.universe.validation.static_access import validate_static_write_targets

    raw = _raw()
    level = next(iter(raw.levels.values()))
    level.affordances.affordances[0].interactions["on_start"] = [
        CommandConfig.model_validate({"if": "false", "then": [{"modify": "secret", "value": "3"}], "else": []})
    ]
    with pytest.raises(CompilationError, match="secret.*engine write"):
        validate_static_write_targets(raw, raw.source_map, {})
    level.affordances.affordances[0].interactions["on_start"] = []
    raw.variables.item_profiles.append("locked")
    item_variable = raw.variables.declarations[0].model_copy(update={"scope": "item", "profile": "locked"})
    raw.variables.declarations.append(item_variable)
    items = ItemsCatalogConfig(
        version="1.0",
        max_items_per_agent=1,
        max_items_in_world=2,
        item_types=[
            dict(
                id="locked_item",
                name="Locked",
                icon="x",
                exclusive=True,
                vfs_profile="locked",
                duration=None,
                cooldown=None,
                interactions={
                    "on_pickup": [],
                    "on_drop": [],
                    "local_commands": [],
                    "inventory_commands": [],
                    "on_use": [{"modify": "item.secret", "value": "3"}],
                },
            )
        ],
    )
    with pytest.raises(CompilationError, match="locked:secret.*engine write"):
        validate_static_write_targets(replace(raw, family_values={**raw.family_values, "items": items}), raw.source_map, {})


def test_compiler_hook_refuses_known_action_with_source_origin(tmp_path):
    import shutil

    import yaml

    from townlet.universe.compiler import UniverseCompiler

    pack = tmp_path / "pack"
    shutil.copytree("configs/simple", pack)
    payload = yaml.safe_load((pack / "variables.yaml").read_text())
    variable = dict(
        id="locked_state",
        scope="agent",
        lifetime="episode",
        type="scalar",
        expression=None,
        semantic_type="custom",
        bounds=None,
        initial_value=0.0,
        readable_by=["engine"],
        writable_by=[],
        exposed_to=[],
    )
    payload["variables"]["declarations"].append(variable)
    (pack / "variables.yaml").write_text(yaml.safe_dump(payload))
    actions = yaml.safe_load((pack / "actions.yaml").read_text())
    actions["actions"]["custom_actions"][0]["writes"] = [
        dict(
            variable_id=variable["id"],
            expression=variable["id"],
            condition="false",
            composition="overwrite",
            phase="after_interactions",
            priority=0,
            clamp=None,
            telemetry_label="denied",
        )
    ]
    (pack / "actions.yaml").write_text(yaml.safe_dump(actions))
    with pytest.raises(CompilationError, match="UAC-STATIC-WRITE") as error:
        UniverseCompiler().compile(pack, use_cache=False)
    assert "actions.yaml:" in str(error.value)


def test_unsupported_authored_initial_state_refuses_at_typed_boundary():
    from pydantic import ValidationError

    from townlet.config.effects_config import CommandConfig
    from townlet.config.items_config import ItemAppearanceRuleConfig

    with pytest.raises(ValidationError, match="initial_state") as command_error:
        CommandConfig.model_validate({"spawn_item": "item", "position": "self", "initial_state": {"secret": 3.0}})
    assert command_error.value.errors()[0]["type"] == "extra_forbidden"
    with pytest.raises(ValidationError, match="initial_state") as appearance_error:
        ItemAppearanceRuleConfig.model_validate(
            {
                "item_type": "item",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "max_total": None,
                "when": None,
                "schedule": None,
                "initial_state": {"secret": 3.0},
            }
        )
    assert appearance_error.value.errors()[0]["type"] == "extra_forbidden"


@pytest.mark.parametrize(
    "effect_scope,collection,path,denied",
    [
        # A bare name is the registry variable wherever it is written; `item.<x>` in an
        # inventory loop names a dynamically selected item, authorized at runtime.
        ("agent", "inventory_items", "secret", True),
        ("item", "all_agents", "secret", True),
        ("agent", "inventory_items", "item.secret", False),
    ],
)
def test_for_each_preserves_self_and_retargets_target_namespace(effect_scope, collection, path, denied):
    from townlet.universe.validation.static_access import validate_static_write_targets

    raw = _raw()
    # Same name is read-only in ordinary state and writable in an item profile.
    raw.variables.item_profiles.append("inventory")
    raw.variables.declarations.append(
        raw.variables.declarations[0].model_copy(update={"scope": "item", "profile": "inventory", "writable_by": ["engine"]})
    )
    effects = EffectsConfig(
        version="1.0",
        traits={},
        effect_definitions=[
            dict(
                id="loop",
                scope=effect_scope,
                duration=3,
                reapply_policy="stack",
                observable=False,
                on_spawn=[{"for_each": collection, "do": [{"modify": path, "value": "3"}]}],
                on_tick=[],
                on_despawn=[],
                on_interrupt=[],
            )
        ],
        max_active_effects={"global": 0, "agent": 1, "item": 1, "affordance": 0},
    )
    if denied:
        with pytest.raises(CompilationError, match="secret.*engine write"):
            validate_static_write_targets(replace(raw, family_values={**raw.family_values, "effects": effects}), raw.source_map, {})
    else:
        validate_static_write_targets(replace(raw, family_values={**raw.family_values, "effects": effects}), raw.source_map, {})
