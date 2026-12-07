"""Exact required-field checks for nested compiled-artifact structures."""

from __future__ import annotations

import re
import shutil
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import msgpack
import pytest
import yaml

from townlet.universe.compiled import COMPILED_SCHEMA_VERSION, CompiledUniverse

PRIMARY_LEVEL_ALIAS_FIELDS = (
    "brain",
    "token_spec",
    "token_type_schema_hash",
    "layout_hash",
    "observation_schema_hash",
    "vfs_variables",
    "variable_schema_hash",
    "action_space_metadata",
    "runtime_action_space",
    "action_schema_hash",
    "transition_graph_hash",
    "vfs_hash",
    "meter_metadata",
    "affordance_metadata",
    "token_advisories",
    "drive_hash",
    "curriculum_hash",
    "bars_hash",
    "affordances_hash",
    "learner_hash",
    "run_hash",
    "evaluation_hash",
)

PRIMARY_LEVEL_PAYLOAD_FIELDS = tuple(
    "action_metadata" if field_name == "action_space_metadata" else field_name for field_name in PRIMARY_LEVEL_ALIAS_FIELDS
)

COMMAND_NODE_FIELDS = (
    "type",
    "path",
    "value_expr",
    "effect_id",
    "target",
    "target_expr",
    "intensity",
    "item_type",
    "position",
    "position_expr",
    "quantity",
    "initial_state",
    "sample_distribution",
    "sample_params",
    "sample_store_path",
    "condition_expr",
    "then_commands",
    "else_commands",
    "collection",
    "collection_expr",
    "iterator",
    "body",
    "switch_expr",
    "cases",
    "default_commands",
    "parallel_commands",
    "delay_ticks_expr",
    "delay_commands",
)

COMPILED_VFS_PROFILE_FIELDS = (
    "global_profile",
    "agent_profile",
    "item_profiles",
)

COMPILED_VARIABLE_FIELDS = (
    "readable_by",
    "writable_by",
    "name",
    "type",
    "lifetime",
    "expression",
    "initial_value",
    "result_type",
    "exposed_to",
    "shape",
    "initial_value_mode",
    "initial_value_params",
    "dims",
    "semantic_type",
    "normalization",
)

LEVEL_FIELDS = (
    "level_name",
    "brain",
    "bars",
    "affordances",
    "drive",
    "drive_hash",
    "curriculum_hash",
    "bars_hash",
    "affordances_hash",
    "learner_hash",
    "run_hash",
    "evaluation_hash",
    "curriculum",
    "learner",
    "run",
    "evaluation",
    "token_spec",
    "token_type_schema_hash",
    "layout_hash",
    "action_metadata",
    "runtime_action_space",
    "action_schema_hash",
    "transition_graph_hash",
    "vfs_hash",
    "meter_metadata",
    "meter_declarations",
    "affordance_metadata",
    "observation_schema_hash",
    "vfs_variables",
    "variable_schema_hash",
    "items_appearance",
    "token_advisories",
)


@pytest.fixture(scope="module")
def artifact_payload(compile_universe) -> dict[str, Any]:
    compiled: CompiledUniverse = compile_universe(Path("configs/reference/model_pack"), primary_level="L0_demo")
    return compiled.to_dict()


def test_primary_level_products_exist_only_on_level_metadata(artifact_payload: dict[str, Any]) -> None:
    compiled_fields = {field.name for field in fields(CompiledUniverse)}

    assert compiled_fields.isdisjoint(PRIMARY_LEVEL_ALIAS_FIELDS)
    assert set(artifact_payload).isdisjoint(PRIMARY_LEVEL_ALIAS_FIELDS)
    assert set(PRIMARY_LEVEL_PAYLOAD_FIELDS) <= set(artifact_payload["all_levels"]["L0_demo"])


@pytest.mark.parametrize(
    "previous_version",
    [
        "1.43",
        "1.44",
        "1.45",
        "1.46",
        "1.47",
        "1.48",
        "1.50",
        "1.51",
        "1.52",
        "1.53",
        "1.54",
        "1.55",
        "1.56",
        "1.57",
        "1.58",
        "1.59",
        "1.60",
        "1.61",
        "1.62",
        "1.63",
        "1.64",
        "1.72",
    ],
)
def test_level_brain_and_strata_actions_require_current_schema(artifact_payload, previous_version) -> None:
    assert artifact_payload["compiled_schema_version"] == COMPILED_SCHEMA_VERSION
    previous = dict(artifact_payload, compiled_schema_version=previous_version)
    with pytest.raises(ValueError, match=rf"{re.escape(previous_version)}.*{re.escape(COMPILED_SCHEMA_VERSION)}"):
        CompiledUniverse.from_dict(previous)


def test_artifact_refuses_injected_effect_program(artifact_payload):
    payload = deepcopy(artifact_payload)
    command = payload["compiled_effect_catalog"]["effects"]["ate_food"]["on_spawn"][0]
    assert "value_ast" not in command
    command["value_ast"] = ["Constant", 99.0]
    with pytest.raises(ValueError, match=r"on_spawn\[0\].*value_ast"):
        CompiledUniverse.from_dict(payload)


def test_compiled_artifact_requires_presentation(artifact_payload: dict[str, Any]) -> None:
    """Observer-only, but carried: an artifact without the block is stale, not "no presentation"."""
    payload = artifact_payload.copy()
    payload.pop("presentation")

    _assert_missing_field(payload, "presentation")


def _assert_missing_field(payload: dict[str, Any], field_path: str) -> None:
    with pytest.raises(ValueError, match=re.escape(f"missing required field '{field_path}'")):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("field_name", COMMAND_NODE_FIELDS)
def test_compiled_artifact_requires_every_serialized_command_field(artifact_payload: dict[str, Any], field_name: str) -> None:
    payload = artifact_payload.copy()
    payload["compiled_effect_catalog"] = artifact_payload["compiled_effect_catalog"].copy()
    payload["compiled_effect_catalog"]["effects"] = artifact_payload["compiled_effect_catalog"]["effects"].copy()
    payload["compiled_effect_catalog"]["effects"]["ate_food"] = artifact_payload["compiled_effect_catalog"]["effects"]["ate_food"].copy()
    payload["compiled_effect_catalog"]["effects"]["ate_food"]["on_spawn"] = [
        artifact_payload["compiled_effect_catalog"]["effects"]["ate_food"]["on_spawn"][0].copy()
    ]
    command = payload["compiled_effect_catalog"]["effects"]["ate_food"]["on_spawn"][0]
    command.pop(field_name)

    _assert_missing_field(payload, f"compiled_effect_catalog.effects.ate_food.on_spawn[0].{field_name}")


@pytest.mark.parametrize("field_name", ("when", "commands"))
def test_compiled_artifact_requires_every_serialized_switch_case_field(compile_universe, tmp_path, field_name: str) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/reference/model_pack"), pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "effects.yaml"
    document = yaml.safe_load(path.read_text())
    effect = next(effect for effect in document["effects"]["effect_definitions"] if effect["id"] == "ate_food")
    body = effect["on_spawn"]
    effect["on_spawn"] = [{"switch": "1.0", "cases": [{"when": "1.0", "do": body}], "default": []}]
    path.write_text(yaml.safe_dump(document))
    payload = compile_universe(pack).to_dict()
    payload["compiled_effect_catalog"]["effects"]["ate_food"]["on_spawn"][0]["cases"][0].pop(field_name)

    _assert_missing_field(payload, f"compiled_effect_catalog.effects.ate_food.on_spawn[0].cases[0].{field_name}")


@pytest.mark.parametrize("field_name", COMPILED_VFS_PROFILE_FIELDS)
def test_compiled_artifact_requires_every_vfs_profile_field(artifact_payload: dict[str, Any], field_name: str) -> None:
    payload = artifact_payload.copy()
    payload["compiled_vfs_profiles"] = artifact_payload["compiled_vfs_profiles"].copy()
    payload["compiled_vfs_profiles"].pop(field_name)

    _assert_missing_field(payload, f"compiled_vfs_profiles.{field_name}")


@pytest.mark.parametrize("profile_name", ("global_profile", "agent_profile"))
@pytest.mark.parametrize("field_name", ("variables", "dependencies"))
def test_compiled_artifact_requires_every_global_style_profile_field(
    artifact_payload: dict[str, Any], profile_name: str, field_name: str
) -> None:
    payload = artifact_payload.copy()
    payload["compiled_vfs_profiles"] = artifact_payload["compiled_vfs_profiles"].copy()
    payload["compiled_vfs_profiles"][profile_name] = artifact_payload["compiled_vfs_profiles"][profile_name].copy()
    payload["compiled_vfs_profiles"][profile_name].pop(field_name)

    _assert_missing_field(payload, f"compiled_vfs_profiles.{profile_name}.{field_name}")


@pytest.mark.parametrize("field_name", ("profile_name", "variables"))
def test_compiled_artifact_requires_every_item_profile_field(artifact_payload: dict[str, Any], field_name: str) -> None:
    payload = artifact_payload.copy()
    payload["compiled_vfs_profiles"] = artifact_payload["compiled_vfs_profiles"].copy()
    payload["compiled_vfs_profiles"]["item_profiles"] = artifact_payload["compiled_vfs_profiles"]["item_profiles"].copy()
    payload["compiled_vfs_profiles"]["item_profiles"]["default_item"] = artifact_payload["compiled_vfs_profiles"]["item_profiles"][
        "default_item"
    ].copy()
    payload["compiled_vfs_profiles"]["item_profiles"]["default_item"].pop(field_name)

    _assert_missing_field(payload, f"compiled_vfs_profiles.item_profiles.default_item.{field_name}")


@pytest.mark.parametrize("field_name", COMPILED_VARIABLE_FIELDS)
@pytest.mark.parametrize("profile_path", ("global_profile", "agent_profile", "item_profiles.default_item"))
def test_compiled_artifact_requires_every_serialized_vfs_variable_field(
    artifact_payload: dict[str, Any], field_name: str, profile_path: str
) -> None:
    payload = deepcopy(artifact_payload)
    profile = payload["compiled_vfs_profiles"]
    for component in profile_path.split("."):
        profile = profile[component]
    profile["variables"][0].pop(field_name)
    _assert_missing_field(payload, f"compiled_vfs_profiles.{profile_path}.variables[0].{field_name}")


@pytest.mark.parametrize("field_name", LEVEL_FIELDS)
def test_compiled_artifact_requires_every_serialized_level_field(artifact_payload: dict[str, Any], field_name: str) -> None:
    payload = artifact_payload.copy()
    payload["all_levels"] = artifact_payload["all_levels"].copy()
    payload["all_levels"]["L0_demo"] = artifact_payload["all_levels"]["L0_demo"].copy()
    payload["all_levels"]["L0_demo"].pop(field_name)

    _assert_missing_field(payload, f"all_levels.L0_demo.{field_name}")


def test_compiled_registry_descriptor_requires_semantic_type_key(artifact_payload: dict[str, Any]) -> None:
    from copy import deepcopy

    payload = deepcopy(artifact_payload)
    payload["all_levels"]["L0_demo"]["vfs_variables"][0].pop("semantic_type")
    _assert_missing_field(payload, "all_levels.L0_demo.vfs_variables[0].semantic_type")


@pytest.mark.parametrize("old_version", ["1.26", "1.27", "1.28", "1.32", "1.70"])
def test_previous_variable_artifact_versions_refuse(artifact_payload: dict[str, Any], old_version: str) -> None:
    payload = {**artifact_payload, "compiled_schema_version": old_version}
    with pytest.raises(ValueError, match="schema mismatch"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_dropped_non_meter_effect_command(artifact_payload):
    payload = deepcopy(artifact_payload)
    payload["compiled_effect_catalog"]["effects"]["ate_food"]["on_spawn"].clear()

    with pytest.raises(ValueError, match=r"on_spawn.*disagrees with"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_effect_text_drift_with_matching_command(compile_universe):
    payload = compile_universe(Path("configs/test/effects_smoke")).to_dict()
    declaration = payload["effects"]["effect_definitions"][0]["on_tick"][0]
    command = payload["compiled_effect_catalog"]["effects"]["energy_regen"]["on_tick"][0]
    assert command["value_expr"] == declaration["value"] and "0.05 * intensity" in declaration["value"]
    declaration["value"] = command["value_expr"] = declaration["value"].replace("0.05 * intensity", "0.95 * intensity")

    with pytest.raises(ValueError, match=re.escape("effects:effect_definitions[0].on_tick[0].value")):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_action_tree_drift_with_unchanged_type(compile_universe):
    payload = compile_universe(Path("configs/test/episode_lanes")).to_dict()
    key = "actions:END_LANE:writes[0].expression"
    tree = payload["all_levels"]["L0_test"]["level_expressions"][key]
    assert tree[1] == "float" and tree[0][-1] == 0.0
    tree[0][-1] = "bad"

    with pytest.raises(ValueError, match=re.escape(key)):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_dropped_spawn_predicate(compile_universe, tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/reference/model_pack"), pack, ignore=shutil.ignore_patterns(".compiled"))
    placement = pack / "levels/L0_demo/items.yaml"
    document = yaml.safe_load(placement.read_text())
    document["items_appearance"]["items"][0]["when"] = "bar.energy > 0.0"
    placement.write_text(yaml.safe_dump(document))
    payload = compile_universe(pack).to_dict()
    level = payload["all_levels"]["L0_demo"]
    key = "levels/L0_demo/items_appearance:items[0].when"
    assert key in level["level_expressions"]
    level["items_appearance"]["items"][0]["when"] = None

    with pytest.raises(ValueError, match=re.escape(key)):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_checked_origin_outside_pack(artifact_payload):
    payload = deepcopy(artifact_payload)
    key, tree = next(iter(payload["effect_expressions"].items()))
    tree[5][0] = "../outside.yaml"

    with pytest.raises(ValueError, match=re.escape(key) + ".*origin"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("path", ("/outside.yaml", "folder/../inside.yaml"))
def test_artifact_refuses_to_encode_nonportable_checked_origin(compile_universe, path):
    compiled = compile_universe(Path("configs/reference/model_pack"))
    key, expr = next(iter(compiled.effect_expressions.items()))
    exprs = {**compiled.effect_expressions, key: replace(expr, origin=replace(expr.origin, path=Path(path)))}
    for root in (None, compiled.experiment_dir):
        if root is not None and not Path(path).is_absolute():
            exprs[key] = replace(expr, origin=replace(expr.origin, path=root / path))
        with pytest.raises(ValueError, match="origin"):
            replace(compiled, experiment_dir=root, effect_expressions=exprs).to_dict()


@pytest.mark.parametrize("ast", (["Unknown"], ["Constant", 0.0]))
def test_artifact_locates_malformed_checked_ast(artifact_payload, ast):
    payload = deepcopy(artifact_payload)
    key, tree = next(iter(payload["effect_expressions"].items()))
    tree[0] = ast
    with pytest.raises(ValueError, match=re.escape(key) + ".*Invalid expression AST node"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("index", (1, 2, 3, 4), ids=("type", "rows", "reads", "context"))
def test_artifact_refuses_changed_expression_proof(artifact_payload, index):
    payload = deepcopy(artifact_payload)
    key = "effects:effect_definitions[0].on_tick[0].value"
    tree = payload["effect_expressions"][key]
    if index == 1:
        tree[index] = "bool"
    elif index == 2:
        tree[index] = "affordance"
    elif index == 3:
        assert tree[index]
        tree[index].clear()
    else:
        tree[index][0] = "a different context"
    with pytest.raises(ValueError, match=re.escape(key) + ".*disagrees with"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_missing_checked_tree(artifact_payload):
    payload = deepcopy(artifact_payload)
    key = next(iter(payload["effect_expressions"]))
    del payload["effect_expressions"][key]
    with pytest.raises(ValueError, match=re.escape(key) + ".*missing"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_vfs_profile_text_drift(compile_universe):
    payload = compile_universe(Path("configs/default_curriculum"), primary_level="L1_full_observability").to_dict()
    variables = payload["compiled_vfs_profiles"]["global_profile"]["variables"]
    day_phase = next(variable for variable in variables if variable["name"] == "day_phase")
    assert day_phase["expression"] == "tick"
    day_phase["expression"] = "0"
    with pytest.raises(ValueError, match=r"compiled_vfs_profiles\.global_profile\.variables\[0\]\.expression"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_undeclared_command_record(artifact_payload):
    payload = deepcopy(artifact_payload)
    commands = payload["all_levels"]["L0_demo"]["level_commands"]
    commands["items:item_types[1000].interactions.on_use"] = []
    with pytest.raises(ValueError, match=r"level_commands.*item_types\[1000\].*no declared site"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_injected_spawn_program(artifact_payload):
    payload = deepcopy(artifact_payload)
    payload["all_levels"]["L0_demo"]["items_appearance"]["items"][0]["when_ast"] = ["Constant", None, None, None, True]
    with pytest.raises(ValueError, match=r"items_appearance:items\[0\]\.when_ast"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_dropped_runtime_action_condition(compile_universe, tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/episode_lanes"), pack, ignore=shutil.ignore_patterns(".compiled"))
    actions = pack / "actions.yaml"
    document = yaml.safe_load(actions.read_text())
    action = next(action for action in document["actions"]["custom_actions"] if action["name"] == "END_LANE")
    action["writes"][0]["condition"] = "bar.energy > 0.0"
    actions.write_text(yaml.safe_dump(document))
    payload = compile_universe(pack).to_dict()
    level = payload["all_levels"]["L0_test"]
    action = next(action for action in level["runtime_action_space"]["actions"] if action["name"] == "END_LANE")
    action["writes"][0]["condition"] = None

    with pytest.raises(ValueError, match=r"runtime_action_space.*writes.*condition"):
        CompiledUniverse.from_dict(payload)


def test_cache_refuses_duplicate_checked_expression_key(artifact_payload, tmp_path):
    packer = msgpack.Packer(use_bin_type=True)
    effect_field = "effect_expressions"
    expressions = list(artifact_payload[effect_field].items())
    key, expr = expressions[0]
    path = tmp_path / "duplicate.msgpack"
    path.write_bytes(
        packer.pack_map_header(len(artifact_payload))
        + b"".join(
            packer.pack(field) + (packer.pack_map_pairs([*expressions, (key, expr)]) if field == effect_field else packer.pack(value))
            for field, value in artifact_payload.items()
        )
    )
    with pytest.raises(ValueError, match="duplicate field.*" + re.escape(key)):
        CompiledUniverse.load_from_cache(path)


def test_artifact_refuses_swapped_effect_catalog_positions(compile_universe, tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/effects_smoke"), pack, ignore=shutil.ignore_patterns(".compiled"))
    effects_path = pack / "effects.yaml"
    document = yaml.safe_load(effects_path.read_text())
    definitions = document["effects"]["effect_definitions"]
    empty = next(effect for effect in definitions if effect["id"] == "buff_replace")
    definitions.append({**empty, "id": "second_empty_effect", "observable": False})
    effects_path.write_text(yaml.safe_dump(document))
    payload = compile_universe(pack).to_dict()
    catalog = payload["compiled_effect_catalog"]
    entries = list(catalog["effects"].items())
    assert [key for key, _ in entries[-2:]] == ["buff_replace", "second_empty_effect"]
    entries[-2:] = reversed(entries[-2:])
    catalog["effects"] = dict(entries)

    with pytest.raises(ValueError, match=r"compiled_effect_catalog.*order"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_swapped_runtime_action_ids(compile_universe):
    payload = compile_universe(Path("configs/test/episode_lanes")).to_dict()
    actions = payload["all_levels"]["L0_test"]["runtime_action_space"]["actions"]
    by_name = {action["name"]: action for action in actions}
    wait, end = by_name["WAIT"], by_name["END_LANE"]
    wait["id"], end["id"] = end["id"], wait["id"]

    with pytest.raises(ValueError, match=r"runtime_action_space.*\.id"):
        CompiledUniverse.from_dict(payload)


def test_artifact_refuses_missing_evaluation_mark(compile_universe):
    payload = compile_universe(Path("configs/default_curriculum"), primary_level="L1_full_observability").to_dict()
    payload["vfs_evaluation_marks"]["global"].remove("day_phase")

    with pytest.raises(ValueError, match=r"vfs_evaluation_marks\.global"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("__extra__", 1),
        ("initial_value", 12345.0),
        ("exposed_to", []),
        ("lifetime", "persistent"),
        ("readable_by", ["engine"]),
        ("semantic_type", "temporal"),
    ),
)
@pytest.mark.parametrize("scope", ("global_profile", "agent_profile", "item_profiles.default_item"))
def test_artifact_refuses_changed_profile_variable(artifact_payload, scope, field, value):
    payload = deepcopy(artifact_payload)
    profile = payload["compiled_vfs_profiles"]
    for component in scope.split("."):
        profile = profile[component]
    variable = profile["variables"][0]
    if field == "exposed_to" and not variable[field]:
        value = ["agent"]
    if field == "lifetime" and variable[field] == value:
        value = "tick"
    if field == "semantic_type" and variable[field] == value:
        value = "resource"
    assert field not in variable or variable[field] != value
    variable[field] = value
    with pytest.raises(ValueError, match=rf"compiled_vfs_profiles\.{re.escape(scope)}.*{field}"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("change", ("order", "extra dependency", "changed dependency"))
def test_artifact_refuses_changed_profile_structure(artifact_payload, change):
    payload = deepcopy(artifact_payload)
    scope = "agent_profile" if change == "order" else "global_profile"
    profile = payload["compiled_vfs_profiles"][scope]
    if change == "order":
        assert len(profile["variables"]) > 1
        profile["variables"].reverse()
        field = "variables"
    else:
        dependencies = profile["dependencies"]
        key = "__extra__" if change == "extra dependency" else next(iter(dependencies))
        dependencies[key] = ["__ghost__"]
        field = "dependencies"
    with pytest.raises(ValueError, match=rf"compiled_vfs_profiles\.{scope}\.{field}"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("pack_name", ("reference/model_pack", "default_curriculum"))
def test_family_hashes_ignore_pack_directory(compile_universe, tmp_path, pack_name):
    packs = [tmp_path / "left", tmp_path / "right"]
    for directory in packs:
        shutil.copytree(Path("configs") / pack_name, directory, ignore=shutil.ignore_patterns(".compiled"))
    primary = sorted(p.name for p in (packs[0] / "levels").iterdir() if p.is_dir())[0]
    left, right = (compile_universe(directory, primary_level=primary) for directory in packs)
    assert left.metadata.provenance_id != right.metadata.provenance_id
    assert left.family_hashes == right.family_hashes
    assert {name: level.family_hashes for name, level in left.all_levels.items()} == {
        name: level.family_hashes for name, level in right.all_levels.items()
    }


@pytest.mark.parametrize("level_scope", (False, True), ids=("pack", "level"))
def test_every_registered_family_stamp_is_recomputed(artifact_payload, level_scope):
    from townlet.universe.families import artifact_hash_fields

    for field, _ in artifact_hash_fields(level_scope):
        payload = deepcopy(artifact_payload)
        target = payload["all_levels"]["L0_demo"] if level_scope else payload
        target[field] = "0" * 64
        with pytest.raises(ValueError, match=field):
            CompiledUniverse.from_dict(payload)


def test_artifact_does_not_persist_transition_program_or_history_rings(artifact_payload):
    payload = deepcopy(artifact_payload)
    assert "vfs_history_spec" not in payload
    level = payload["all_levels"]["L0_demo"]
    assert "transition_schedule" not in level
    level["transition_schedule"] = {}
    with pytest.raises(ValueError, match="transition_schedule"):
        CompiledUniverse.from_dict(payload)
