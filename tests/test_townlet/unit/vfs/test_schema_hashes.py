"""Tests for VFS schema provenance hashes."""

from dataclasses import fields, replace
from pathlib import Path

import yaml

from tests.test_townlet.helpers.config_builder import PRIMARY_LEVEL_NAME, prepare_config_dir
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from townlet.config.affordances_v2_config import ModulationParamConfig
from townlet.environment.action_config import ActionConfig
from townlet.identity import identity
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto import RuntimeAction
from townlet.universe.token_hashes import compute_observation_schema_hash
from townlet.vfs import vtc
from townlet.vfs.namespace import TRANSITION_WRITE, Namespace
from townlet.vfs.schema import NormalizationSpec, VariableDef, VariableScope
from townlet.vfs.schema_hashes import (
    compute_action_schema_hash,
    compute_expression_schema_hash,
    compute_variable_schema_hash,
    compute_vfs_hash,
)
from townlet.vfs.transition_graph import TransitionPhaseGraph
from townlet.vfs.transition_schedule import VTCTransitionSchedule
from townlet.vfs.vtc import (
    VTCWriteTarget,
    compile_vtc_action_writes_with_phase_graph,
)
from townlet.world.expression.checked import Origin, check_expr


def _checked_actions(actions):
    namespace = Namespace(variables=[("energy", VariableScope.AGENT, "scalar", ())], item_profiles={})
    checked = {}
    for action in actions:
        for index, write in enumerate(action.writes):
            for field in ("expression", "condition"):
                text = write[field]
                if text is not None:
                    key = f"actions:{action.name}:writes[{index}].{field}"
                    checked[key] = check_expr(text, Origin.synthetic("<test>", key), TRANSITION_WRITE, namespace)
    return checked


ENERGY_SCOPES = {"energy": VTCWriteTarget(VariableScope.AGENT, "scalar", (), bounds=None, expression=None)}


def _schedule_identity(phase_graph, action_writes, **programs):
    # Use the same typed schedule as production, with only the program under test populated.
    empty = {field.name: None for field in fields(VTCTransitionSchedule) if field.name not in ("phase_graph", "action_write_program")}
    return identity(VTCTransitionSchedule(phase_graph, action_writes, **{**empty, **programs}))


def test_canonical_variable_schema_uses_sorted_contract_fields() -> None:
    """Variable schema hashes should be based on the explicit state ABI fields."""
    variable = VariableDef(
        computed=False,
        bounds=None,
        id="energy",
        scope="agent",
        type="scalar",
        lifetime="tick",
        readable_by=["engine", "agent"],
        writable_by=["engine"],
        default=1.0,
        normalization=NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=False),
        description="Description is not part of the state ABI hash",
    )

    baseline = compute_variable_schema_hash((variable,), {})
    for field, replacement in {"id": "water", "scope": "global", "lifetime": "episode", "default": 0.0}.items():
        assert baseline != compute_variable_schema_hash((variable.model_copy(update={field: replacement}),), {})
    assert baseline == compute_variable_schema_hash((variable.model_copy(update={"description": "renamed"}),), {})


def test_variable_schema_hash_is_order_stable() -> None:
    """Variable order and permission ordering should not change the ABI hash."""
    energy = VariableDef(
        computed=False,
        bounds=None,
        id="energy",
        scope="agent",
        type="scalar",
        lifetime="tick",
        readable_by=["engine", "agent"],
        writable_by=["engine"],
        default=1.0,
        normalization=NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=False),
    )
    position = VariableDef(
        computed=False,
        bounds=None,
        id="position",
        scope="agent",
        type="vecNf",
        dims=2,
        lifetime="tick",
        readable_by=["agent", "engine"],
        writable_by=["engine"],
        default=[0.0, 0.0],
        normalization=NormalizationSpec(kind="minmax", min=[0.0, 0.0], max=[10.0, 10.0], clip=False),
    )
    energy_reordered_permissions = energy.model_copy(update={"readable_by": ["agent", "engine"]})

    left_hash = compute_variable_schema_hash((energy, position), {})
    right_hash = compute_variable_schema_hash((position, energy_reordered_permissions), {})

    assert left_hash == right_hash
    assert len(left_hash) == 64


def test_variable_schema_hash_changes_when_abi_field_changes() -> None:
    """Changing a hashed variable ABI field should produce a new digest."""
    variable = VariableDef(
        computed=False,
        bounds=None,
        id="energy",
        scope="agent",
        type="scalar",
        lifetime="tick",
        readable_by=["agent", "engine"],
        writable_by=["engine"],
        default=1.0,
        normalization=NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=False),
    )

    changed_range = variable.model_copy(update={"normalization": NormalizationSpec(kind="minmax", min=0.0, max=2.0, clip=False)})
    changed_permissions = variable.model_copy(update={"writable_by": []})

    assert compute_variable_schema_hash((variable,), {}) != compute_variable_schema_hash((changed_range,), {})
    assert compute_variable_schema_hash((variable,), {}) != compute_variable_schema_hash((changed_permissions,), {})


def test_compiler_surfaces_variable_schema_hash(tmp_path: Path) -> None:
    """UniverseCompiler should emit the variable schema hash on the compiled artifact."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    profiles = {
        "variables": {
            "version": "1.0",
            "item_profiles": [],
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "day_count",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "persistent",
                    "semantic_type": "custom",
                    "bounds": None,
                    "initial_value": 0,
                    "exposed_to": [],
                }
            ],
        }
    }
    (experiment_dir / "variables.yaml").write_text(yaml.dump(keep_pack_meters(experiment_dir, profiles)))

    compiled = UniverseCompiler().compile(experiment_dir, primary_level=PRIMARY_LEVEL_NAME, use_cache=False)
    level = compiled.get_level(PRIMARY_LEVEL_NAME)

    assert level.variable_schema_hash == compute_variable_schema_hash(level.vfs_variables, compiled.compiled_vfs_profiles.item_profiles)
    assert compiled.to_dict()["all_levels"][PRIMARY_LEVEL_NAME]["variable_schema_hash"] == level.variable_schema_hash


def test_compiler_surfaces_observation_schema_hash(tmp_path: Path) -> None:
    """UniverseCompiler should emit the observation schema hash on the compiled artifact."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")

    compiled = UniverseCompiler().compile(experiment_dir, primary_level=PRIMARY_LEVEL_NAME, use_cache=False)
    level = compiled.get_level(PRIMARY_LEVEL_NAME)

    assert level.observation_schema_hash == compute_observation_schema_hash(level.token_spec)
    assert compiled.to_dict()["all_levels"][PRIMARY_LEVEL_NAME]["observation_schema_hash"] == level.observation_schema_hash


def test_canonical_action_schema_uses_action_abi_fields() -> None:
    """Action hashes should use IDs, names, masks, movement shape, and writes."""
    action = RuntimeAction(
        id=2,
        name="REST",
        type="passive",
        enabled=True,
        source="custom",
        costs={"energy": 0.1},
        effects={"mood": 0.2},
        delta=None,
        description="Descriptions are not part of the action ABI hash",
        icon=None,
        source_affordance=None,
        writes=(
            {
                "variable_id": "energy",
                "expression": "energy + 0.2",
                "condition": None,
                "composition": "additive_delta",
                "phase": "action_effects",
                "priority": 0,
                "clamp": [0.0, 1.0],
                "telemetry_label": "rest_energy_gain",
            },
        ),
    )

    checked = _checked_actions((action,))
    baseline = compute_action_schema_hash((action,), checked)
    for field, replacement in {"id": 3, "costs": {"energy": 0.2}, "effects": {}, "delta": (0.0, 1.0)}.items():
        assert baseline != compute_action_schema_hash((replace(action, **{field: replacement}),), checked)
    renamed = replace(action, description="new prose", icon="icon", writes=({**action.writes[0], "telemetry_label": "renamed"},))
    assert baseline == compute_action_schema_hash((renamed,), checked)


def test_action_schema_hash_sorts_by_action_id() -> None:
    """Action IDs define the policy ABI order, independent of tuple ordering."""
    wait = RuntimeAction(id=0, name="WAIT", type="passive", enabled=True, source="custom")
    rest = RuntimeAction(id=1, name="REST", type="passive", enabled=True, source="custom")

    assert compute_action_schema_hash((wait, rest), {}) == compute_action_schema_hash((rest, wait), {})


def test_action_schema_hash_changes_when_mask_or_writes_change() -> None:
    """Enabled masks and declared writes are policy/action-space ABI fields."""
    base = RuntimeAction(id=0, name="REST", type="passive", enabled=True, source="custom")
    disabled = RuntimeAction(id=0, name="REST", type="passive", enabled=False, source="custom")
    changed_writes = RuntimeAction(
        id=0,
        name="REST",
        type="passive",
        enabled=True,
        source="custom",
        writes=(
            {
                "variable_id": "energy",
                "expression": "energy + 0.2",
                "condition": None,
                "composition": "additive_delta",
                "phase": "after_interactions",
                "priority": 0,
                "clamp": None,
                "telemetry_label": "gain",
            },
        ),
    )

    assert compute_action_schema_hash((base,), {}) != compute_action_schema_hash((disabled,), {})
    assert compute_action_schema_hash((base,), {}) != compute_action_schema_hash((changed_writes,), _checked_actions((changed_writes,)))


def test_compiler_surfaces_action_schema_hash(tmp_path: Path) -> None:
    """UniverseCompiler should emit the action schema hash on the compiled artifact."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")

    compiled = UniverseCompiler().compile(experiment_dir, primary_level=PRIMARY_LEVEL_NAME, use_cache=False)
    level = compiled.get_level(PRIMARY_LEVEL_NAME)

    assert level.action_schema_hash == compute_action_schema_hash(level.runtime_action_space.actions, level.level_expressions)
    assert compiled.to_dict()["all_levels"][PRIMARY_LEVEL_NAME]["action_schema_hash"] == level.action_schema_hash


def test_transition_graph_hash_binds_phases_and_compiled_rule_fields() -> None:
    """Transition hashes should bind scheduler order and compiled action-write semantics."""
    phase_graph = TransitionPhaseGraph(("phase_a", "phase_b"), "phase_b")

    def make_action(*, expression: str, composition: str) -> ActionConfig:
        return ActionConfig(
            id=3,
            name="REST",
            type="passive",
            costs={},
            effects={},
            delta=None,
            enabled=True,
            description=None,
            icon=None,
            source="custom",
            source_affordance=None,
            writes=[
                {
                    "variable_id": "energy",
                    "expression": expression,
                    "condition": "energy < 0.8",
                    "composition": composition,
                    "phase": "phase_b",
                    "priority": 5,
                    "clamp": [0.0, 1.0],
                    "telemetry_label": "rest_energy_gain",
                }
            ],
        )

    action = make_action(expression="energy + 0.25", composition="additive_delta")
    program = compile_vtc_action_writes_with_phase_graph([action], ENERGY_SCOPES, phase_graph)

    baseline = _schedule_identity(phase_graph, program)
    reordered_graph = TransitionPhaseGraph(("phase_b", "phase_a"), "phase_a")
    changed_expression = make_action(expression="energy + 0.5", composition="additive_delta")
    changed_composition = make_action(expression="energy + 0.25", composition="overwrite")

    assert baseline != ""
    assert baseline != _schedule_identity(
        reordered_graph,
        compile_vtc_action_writes_with_phase_graph([action], ENERGY_SCOPES, reordered_graph),
    )
    assert baseline != _schedule_identity(
        phase_graph,
        compile_vtc_action_writes_with_phase_graph([changed_expression], ENERGY_SCOPES, phase_graph),
    )
    assert baseline != _schedule_identity(
        phase_graph, compile_vtc_action_writes_with_phase_graph([changed_composition], ENERGY_SCOPES, phase_graph)
    )


def test_transition_graph_hash_binds_modulation_rules() -> None:
    """Transition hashes should bind compiled affordance modulation semantics."""
    assert hasattr(vtc, "compile_vtc_modulations_with_phase_graph"), "VTC modulation compiler is required"

    phase_graph = TransitionPhaseGraph.default()
    action_program = compile_vtc_action_writes_with_phase_graph([], {}, phase_graph)
    modulation = ModulationParamConfig(
        bar="energy",
        affordances=["WORK"],
        type="linear_multiplier",
        threshold=0.3,
        min_multiplier=0.5,
    )
    changed_modulation = modulation.model_copy(update={"min_multiplier": 0.25})

    modulation_program = vtc.compile_vtc_modulations_with_phase_graph([modulation], phase_graph)

    baseline = _schedule_identity(phase_graph, action_program, modulation_program=modulation_program)

    assert baseline != _schedule_identity(
        phase_graph,
        action_program,
        modulation_program=vtc.compile_vtc_modulations_with_phase_graph([changed_modulation], phase_graph),
    )


def test_transition_graph_hash_binds_passive_depletion_rules() -> None:
    """Transition hashes should bind compiled passive-depletion semantics."""
    assert hasattr(vtc, "compile_vtc_passive_depletions_with_phase_graph"), "VTC passive depletion compiler is required"

    phase_graph = TransitionPhaseGraph.default()
    action_program = compile_vtc_action_writes_with_phase_graph([], {}, phase_graph)
    meter = {"name": "energy", "recovery": {"natural": 0.0}, "depletion": {"passive": 0.1}, "bounds": {"min": 0.0, "max": 1.0}}
    changed_meter = {"name": "energy", "recovery": {"natural": 0.0}, "depletion": {"passive": 0.2}, "bounds": {"min": 0.0, "max": 1.0}}

    passive_program = vtc.compile_vtc_passive_depletions_with_phase_graph([meter], phase_graph)

    baseline = _schedule_identity(phase_graph, action_program, passive_depletion_program=passive_program)

    assert baseline != _schedule_identity(
        phase_graph,
        action_program,
        passive_depletion_program=vtc.compile_vtc_passive_depletions_with_phase_graph([changed_meter], phase_graph),
    )


def test_transition_graph_hash_binds_interaction_progress_rules() -> None:
    """Transition hashes should bind VTC multi-tick progress and completion semantics."""
    phase_graph = TransitionPhaseGraph.default()
    action_program = compile_vtc_action_writes_with_phase_graph([], {}, phase_graph)
    affordance = {"name": "SLEEP", "interaction_type": "multi_tick", "duration_ticks": 5}
    changed_affordance = {"name": "SLEEP", "interaction_type": "multi_tick", "duration_ticks": 6}

    interaction_program = vtc.compile_vtc_interaction_progress_with_phase_graph([affordance], phase_graph)

    baseline = _schedule_identity(phase_graph, action_program, interaction_progress_program=interaction_program)

    assert baseline != _schedule_identity(
        phase_graph,
        action_program,
        interaction_progress_program=vtc.compile_vtc_interaction_progress_with_phase_graph([changed_affordance], phase_graph),
    )


def test_transition_graph_hash_binds_transition_rules() -> None:
    """Transition hashes bind a compiled transition rule's declared fields and ASTs; derived reads are not identity."""

    phase_graph = TransitionPhaseGraph.default()
    action_program = compile_vtc_action_writes_with_phase_graph([], {}, phase_graph)

    def social_program(*, delta: float) -> vtc.VTCTransitionRuleProgram:
        return vtc.compile_vtc_transition_rules_with_phase_graph(
            [
                {
                    "id": "seen_stealing_damages_reputation",
                    "phase": "after_effects",
                    "condition": "was_observed and chosen_action == 7",
                    "writes": [
                        {
                            "variable_id": "reputation",
                            "effect": "reputation_delta",
                            "expression": str(delta),
                            "composition": "additive_delta",
                            "clamp": [0.0, 1.0],
                        }
                    ],
                }
            ],
            {
                "reputation": VTCWriteTarget(VariableScope.AGENT, "scalar", (), bounds=None, expression=None),
                "chosen_action": VTCWriteTarget(VariableScope.AGENT, "scalar", (), bounds=None, expression=None),
                "was_observed": VTCWriteTarget(VariableScope.AGENT, "bool", (), bounds=None, expression=None),
            },
            phase_graph,
        )

    program = social_program(delta=-0.15)

    baseline = _schedule_identity(phase_graph, action_program, transition_rule_program=program)
    assert baseline != _schedule_identity(
        phase_graph,
        action_program,
        transition_rule_program=social_program(delta=-0.25),
    )


def test_vfs_hash_combines_component_hashes_and_transition_graph() -> None:
    """The VFS identity should bind all component hashes, including the transition graph."""
    variable_hash = "a" * 64
    observation_hash = "b" * 64
    action_hash = "c" * 64
    transition_hash = "d" * 64
    expression_hash = "h" * 64

    expected = identity((variable_hash, observation_hash, action_hash, transition_hash, expression_hash))

    assert compute_vfs_hash(variable_hash, observation_hash, action_hash, transition_hash, expression_hash) == expected
    assert compute_vfs_hash("e" * 64, observation_hash, action_hash, transition_hash, expression_hash) != expected
    assert compute_vfs_hash(variable_hash, "e" * 64, action_hash, transition_hash, expression_hash) != expected
    assert compute_vfs_hash(variable_hash, observation_hash, "f" * 64, transition_hash, expression_hash) != expected
    assert compute_vfs_hash(variable_hash, observation_hash, action_hash, "g" * 64, expression_hash) != expected
    assert compute_vfs_hash(variable_hash, observation_hash, action_hash, transition_hash, "i" * 64) != expected


def test_compiler_surfaces_vfs_hash(tmp_path: Path) -> None:
    """UniverseCompiler should emit the combined VFS hash on compiled artifacts."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")

    compiled = UniverseCompiler().compile(experiment_dir, primary_level=PRIMARY_LEVEL_NAME, use_cache=False)
    level = compiled.get_level(PRIMARY_LEVEL_NAME)
    profiles = compiled.compiled_vfs_profiles
    assert profiles is not None
    schedule = level.transition_schedule
    bounded = [(variable.id, variable.bounds) for variable in level.vfs_variables if variable.bounds is not None]
    bounds_clamps = vtc.compile_vtc_bounds_clamps_with_phase_graph(bounded, schedule.phase_graph)
    assert bounds_clamps.rules
    assert schedule.bounds_clamp_program == bounds_clamps
    expected = compute_vfs_hash(
        level.variable_schema_hash,
        level.observation_schema_hash,
        level.action_schema_hash,
        level.transition_graph_hash,
        compute_expression_schema_hash(global_profile=profiles.global_profile, agent_profile=profiles.agent_profile),
    )

    assert level.transition_graph_hash != ""
    assert level.transition_graph_hash == identity(level.transition_schedule)
    assert level.vfs_hash == expected
    level_payload = compiled.to_dict()["all_levels"][PRIMARY_LEVEL_NAME]
    assert level_payload["transition_graph_hash"] == level.transition_graph_hash
    assert level_payload["vfs_hash"] == level.vfs_hash


def _item_profile(name: str, *, readers: tuple[str, ...], writers: tuple[str, ...]):
    from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable

    return CompiledItemProfile(
        profile_name=name,
        variables=[
            CompiledVariable(
                bounds=None,
                name="value",
                type="float",
                exposed_to=(),
                lifetime="episode",
                readable_by=readers,
                writable_by=writers,
                initial_value=1.0,
            )
        ],
    )


def test_hidden_qualified_item_permissions_enter_variable_identity() -> None:
    first = _item_profile("first", readers=("engine", "agent"), writers=("engine",))
    denied = _item_profile("first", readers=("engine",), writers=())
    second = _item_profile("second", readers=("engine", "agent"), writers=("engine",))
    original = compute_variable_schema_hash((), {"first": first, "second": second})
    assert original != compute_variable_schema_hash((), {"first": denied, "second": second})
    assert original != compute_variable_schema_hash(
        (), {"third": _item_profile("third", readers=("engine", "agent"), writers=("engine",)), "second": second}
    )


def test_item_policy_order_and_profile_order_are_semantically_stable() -> None:
    original = {
        "first": _item_profile("first", readers=("engine", "agent"), writers=("engine",)),
        "second": _item_profile("second", readers=("engine",), writers=()),
    }
    reordered = {"second": original["second"], "first": _item_profile("first", readers=("agent", "engine"), writers=("engine",))}
    assert compute_variable_schema_hash((), original) == compute_variable_schema_hash((), reordered)


def test_registry_and_qualified_item_identities_cannot_alias() -> None:
    registry = VariableDef(
        computed=False,
        bounds=None,
        id="first.value",
        type="scalar",
        scope="global",
        lifetime="episode",
        default=1.0,
        readable_by=["engine"],
        writable_by=[],
    )
    profile = _item_profile("first", readers=("engine",), writers=())
    assert compute_variable_schema_hash([registry], {}) != compute_variable_schema_hash((), {"first": profile})


def test_item_mapping_name_must_match_profile_identity() -> None:
    import pytest

    with pytest.raises(ValueError, match="profile.*identity"):
        compute_variable_schema_hash((), {"wrong": _item_profile("actual", readers=("engine",), writers=())})
