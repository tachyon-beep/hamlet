import pytest
from pydantic import ValidationError

from townlet.config.variables_config import VariableDeclaration, VariablesConfig
from townlet.environment.vectorized_env import VectorizedHamletEnv


def variable(**changes):
    return {
        "id": "state",
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "exposed_to": [],
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "bounds": None,
        "initial_value": 0.0,
        **changes,
    }


def test_same_variable_contract_for_all_storage_scopes():
    for scope in ["global", "agent", "affordance"]:
        assert VariableDeclaration.model_validate(variable(scope=scope)).scope == scope


@pytest.mark.parametrize("scope", ["zone", "group", "pair", "message", "agent_private"])
def test_deleted_storage_scopes_refuse(scope):
    with pytest.raises(ValidationError, match="scope"):
        VariableDeclaration.model_validate(variable(scope=scope))


def test_initialization_is_explicit_even_for_derived_values():
    payload = variable(scope="global", expression="tick")
    payload.pop("initial_value")
    with pytest.raises(ValidationError, match="initial"):
        VariableDeclaration.model_validate(payload)


def test_reference_null_is_a_declared_unbound_value():
    declaration = VariableDeclaration.model_validate(variable(type="agent_ref", initial_value=None))
    assert declaration.initial_value is None
    payload = variable(type="agent_ref")
    payload.pop("initial_value")
    with pytest.raises(ValidationError, match="initial"):
        VariableDeclaration.model_validate(payload)


@pytest.mark.parametrize("field,value", [("name", "state")])
def test_removed_aliases_refuse(field, value):
    with pytest.raises(ValidationError, match="Extra inputs"):
        VariableDeclaration.model_validate(variable(**{field: value}))


@pytest.mark.parametrize("kind", ["float", "integer", "int64", "vector"])
def test_public_type_has_one_spelling(kind):
    with pytest.raises(ValidationError):
        VariableDeclaration.model_validate(variable(type=kind, initial_value=0))


@pytest.mark.parametrize("initial", [-(1 << 63), 0, (1 << 63) - 1])
def test_int_accepts_a_signed_64_bit_literal_without_float_conversion(initial):
    declaration = VariableDeclaration.model_validate(variable(type="int", initial_value=initial))
    assert type(declaration.initial_value) is int and declaration.initial_value == initial


@pytest.mark.parametrize("initial", [None, True, False, 1.0, 1.5, "3", [3], -(1 << 63) - 1, 1 << 63])
def test_int_initial_value_must_be_an_exact_integer(initial):
    with pytest.raises(ValidationError, match="int64"):
        VariableDeclaration.model_validate(variable(type="int", initial_value=initial))


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"scope": "item", "item_profile": "food"}, "item-arena"),
        ({"exposed_to": ["agent"], "semantic_type": "custom", "normalization": {"kind": "none"}}, "float32"),
        ({"bounds": [0, 4]}, "bounds"),
        ({"dims": 2}, "dims"),
        ({"shape": [1]}, "shape"),
    ],
)
def test_int_requires_single_value_integer_storage(fields, reason):
    with pytest.raises(ValidationError, match=reason):
        VariableDeclaration.model_validate(variable(type="int", initial_value=0, **fields))


@pytest.mark.parametrize("scope", ["affordance"])
def test_unimplemented_expression_scopes_refuse(scope):
    with pytest.raises(ValidationError, match="expression"):
        VariableDeclaration.model_validate(variable(scope=scope, expression="tick"))


def test_item_group_and_runtime_limits_are_explicit():
    accepted = VariableDeclaration.model_validate(variable(scope="item", item_profile="food"))
    assert accepted.item_profile == "food"
    for changes in [
        {"item_profile": None},
        {"lifetime": "persistent"},
        {"expression": "tick"},
        {"type": "vec2f", "initial_value": [0.0, 0.0]},
    ]:
        with pytest.raises(ValidationError):
            VariableDeclaration.model_validate(variable(**{"scope": "item", "item_profile": "food", **changes}))


@pytest.mark.parametrize("profile", ["food", None])
def test_non_item_variables_omit_item_profile(profile):
    with pytest.raises(ValidationError, match="item_profile"):
        VariableDeclaration.model_validate(variable(item_profile=profile))


def test_normalization_is_consumed_exactly_at_exposure():
    with pytest.raises(ValidationError, match="normalization"):
        VariableDeclaration.model_validate(variable(semantic_type="custom", exposed_to=["agent"]))
    with pytest.raises(ValidationError, match="normalization"):
        VariableDeclaration.model_validate(variable(normalization={"kind": "minmax", "min": 0, "max": 1, "clip": True}))
    VariableDeclaration.model_validate(
        variable(semantic_type="custom", exposed_to=["agent"], normalization={"kind": "minmax", "min": 0, "max": 1, "clip": True})
    )


@pytest.mark.parametrize("scope", ["agent", "global", "affordance", "item"])
@pytest.mark.parametrize("label", ["custom", "temporal", None])
def test_hidden_declarations_omit_semantic_type_even_when_agent_readable(scope, label):
    payload = variable(scope=scope, **({"item_profile": "food"} if scope == "item" else {}))
    declaration = VariableDeclaration.model_validate(payload)
    assert declaration.semantic_type is None
    assert "semantic_type" not in declaration.model_dump(exclude_unset=True)
    with pytest.raises(ValidationError, match="semantic_type"):
        VariableDeclaration.model_validate({**payload, "semantic_type": label})


@pytest.mark.parametrize("scope", ["agent", "global", "affordance", "item"])
def test_exposed_declarations_require_a_real_semantic_type(scope):
    payload = variable(
        scope=scope,
        exposed_to=["agent"],
        normalization={"kind": "minmax", "min": 0, "max": 1, "clip": True},
        **({"item_profile": "food"} if scope == "item" else {}),
    )
    for changes in ({}, {"semantic_type": None}, {"semantic_type": "typo"}):
        with pytest.raises(ValidationError, match="semantic_type"):
            VariableDeclaration.model_validate({**payload, **changes})
    assert VariableDeclaration.model_validate({**payload, "semantic_type": "custom"}).semantic_type == "custom"


def test_empty_item_profile_remains_a_real_binding_target():
    config = VariablesConfig.model_validate(
        {
            "version": "1.0",
            "traits": {},
            "item_profiles": ["default_item"],
            "declarations": [],
        }
    )
    assert config.item_profiles == ["default_item"]


@pytest.mark.parametrize(
    "mode,params",
    [
        ("random_normal", {"mean": 0.0, "std": -1.0}),
        ("random_normal", {"mean": float("nan"), "std": 1.0}),
        ("random_uniform", {"low": 2.0, "high": 1.0}),
        ("random_uniform", {"low": 0.0, "high": float("inf")}),
    ],
)
def test_random_initializer_parameters_refuse_before_allocation(mode, params):
    payload = variable(type="tensor1d", shape=[2], initial_value_mode=mode, initial_value_params=params)
    payload.pop("initial_value")
    with pytest.raises(ValidationError, match="initializer"):
        VariableDeclaration.model_validate(payload)


def _reset_compiled_env(compiled, level_name, world_ids):
    from townlet.config.world_roster import WorldRosterDeclaration

    env = VectorizedHamletEnv.from_universe(
        compiled,
        num_agents=len(world_ids),
        level_name=level_name,
        device="cpu",
        world_roster=WorldRosterDeclaration(world_ids),
        training_seed=compiled.get_level(level_name).run.identity.seed,
        lane_world_ids=world_ids,
    )
    owner = object()
    role_owners = dict.fromkeys(
        ("population", "curriculum", "exploration", "network", "optimizer", "scheduler", "replay", "selection", "curiosity"),
        owner,
    )
    authority = env.bind_boundary_authority(owner=owner, role_owners=role_owners)
    release = env.install_boundary_release(authority.bootstrap())
    env.reset(reservation=env.prepare_episode(batch_episode=0, release=release))
    return env


def test_item_reference_null_initializes_actual_arena_as_unbound(tmp_path):
    import shutil

    import yaml

    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.compiler import UniverseCompiler

    directory = tmp_path / "pack"
    shutil.copytree("configs/test/items_smoke", directory)
    path = directory / "variables.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["variables"]["declarations"].append(
        variable(id="claimant", scope="item", item_profile="food", type="agent_ref", initial_value=None)
    )
    path.write_text(yaml.safe_dump(payload))
    compiled = UniverseCompiler().compile(directory, use_cache=False)
    for universe in (compiled, CompiledUniverse.from_dict(compiled.to_dict())):
        env = _reset_compiled_env(universe, "L0_smoke", ("unbound-item",))
        item = env.item_manager.spawn_item(0, item_type="apple", position=(0, 0), current_tick=0)
        assert item is not None
        assert env.vfs_registry.read_item("food", "claimant", item.vfs_index, reader="engine") == -1


@pytest.mark.parametrize("key,value", [("evaluation_mode", "eager"), ("evaluation_mode", "mark_and_sweep"), ("debug_logging", False)])
def test_deleted_evaluation_settings_refuse_as_extra_fields(key, value):
    """Mark-and-sweep is the only evaluator: the settings are not vocabulary."""
    payload = dict(version="1.0", item_profiles=[], declarations=[variable(scope="global")])
    payload[key] = value
    with pytest.raises(ValidationError, match=rf"{key}\n  Extra inputs are not permitted"):
        VariablesConfig.model_validate(payload)


@pytest.mark.parametrize(
    "dtype,initial,extra", [("bool", True, {}), ("agent_ref", 0, {}), ("vec2i", [0, 0], {}), ("vecNi", [0], {"dims": 1})]
)
def test_registry_exposure_refuses_non_float_storage_before_construction(dtype, initial, extra):
    with pytest.raises(ValidationError, match="float32"):
        VariableDeclaration.model_validate(
            variable(
                type=dtype, initial_value=initial, semantic_type="custom", exposed_to=["agent"], normalization={"kind": "none"}, **extra
            )
        )


@pytest.mark.parametrize("dtype,width,extra", [("vec2f", 2, {}), ("vec3f", 3, {}), ("vecNf", 1, {"dims": 1})])
def test_float_vector_exposure_preserves_actual_declared_element_axes(tmp_path, dtype, width, extra):
    import shutil

    import yaml

    from townlet.universe.compiler import UniverseCompiler
    from townlet.vfs.schema import variable_element_shape

    directory = tmp_path / "pack"
    shutil.copytree("configs/simple", directory)
    path = directory / "variables.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["variables"]["declarations"] = [
        *(meter for meter in payload["variables"]["declarations"] if meter["bounds"] is not None),  # the pack's meters
        variable(
            type=dtype,
            initial_value=[0.0] * width,
            semantic_type="custom",
            exposed_to=["agent"],
            normalization={"kind": "minmax", "min": 0, "max": 1, "clip": True},
            **extra,
        ),
    ]
    path.write_text(yaml.safe_dump(payload))
    compiled = UniverseCompiler().compile(directory, use_cache=False)
    descriptor = next(v for v in compiled.get_level("L0_simple").vfs_variables if v.id == "state")
    assert variable_element_shape(descriptor) == (width,)
    env = _reset_compiled_env(compiled, "L0_simple", ("vector-first", "vector-second"))
    assert env.vfs_registry.get("state", reader="engine").shape == (2, width)


@pytest.mark.parametrize("field", ["readable_by", "writable_by"])
def test_static_access_fields_are_required(field):
    payload = variable()
    payload.pop(field)
    with pytest.raises(ValidationError, match=field):
        VariableDeclaration.model_validate(payload)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"readable_by": ["engine", "engine"]}, "duplicate readers"),
        ({"writable_by": ["engine", "engine"]}, "duplicate writers"),
        ({"readable_by": ["agent"]}, "engine read"),
        ({"readable_by": ["social_model"]}, "readable_by"),
        ({"writable_by": ["agent"]}, "writable_by"),
        ({"writable_by": ["vtc"]}, "writable_by"),
        ({"readable_by": ["engine"], "exposed_to": ["agent"], "normalization": {"kind": "none"}}, "exposure requires read"),
    ],
)
def test_static_access_invalid_policies_refuse(changes, reason):
    with pytest.raises(ValidationError, match=reason):
        VariableDeclaration.model_validate(variable(**changes))


def test_static_access_supports_hidden_immutable_literal():
    declaration = VariableDeclaration.model_validate(variable(readable_by=["engine"], writable_by=[]))
    assert declaration.readable_by == ["engine"]
    assert declaration.writable_by == []


def test_runtime_definition_supports_same_closed_policy():
    from townlet.vfs.schema import VariableDef

    declaration = VariableDef(
        computed=False,
        bounds=None,
        id="literal",
        scope="global",
        type="scalar",
        lifetime="persistent",
        readable_by=["engine"],
        writable_by=[],
        default=3.0,
    )
    assert declaration.writable_by == []
    with pytest.raises(ValidationError, match="engine read"):
        VariableDef(
            computed=False,
            bounds=None,
            id="literal",
            scope="global",
            type="scalar",
            lifetime="persistent",
            readable_by=["agent"],
            writable_by=[],
            default=3.0,
        )


def test_affordance_scope_takes_one_initial_value_per_affordance():
    declared = VariableDeclaration.model_validate(variable(scope="affordance", initial_value={"SLEEP": 1.0, "WORK": 22.5}))
    assert declared.initial_value == {"SLEEP": 1.0, "WORK": 22.5}


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"scope": "agent"}, "only an affordance-scope scalar"),
        ({"scope": "global"}, "only an affordance-scope scalar"),
        ({"scope": "affordance", "type": "vec2f"}, "only an affordance-scope scalar"),
        ({"scope": "affordance", "initial_value": {}}, "at least one affordance"),
        ({"scope": "affordance", "initial_value": {"SLEEP": float("nan")}}, "affordance 'SLEEP' must be a finite number"),
        ({"scope": "affordance", "initial_value": {"SLEEP": True}}, "affordance 'SLEEP' must be a finite number"),
    ],
)
def test_per_affordance_initial_values_refuse_outside_their_contract(changes, reason):
    payload = variable(**{"initial_value": {"SLEEP": 1.0}, **changes})
    with pytest.raises(ValidationError, match=reason):
        VariableDeclaration.model_validate(payload)


def test_affordance_scope_exposes_only_a_scalar():
    exposed = {
        "semantic_type": "custom",
        "exposed_to": ["agent"],
        "normalization": {"kind": "minmax", "min": 0.0, "max": 1.0, "clip": True},
    }
    assert VariableDeclaration.model_validate(variable(scope="affordance", **exposed)).exposed_to == ["agent"]
    with pytest.raises(ValidationError, match="only type scalar can be exposed"):
        VariableDeclaration.model_validate(variable(scope="affordance", type="vec2f", initial_value=[0.0, 0.0], **exposed))
