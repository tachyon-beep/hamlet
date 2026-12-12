"""Regressions for compiler-owned affordance token identity.

An affordance token's identity is its declared parameters: interaction type and duration. What
its commands write is not summarised into the token; a designer exposes what an affordance
yields through a declared variable. Changing a command, a price, the hours or a spawned effect
leaves the affordance's identity unchanged.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import AFFORDANCE_SIGNATURE_WIDTH
from townlet.universe.errors import CompilationError

REFERENCE_PACK = Path("configs/reference/model_pack")
LEVEL = "L0_demo"


def _copy_reference_pack(tmp_path: Path, name: str = "pack") -> Path:
    pack = tmp_path / name
    shutil.copytree(REFERENCE_PACK, pack)
    return pack


def _affordance_payload(pack: Path, name: str) -> tuple[Path, dict, dict]:
    affordances_path = pack / "levels" / LEVEL / "affordances.yaml"
    payload = yaml.safe_load(affordances_path.read_text())
    affordance = next(entry for entry in payload["affordances"]["affordances"] if entry["name"] == name)
    return affordances_path, payload, affordance


def _write_yaml(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _compiled_affordance_signature(pack: Path, name: str) -> tuple[tuple[float, ...], str]:
    compiled = UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    level = compiled.get_level(LEVEL)
    return _affordance_context_signature(level, name), level.observation_schema_hash


def _affordance_context_signature(level, name: str) -> tuple[float, ...]:
    schema = level.token_spec.get_type("affordance")
    assert schema is not None
    binding = next(binding for binding in schema.slot_bindings if binding.filler_ref == name)
    payload = schema.slot_context_payloads[binding.slot_index]
    position_start = schema.payload_features.index("position_0")
    assert position_start == AFFORDANCE_SIGNATURE_WIDTH
    return payload[:position_start]


@pytest.fixture(scope="module")
def reference_universe():
    return UniverseCompiler().compile(REFERENCE_PACK, primary_level=LEVEL, use_cache=False)


def test_affordance_identity_is_interaction_type_and_duration(reference_universe) -> None:
    level = reference_universe.get_level(LEVEL)
    for affordance in level.affordances.affordances:
        signature = _affordance_context_signature(level, affordance.name)
        assert len(signature) == AFFORDANCE_SIGNATURE_WIDTH


def test_a_command_change_leaves_affordance_identity_unchanged(tmp_path: Path) -> None:
    """What an affordance's commands write is not its token identity (the observation hash moves
    with nothing the token carries)."""
    signatures: list[tuple[tuple[float, ...], str]] = []
    for name, delta in (("small", "0.2"), ("large", "0.7")):
        pack = _copy_reference_pack(tmp_path, name)
        path, payload, eat = _affordance_payload(pack, "EAT")
        eat["interactions"]["on_start"] = [{"modify": "energy", "value": f"energy + {delta}"}]
        _write_yaml(path, payload)
        signatures.append(_compiled_affordance_signature(pack, "EAT"))
    assert signatures[0] == signatures[1]


def test_spawned_effect_missing_reference_names_the_affordance_command(tmp_path: Path) -> None:
    pack = _copy_reference_pack(tmp_path)
    path, payload, eat = _affordance_payload(pack, "EAT")
    eat["interactions"]["on_start"] = [{"spawn_effect": "missing_effect", "target": "target", "intensity": 1.0}]
    _write_yaml(path, payload)
    source_line = next(i for i, line in enumerate(path.read_text().splitlines(), 1) if "spawn_effect: missing_effect" in line)

    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)

    (issue,) = refusal.value.issues
    assert issue.code == "EFFECT-SPAWN-UNKNOWN"
    assert issue.location == f"{path}:{source_line}"
    assert "missing_effect" in issue.message
    assert "Declared effect ids: ['ate_food']" in issue.message


def test_renewing_spawned_effect_cycle_compiles_and_renews_one_instance(tmp_path: Path) -> None:
    pack = _copy_reference_pack(tmp_path)
    path, payload, eat = _affordance_payload(pack, "EAT")
    eat["interactions"]["on_start"] = [{"spawn_effect": "ate_food", "target": "target", "intensity": 1.0}]
    eat["interactions"]["on_completion"] = []
    _write_yaml(path, payload)
    effects_path = pack / "effects.yaml"
    effects_payload = yaml.safe_load(effects_path.read_text())["effects"]
    effects_payload["effect_definitions"][0]["on_spawn"] = [{"spawn_effect": "ate_food", "target": "target", "intensity": 1.0}]
    # A renewing cycle stops, so the catalog's spawn-cycle floor lets it through (a stacking or
    # replacing one refuses there). Nothing downstream summarises it, so it compiles.
    effects_payload["effect_definitions"][0]["reapply_policy"] = "renew"
    _write_yaml(effects_path, {"effects": effects_payload})

    universe = UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)

    # At run time the cycle stops within the tick: the self-spawn renews the one live instance
    # instead of adding one, and a later EAT renews it again (its remaining duration resets).
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("w",))
    walk_to_affordances(env, step, ("EAT",))
    interact = next(action.id for action in env.action_space.actions if action.name == "INTERACT")
    wait = next(action.id for action in env.action_space.actions if action.name == "WAIT")
    seen = []
    for tick in range(6):
        result = step(torch.tensor([interact if tick in (0, 3) else wait]))
        assert result.info["effect_spawn_refusals"] == ()
        (effect,) = env.effect_manager.effects_in_world(0)
        assert effect.effect_id == "ate_food"
        seen.append((effect.instance_id, effect.duration_remaining))
    assert len({instance for instance, _ in seen}) == 1
    remaining = [duration for _, duration in seen]
    assert remaining[3] == remaining[0] and remaining[1] == remaining[0] - 1 and remaining[2] == remaining[0] - 2


def test_non_finite_literal_refuses_at_type_check(tmp_path: Path) -> None:
    pack = _copy_reference_pack(tmp_path)
    path, payload, eat = _affordance_payload(pack, "EAT")
    eat["interactions"]["on_start"] = [
        {"modify": "energy", "value": "energy + 1e309"},
    ]
    eat["interactions"]["on_completion"] = []
    _write_yaml(path, payload)

    # The type checker refuses the literal: a float
    # literal outside the float32 range never reaches any consumer.
    with pytest.raises(CompilationError) as excinfo:
        UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    message = str(excinfo.value)
    assert re.search(r"affordances\.yaml:\d+", message), message
    assert "'energy + 1e309' does not type-check: Float literal inf is outside the float32 range" in message, message


def test_opening_hours_change_no_affordance_identity(tmp_path: Path) -> None:
    """Hours are an ``available_when`` expression, not a declared affordance parameter, so the
    affordance's identity is unchanged."""
    signatures: list[tuple[tuple[float, ...], str]] = []
    for name, available_when in (("always", "true"), ("business_hours", "time_in_window(tick, 8, 18, 24)")):
        pack = _copy_reference_pack(tmp_path, name)
        path, payload, eat = _affordance_payload(pack, "EAT")
        eat["available_when"] = available_when
        _write_yaml(path, payload)
        signatures.append(_compiled_affordance_signature(pack, "EAT"))

    assert signatures[0][0] == signatures[1][0]
    assert signatures[0][1] == signatures[1][1]


def test_declared_duration_changes_identity_and_hash(tmp_path: Path) -> None:
    signatures: list[tuple[tuple[float, ...], str]] = []
    for duration in (2, 3):
        pack = _copy_reference_pack(tmp_path, f"duration_{duration}")
        path, payload, work = _affordance_payload(pack, "WORK")
        work["duration_ticks"] = duration
        _write_yaml(path, payload)
        signatures.append(_compiled_affordance_signature(pack, "WORK"))

    assert signatures[0][0] != signatures[1][0]
    assert signatures[0][1] != signatures[1][1]


def _set_work_per_tick_writes(pack: Path, deltas: tuple[float, ...]) -> None:
    path, payload, work = _affordance_payload(pack, "WORK")
    work["interactions"]["per_tick"] = [{"modify": "energy", "value": f"energy + {delta}"} for delta in deltas]
    work["interactions"]["on_completion"] = []
    _write_yaml(path, payload)


def test_any_number_of_writes_compiles(tmp_path: Path) -> None:
    """No fixed summary width bounds how many writes an interaction list holds."""
    pack = _copy_reference_pack(tmp_path)
    _set_work_per_tick_writes(pack, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7))

    UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)


@pytest.mark.parametrize(
    ("field", "left", "right"),
    (
        pytest.param("spawn_intensity", 0.5, 2.0, id="command-intensity"),
        pytest.param("duration", 2, 20, id="effect-duration"),
        pytest.param("reapply_policy", "renew", "stack", id="effect-reapply"),
        pytest.param("observable", False, True, id="effect-observable"),
    ),
)
def test_spawned_effect_behavior_parameters_leave_affordance_identity_unchanged(
    tmp_path: Path,
    field: str,
    left: object,
    right: object,
) -> None:
    signatures: list[tuple[tuple[float, ...], str]] = []
    for side, value in (("left", left), ("right", right)):
        pack = _copy_reference_pack(tmp_path, side)
        path, payload, eat = _affordance_payload(pack, "EAT")
        eat["interactions"]["on_start"] = [
            {
                "spawn_effect": "ate_food",
                "target": "target",
                "intensity": value if field == "spawn_intensity" else 1.0,
            }
        ]
        _write_yaml(path, payload)
        if field != "spawn_intensity":
            effects_path = pack / "effects.yaml"
            effects_payload = yaml.safe_load(effects_path.read_text())["effects"]
            effects_payload["effect_definitions"][0][field] = value
            _write_yaml(effects_path, {"effects": effects_payload})
        signatures.append(_compiled_affordance_signature(pack, "EAT"))

    assert signatures[0][0] == signatures[1][0]


def test_affordance_spawn_target_self_refuses_at_the_command(tmp_path: Path) -> None:
    """`self` binds no entity in an affordance interaction, so the static entity check refuses it at
    the command, before identity extraction, naming the spelling to write. A constant target
    ("0", "1") refuses as [EFFECT-SPAWN-TARGET] too (S1): tests/test_townlet/unit/universe/test_spawn_target_literal.py."""
    pack = _copy_reference_pack(tmp_path)
    path, payload, eat = _affordance_payload(pack, "EAT")
    eat["interactions"]["on_start"] = [{"spawn_effect": "ate_food", "target": "self", "intensity": 1.0}]
    _write_yaml(path, payload)

    with pytest.raises(CompilationError) as excinfo:
        UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    message = str(excinfo.value)
    target_line = next(number for number, line in enumerate(path.read_text().splitlines(), start=1) if "target: self" in line)
    assert "[EFFECT-SPAWN-TARGET]" in message, message
    assert f"affordances.yaml:{target_line} " in message, message
    assert "target 'self' names no entity in an affordance interaction" in message, message
    assert 'Write target: "target"' in message, message


def test_non_cyclic_nested_spawn_effect_compiles(tmp_path: Path) -> None:
    pack = _copy_reference_pack(tmp_path)
    path, payload, eat = _affordance_payload(pack, "EAT")
    eat["interactions"]["on_start"] = [{"spawn_effect": "ate_food", "target": "target", "intensity": 1.0}]
    _write_yaml(path, payload)
    effects_path = pack / "effects.yaml"
    effects_payload = yaml.safe_load(effects_path.read_text())["effects"]
    effects_payload["effect_definitions"].append(
        {
            "id": "leaf",
            "scope": "agent",
            "duration": 2,
            "reapply_policy": "renew",
            "observable": True,
            "on_spawn": [],
            "on_tick": [{"modify": "energy", "value": "energy + 0.1"}],
            "on_despawn": [],
            "on_interrupt": [],
        }
    )
    effects_payload["effect_definitions"][0]["on_spawn"] = [{"spawn_effect": "leaf", "target": "target", "intensity": 1.0}]
    _write_yaml(effects_path, {"effects": effects_payload})

    UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)


def test_expression_inlined_by_lowering_round_trips(tmp_path: Path) -> None:
    from townlet.universe.compiled import CompiledUniverse
    from townlet.world.expression.ast_nodes import BinaryOp, Constant

    pack = _copy_reference_pack(tmp_path)
    variables = pack / "variables.yaml"
    payload = yaml.safe_load(variables.read_text())
    payload["variables"]["declarations"].append(
        {
            "id": "authored_delta",
            "scope": "global",
            "type": "scalar",
            "lifetime": "episode",
            "semantic_type": "custom",
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": 0.0,
            "expression": "0.125",
        }
    )
    _write_yaml(variables, payload)
    path, payload, eat = _affordance_payload(pack, "EAT")
    eat["interactions"]["on_start"] = [{"modify": "energy", "value": "energy + authored_delta"}]
    _write_yaml(path, payload)

    cold = UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    warm = CompiledUniverse.from_dict(cold.to_dict())
    for universe in (cold, warm):
        level = universe.get_level(LEVEL)
        (command,) = level.interactions.affordances["EAT"].on_start
        assert isinstance(command.value_ast, BinaryOp) and command.value_ast.right == Constant(0.125)
        assert command.value_expr is None
    assert _affordance_context_signature(cold.get_level(LEVEL), "EAT") == _affordance_context_signature(warm.get_level(LEVEL), "EAT")
