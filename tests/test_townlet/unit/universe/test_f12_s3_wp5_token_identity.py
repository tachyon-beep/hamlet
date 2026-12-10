"""Token-spec refusals are located, coded compile diagnostics; identity is gated on the brain.

VFS round-2 F12 (`r10_indistinguishable.py`): token-spec refusals used to leave the compiler
as bare ``ValueError``s with no code, stage or ``file:line``. S3: the indistinguishability
rule refused two parameter-identical exposed variables for every brain, although only a
permutation-invariant token encoder (``brain.encoder.type: token_set``) cannot tell such tokens apart; a flat brain reads slots by position.
Compiler WP5 (C8, effects F15): the same check now covers affordances and catalogued effects.
"""

from __future__ import annotations

import copy
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from townlet.config.brain_config import BrainConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.observation import identities_the_encoder_cannot_separate, reads_tokens_as_a_set
from townlet.universe.dto.token_spec import TokenIdentity, TokenSubject
from townlet.universe.errors import CompilationError

WITNESS_PACK = Path("configs/static_epistemic_access")  # dueling brain, 8x8 grid: the r10 witness
ASPATIAL_PACK = Path("configs/aspatial_test")  # feedforward brain, no position lanes
TOKEN_BRAIN = Path("configs/test/token_set_smoke/brain.yaml")  # token_set, mean aggregator
LEVEL = "L0_simple"
ASPATIAL_LEVEL = "L0"

MINMAX = {"kind": "minmax", "min": 0.0, "max": 1.0, "clip": True}


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _edit(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    payload = _load(path)
    mutate(payload)
    _dump(path, payload)


def _pack(tmp_path: Path, *, token_brain: bool, base: Path = WITNESS_PACK) -> Path:
    dest = tmp_path / ("token_brain" if token_brain else "flat_brain")
    shutil.copytree(base, dest, ignore=shutil.ignore_patterns(".compiled"))
    if token_brain:
        shutil.copyfile(TOKEN_BRAIN, dest / "brain.yaml")
    return dest


def _declaration(var_id: str) -> dict[str, Any]:
    return {
        "id": var_id,
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "semantic_type": "custom",
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": ["agent"],
        "bounds": None,
        "initial_value": 0.0,
        "normalization": dict(MINMAX),
    }


def _twin_variables(pack: Path) -> None:
    """r10: hunger and thirst, equal in every declared parameter, driven by different writes."""

    def add(payload: dict[str, Any]) -> None:
        payload["variables"]["declarations"].extend([_declaration("hunger"), _declaration("thirst")])

    _edit(pack / "variables.yaml", add)

    def writes(payload: dict[str, Any]) -> None:
        advance = next(action for action in payload["actions"]["custom_actions"] if action["name"] == "ADVANCE")
        advance["writes"] = [
            {
                "variable_id": var_id,
                "expression": expr,
                "condition": None,
                "composition": "additive_delta",
                "phase": "after_completions",
                "priority": 0,
                "clamp": None,
                "telemetry_label": f"w_{var_id}",
            }
            for var_id, expr in (("hunger", "0.1"), ("thirst", "0.3"))
        ]

    _edit(pack / "actions.yaml", writes)


def _twin_affordances(pack: Path, *, level: str = LEVEL, original: str = "SLEEP", twin_name: str = "NAP", enable: bool = True) -> None:
    """A second affordance identical to ``original`` in interaction type, duration, hours and meter writes."""

    def add(payload: dict[str, Any]) -> None:
        affordances = payload["affordances"]["affordances"]
        source = next(entry for entry in affordances if entry["name"] == original)
        twin = copy.deepcopy(source)
        twin["name"] = twin_name
        affordances.append(twin)

    _edit(pack / "levels" / level / "affordances.yaml", add)

    def declare(payload: dict[str, Any]) -> None:
        payload["environment"]["affordances"].append({"name": twin_name})

    _edit(pack / "environment.yaml", declare)

    if enable:

        def deploy(payload: dict[str, Any]) -> None:
            payload["curriculum"]["enabled_affordances"].append(twin_name)

        level_dir = pack / "levels" / level
        _edit(level_dir / "curriculum.yaml", deploy)
        arena_path = level_dir / "arena.yaml"
        if arena_path.exists():
            _edit(arena_path, lambda doc: doc["arena"]["placement"]["affordances"].update({twin_name: {"type": "random", "zone": None}}))


def _effect(effect_id: str, *, observable: bool = True) -> dict[str, Any]:
    return {
        "id": effect_id,
        "scope": "agent",
        "duration": 20,
        "reapply_policy": "renew",
        "observable": observable,
        "on_spawn": [],
        "on_tick": [{"modify": "energy", "value": "energy + (0.05 * intensity)"}],
        "on_despawn": [],
        "on_interrupt": [],
    }


def _twin_effects(pack: Path, *, observable: bool = True) -> None:
    """Two catalogued effects identical in scope, duration and reapply policy."""

    def add(payload: dict[str, Any]) -> None:
        payload["effects"]["effect_definitions"] = [_effect("regen", observable=observable), _effect("second_wind", observable=observable)]
        payload["effects"]["max_active_effects"] = {"global": 0, "agent": 2, "item": 0, "affordance": 0}

    _edit(pack / "effects.yaml", add)


def _compile(pack: Path, *, level: str = LEVEL) -> Any:
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=False)


def _refusal(pack: Path, *, level: str = LEVEL) -> str:
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack, level=level)
    assert excinfo.value.stage.startswith("Stage 7"), excinfo.value.stage
    return str(excinfo.value)


def _line_of(path: Path, needle: str) -> int:
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if needle in line:
            return number
    raise AssertionError(f"{needle!r} not in {path}")


# --------------------------------------------------------------------------- S3 + F12: variables


def test_r10_twin_variables_refuse_under_a_token_brain_with_code_and_both_locations(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=True)
    _twin_variables(pack)
    message = _refusal(pack)
    variables_yaml = pack / "variables.yaml"
    thirst_line = _line_of(variables_yaml, "id: thirst")
    hunger_line = _line_of(variables_yaml, "id: hunger")

    assert "[TOKEN-IDENTITY]" in message
    assert f"variables.yaml:{thirst_line} - Variable 'hunger' and Variable 'thirst'" in message
    assert f"Variable 'hunger' is declared at {variables_yaml}:{hunger_line}" in message
    # The message says what the encoder sees and why only a set-pooling brain cares; it
    # never tells the author to change a behavioural parameter to satisfy the compiler.
    assert "permutation-invariant" in message
    assert "scope, semantic type, normalization kind and bounds" in message
    assert "by position" in message
    assert "Add a distinguishing" not in message


def test_r10_twin_variables_compile_under_a_flat_brain(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=False)
    assert BrainConfig.model_validate(_load(pack / "brain.yaml")["brain"]).head.type == "dueling_q"
    _twin_variables(pack)
    universe = _compile(pack)
    level = universe.get_level(LEVEL)
    refs = [binding.filler_ref for binding in level.token_spec.get_type("variable_element").slot_bindings]
    assert "hunger" in refs and "thirst" in refs


def test_r10_twin_variables_compile_under_a_token_brain_once_one_parameter_differs(tmp_path: Path) -> None:
    # Not an escape hatch the message recommends — a check that the refusal is about the
    # declared identity, not about the pair of names.
    pack = _pack(tmp_path, token_brain=True)
    _twin_variables(pack)

    def retype(payload: dict[str, Any]) -> None:
        thirst = next(entry for entry in payload["variables"]["declarations"] if entry["id"] == "thirst")
        thirst["lifetime"] = "tick"

    _edit(pack / "variables.yaml", retype)
    _compile(pack)


@pytest.mark.parametrize("memory", [{"type": "none"}, {"type": "lstm", "hidden_size": 4, "num_layers": 1, "dropout": 0.0}])
@pytest.mark.parametrize("encoder", ["token_set", "flat_mlp"])
def test_permutation_invariant_gate_follows_the_encoder(memory, encoder):
    payload = _load(TOKEN_BRAIN)["brain"]
    payload["memory"] = memory
    if encoder == "flat_mlp":
        payload["encoder"] = {"type": "flat_mlp", "hidden": [8], "activation": "relu", "dropout": 0.0, "layer_norm": False}
    assert reads_tokens_as_a_set(BrainConfig.model_validate(payload)) is (encoder == "token_set")


# --------------------------------------------------------------------------- WP5: affordances and effects


def test_twin_affordances_on_a_grid_compile_under_a_token_brain(tmp_path: Path) -> None:
    # Two beds at different positions differ in the affordance token's position and
    # egocentric lanes every episode, under fixed and random deployment alike: the set
    # encoder can tell them apart, so the identity check does not apply on a spatial substrate.
    pack = _pack(tmp_path, token_brain=True)
    _twin_affordances(pack)
    universe = _compile(pack)
    level = universe.get_level(LEVEL)
    assert level.token_spec.position_rank > 0
    refs = [binding.filler_ref for binding in level.token_spec.get_type("affordance").slot_bindings]
    assert "SLEEP" in refs and "NAP" in refs


def test_twin_affordances_on_an_aspatial_substrate_refuse_under_a_token_brain(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=True, base=ASPATIAL_PACK)
    _twin_affordances(pack, level=ASPATIAL_LEVEL, original="Bed", twin_name="Cot")
    message = _refusal(pack, level=ASPATIAL_LEVEL)
    affordances_yaml = pack / "levels" / ASPATIAL_LEVEL / "affordances.yaml"

    assert "[TOKEN-IDENTITY]" in message
    assert f"affordances.yaml:{_line_of(affordances_yaml, 'name: Cot')} - Affordance 'Bed' and Affordance 'Cot'" in message
    assert f"Affordance 'Bed' is declared at {affordances_yaml}:{_line_of(affordances_yaml, 'name: Bed')}" in message
    assert "interaction type, duration, opening hours and the reachable meter writes" in message
    assert "no position lanes" in message


def test_twin_affordances_on_an_aspatial_substrate_compile_when_the_twin_is_not_deployed(tmp_path: Path) -> None:
    # An affordance outside enabled_affordances publishes presence 0 forever: padding, not a twin.
    pack = _pack(tmp_path, token_brain=True, base=ASPATIAL_PACK)
    _twin_affordances(pack, level=ASPATIAL_LEVEL, original="Bed", twin_name="Cot", enable=False)
    universe = _compile(pack, level=ASPATIAL_LEVEL)
    assert "Cot" not in universe.get_level(ASPATIAL_LEVEL).curriculum.curriculum.enabled_affordances


def test_twin_affordances_on_an_aspatial_substrate_compile_under_a_flat_brain(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=False, base=ASPATIAL_PACK)
    _twin_affordances(pack, level=ASPATIAL_LEVEL, original="Bed", twin_name="Cot")
    universe = _compile(pack, level=ASPATIAL_LEVEL)
    refs = [binding.filler_ref for binding in universe.get_level(ASPATIAL_LEVEL).token_spec.get_type("affordance").slot_bindings]
    assert refs == ["Bed", "Cot"]


def test_twin_effects_refuse_under_a_token_brain_located_in_the_effects_declaration(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=True)
    _twin_effects(pack)
    message = _refusal(pack)
    effects_yaml = pack / "effects.yaml"

    assert "[TOKEN-IDENTITY]" in message
    assert f"effects.yaml:{_line_of(effects_yaml, 'id: second_wind')} - Effect 'regen' and Effect 'second_wind'" in message
    assert f"Effect 'regen' is declared at {effects_yaml}:{_line_of(effects_yaml, 'id: regen')}" in message
    assert "scope, duration and reapply policy, not what the effect writes" in message
    # Effect slots are bound dynamically: the message must not claim a flat brain reads them apart by position.
    assert "by position" not in message


def test_unobservable_twin_effects_compile_under_a_token_brain(tmp_path: Path) -> None:
    # observable: false effects are never published, so no token exists to alias.
    pack = _pack(tmp_path, token_brain=True)
    _twin_effects(pack, observable=False)
    _compile(pack)


def test_twin_effects_compile_under_a_flat_brain(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=False)
    _twin_effects(pack)
    universe = _compile(pack)
    contexts = universe.get_level(LEVEL).token_spec.get_type("effect").effect_catalog_contexts
    assert [context.context_ref for context in contexts] == ["effect:regen", "effect:second_wind"]


# --------------------------------------------------------------------------- slot_identity


def _slot_identity(pack: Path, value: str) -> None:
    """Declare ``slot_identity``; ``learned`` also moves the smoke brain (linear under mean, which
    refuses ``learned``) to attention, where a slot embedding binds."""

    def declare(payload: dict[str, Any]) -> None:
        payload["brain"]["encoder"]["slot_identity"] = value
        if value == "learned":
            payload["brain"]["encoder"]["aggregator"] = {"type": "attention", "num_heads": 2}

    _edit(pack / "brain.yaml", declare)


_ONE_OF_EACH = (
    TokenIdentity(TokenSubject("variable", "v", None), ("variable",)),
    TokenIdentity(TokenSubject("affordance", "a", None), ("affordance",)),
    TokenIdentity(TokenSubject("effect", "e", None), ("effect",)),
)


@pytest.mark.parametrize("slot_identity", ["none", "learned"])
@pytest.mark.parametrize("encoder", ["token_set", "flat_mlp"])
def test_identity_check_covers_what_the_encoder_cannot_separate(encoder, slot_identity):
    payload = _load(TOKEN_BRAIN)["brain"]
    payload["encoder"]["slot_identity"] = slot_identity
    payload["encoder"]["aggregator"] = {"type": "attention", "num_heads": 2}
    if encoder == "flat_mlp":
        payload["encoder"] = {"type": "flat_mlp", "hidden": [8], "activation": "relu", "dropout": 0.0, "layer_norm": False}
    checked = identities_the_encoder_cannot_separate(BrainConfig.model_validate(payload), _ONE_OF_EACH)
    expected = {"flat_mlp": set(), "token_set": {"variable", "affordance", "effect"} if slot_identity == "none" else {"effect"}}[encoder]
    assert {identity.subject.kind for identity in checked} == expected


def test_slot_identity_is_required_on_a_token_set_encoder_and_refused_on_flat_mlp():
    payload = _load(TOKEN_BRAIN)["brain"]
    del payload["encoder"]["slot_identity"]
    with pytest.raises(ValueError, match="slot_identity"):
        BrainConfig.model_validate(payload)
    payload["encoder"] = {
        "type": "flat_mlp",
        "hidden": [8],
        "activation": "relu",
        "dropout": 0.0,
        "layer_norm": False,
        "slot_identity": "none",
    }
    with pytest.raises(ValueError, match="slot_identity"):
        BrainConfig.model_validate(payload)


def _set_brain(pack: Path, *, row_encoder: dict[str, Any], aggregator: dict[str, Any], slot_identity: str) -> None:
    def declare(payload: dict[str, Any]) -> None:
        payload["brain"]["encoder"].update(row_encoder=row_encoder, aggregator=aggregator, slot_identity=slot_identity)

    _edit(pack / "brain.yaml", declare)


_LINEAR = {"mode": "linear"}
_MLP = {"mode": "interaction_mlp", "hidden_width": 8}
_MEAN = {"type": "mean"}
_ATTENTION = {"type": "attention", "num_heads": 2}


def test_twin_variables_on_linear_mean_name_only_ways_out_that_work(tmp_path: Path) -> None:
    # `learned` alone is refused on a linear row encoder under mean; the refusal must not loop the
    # author into it. It names a declared difference, or `learned` together with a nonlinearity.
    pack = _pack(tmp_path, token_brain=True)
    _set_brain(pack, row_encoder=_LINEAR, aggregator=_MEAN, slot_identity="none")
    _twin_variables(pack)
    message = _refusal(pack)
    assert "[TOKEN-IDENTITY]" in message
    assert "Declare a real difference between the two." in message
    assert "slot_identity: learned alone is refused on this brain" in message
    assert "row_encoder: {mode: interaction_mlp, hidden_width: <n>} or aggregator: {type: attention, num_heads: <n>}" in message
    assert "or declare encoder.slot_identity: learned to give" not in message

    # Each named way out compiles the pack as it stands.
    for row_encoder, aggregator in ((_MLP, _MEAN), (_LINEAR, _ATTENTION)):
        _set_brain(pack, row_encoder=row_encoder, aggregator=aggregator, slot_identity="learned")
        _compile(pack)


@pytest.mark.parametrize(("row_encoder", "aggregator"), [(_MLP, _MEAN), (_LINEAR, _ATTENTION), (_MLP, _ATTENTION)])
def test_twin_variables_on_a_binding_brain_name_learned(tmp_path: Path, row_encoder, aggregator) -> None:
    pack = _pack(tmp_path, token_brain=True)
    _set_brain(pack, row_encoder=row_encoder, aggregator=aggregator, slot_identity="none")
    _twin_variables(pack)
    message = _refusal(pack)
    assert "or declare encoder.slot_identity: learned to give every static slot its own learned embedding" in message
    assert "alone is refused" not in message
    assert "slot embeddings transfer only between identical slot bindings" in message
    _set_brain(pack, row_encoder=row_encoder, aggregator=aggregator, slot_identity="learned")
    _compile(pack)


def test_twin_variables_compile_under_learned_slot_identity(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=True)
    _slot_identity(pack, "learned")
    _twin_variables(pack)
    level = _compile(pack).get_level(LEVEL)
    refs = [binding.filler_ref for binding in level.token_spec.get_type("variable_element").slot_bindings]
    assert "hunger" in refs and "thirst" in refs


def test_twin_affordances_on_an_aspatial_substrate_compile_under_learned_slot_identity(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=True, base=ASPATIAL_PACK)
    _slot_identity(pack, "learned")
    _twin_affordances(pack, level=ASPATIAL_LEVEL, original="Bed", twin_name="Cot")
    universe = _compile(pack, level=ASPATIAL_LEVEL)
    refs = [binding.filler_ref for binding in universe.get_level(ASPATIAL_LEVEL).token_spec.get_type("affordance").slot_bindings]
    assert refs == ["Bed", "Cot"]


def test_twin_effects_refuse_under_learned_slot_identity(tmp_path: Path) -> None:
    # Effect slots are assigned at runtime and get no slot embedding: `learned` cannot tell
    # twin effects apart, so the refusal stands.
    pack = _pack(tmp_path, token_brain=True)
    _slot_identity(pack, "learned")
    _twin_effects(pack)
    message = _refusal(pack)
    assert "[TOKEN-IDENTITY]" in message
    assert "Effect 'regen' and Effect 'second_wind'" in message
    assert "slot_identity: learned included" in message


def test_learned_slot_identity_with_a_linear_row_encoder_under_mean_refuses_at_compile(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=True)
    _edit(pack / "brain.yaml", lambda payload: payload["brain"]["encoder"].update(slot_identity="learned"))
    with pytest.raises(CompilationError, match="slot_identity: learned cannot work"):
        _compile(pack)


# --------------------------------------------------------------------------- F12: every token-spec refusal is located


@pytest.mark.parametrize(
    ("label", "normalization", "fragment"),
    [
        ("unclipped_range", {"kind": "minmax", "min": 0.0, "max": 4.0, "clip": False}, "bounded normalization kind"),
        ("one_hot", {"kind": "one_hot", "categories": 4}, "one_hot is refused on tokenized variables"),
        ("rank_scaled", {"kind": "rank_scaled"}, "rank_scaled is refused"),
    ],
)
def test_exposure_refusals_carry_code_and_the_variable_line(
    tmp_path: Path, label: str, normalization: dict[str, Any], fragment: str
) -> None:
    pack = _pack(tmp_path, token_brain=False)

    def mutate(payload: dict[str, Any]) -> None:
        next(d for d in payload["variables"]["declarations"] if d["id"] == "public_state")["normalization"] = normalization

    _edit(pack / "variables.yaml", mutate)
    message = _refusal(pack)
    variables_yaml = pack / "variables.yaml"
    assert "[TOKEN-EXPOSURE]" in message, label
    assert f"{variables_yaml}:{_line_of(variables_yaml, 'id: public_state')} - Variable 'public_state'" in message
    assert fragment in message


def test_exposed_item_variable_without_item_capacity_is_a_located_capacity_refusal(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=False)

    def mutate(payload: dict[str, Any]) -> None:
        payload["variables"]["item_profiles"] = ["food"]
        payload["variables"]["declarations"].append(
            {
                "id": "freshness",
                "scope": "item",
                "profile": "food",
                "type": "scalar",
                "lifetime": "episode",
                "semantic_type": "custom",
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "exposed_to": ["agent"],
                "bounds": None,
                "initial_value": 1.0,
                "normalization": dict(MINMAX),
            }
        )

    _edit(pack / "variables.yaml", mutate)
    message = _refusal(pack)
    variables_yaml = pack / "variables.yaml"
    assert "[TOKEN-CAPACITY]" in message
    assert f"{variables_yaml}:{_line_of(variables_yaml, 'id: freshness')} - Item-profile variable(s) food.freshness" in message
    assert re.search(r"`item` token capacity is 0", message)


def test_affordance_identity_extraction_refusal_is_located_at_the_affordance(tmp_path: Path) -> None:
    pack = _pack(tmp_path, token_brain=False)
    _twin_effects(pack)

    # A nested spawn chain is unrepresentable in the fixed-width identity. (`target: "self"` used to
    # serve here; it binds no entity in an affordance interaction and now refuses earlier, at the command.)
    def chain(payload: dict[str, Any]) -> None:
        regen = next(entry for entry in payload["effects"]["effect_definitions"] if entry["id"] == "regen")
        regen["on_spawn"] = [{"spawn_effect": "second_wind", "target": "target", "intensity": 1.0}]

    _edit(pack / "effects.yaml", chain)

    def mutate(payload: dict[str, Any]) -> None:
        sleep = next(entry for entry in payload["affordances"]["affordances"] if entry["name"] == "SLEEP")
        sleep["interactions"]["on_start"] = [{"spawn_effect": "regen", "target": "target", "intensity": 1.0}]

    affordances_yaml = pack / "levels" / LEVEL / "affordances.yaml"
    _edit(affordances_yaml, mutate)
    message = _refusal(pack)
    assert "[TOKEN-SPEC]" in message
    assert f"{affordances_yaml}:{_line_of(affordances_yaml, 'name: SLEEP')} - Affordance 'SLEEP'" in message
    assert "nested spawn_effect chain regen -> second_wind" in message
