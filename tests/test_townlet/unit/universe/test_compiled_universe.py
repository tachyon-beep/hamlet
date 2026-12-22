"""Tests for CompiledUniverse Stage 7 artifact."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import msgpack  # type: ignore[import]
import pytest
import yaml

from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
from townlet.config.resolved_launch import resolve_launch
from townlet.training.checkpoint_utils import attach_universe_metadata
from townlet.universe.compiled import COMPILED_SCHEMA_VERSION, CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import BASE_POSITION_WIDTH


@pytest.fixture(scope="module")
def compiled_payload() -> dict[str, Any]:
    compiled = UniverseCompiler().compile(Path("configs/default_curriculum"))
    return compiled.to_dict()


def _minimal_token_spec(payload: dict[str, Any]) -> dict[str, Any]:
    return payload["all_levels"]["L0_0_minimal"]["token_spec"]


def _token_type(payload: dict[str, Any], type_name: str) -> dict[str, Any]:
    return next(entry for entry in _minimal_token_spec(payload)["types"] if entry["type_name"] == type_name)


def test_compiler_returns_compiled_universe() -> None:
    compiler = UniverseCompiler()
    compiled = compiler.compile(Path("configs/default_curriculum"))

    assert isinstance(compiled, CompiledUniverse)
    # universe_name comes from experiment.yaml metadata.name
    assert compiled.metadata.universe_name == "Complete Reference Example"
    assert compiled.get_level("L0_0_minimal").token_spec.total_dims == compiled.level_summary("L0_0_minimal").observation_dim


def test_compiled_universe_is_frozen() -> None:
    compiler = UniverseCompiler()
    compiled = compiler.compile(Path("configs/default_curriculum"))

    try:
        compiled.metadata = None  # type: ignore[attr-defined]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("CompiledUniverse should be frozen")


def _visible_offers(universe: CompiledUniverse) -> list[float]:
    env, _ = start_named_action_episode(universe, level=OFFER_LEVEL, worlds=("w0",))
    obs = env._get_observations()
    return [obs[0, start].item() for kind, _, start, _ in env.token_spec.row_layout() if kind == "affordance"]


@pytest.mark.parametrize("transport", ["fresh", "cache", "messagepack", "dictionary", "clone"])
def test_nested_edits_cannot_hide_visible_targets_or_change_identity(tmp_path: Path, transport: str) -> None:
    pack = offer_pack(tmp_path, spatial=True)
    compiler = UniverseCompiler()
    original = compiler.compile(pack)
    payload = original.to_dict()
    if transport == "cache":
        compiled = compiler.compile(pack)
    elif transport == "messagepack":
        compiled = CompiledUniverse.load_from_cache(compiler.cache_artifact_path(pack, original.metadata.provenance_id))
    elif transport == "dictionary":
        compiled = CompiledUniverse.from_dict(payload)
        payload["all_levels"][OFFER_LEVEL]["level"]["active_vision"] = "partial"
    elif transport == "clone":
        compiled = original.clone()
    else:
        compiled = original

    assert _visible_offers(compiled) == [1, 1]
    before = compiled.to_dict()
    hashes = compiled.resume_family_hashes_for_level(OFFER_LEVEL)
    identity = compiled.resume_hash_for_level(OFFER_LEVEL)
    for level in (compiled.get_level(OFFER_LEVEL), compiled.all_levels[OFFER_LEVEL], next(iter(compiled.all_levels.values()))):
        for settings in (level.settings, level.authored_settings, level.family_values["level"]):
            settings.active_vision = "partial"
            settings.vision_range = 0.1
            assert _visible_offers(compiled) == [1, 1]
        level.settings.enabled_affordances.clear()
        level.family_hashes["level_hash"] = "changed"
        level.identity_keys.clear()
        level.level_commands.clear()
        level.level_expressions.clear()
    with pytest.raises(TypeError):
        del compiled.all_levels[OFFER_LEVEL]
    compiled.family_hashes.clear()
    compiled.family_values.clear()
    compiled.effect_expressions.clear()
    compiled.effect_commands.clear()
    compiled.compiled_vfs_profiles.item_profiles["other"] = {}
    compiled.to_dict()["all_levels"][OFFER_LEVEL]["level"]["enabled_affordances"].clear()
    assert compiled.to_dict() == before
    assert compiled.resume_family_hashes_for_level(OFFER_LEVEL) == hashes
    assert compiled.resume_hash_for_level(OFFER_LEVEL) == identity
    assert _visible_offers(compiled) == [1, 1]


def test_one_consumers_runtime_and_settings_cannot_change_another(tmp_path: Path) -> None:
    compiled = UniverseCompiler().compile(offer_pack(tmp_path, spatial=False))
    before = compiled.to_dict()
    worker, step = start_named_action_episode(compiled, level=OFFER_LEVEL, worlds=("w0",))
    step("INTERACT")
    assert worker.vfs_registry.get("money", reader="engine").item() == 10.0
    worker.level.settings.enabled_affordances.clear()
    worker.level.level_commands.clear()
    other, act = start_named_action_episode(compiled, level=OFFER_LEVEL, worlds=("w0",))
    assert other.vfs_registry.get("money", reader="engine").item() == 0.0
    assert set(other.level.settings.enabled_affordances) == {"Bed", "Job"}
    act("INTERACT")
    assert other.vfs_registry.get("money", reader="engine").item() == 10.0
    assert compiled.to_dict() == before


def test_publication_takes_ownership_of_constructor_inputs(tmp_path: Path) -> None:
    compiler = UniverseCompiler()
    compiled = compiler.compile(offer_pack(tmp_path, spatial=True))
    before = compiled.to_dict()
    level = compiled.get_level(OFFER_LEVEL)
    levels = {OFFER_LEVEL: level}
    declarations = compiled.family_values
    profiles = compiled.compiled_vfs_profiles
    marks = compiler.source_map
    assert marks is not None and profiles is not None and profiles.item_profiles is not None
    published = replace(compiled, _all_levels=levels, _family_values=declarations, _compiled_vfs_profiles=profiles, source_map=marks)
    levels.clear()
    level.settings.active_vision = "partial"
    level.settings.vision_range = 0.1
    declarations.clear()
    profiles.item_profiles.clear()
    profiles.item_profiles["unknown"] = {}
    marks.record("actions", tmp_path / "other.yaml", 12)
    assert published.to_dict() == before == compiled.to_dict()
    assert _visible_offers(published) == [1, 1]


def test_publication_rejects_settings_disagreeing_with_their_stamped_declaration(tmp_path: Path) -> None:
    compiled = UniverseCompiler().compile(offer_pack(tmp_path, spatial=True))
    view = compiled.get_level(OFFER_LEVEL)
    view.settings.active_vision = "partial"
    view.settings.vision_range = 0.1
    with pytest.raises(ValueError, match="active_vision"):
        replace(compiled, _all_levels={OFFER_LEVEL: view})


def test_partial_vision_source_edit_changes_observations_and_resume_identity(tmp_path: Path) -> None:
    pack = offer_pack(tmp_path, spatial=True)
    compiler = UniverseCompiler()
    global_view = compiler.compile(pack)
    source = pack / "levels" / OFFER_LEVEL / "level.yaml"
    level = yaml.safe_load(source.read_text())
    level["level"].update(active_vision="partial", vision_range=0.1)
    source.write_text(yaml.safe_dump(level))
    partial = compiler.compile(pack)
    assert _visible_offers(partial) == [0, 0]
    assert partial.get_level(OFFER_LEVEL).level_hash != global_view.get_level(OFFER_LEVEL).level_hash
    assert partial.resume_hash_for_level(OFFER_LEVEL) != global_view.resume_hash_for_level(OFFER_LEVEL)
    assert _visible_offers(global_view) == [1, 1]


def test_launch_seed_view_keeps_its_own_checked_settings_and_identity(tmp_path: Path) -> None:
    pack = offer_pack(tmp_path, spatial=True)
    authored = UniverseCompiler().compile(pack)
    assert authored.get_level(OFFER_LEVEL).run.identity.seed == 42
    override = authored.with_run_seed(OFFER_LEVEL, 41)
    override.get_level(OFFER_LEVEL).settings.enabled_affordances.clear()
    assert authored.get_level(OFFER_LEVEL).settings.enabled_affordances == ["Bed", "Job"]
    assert override.get_level(OFFER_LEVEL).settings.enabled_affordances == ["Bed", "Job"]
    assert resolve_launch(pack, level_name=None).compiled.get_level(OFFER_LEVEL).run.identity.seed == 42
    source = pack / "levels" / OFFER_LEVEL / "run.yaml"
    document = yaml.safe_load(source.read_text())
    document["run"]["identity"]["seed"] = 41
    source.write_text(yaml.safe_dump(document))
    edited = UniverseCompiler().compile(pack)
    for candidate in (override, CompiledUniverse.from_dict(override.to_dict())):
        assert candidate.get_level(OFFER_LEVEL).run.identity.seed == 41
        assert candidate.get_level(OFFER_LEVEL).run_hash == edited.get_level(OFFER_LEVEL).run_hash
        assert candidate.resume_hash_for_level(OFFER_LEVEL) == edited.resume_hash_for_level(OFFER_LEVEL)
        assert candidate.resume_hash_for_level(OFFER_LEVEL) != authored.resume_hash_for_level(OFFER_LEVEL)
        assert candidate.metadata.config_hash == authored.metadata.config_hash != edited.metadata.config_hash


def test_one_selected_level_copy_binds_all_ticks_and_checkpoint_family_stamps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import townlet.universe.compiled as artifact

    compiled = UniverseCompiler().compile(offer_pack(tmp_path, spatial=True))
    materialised = []
    profile_bindings = []
    clone = artifact._clone_level
    profile = CompiledUniverse.compiled_vfs_profiles

    def count(level):
        materialised.append(level.level_name)
        return clone(level)

    def bind(universe):
        profile_bindings.append(universe)
        return profile.__get__(universe)

    monkeypatch.setattr(artifact, "_clone_level", count)
    monkeypatch.setattr(CompiledUniverse, "compiled_vfs_profiles", property(bind))
    _, step = start_named_action_episode(compiled, level=OFFER_LEVEL, worlds=("w0",))
    materialised.clear()
    for _ in range(3):
        step("WAIT")
    assert materialised == []
    assert profile_bindings == [compiled]
    checkpoint = {}
    attach_universe_metadata(checkpoint, compiled, OFFER_LEVEL)
    assert materialised == [OFFER_LEVEL]
    assert checkpoint["level_name"] == OFFER_LEVEL


@pytest.mark.parametrize(
    "case",
    (
        "token_spec_unknown",
        "token_type_unknown",
        "slot_binding_unknown",
        "slot_binding_legacy_static_signature",
        "effect_context_unknown",
    ),
)
def test_compiled_token_artifact_rejects_unknown_and_legacy_keys(compiled_payload: dict[str, Any], case: str) -> None:
    payload = deepcopy(compiled_payload)
    token_spec = _minimal_token_spec(payload)
    token_type = _token_type(payload, "self")
    binding = token_type["slot_bindings"][0]

    if case == "token_spec_unknown":
        token_spec["unknown"] = "must refuse"
    elif case == "token_type_unknown":
        token_type["unknown"] = "must refuse"
    elif case == "slot_binding_unknown":
        binding.pop("static_signature", None)
        binding["unknown"] = "must refuse"
    elif case == "slot_binding_legacy_static_signature":
        binding["static_signature"] = None
    else:
        effect_type = _token_type(payload, "effect")
        effect_type["catalog_contexts"] = [
            {
                "context_ref": "effect:test",
                "fixed_payload": [0.0] * len(effect_type["payload_features"]),
                "unknown": "must refuse",
            }
        ]

    with pytest.raises(ValueError, match="token|Token|cache"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize(
    ("case", "value"),
    (
        ("position_rank", True),
        ("position_rank", -1),
        ("position_rank", BASE_POSITION_WIDTH + 1),
        ("position_rank", "2"),
        ("transport_version", "full-payload-legacy"),
        ("missing_transport_version", None),
    ),
)
def test_compiled_token_artifact_rejects_invalid_rank_and_transport_version(
    compiled_payload: dict[str, Any], case: str, value: object
) -> None:
    payload = deepcopy(compiled_payload)
    token_spec = _minimal_token_spec(payload)
    token_spec.setdefault("position_rank", 2)
    token_spec.setdefault("transport_version", "compact-1")

    if case == "missing_transport_version":
        token_spec.pop("transport_version", None)
    else:
        token_spec[case] = value

    with pytest.raises(ValueError, match="position_rank|transport_version"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize(
    "case",
    (
        "non_effect_context_count",
        "effect_slot_contexts",
        "non_effect_catalog_contexts",
        "malformed_width",
        "nonfinite_payload",
        "out_of_bounds_payload",
        "empty_effect_ref",
        "duplicate_effect_ref",
    ),
)
def test_compiled_token_artifact_rejects_invalid_context_tables(compiled_payload: dict[str, Any], case: str) -> None:
    payload = deepcopy(compiled_payload)
    self_type = _token_type(payload, "self")
    effect_type = _token_type(payload, "effect")
    self_width = len(self_type["payload_features"])
    effect_width = len(effect_type["payload_features"])
    self_type["slot_context_payloads"] = [[0.0] * self_width]
    self_type["catalog_contexts"] = []
    effect_type["slot_context_payloads"] = []
    effect_type["catalog_contexts"] = []

    if case == "non_effect_context_count":
        self_type["slot_context_payloads"] = []
    elif case == "effect_slot_contexts":
        effect_type["slot_context_payloads"] = [[0.0] * effect_width]
    elif case == "non_effect_catalog_contexts":
        self_type["catalog_contexts"] = [{"context_ref": "wrong", "fixed_payload": [0.0] * self_width}]
    elif case == "malformed_width":
        self_type["slot_context_payloads"] = [[0.0] * (self_width - 1)]
    elif case == "nonfinite_payload":
        self_type["slot_context_payloads"][0][0] = float("nan")
    elif case == "out_of_bounds_payload":
        self_type["slot_context_payloads"][0][0] = 1.0001
    elif case == "empty_effect_ref":
        effect_type["catalog_contexts"] = [{"context_ref": "", "fixed_payload": [0.0] * effect_width}]
    else:
        context = {"context_ref": "effect:duplicate", "fixed_payload": [0.0] * effect_width}
        effect_type["catalog_contexts"] = [context, deepcopy(context)]

    with pytest.raises(ValueError, match="context|payload|effect"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("load_mode", ("from_dict", "msgpack_cache"))
def test_schema_version_refuses_before_invalid_token_payload(compiled_payload: dict[str, Any], tmp_path: Path, load_mode: str) -> None:
    payload = deepcopy(compiled_payload)
    payload["compiled_schema_version"] = f"stale-{COMPILED_SCHEMA_VERSION}"
    _minimal_token_spec(payload).pop("types")

    with pytest.raises(ValueError, match=r"schema mismatch.*level\.yaml.*Q head.*token.*Recompile the config pack"):
        if load_mode == "from_dict":
            CompiledUniverse.from_dict(payload)
        else:
            cache_path = tmp_path / "stale.msgpack"
            cache_path.write_bytes(msgpack.packb(payload, use_bin_type=True))
            CompiledUniverse.load_from_cache(cache_path)
