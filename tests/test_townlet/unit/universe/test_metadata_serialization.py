"""Round-trip serialization tests for compiler metadata DTOs."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, is_dataclass
from pathlib import Path

import msgpack  # type: ignore[import]
import pytest

from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto import (
    ActionMetadata,
    ActionSpaceMetadata,
    AffordanceInfo,
    AffordanceMetadata,
    MeterInfo,
    MeterMetadata,
    UniverseMetadata,
)


def _to_plain(obj):
    if is_dataclass(obj):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_plain(v) for v in obj]
    return obj


def test_universe_metadata_round_trip() -> None:
    """UniverseMetadata and related DTOs should survive JSON round-trip."""
    config_dir = Path("configs/test/model_config")
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, primary_level="L0_test", use_cache=False)

    metadata = compiled.metadata
    level = compiled.get_level(compiled.metadata.primary_level)
    action_meta = level.action_metadata
    meter_meta = level.meter_metadata
    affordance_meta = level.affordance_metadata

    def _round_trip(dataclass_obj, factory):
        payload = json.loads(json.dumps(_to_plain(dataclass_obj)))
        return factory(payload)

    def _meta_factory(payload: dict) -> UniverseMetadata:
        payload["meter_names"] = tuple(payload["meter_names"])
        payload["meter_name_to_index"] = payload["meter_name_to_index"]
        payload["affordance_ids"] = tuple(payload["affordance_ids"])
        payload["affordance_id_to_index"] = payload["affordance_id_to_index"]
        return UniverseMetadata(**payload)

    def _action_meta_factory(payload: dict) -> ActionSpaceMetadata:
        actions = tuple(ActionMetadata(**action) for action in payload["actions"])
        labels_raw = payload.get("labels", {})
        labels = {int(k): v for k, v in labels_raw.items()}
        return ActionSpaceMetadata(
            total_actions=payload["total_actions"],
            actions=actions,
            labels=labels,
            label_description=payload.get("label_description"),
            label_domain=payload.get("label_domain"),
        )

    def _meter_meta_factory(payload: dict) -> MeterMetadata:
        meters = tuple(MeterInfo(**meter) for meter in payload["meters"])
        return MeterMetadata(meters=meters)

    def _affordance_meta_factory(payload: dict) -> AffordanceMetadata:
        affordances = tuple(AffordanceInfo(**aff) for aff in payload["affordances"])
        return AffordanceMetadata(affordances=affordances)

    reconstructed_metadata = _round_trip(metadata, _meta_factory)
    reconstructed_action_meta = _round_trip(action_meta, _action_meta_factory)
    reconstructed_meter_meta = _round_trip(meter_meta, _meter_meta_factory)
    reconstructed_affordance_meta = _round_trip(affordance_meta, _affordance_meta_factory)

    assert reconstructed_metadata == metadata
    assert reconstructed_action_meta == action_meta
    assert reconstructed_meter_meta == meter_meta
    assert reconstructed_affordance_meta == affordance_meta


def test_compiled_universe_msgpack_round_trip(tmp_path: Path) -> None:
    compiler = UniverseCompiler()
    compiled = compiler.compile(Path("configs/test/model_config"), primary_level="L0_test")

    artifact_path = tmp_path / "compiled.msgpack"
    compiled.save_to_cache(artifact_path)
    reconstructed = CompiledUniverse.load_from_cache(artifact_path)
    compiled_level = compiled.get_level(compiled.metadata.primary_level)
    reconstructed_level = reconstructed.get_level(reconstructed.metadata.primary_level)

    assert reconstructed.metadata == compiled.metadata
    # The TokenSpec is the artifact's observation product since the unit-3 cut, and it
    # must survive the msgpack round trip identically — hashes and slot bindings both.
    assert reconstructed_level.token_spec == compiled_level.token_spec
    assert reconstructed_level.token_type_schema_hash == compiled_level.token_type_schema_hash
    assert reconstructed_level.layout_hash == compiled_level.layout_hash
    assert reconstructed_level.observation_schema_hash == compiled_level.observation_schema_hash
    assert reconstructed_level.action_metadata == compiled_level.action_metadata
    assert reconstructed_level.meter_metadata == compiled_level.meter_metadata
    assert reconstructed_level.affordance_metadata == compiled_level.affordance_metadata
    with pytest.raises(FrozenInstanceError):
        reconstructed.metadata = None  # type: ignore[attr-defined]


def test_compiled_universe_schema_version_guard(tmp_path: Path) -> None:
    compiler = UniverseCompiler()
    compiled = compiler.compile(Path("configs/test/model_config"), primary_level="L0_test", use_cache=False)
    artifact_path = tmp_path / "compiled.msgpack"
    compiled.save_to_cache(artifact_path)

    # Fresh artifact should load normally
    loaded = CompiledUniverse.load_from_cache(artifact_path)
    assert loaded.metadata == compiled.metadata

    # Tamper with schema version to simulate stale cache
    payload = msgpack.unpackb(artifact_path.read_bytes(), raw=False, strict_map_key=False)
    payload["compiled_schema_version"] = "0.0-test"
    tampered_path = tmp_path / "tampered.msgpack"
    tampered_path.write_bytes(msgpack.packb(payload, use_bin_type=True))

    with pytest.raises(ValueError, match="schema mismatch"):
        CompiledUniverse.load_from_cache(tampered_path)


def test_compiled_universe_requires_schema_version(tmp_path: Path) -> None:
    compiler = UniverseCompiler()
    compiled = compiler.compile(Path("configs/test/model_config"), primary_level="L0_test", use_cache=False)
    payload = compiled.to_dict()
    payload.pop("compiled_schema_version")
    missing_version_path = tmp_path / "missing-schema-version.msgpack"
    missing_version_path.write_bytes(msgpack.packb(payload, use_bin_type=True))

    with pytest.raises(ValueError, match="missing required field 'compiled_schema_version'"):
        CompiledUniverse.load_from_cache(missing_version_path)
