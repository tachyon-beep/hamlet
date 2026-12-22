"""Compiled identity must reconcile against the captured authoring in isolation."""

import shutil
from dataclasses import replace

import msgpack
import pytest
import yaml

from tests.test_townlet.helpers.config_builder import TEST_LEVEL_NAME
from townlet.config.brain_config import BrainConfig
from townlet.identity import identity
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.stages import CompilationStage

SECONDARY = "secondary"


@pytest.fixture
def pack(config_pack_factory):
    directory = config_pack_factory()
    shutil.copytree(directory / "levels" / TEST_LEVEL_NAME, directory / "levels" / SECONDARY)
    return directory


def compile_pack(pack, *, use_cache=False):
    return UniverseCompiler().compile(pack, use_cache=use_cache)


def write_replacement(pack, *, edit):
    brain = yaml.safe_load((pack / "brain.yaml").read_text())["brain"]
    edit(brain)
    (pack / "levels" / TEST_LEVEL_NAME / "brain.yaml").write_text(yaml.safe_dump({"brain": brain}))


@pytest.mark.parametrize("replacement", ["inherited", "equal", "distinct"])
def test_declared_brain_and_stamps_survive_standalone_transport(pack, tmp_path, replacement):
    if replacement == "equal":
        write_replacement(pack, edit=lambda brain: None)
    elif replacement == "distinct":
        write_replacement(pack, edit=lambda brain: brain["encoder"].update(dropout=0.125))
    compiled = compile_pack(pack)
    level = compiled.get_level(TEST_LEVEL_NAME)
    pack_brain = BrainConfig.model_validate(yaml.safe_load((pack / "brain.yaml").read_text())["brain"])
    expected_pack_hash = identity(pack_brain)
    expected_brain_hash = identity(level.brain)
    path = tmp_path / "export.msgpack"
    compiled.save_to_cache(path)
    pack.rename(pack.with_name(pack.name + "-removed"))
    payload = compiled.to_dict()
    for observed in (compiled, compiled.clone(), CompiledUniverse.from_dict(payload), CompiledUniverse.load_from_cache(path)):
        assert observed.get_level(TEST_LEVEL_NAME).brain_hash == expected_brain_hash
        assert observed.pack_brain_hash == expected_pack_hash
        assert observed.get_level(TEST_LEVEL_NAME).brain_replaced is (replacement != "inherited")
        assert (observed.pack_brain_hash != observed.get_level(TEST_LEVEL_NAME).brain_hash) is (replacement == "distinct")
        assert observed.to_dict() == payload
        assert all(observed.get_level(name).level_name == name for name in observed.available_levels)


@pytest.mark.parametrize(
    ("field_path", "expected"),
    [
        (("all_levels", TEST_LEVEL_NAME, "brain_hash"), "brain_hash"),
        (("all_levels", SECONDARY, "brain_hash"), "brain_hash"),
        (("pack_brain_hash",), "pack_brain_hash"),
        (("all_levels", TEST_LEVEL_NAME, "learner_hash"), "learner_hash"),
        (("all_levels", SECONDARY, "learner_hash"), "learner_hash"),
        (("all_levels", TEST_LEVEL_NAME, "run_hash"), "run_hash"),
        (("all_levels", SECONDARY, "evaluation_hash"), "evaluation_hash"),
    ],
)
def test_stale_stamps_are_rejected_in_standalone_import(pack, tmp_path, field_path, expected):
    write_replacement(pack, edit=lambda brain: brain["encoder"].update(dropout=0.125))
    payload = compile_pack(pack).to_dict()
    target = payload
    for field in field_path[:-1]:
        target = target[field]
    target[field_path[-1]] = "f" * 64
    payload["experiment_dir"] = None
    with pytest.raises(ValueError, match=expected):
        CompiledUniverse.from_dict(payload)
    path = tmp_path / "stale.msgpack"
    path.write_bytes(msgpack.packb(payload, use_bin_type=True))
    with pytest.raises(ValueError, match=expected):
        CompiledUniverse.load_from_cache(path)


@pytest.mark.parametrize("stamp", ["brain_hash", "authored_brain_hash"])
def test_deleted_pack_brain_stamps_are_refused_as_stale(pack, stamp):
    """The pack-scope copies of one level's brain stamp are gone; an artifact carrying one is stale."""
    payload = compile_pack(pack).to_dict()
    assert stamp not in payload
    payload[stamp] = payload["all_levels"][TEST_LEVEL_NAME]["brain_hash"]
    with pytest.raises(ValueError, match=rf"unknown field\(s\) \['{stamp}'\]"):
        CompiledUniverse.from_dict(payload)


def test_foreign_run_aggregate_is_refused(pack):
    payload = compile_pack(pack).to_dict()
    payload["effective_run"] = {}
    with pytest.raises(ValueError, match="effective_run"):
        CompiledUniverse.from_dict(payload)


def test_modified_payload_identity_is_diagnosed(pack):
    write_replacement(
        pack,
        edit=lambda brain: brain.update(encoder=dict(type="flat_mlp", hidden=[16], activation="relu", dropout=0.0, layer_norm=False)),
    )
    compiled = compile_pack(pack)
    payload = compiled.to_dict()
    brain = payload["all_levels"][TEST_LEVEL_NAME]["brain"]
    brain["encoder"]["activation"] = "gelu"
    # A replaced level's brain_hash is recomputed from its stored declaration on load, not trusted.
    with pytest.raises(ValueError, match=rf"'all_levels\.{TEST_LEVEL_NAME}\.brain_hash' disagrees with its checked declaration"):
        CompiledUniverse.from_dict(payload)


def test_network_replacement_identity_roundtrip(pack, tmp_path):
    before = compile_pack(pack)
    write_replacement(pack, edit=lambda brain: brain["encoder"].update(dropout=0.375))
    after = compile_pack(pack)
    assert after.get_level(TEST_LEVEL_NAME).brain_hash != before.get_level(TEST_LEVEL_NAME).brain_hash
    assert after.pack_brain_hash == before.pack_brain_hash
    assert after.get_level(SECONDARY).brain_hash == before.get_level(SECONDARY).brain_hash
    path = tmp_path / "network.msgpack"
    after.save_to_cache(path)
    for observed in (after.clone(), CompiledUniverse.from_dict(after.to_dict()), CompiledUniverse.load_from_cache(path)):
        assert observed.get_level(TEST_LEVEL_NAME).brain_hash == after.get_level(TEST_LEVEL_NAME).brain_hash
        assert observed.resume_hash_for_level(TEST_LEVEL_NAME) == after.resume_hash_for_level(TEST_LEVEL_NAME)


def test_mismatched_authored_training_and_selected_brain_are_refused(pack):
    compiled = compile_pack(pack)
    payload = compiled.to_dict()
    training = payload["all_levels"][SECONDARY]["learner"]
    training["algorithm"]["gamma"] = 0.5 if training["algorithm"]["gamma"] != 0.5 else 0.75
    with pytest.raises(ValueError, match=rf"{SECONDARY}.*learner_hash"):
        CompiledUniverse.from_dict(payload)

    payload = compiled.to_dict()
    payload["all_levels"][TEST_LEVEL_NAME]["brain"]["encoder"]["dropout"] = 0.125
    brain = BrainConfig.model_validate(payload["all_levels"][TEST_LEVEL_NAME]["brain"])
    payload["all_levels"][TEST_LEVEL_NAME]["brain_hash"] = identity(brain)
    with pytest.raises(ValueError, match="inherited brain disagrees with pack_brain"):
        CompiledUniverse.from_dict(payload)


def test_replacement_rejects_pack_stamp_computed_from_selected_brain(pack):
    write_replacement(pack, edit=lambda brain: brain["encoder"].update(dropout=0.125))
    payload = compile_pack(pack).to_dict()
    level_brain_hash = payload["all_levels"][TEST_LEVEL_NAME]["brain_hash"]
    assert level_brain_hash != payload["pack_brain_hash"]
    payload["pack_brain_hash"] = level_brain_hash
    with pytest.raises(ValueError, match="pack_brain_hash"):
        CompiledUniverse.from_dict(payload)


def test_inherited_brain_is_bound_to_pack_brain(pack):
    payload = compile_pack(pack).to_dict()
    brain = payload["all_levels"][SECONDARY]["brain"]
    brain["encoder"]["dropout"] += 0.5
    with pytest.raises(ValueError, match=rf"{SECONDARY}.*inherited brain"):
        CompiledUniverse.from_dict(payload)


def test_cache_reuses_coherent_artifact_and_recompiles_stale_schema_or_stamp(pack, monkeypatch):
    original = compile_pack(pack, use_cache=True)
    path = UniverseCompiler().cache_artifact_path(pack, original.metadata.provenance_id)

    stages = []
    with monkeypatch.context() as patch:
        patch.setattr(UniverseCompiler, "_log_stage", lambda self, stage: stages.append(stage))
        assert compile_pack(pack, use_cache=True).to_dict() == original.to_dict()
    assert stages == [CompilationStage.PREFLIGHT]
    for field, value, expected in (
        ("compiled_schema_version", "1.48", "schema mismatch"),
        ("pack_brain_hash", "f" * 64, "pack_brain_hash"),
    ):
        payload = original.to_dict()
        payload[field] = value
        path.write_bytes(msgpack.packb(payload, use_bin_type=True))
        with pytest.raises(ValueError, match=expected):
            CompiledUniverse.load_from_cache(path)
        fresh = compile_pack(pack, use_cache=True)
        assert fresh.pack_brain_hash == original.pack_brain_hash
        assert CompiledUniverse.load_from_cache(path).to_dict() == fresh.to_dict()


def test_token_identity_remains_checked_during_brain_and_training_reconciliation(pack):
    payload = compile_pack(pack).to_dict()
    payload["all_levels"][SECONDARY]["token_type_schema_hash"] = "f" * 64
    with pytest.raises(ValueError, match="token_type_schema_hash"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize(("name", "other"), [(TEST_LEVEL_NAME, SECONDARY), (SECONDARY, TEST_LEVEL_NAME)])
@pytest.mark.parametrize("transport", ["dictionary", "messagepack"])
def test_embedded_level_name_matches_lookup_key_on_import(pack, tmp_path, name, other, transport):
    write_replacement(pack, edit=lambda brain: None)
    payload = compile_pack(pack).to_dict()
    payload["all_levels"][name]["level_name"] = other
    with pytest.raises(ValueError, match="level_name disagrees with all_levels key"):
        if transport == "dictionary":
            CompiledUniverse.from_dict(payload)
        else:
            path = tmp_path / "wrong-level.msgpack"
            path.write_bytes(msgpack.packb(payload, use_bin_type=True))
            CompiledUniverse.load_from_cache(path)


@pytest.mark.parametrize(("name", "other"), [(TEST_LEVEL_NAME, SECONDARY), (SECONDARY, TEST_LEVEL_NAME)])
@pytest.mark.parametrize("operation", ["clone", "to_dict", "save_to_cache"])
def test_embedded_level_name_matches_lookup_key_before_copy_or_export(pack, tmp_path, name, other, operation):
    compiled = compile_pack(pack)
    # Deliberately corrupt internal state to test the last export guard.
    compiled._all_levels[name] = replace(compiled.get_level(name), level_name=other)
    args = (tmp_path / "wrong-level.msgpack",) if operation == "save_to_cache" else ()
    with pytest.raises(ValueError, match="level_name disagrees with all_levels key"):
        getattr(compiled, operation)(*args)


@pytest.mark.parametrize("transport", ["dict", "msgpack"])
@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("nan", "finite"),
        ("positive_infinity", "finite"),
        ("negative_infinity", "finite"),
        ("unknown_field", "unresolved_claim"),
        ("missing_behaviour", "behaviour"),
    ],
)
def test_standalone_run_requires_typed_validation_and_complete_payload(pack, tmp_path, transport, mutation, expected):
    payload = compile_pack(pack).to_dict()
    run = payload["all_levels"][TEST_LEVEL_NAME]["learner"]
    match mutation:
        case "nan" | "positive_infinity" | "negative_infinity":
            nonfinite = {"nan": float("nan"), "positive_infinity": float("inf"), "negative_infinity": -float("inf")}
            run["behaviour"]["start"] = nonfinite[mutation]
        case "unknown_field":
            run["unresolved_claim"] = True
        case "missing_behaviour":
            del run["behaviour"]
    if transport == "msgpack":
        path = tmp_path / "mutated-learner.msgpack"
        path.write_bytes(msgpack.packb(payload, use_bin_type=True))
        with pytest.raises(ValueError, match=expected):
            CompiledUniverse.load_from_cache(path)
    else:
        with pytest.raises(ValueError, match=expected):
            CompiledUniverse.from_dict(payload)
