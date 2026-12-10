"""Real authored compilation keeps the selected meter roster in its own products."""

import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path

import msgpack
import pytest
import yaml

from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.config.run_config import RunConfig
from townlet.universe.compiled import COMPILED_SCHEMA_VERSION, CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def pack(tmp_path):
    destination = tmp_path / "authored-pack"
    shutil.copytree(ROOT / "configs/test/token_set_smoke", destination, ignore=shutil.ignore_patterns(".compiled"))
    return destination


def edit(path, update):
    payload = yaml.safe_load(path.read_text())
    update(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def compile_pack(pack, *, level="L0_test", cache=False):
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=cache)


def roster(compiled):
    return tuple(meter.name for meter in compiled.get_level(compiled.metadata.primary_level).meter_declarations)


def reverse_meter_declarations(pack):
    """Reverse the meters' order in the variables declaration, leaving every other variable in place."""

    def update(payload):
        declarations = payload["variables"]["declarations"]
        slots = [index for index, declaration in enumerate(declarations) if declaration["bounds"] is not None]
        meters = [declarations[index] for index in slots]
        for index, meter in zip(slots, reversed(meters), strict=True):
            declarations[index] = meter

    edit(pack / "variables.yaml", update)


def test_the_roster_is_the_variable_declaration_order_whatever_order_bars_lists(pack):
    declared = tuple(
        variable["id"]
        for variable in yaml.safe_load((pack / "variables.yaml").read_text())["variables"]["declarations"]
        if variable["bounds"] is not None
    )
    edit(pack / "levels/L1_attention/bars.yaml", lambda p: p["bars"]["meters"].reverse())
    first = compile_pack(pack)
    selected = compile_pack(pack, level="L1_attention")
    assert roster(first) == roster(selected) == declared
    assert selected.metadata.primary_level == "L1_attention"
    assert tuple(m.name for m in selected.get_level("L1_attention").meter_metadata.meters) == declared
    assert selected.metadata.meter_names == declared
    reverse_meter_declarations(pack)
    assert roster(compile_pack(pack, level="L1_attention")) == tuple(reversed(declared))


def test_arbitrary_authored_names_are_not_replaced_by_global_defaults(pack):
    replacements = {"energy": "reserve_alpha", "health": "thermal_budget"}
    for path in pack.rglob("*.yaml"):
        text = path.read_text()
        for before, after in replacements.items():
            text = text.replace(before, after)
        path.write_text(text)
    compiled = compile_pack(pack)
    expected = roster(compiled)
    assert expected[:2] == ("reserve_alpha", "thermal_budget")
    assert tuple(m.name for m in compiled.get_level("L0_test").meter_declarations) == expected


def test_current_native_dict_json_msgpack_clone_and_cache_roundtrip(pack, tmp_path):
    compiled = compile_pack(pack, cache=True)
    original = compiled.to_dict()
    assert original["compiled_schema_version"] == COMPILED_SCHEMA_VERSION
    run = compiled.get_level("L0_test").run
    assert RunConfig.model_validate(json.loads(run.model_dump_json())) == run
    path = tmp_path / "current.msgpack"
    compiled.save_to_cache(path)
    before = path.read_bytes()
    variants = (
        CompiledUniverse.from_dict(original),
        CompiledUniverse.load_from_cache(path),
        compiled.clone(),
        compile_pack(pack, cache=True),
    )
    for other in variants:
        assert other.to_dict() == original
        assert roster(other) == roster(compiled)
        assert other.get_level("L0_test").run == run
        assert other.brain_hash == compiled.brain_hash
        assert other.pack_brain_hash == compiled.pack_brain_hash
    assert path.read_bytes() == before
    exported = variants[0].to_dict()
    exported["all_levels"]["L0_test"]["run"]["identity"]["seed"] = 100
    assert compiled.to_dict() == original


@pytest.mark.parametrize("operation", ["clone", "to_dict", "save_to_cache"])
def test_foreign_run_declaration_refuses_before_clone_or_export(pack, tmp_path, operation):
    compiled = compile_pack(pack)
    selected = compiled.get_level("L0_test")
    run_payload = selected.run.model_dump()
    run_payload["identity"]["seed"] += 1
    foreign = RunConfig.model_validate(run_payload)
    selected.family_values["run"] = foreign
    target = tmp_path / "must-remain-unchanged.msgpack"
    target.write_bytes(b"original sentinel")
    with pytest.raises(ValueError, match="run_hash"):
        if operation == "clone":
            compiled.clone()
        elif operation == "to_dict":
            compiled.to_dict()
        else:
            compiled.save_to_cache(target)
    assert selected.run == foreign
    assert target.read_bytes() == b"original sentinel"


@pytest.mark.parametrize("surface", ["bars", "declarations", "meter_metadata", "summary"])
def test_selected_roster_products_must_agree(pack, surface):
    compiled = compile_pack(pack)
    original = compiled.to_dict()
    payload = deepcopy(original)
    level = payload["all_levels"]["L0_test"]
    if surface == "bars":
        level["bars"]["meters"].reverse()
    elif surface == "declarations":
        level["meter_declarations"].reverse()
    elif surface == "meter_metadata":
        level["meter_metadata"]["meters"].reverse()
    else:
        payload["metadata"]["meter_names"] = list(reversed(payload["metadata"]["meter_names"]))
    with pytest.raises(ValueError):
        CompiledUniverse.from_dict(payload)
    assert compiled.to_dict() == original


@pytest.mark.parametrize("change", ["obsolete_view", "missing_run", "hash", "seed"])
def test_current_run_payload_tampering_refuses(pack, change):
    compiled = compile_pack(pack)
    original = compiled.to_dict()
    payload = deepcopy(original)
    level = payload["all_levels"]["L0_test"]
    if change == "obsolete_view":
        payload["effective_run"] = {}
    elif change == "missing_run":
        level.pop("run")
    elif change == "hash":
        level["run_hash"] = "0" * 64
    else:
        level["run"]["identity"]["seed"] += 1
    with pytest.raises(ValueError):
        CompiledUniverse.from_dict(payload)
    assert compiled.to_dict() == original


@pytest.mark.parametrize("version", ["1.40", "1.41", "1.39", "future", None])
def test_old_unknown_and_missing_native_version_refuse_read_only(pack, tmp_path, version):
    payload = compile_pack(pack).to_dict()
    if version is None:
        payload.pop("compiled_schema_version")
    else:
        payload["compiled_schema_version"] = version
    path = tmp_path / "obsolete.msgpack"
    path.write_bytes(msgpack.packb(payload, use_bin_type=True))
    before = path.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    with pytest.raises(ValueError, match="schema mismatch|missing required field"):
        CompiledUniverse.from_dict(payload)
    with pytest.raises(ValueError, match="schema mismatch|missing required field"):
        CompiledUniverse.load_from_cache(path)
    assert path.read_bytes() == before
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("cache_state", ["old", "corrupt"])
def test_authored_compile_preserves_cache_recovery(pack, cache_state):
    compiler = UniverseCompiler()
    first = compiler.compile(pack, primary_level="L0_test", use_cache=True)
    path = pack / ".compiled/universe-L0_test.msgpack"
    if cache_state == "old":
        payload = first.to_dict()
        payload["compiled_schema_version"] = "1.40"
        path.write_bytes(msgpack.packb(payload, use_bin_type=True))
    else:
        path.write_bytes(b"not a MessagePack compiled universe")
    rebuilt = compiler.compile(pack, primary_level="L0_test", use_cache=True)
    assert rebuilt.to_dict()["compiled_schema_version"] == COMPILED_SCHEMA_VERSION
    assert roster(rebuilt) == roster(first)
    assert CompiledUniverse.load_from_cache(path).get_level("L0_test").run_hash == first.get_level("L0_test").run_hash


def test_authored_roster_edit_moves_cache_fingerprint_not_run_policy(pack):
    first = compile_pack(pack, cache=True)
    reverse_meter_declarations(pack)
    second = compile_pack(pack, cache=True)
    assert roster(second) == tuple(reversed(roster(first)))
    assert first.get_level("L0_test").learner_hash == second.get_level("L0_test").learner_hash
    assert first.metadata.config_hash != second.metadata.config_hash
    assert first.metadata.provenance_id != second.metadata.provenance_id


def test_fresh_current_recurrent_authoring_replaces_obsolete_runtime_success_claim(pack, tmp_path):
    brain = yaml.safe_load((ROOT / "configs/test/bac_remediation/recurrent/brain.yaml").read_text())["brain"]
    edit(pack / "brain.yaml", lambda p: p["brain"].update(brain))
    edit(
        pack / "levels/L0_test/learner.yaml",
        lambda p: with_sequences(
            p["learner"], length=8, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean"
        ),
    )
    compiled = compile_pack(pack)
    assert compiled.get_level("L0_test").brain.memory.type == "lstm"
    path = tmp_path / "current-recurrent.msgpack"
    compiled.save_to_cache(path)
    restored = CompiledUniverse.load_from_cache(path)
    assert restored.get_level("L0_test").brain.memory.type == "lstm"
    assert restored.get_level("L0_test").learner_hash == compiled.get_level("L0_test").learner_hash
