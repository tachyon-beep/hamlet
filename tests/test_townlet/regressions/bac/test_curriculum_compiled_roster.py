"""Real authored compilation binds the current curriculum view to selected bars."""

import hashlib
import json
import shutil
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import msgpack
import pytest
import torch
import yaml

from townlet.config.effective_run import EffectiveRunConfig, resolve_effective_run
from townlet.curriculum.factory import build_curriculum
from townlet.training.episode import EpisodeCompletion, LaneOutcome
from townlet.universe.compiled import CompiledUniverse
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


def assert_exact_tree(actual, expected):
    """Compare every native-state leaf without invoking tensor truth conversion."""
    assert type(actual) is type(expected)
    if isinstance(actual, torch.Tensor):
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device
        assert actual.layout == expected.layout
        assert actual.shape == expected.shape
        assert torch.equal(actual, expected)
    elif isinstance(actual, Mapping):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_exact_tree(actual[key], expected[key])
    elif isinstance(actual, list | tuple):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            assert_exact_tree(actual_item, expected_item)
    else:
        assert actual == expected


def compile_pack(pack, *, level="L0_test", cache=False):
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=cache)


def roster(compiled):
    return tuple(meter.name for meter in compiled.get_level(compiled.metadata.primary_level).bars.meters)


def resolve_for(compiled, *, names, training=None):
    run = compiled.effective_run
    return resolve_effective_run(
        run.base_brain,
        run.training if training is None else training,
        primary_level=run.primary_level,
        origins=run.origins,
        drive_intrinsic=compiled.get_level(run.primary_level).drive.intrinsic,
        declared_meter_names=names,
    )


def manager_for(compiled):
    run = compiled.effective_run
    assert run.options.curriculum is not None
    manager = build_curriculum(
        run.training,
        curriculum_options=run.options.curriculum,
        static_policy=run.static_policy,
        device=torch.device("cpu"),
    )
    manager.initialize_population(run.training.population.size)
    return manager


def test_actual_selected_level_roster_reaches_current_factory(pack):
    environment = yaml.safe_load((pack / "environment.yaml").read_text())
    metadata_order = tuple(meter["name"] for meter in environment["environment"]["meters"])
    edit(pack / "levels/L1_attention/bars.yaml", lambda p: p["bars"]["meters"].reverse())
    first = compile_pack(pack)
    selected = compile_pack(pack, level="L1_attention")
    expected = roster(selected)
    assert expected == tuple(reversed(roster(first)))
    assert selected.metadata.primary_level == "L1_attention"
    assert selected.effective_run.primary_level == "L1_attention"
    assert selected.effective_run.static_policy.active_meters == expected
    assert tuple(m.name for m in selected.get_level("L1_attention").meter_declarations) == expected
    assert tuple(m.name for m in selected.get_level("L1_attention").meter_metadata.meters) == metadata_order
    assert selected.metadata.meter_names == metadata_order
    assert selected.effective_run.options.curriculum.commit_mode == "completion"
    assert selected.effective_run.options.curriculum.difficulty_mode == "stage_band"
    manager = manager_for(selected)
    decisions = manager.get_batch_decisions(None, [f"lane-{i}" for i in range(selected.effective_run.training.population.size)])
    assert all(decision.difficulty_level == 0.5 for decision in decisions)
    assert all(decision.reward_mode == "shaped" for decision in decisions)
    assert all(decision.depletion_multiplier == 1.0 for decision in decisions)
    assert all(decision.active_meters == list(expected) for decision in decisions)
    decisions[0].active_meters.clear()
    assert manager.get_batch_decisions(None, [f"lane-{i}" for i in range(len(decisions))])[0].active_meters == list(expected)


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
    assert compiled.effective_run.static_policy.active_meters == expected
    manager = manager_for(compiled)
    ids = [f"lane-{i}" for i in range(compiled.effective_run.training.population.size)]
    assert manager.get_batch_decisions(None, ids)[0].active_meters == list(expected)


def test_current_native_dict_json_msgpack_clone_and_cache_roundtrip(pack, tmp_path):
    compiled = compile_pack(pack, cache=True)
    original = compiled.to_dict()
    assert original["compiled_schema_version"] == "1.42"
    run = compiled.effective_run
    assert run.static_policy.active_meters == roster(compiled)
    portable = json.loads(json.dumps(run.to_dict()))
    assert isinstance(portable["static_policy"]["active_meters"], list)
    assert EffectiveRunConfig.from_dict(portable).static_policy.active_meters == roster(compiled)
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
        assert other.effective_run.static_policy.active_meters == roster(other)
        assert other.execution_hash == compiled.execution_hash
        assert other.authored_identity == compiled.authored_identity
        assert other.brain_hash == compiled.brain_hash
        assert other.pack_brain_hash == compiled.pack_brain_hash
        assert other.effective_run.origins == run.origins
    assert path.read_bytes() == before
    exported = variants[0].to_dict()
    exported["effective_run"]["static_policy"]["active_meters"] = ["foreign"]
    assert compiled.to_dict() == original


@pytest.mark.parametrize("strategy", ["static", "adversarial"])
def test_self_consistent_foreign_roster_refuses_expected_world_restore(pack, strategy):
    edit(pack / "levels/L0_test/training.yaml", lambda p: p["training"]["curriculum"].update(strategy=strategy))
    compiled = compile_pack(pack)
    original = compiled.to_dict()
    names = tuple(reversed(roster(compiled)))
    foreign = resolve_for(compiled, names=names)
    assert EffectiveRunConfig.from_dict(foreign.to_dict()).to_dict() == foreign.to_dict()
    assert (foreign.execution_hash != compiled.execution_hash) == (strategy == "static")
    payload = deepcopy(original)
    payload["effective_run"] = foreign.to_dict()
    with pytest.raises(ValueError, match="effective_run|roster|meter"):
        CompiledUniverse.from_dict(payload)
    assert compiled.to_dict() == original


@pytest.mark.parametrize("operation", ["clone", "to_dict", "save_to_cache"])
def test_foreign_effective_view_refuses_before_clone_or_export(pack, tmp_path, operation):
    compiled = compile_pack(pack)
    foreign = resolve_for(compiled, names=("foreign_meter",))
    object.__setattr__(compiled, "effective_run", foreign)
    before = foreign.to_dict()
    target = tmp_path / "must-remain-unchanged.msgpack"
    target.write_bytes(b"original sentinel")
    with pytest.raises(ValueError, match="effective_run|roster|meter"):
        if operation == "clone":
            compiled.clone()
        elif operation == "to_dict":
            compiled.to_dict()
        else:
            compiled.save_to_cache(target)
    assert compiled.effective_run.to_dict() == before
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


@pytest.mark.parametrize("change", ["missing_policy", "missing_view", "hash", "role", "duplicate", "blank", "nonstring"])
def test_current_effective_payload_tampering_refuses(pack, change):
    compiled = compile_pack(pack)
    original = compiled.to_dict()
    payload = deepcopy(original)
    run = payload["effective_run"]
    if change == "missing_policy":
        run.pop("static_policy")
    elif change == "missing_view":
        payload.pop("effective_run")
    elif change == "hash":
        run["execution_hash"] = "0" * 64
    elif change == "role":
        run["field_roles"]["static_policy.active_meters"]["status"] = "active"
    else:
        names = {"duplicate": ["repeated", "repeated"], "blank": [" "], "nonstring": [3]}
        run["static_policy"]["active_meters"] = names[change]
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
        payload.pop("effective_run")
        path.write_bytes(msgpack.packb(payload, use_bin_type=True))
    else:
        path.write_bytes(b"not a MessagePack compiled universe")
    rebuilt = compiler.compile(pack, primary_level="L0_test", use_cache=True)
    assert rebuilt.to_dict()["compiled_schema_version"] == "1.42"
    assert rebuilt.effective_run.static_policy.active_meters == roster(rebuilt)
    assert CompiledUniverse.load_from_cache(path).execution_hash == first.execution_hash


def test_authored_roster_edit_moves_static_identity_and_cache_fingerprint(pack):
    first = compile_pack(pack, cache=True)
    edit(pack / "levels/L0_test/bars.yaml", lambda p: p["bars"]["meters"].reverse())
    second = compile_pack(pack, cache=True)
    assert second.effective_run.static_policy.active_meters == tuple(reversed(roster(first)))
    assert first.execution_hash != second.execution_hash
    assert first.metadata.config_hash != second.metadata.config_hash
    assert first.metadata.provenance_id != second.metadata.provenance_id
    assert first.effective_run.field_roles["static_policy.active_meters"].status == "unqualified"
    assert second.effective_run.field_roles["static_policy.reward_mode"].status == "unqualified"


def test_fresh_current_recurrent_authoring_replaces_obsolete_runtime_success_claim(pack, tmp_path):
    architecture = yaml.safe_load((ROOT / "configs/test/bac_remediation/recurrent/brain.yaml").read_text())["architecture"]
    edit(pack / "brain.yaml", lambda p: p.update(architecture=architecture))
    compiled = compile_pack(pack)
    assert compiled.effective_run.effective_brain.architecture.type == "recurrent"
    path = tmp_path / "current-recurrent.msgpack"
    compiled.save_to_cache(path)
    restored = CompiledUniverse.load_from_cache(path)
    assert restored.effective_run.effective_brain.architecture.type == "recurrent"
    assert restored.execution_hash == compiled.execution_hash
    assert restored.get_level("L0_test").training_hash == compiled.get_level("L0_test").training_hash


def completion(compiled, *, sequence):
    return LaneOutcome(
        outcome=EpisodeCompletion(
            agent_idx=0,
            reason="cap",
            survival_time=10,
            final_observation=torch.zeros(2),
            final_meters=torch.ones(len(roster(compiled))),
        ),
        batch_episode=sequence,
        planned_horizon=10,
        reward_total=0.0,
        reward_extrinsic=0.0,
        reward_intrinsic=0.0,
        reward_shaping=0.0,
        policy_entropy=0.0,
        world_id="authored-compile-test-world",
        world_episode_seq=sequence,
    )


@pytest.mark.parametrize("mode,rate,expected", [("stage_band", 0.01, 0.25), ("rate_limited", 0.01, 0.1), ("rate_limited", 0.1, 0.25)])
def test_authored_compiled_modes_rates_and_owned_native_future(pack, mode, rate, expected):
    def author(payload):
        training = payload["training"]
        training["curriculum"]["strategy"] = "adversarial"
        training["curriculum"]["adversarial"].update(
            adaptation_rate=rate,
            min_difficulty=0.0,
            max_difficulty=1.0,
            min_steps_at_stage=1,
            survival_advance_threshold=0.8,
            survival_retreat_threshold=0.2,
            entropy_gate=0.5,
        )
        training["bac_options"] = {"curriculum": {"commit_mode": "completion", "difficulty_mode": mode}}

    edit(pack / "levels/L0_test/training.yaml", author)
    compiled = compile_pack(pack)
    assert compiled.effective_run.options.curriculum.difficulty_mode == mode
    assert compiled.effective_run.training.curriculum.adversarial.adaptation_rate == rate
    manager = manager_for(compiled)
    ids = [f"lane-{i}" for i in range(compiled.effective_run.training.population.size)]
    outcome = completion(compiled, sequence=0)
    manager.commit_episode_outcomes([outcome])
    assert manager.get_batch_decisions(None, ids)[0].difficulty_level == pytest.approx(expected)
    state = manager.checkpoint_state()
    assert set(state) == {"version", "strategy", "completion"}
    assert state["version"] == 3
    manager.commit_episode_outcomes([outcome])
    assert_exact_tree(manager.checkpoint_state(), state)
    restored = manager_for(CompiledUniverse.from_dict(compiled.to_dict()))
    restored.validate_checkpoint_state(state)
    restored.load_state(state)
    owned = deepcopy(state)
    state.clear()
    assert_exact_tree(restored.checkpoint_state(), owned)
    future = completion(compiled, sequence=1)
    manager.commit_episode_outcomes([future])
    prepared = restored.prepare_episode_outcomes([future])
    restored.commit_prepared_episode_outcomes(prepared)
    assert_exact_tree(restored.checkpoint_state(), manager.checkpoint_state())
    assert restored.get_batch_decisions(None, ids) == manager.get_batch_decisions(None, ids)
