"""Identity follows its owning declaration rather than a duplicate run aggregate."""

import shutil
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from townlet.identity import identity
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def pack(tmp_path):
    destination = tmp_path / "pack"
    shutil.copytree(
        ROOT / "configs/test/token_set_smoke",
        destination,
        ignore=shutil.ignore_patterns(".compiled"),
    )
    return destination


def edit(path, update):
    payload = yaml.safe_load(path.read_text())
    update(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def compile_pack(pack, *, cache=False):
    return UniverseCompiler().compile(pack, use_cache=cache)


def test_preset_edit_refuses_an_unselected_slot_fields(pack):
    compile_pack(pack)
    edit(pack / "brain.yaml", lambda p: p["brain"]["memory"].update(hidden_size=17))
    with pytest.raises(CompilationError, match=r"memory\.hidden_size"):
        compile_pack(pack)


def test_learner_parameters_have_no_brain_shadow(pack):
    before = compile_pack(pack)
    path = pack / "levels/L0_test/learner.yaml"

    def overrides(p):
        learner = p["learner"]
        learner["algorithm"].update(gamma=0.73, target_sync_updates=13, double=True)
        learner["optimizer"]["learning_rate"] = 0.0007
        learner["replay"]["capacity"] = 2048

    edit(path, overrides)
    universe = compile_pack(pack)
    level = universe.get_level("L0_test")
    assert level.brain_hash == identity(level.brain) == before.get_level("L0_test").brain_hash
    assert universe.resume_hash_for_level("L0_test") != before.resume_hash_for_level("L0_test")
    assert set(level.brain.model_dump()) == {"description", "reward", "encoder", "memory", "head"}
    assert level.brain.reward == level.reward_program.reward_id
    assert level.learner.algorithm.gamma == 0.73
    assert level.learner.algorithm.target_sync_updates == 13
    assert level.learner.algorithm.double is True
    assert level.learner.optimizer.learning_rate == 0.0007
    assert level.learner.replay.capacity == 2048


def test_split_declaration_cache_roundtrip(pack, tmp_path):
    first = compile_pack(pack, cache=True)
    path = tmp_path / "new.msgpack"
    first.save_to_cache(path)
    before = first.to_dict()
    assert "effective_run" not in before
    for other in (
        CompiledUniverse.from_dict(before),
        CompiledUniverse.load_from_cache(path),
        compile_pack(pack, cache=True),
        first.clone(),
    ):
        assert other.to_dict() == before
        assert other.resume_hash_for_level("L0_test") == first.resume_hash_for_level("L0_test")
        assert other.get_level("L0_test").brain_hash == first.get_level("L0_test").brain_hash
    for family, field, replacement in (
        ("learner", "learner_hash", "0" * 64),
        ("run", "run_hash", "0" * 64),
        ("evaluation", "evaluation_hash", "0" * 64),
        ("brain:undeclared", "brain", {**before["all_levels"]["L0_test"]["brain"], "undeclared": True}),
    ):
        corrupted = deepcopy(before)
        corrupted["all_levels"]["L0_test"][field] = replacement
        with pytest.raises(ValueError, match=family):
            CompiledUniverse.from_dict(corrupted)
        assert first.to_dict() == before
    exported = first.to_dict()
    exported["all_levels"]["L0_test"]["brain"]["description"] = "changed outside the artifact"
    assert first.to_dict() == before


def test_unselected_intrinsic_fields_refuse_at_compile(pack):
    edit(
        pack / "levels/L0_test/learner.yaml",
        lambda p: p["learner"].update(
            intrinsic={
                "strategy": "none",
                "rnd_config": {
                    "feature_dim": 128,
                    "learning_rate": 0.25,
                    "predictor_batch_size": 32,
                },
            }
        ),
    )
    with pytest.raises(CompilationError, match="rnd_config"):
        compile_pack(pack)


def test_curiosity_predictor_batch_and_training_replay_batch_have_distinct_homes(pack):
    edit(
        pack / "levels/L0_test/learner.yaml",
        lambda p: p["learner"].update(
            intrinsic={
                "strategy": "rnd",
                "scope": "shared",
                "base_weight": 0.1,
                "weight": "1.0",
                "initial_weight": 0.5,
                "rnd_config": {
                    "feature_dim": 128,
                    "learning_rate": 0.0001,
                    "predictor_batch_size": 8,
                },
            }
        ),
    )
    universe = compile_pack(pack, cache=True)
    original = universe.exploration_policy_for_level("L0_test")
    assert universe.get_level("L0_test").learner.replay.batch_size == 32
    assert original.predictor_batch_size == 8
    assert original.max_pending_rows == max(2 * universe.get_level("L0_test").run.identity.worlds, 8)
    assert compile_pack(pack, cache=True).resume_hash_for_level("L0_test") == universe.resume_hash_for_level("L0_test")
    edit(pack / "levels/L0_test/learner.yaml", lambda p: p["learner"]["replay"].update(batch_size=16))
    changed = compile_pack(pack)
    policy = changed.exploration_policy_for_level("L0_test")
    assert changed.get_level("L0_test").learner.replay.batch_size == 16 and policy.predictor_batch_size == 8
    assert policy.policy_identity == original.policy_identity
    assert changed.resume_hash_for_level("L0_test") != universe.resume_hash_for_level("L0_test")


def test_evaluation_changes_recorded_identity_only(pack):
    before = compile_pack(pack)
    edit(pack / "levels/L0_test/evaluation.yaml", lambda p: p["evaluation"].update(seed=9876))
    after = compile_pack(pack)
    assert after.get_level("L0_test").evaluation.seed == 9876
    assert after.get_level("L0_test").evaluation_hash != before.get_level("L0_test").evaluation_hash
    assert after.get_level("L0_test").brain_hash == before.get_level("L0_test").brain_hash
    assert after.resume_hash_for_level("L0_test") == before.resume_hash_for_level("L0_test")


def test_run_output_metadata_does_not_move_resume_gate(pack):
    before = compile_pack(pack)
    edit(pack / "levels/L0_test/run.yaml", lambda p: p["run"]["envelope"].update(output_subdir="different-output-folder"))
    after = compile_pack(pack)
    assert before.to_dict() != after.to_dict()
    assert after.resume_hash_for_level("L0_test") == before.resume_hash_for_level("L0_test")


@pytest.mark.parametrize("version", ["1.60", "1.59", "1.40", "1.41", "1.39", "9.99"])
def test_obsolete_compiled_cache_refuses_without_rewriting_payload(pack, version):
    current = compile_pack(pack)
    payload = current.to_dict()
    payload["compiled_schema_version"] = version
    original = deepcopy(payload)
    with pytest.raises(ValueError, match="schema mismatch"):
        CompiledUniverse.from_dict(payload)
    assert payload == original


@pytest.mark.parametrize("change", ["network", "description"])
def test_only_network_changes_move_brain_identity(pack, change):
    first = compile_pack(pack)
    if change == "network":
        edit(pack / "brain.yaml", lambda p: p["brain"]["encoder"].update(token_embed_dim=24))
    else:
        edit(pack / "brain.yaml", lambda p: p["brain"].update(description="new authoring description"))
    second = compile_pack(pack)
    assert (first.get_level("L0_test").brain_hash != second.get_level("L0_test").brain_hash) == (change == "network")
    assert (first.resume_hash_for_level("L0_test") != second.resume_hash_for_level("L0_test")) == (change == "network")


def test_inactive_optimizer_preset_refuses_at_compile(pack):
    edit(pack / "levels/L0_test/learner.yaml", lambda p: p["learner"]["optimizer"].update(sgd_momentum=0.375))
    with pytest.raises(CompilationError, match="optimizer.sgd_momentum"):
        compile_pack(pack)


def test_selected_provider_projection_roundtrips_without_options_envelope(pack):
    from townlet.config.exploration_policy import ResolvedExplorationPolicy

    edit(
        pack / "levels/L0_test/learner.yaml",
        lambda p: p["learner"].update(
            intrinsic={
                "strategy": "icm",
                "scope": "per_world",
                "base_weight": 0.2,
                "weight": "1.0",
                "initial_weight": 0.5,
                "icm_config": {
                    "feature_dim": 7,
                    "hidden_dim": 17,
                    "learning_rate": 0.001,
                    "inverse_weight": 0.7,
                    "forward_weight": 0.3,
                    "predictor_batch_size": 4,
                },
            }
        ),
    )
    policy = compile_pack(pack).exploration_policy_for_level("L0_test")
    assert policy.predictor_input_kind == "transition"
    assert policy.provider_parameters["hidden_dim"] == 17
    assert policy.predictor_batch_size == 4
    assert policy.predictor_cardinality == 1
    payload = policy.to_dict()
    assert set(payload).isdisjoint({"authored_options", "options", "static_policy", "derivations"})
    assert ResolvedExplorationPolicy.from_dict(payload).to_dict() == payload


@pytest.mark.parametrize(
    "family,path,value",
    [
        ("learner", ("algorithm", "gamma"), 0.5),
        ("run", ("identity", "seed"), 7),
        ("evaluation", ("seed",), 7),
    ],
)
def test_tampered_split_family_value_refuses_on_load(pack, family, path, value):
    """A compiled payload whose family value no longer matches its stamped hash cannot be loaded."""
    payload = compile_pack(pack).to_dict()
    level = next(iter(payload["all_levels"].values()))
    node = level[family]
    for key in path[:-1]:
        node = node[key]
    assert node[path[-1]] != value
    node[path[-1]] = value
    with pytest.raises(ValueError, match=rf"all_levels.*{family}_hash.*checked declaration"):
        CompiledUniverse.from_dict(payload)
