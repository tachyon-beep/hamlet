"""The drive owns scope, which controls seed custody and queue geometry."""

import importlib.util
from pathlib import Path

import pytest

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet._fixtures.declaration_docs import learner_dto, yaml_document
from townlet.config.exploration_policy import ResolvedExplorationPolicy, resolve_exploration_policy

STREAMS = ("model_init", "target", "predictor", "service")


def _policy(scope, strategy, population, batch):
    level = Path("configs/test/token_set_smoke/levels/L0_test")
    return resolve_exploration_policy(
        declare_intrinsic(strategy, scope=scope, predictor_batch_size=batch),
        behaviour=learner_dto(level).behaviour,
        worlds=population,
        max_episode_length=yaml_document(level / "curriculum.yaml")["curriculum"]["episode"]["time_limit"],
    )


def test_scope_is_an_executable_drive_choice():
    shared = _policy("shared", "rnd", 8, 3)
    private = _policy("per_world", "rnd", 8, 3)
    assert shared.policy_identity != private.policy_identity
    assert shared.max_pending_rows == 16
    assert private.max_pending_rows == 3
    assert shared.service_clock_unit == "vector_tick"
    assert private.service_clock_unit == "world_eligible_admission"


def test_world_seed_is_stable_under_lane_reorder() -> None:
    module_name = "townlet.exploration.world_curiosity_state"
    assert importlib.util.find_spec(module_name) is not None, "PW01 must provide the world identity/seed contract primitive"
    primitive = importlib.import_module(module_name)
    descriptor_type = getattr(primitive, "WorldCuriosityDescriptor", None)
    derive_seed = getattr(primitive, "derive_world_seed", None)
    assert descriptor_type is not None and callable(derive_seed)
    ids = ("a.b", "a/b", "世界", "é", "e\u0301", "A.B")
    policy = _policy("per_world", "rnd", len(ids), 3)

    def describe(world_ids: tuple[str, ...], selected: ResolvedExplorationPolicy):
        return descriptor_type.from_policy(selected, world_ids=world_ids, observation_dim=7, action_dim=4, training_seed=42)

    original = describe(ids, policy)
    reordered = describe(tuple(reversed(ids)), policy)
    spectator = describe(("spectator", *reversed(ids)), _policy("per_world", "rnd", len(ids) + 1, 3))
    assert original.world_ids == ids
    assert original.canonical_world_ids == tuple(sorted(ids))
    assert original.world_binding_hash != reordered.world_binding_hash != spectator.world_binding_hash
    assert policy.policy_identity == _policy("per_world", "rnd", 97, 3).policy_identity
    portable = original.to_dict()
    assert portable["schema_version"] == 2 and portable["scope"] == "per_world"
    assert portable["service_clock_unit"] == "world_eligible_admission"
    assert portable["provider_kind"] == "rnd" and portable["provider_parameter_hash"]
    assert portable["guarantee"] == "world_id_owned_state"
    assert set(portable["seeds"]) == set(ids)
    assert descriptor_type.from_dict(portable).to_dict() == portable
    local_seeds = set()
    for world_id in ids:
        assert set(portable["seeds"][world_id]) == set(STREAMS)
        for component in STREAMS:
            seed = original.seed_for(world_id, component)
            assert type(seed) is int and 0 <= seed < 2**63
            assert seed == reordered.seed_for(world_id, component) == spectator.seed_for(world_id, component)
            assert seed == derive_seed(training_seed=42, world_id=world_id, provider_kind="rnd", component=component)
            assert seed == portable["seeds"][world_id][component]
            local_seeds.add(seed)
            assert seed != derive_seed(training_seed=43, world_id=world_id, provider_kind="rnd", component=component)
            assert seed != derive_seed(training_seed=42, world_id=world_id, provider_kind="icm", component=component)
    assert len(local_seeds) == len(ids) * len(STREAMS)
    # Model/queue geometry and active provider parameters cannot leak into the KDF.
    altered = describe(ids, _policy("per_world", "rnd", len(ids), 11))
    for world_id in ids:
        assert altered.seed_for(world_id, "predictor") == original.seed_for(world_id, "predictor")
    for invalid in (("a.b", "a.b"), ("",), ("ok", "")):
        with pytest.raises(ValueError, match="world|World|duplicate|nonempty"):
            describe(invalid, policy)
    for bad_seed in (-1, True, 1.5):
        with pytest.raises(ValueError):
            derive_seed(training_seed=bad_seed, world_id="a.b", provider_kind="rnd", component="predictor")
    for bad_id in ("", None):
        with pytest.raises(ValueError):
            derive_seed(training_seed=42, world_id=bad_id, provider_kind="rnd", component="predictor")
    owned = original.to_dict()
    owned["seeds"]["a.b"]["predictor"] += 1
    assert original.to_dict() == portable
    with pytest.raises(ValueError):
        descriptor_type.from_dict(owned)
