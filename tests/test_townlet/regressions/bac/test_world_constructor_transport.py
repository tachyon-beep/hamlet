"""Required current world identity reaches real constructor entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from townlet.config.world_roster import WorldRosterDeclaration, canonical_hash
from townlet.environment import env_factory
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import COMPILED_SCHEMA_VERSION, CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

AUTHORED_IDS = ("world:amber/007", "world:birch/002")
SEED = 918273
ROUTES = ("compiled", "factory", "classmethod")


@pytest.fixture(scope="module")
def compiled() -> CompiledUniverse:
    """Compile the actual current authored pack, without using mutable caches."""
    result = UniverseCompiler().compile(Path("configs/test/token_set_smoke"), primary_level="L0_test", use_cache=False)
    assert result.to_dict()["compiled_schema_version"] == COMPILED_SCHEMA_VERSION
    return result


@pytest.fixture
def roster() -> WorldRosterDeclaration:
    return WorldRosterDeclaration.from_dict({"schema": "world-roster-v1", "world_ids": list(AUTHORED_IDS)})


def constructor_inputs(roster: WorldRosterDeclaration) -> dict[str, Any]:
    return {
        "level_name": "L0_test",
        "num_agents": len(AUTHORED_IDS),
        "device": "cpu",
        "world_roster": roster,
        "training_seed": SEED,
        "lane_world_ids": AUTHORED_IDS,
    }


def construct(route: str, compiled: CompiledUniverse, inputs: dict[str, Any]) -> VectorizedHamletEnv:
    if route == "compiled":
        return compiled.create_environment(**inputs)
    if route == "factory":
        return env_factory.from_universe(VectorizedHamletEnv, compiled, **inputs)
    assert route == "classmethod"
    return VectorizedHamletEnv.from_universe(compiled, **inputs)


def assert_fresh(env: VectorizedHamletEnv, ids: tuple[str, ...]) -> None:
    assert env.world_ids == ids
    assert dict(env.accepted_episode_seqs) == dict.fromkeys(ids, 0)
    assert env.world_phase == "fresh-unbound"
    assert not bool(env.step_counts.any())
    with pytest.raises(TypeError, match="reservation"):
        env.reset()
    assert env.world_phase == "fresh-unbound"
    assert dict(env.accepted_episode_seqs) == dict.fromkeys(ids, 0)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("device", ("cpu", torch.device("cpu")))
def test_real_entry_point_transports_explicit_world_identity(compiled, roster, route, device):
    inputs = constructor_inputs(roster)
    inputs["device"] = device
    before = roster.to_dict()
    env = construct(route, compiled, inputs)
    assert_fresh(env, AUTHORED_IDS)
    assert env.device == torch.device("cpu")
    assert env.num_agents == len(AUTHORED_IDS)
    assert env.universe is compiled
    assert env.level is compiled.get_level("L0_test")
    assert env.level_name == "L0_test"
    assert env.semantic_execution_identity == canonical_hash(
        {"resume": compiled.resume_hash_for_level("L0_test"), "membership": roster.semantic_identity, "seed": SEED}
    )
    assert roster.to_dict() == before
    assert env.token_spec == env.level.token_spec
    assert env.meter_count == env.metadata.meter_count
    assert env.vfs_registry.agent_state().shape == (len(AUTHORED_IDS), len(env.vfs_registry.agent_state_names))
    assert env.meter_count <= len(env.vfs_registry.agent_state_names)


@pytest.mark.parametrize("route", ROUTES)
def test_reversed_lane_binding_preserves_authored_roster_and_semantic_identity(compiled, roster, route):
    inputs = constructor_inputs(roster)
    before = roster.to_dict()
    forward = construct(route, compiled, inputs)
    inputs["lane_world_ids"] = tuple(reversed(AUTHORED_IDS))
    reverse = construct(route, compiled, inputs)
    assert_fresh(reverse, tuple(reversed(AUTHORED_IDS)))
    assert reverse.semantic_execution_identity == forward.semantic_execution_identity
    assert roster.to_dict() == before
    assert before["world_ids"] == list(AUTHORED_IDS)
    assert forward.world_ids == AUTHORED_IDS


@pytest.mark.parametrize("route", ROUTES)
def test_explicit_seed_changes_world_identity_without_changing_compiled_policy(compiled, roster, route):
    inputs = constructor_inputs(roster)
    original_policy = compiled.exploration_policy_for_level("L0_test").to_dict()
    first = construct(route, compiled, inputs)
    inputs["training_seed"] = SEED + 1
    second = construct(route, compiled, inputs)
    assert first.semantic_execution_identity != second.semantic_execution_identity
    assert second.semantic_execution_identity == canonical_hash(
        {"resume": compiled.resume_hash_for_level("L0_test"), "membership": roster.semantic_identity, "seed": SEED + 1}
    )
    assert compiled.exploration_policy_for_level("L0_test").to_dict() == original_policy
    assert_fresh(first, AUTHORED_IDS)
    assert_fresh(second, AUTHORED_IDS)


@pytest.mark.parametrize("route", ROUTES)
def test_fresh_instances_own_live_tensors_and_cursor_views(compiled, roster, route):
    first = construct(route, compiled, constructor_inputs(roster))
    second = construct(route, compiled, constructor_inputs(roster))
    assert first is not second
    assert first.vfs_registry.agent_state().data_ptr() != second.vfs_registry.agent_state().data_ptr()
    assert first.step_counts is not second.step_counts
    baseline = second.vfs_registry.agent_state().clone()
    first.vfs_registry.agent_state().add_(13)
    first.step_counts.add_(7)
    assert torch.equal(second.vfs_registry.agent_state(), baseline)
    assert_fresh(second, AUTHORED_IDS)
    with pytest.raises(TypeError):
        first.accepted_episode_seqs[AUTHORED_IDS[0]] = 99
    assert dict(first.accepted_episode_seqs) == dict.fromkeys(AUTHORED_IDS, 0)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("missing", ("world_roster", "training_seed", "lane_world_ids", "level_name", "num_agents", "device"))
def test_absent_explicit_constructor_inputs_refuse_before_rng(compiled, roster, route, missing):
    inputs = constructor_inputs(roster)
    inputs.pop(missing)
    before = torch.random.get_rng_state().clone()
    with pytest.raises(TypeError, match=missing):
        construct(route, compiled, inputs)
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("world_roster", None),
        ("world_roster", {"schema": "world-roster-v1", "world_ids": list(AUTHORED_IDS)}),
        ("training_seed", None),
        ("training_seed", True),
        ("training_seed", -1),
        ("training_seed", 1.0),
        ("lane_world_ids", None),
        ("lane_world_ids", (AUTHORED_IDS[0], AUTHORED_IDS[0])),
        ("lane_world_ids", (AUTHORED_IDS[0], "foreign")),
        ("lane_world_ids", (AUTHORED_IDS[0],)),
        ("lane_world_ids", (AUTHORED_IDS[0], "")),
        ("num_agents", 0),
        ("num_agents", True),
        ("num_agents", 1),
        ("num_agents", 2.0),
        ("level_name", None),
        ("level_name", "missing-current-level"),
        ("device", None),
    ),
)
def test_malformed_inputs_refuse_before_rng_or_existing_live_mutation(compiled, roster, route, field, value):
    existing = VectorizedHamletEnv.from_universe(compiled, **constructor_inputs(roster))
    tensors = (existing.positions.clone(), existing.vfs_registry.agent_state().clone(), existing.step_counts.clone())
    identity = existing.semantic_execution_identity
    authored = roster.to_dict()
    inputs = constructor_inputs(roster)
    inputs[field] = value
    before = torch.random.get_rng_state().clone()
    with pytest.raises((ValueError, KeyError)):
        construct(route, compiled, inputs)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert existing.semantic_execution_identity == identity
    assert existing.world_phase == "fresh-unbound"
    assert dict(existing.accepted_episode_seqs) == dict.fromkeys(AUTHORED_IDS, 0)
    for actual, expected in zip((existing.positions, existing.vfs_registry.agent_state(), existing.step_counts), tensors, strict=True):
        assert torch.equal(actual, expected)
    assert roster.to_dict() == authored


def test_classmethod_uses_factory_for_real_subclass_construction(compiled, roster, monkeypatch):
    class SpecializedEnv(VectorizedHamletEnv):
        pass

    original = env_factory.from_universe
    received = []

    def through_factory(env_cls, universe, **inputs):
        received.append((env_cls, universe, dict(inputs)))
        return original(env_cls, universe, **inputs)

    monkeypatch.setattr(env_factory, "from_universe", through_factory)
    inputs = constructor_inputs(roster)
    env = SpecializedEnv.from_universe(compiled, **inputs)
    assert type(env) is SpecializedEnv
    assert_fresh(env, AUTHORED_IDS)
    assert len(received) == 1
    env_cls, actual_universe, actual_inputs = received[0]
    assert env_cls is SpecializedEnv
    assert actual_universe is compiled
    assert actual_inputs == inputs
    assert actual_inputs["world_roster"] is roster
    assert actual_inputs["lane_world_ids"] is inputs["lane_world_ids"]
