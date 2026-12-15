"""Expressions evaluate on the shipped default shape —
mark_and_sweep with canonical variable declarations."""

from __future__ import annotations

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import TEST_LEVEL_NAME, prepare_config_dir
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


def _make_env(tmp_path, profile_payload, num_agents=2):
    config_dir = prepare_config_dir(tmp_path)
    (config_dir / "variables.yaml").write_text(yaml.safe_dump(keep_pack_meters(config_dir, profile_payload)))
    u = UniverseCompiler().compile(config_dir)
    worlds = tuple(f"profile-world-{i}" for i in range(num_agents))
    return start_named_action_episode(u, level=TEST_LEVEL_NAME, worlds=worlds)


_PROFILES = {
    "variables": {
        "version": "1.0",
        "traits": {},
        "item_profiles": ["default_item"],
        "declarations": [
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "stash",
                "scope": "global",
                "type": "scalar",
                "lifetime": "persistent",
                "expression": None,
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 1.0,
                "exposed_to": [],
            },
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "tick_echo",
                "scope": "global",
                "type": "scalar",
                "lifetime": "persistent",
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 0.0,
                "exposed_to": [],
                "expression": "tick * 2.0",
            },
        ],
    }
}


def _step_with_engine_write(env, step, monkeypatch, name, value):
    evaluate = env._evaluate_vfs_profiles
    writes = []

    def write_then_evaluate():
        env.vfs_registry.set_engine_value(name, value)
        writes.append(name)
        evaluate()

    with monkeypatch.context() as patch:
        patch.setattr(env, "_evaluate_vfs_profiles", write_then_evaluate)
        step("WAIT")
    assert writes == [name]


def _global_value(env, name) -> float:
    """A global's value, asserted equal in every world (one row per world, S1)."""
    rows = env.vfs_registry.get(name, reader="engine")
    assert rows.shape == (env.num_agents,) and bool((rows == rows[0]).all()), rows
    return float(rows[0])


def test_global_expression_advances_under_mark_and_sweep_default(tmp_path):
    env, step = _make_env(tmp_path, _PROFILES)
    for _ in range(3):
        step("WAIT")
    # The value MOVED, which is the whole ticket; pin the exact phase relation: the
    # evaluator runs after the clock advance, at the instant the observation describes.
    assert _global_value(env, "tick_echo") == 2.0 * env.global_tick


def test_static_survives_engine_write_unclobbered(tmp_path, monkeypatch):
    env, step = _make_env(tmp_path, _PROFILES)
    _step_with_engine_write(env, step, monkeypatch, "stash", torch.full((env.num_agents,), 7.0))
    assert _global_value(env, "stash") == 7.0  # statics are storage, never re-evaluated


_DEPENDENCY_PROFILES = {
    "variables": {
        "version": "1.0",
        "traits": {},
        "item_profiles": ["default_item"],
        "declarations": [
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "base",
                "scope": "global",
                "type": "scalar",
                "lifetime": "persistent",
                "expression": None,
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 1.0,
                "exposed_to": [],
            },
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "derived",
                "scope": "global",
                "type": "scalar",
                "lifetime": "persistent",
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 0.0,
                "exposed_to": [],
                "expression": "base + 1.0",
            },
        ],
    }
}


def test_static_dependency_of_marked_expression_is_not_clobbered_by_write_back(tmp_path, monkeypatch):
    """Regression: only `derived` is marked (expression, exposed_to
    defaults to ["agent"]); `base` is a static dependency the evaluator chases via
    add_with_deps and re-emits at its INITIAL value. The write-back loop must skip
    that re-emitted static rather than clobber an engine write with it — while still
    letting the dependency chase feed the evaluation of `derived` itself.
    """
    env, step = _make_env(tmp_path, _DEPENDENCY_PROFILES)
    _step_with_engine_write(env, step, monkeypatch, "base", torch.full((env.num_agents,), 99.0))
    assert _global_value(env, "base") == 99.0  # static write-back skipped, not clobbered to 1.0
    assert _global_value(env, "derived") == 100.0  # evaluated FROM the engine-written base


# --- Agent-profile evaluation has its own call site ---

_AGENT_PROFILES = {
    "variables": {
        "version": "1.0",
        "traits": {},
        "item_profiles": ["default_item"],
        "declarations": [
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "wealth_static",
                "scope": "agent",
                "type": "scalar",
                "lifetime": "episode",
                "expression": None,
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 1.0,
                "exposed_to": [],
            },
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "low_energy",
                "scope": "agent",
                "type": "bool",
                "lifetime": "episode",
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": False,
                "exposed_to": [],
                "expression": "energy < 2.0",
            },
        ],
    }
}


def test_agent_expression_evaluates_per_agent(tmp_path):
    env, step = _make_env(tmp_path, _AGENT_PROFILES)
    step("WAIT")
    value = env.vfs_registry.get("low_energy", reader="engine")
    assert value.shape[0] == env.num_agents
    # bars are normalized [0,1] in this engine, so energy < 2.0 is true for every agent —
    # the assertion is that the expression RAN and wrote per-agent, not its economics:
    assert bool(value.reshape(-1).all())


def test_agent_static_is_never_clobbered(tmp_path, monkeypatch):
    env, step = _make_env(tmp_path, _AGENT_PROFILES)
    _step_with_engine_write(env, step, monkeypatch, "wealth_static", torch.full((env.num_agents,), 9.0))
    assert float(env.vfs_registry.get("wealth_static", reader="engine").reshape(-1)[0]) == 9.0


_AGENT_DEPENDENCY_PROFILES = {
    "variables": {
        "version": "1.0",
        "traits": {},
        "item_profiles": ["default_item"],
        "declarations": [
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "base",
                "scope": "agent",
                "type": "scalar",
                "lifetime": "episode",
                "expression": None,
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 1.0,
                "exposed_to": [],
            },
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "derived",
                "scope": "agent",
                "type": "scalar",
                "lifetime": "episode",
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 0.0,
                "exposed_to": [],
                "expression": "base + 1.0",
            },
        ],
    }
}


def test_agent_static_dependency_of_marked_expression_is_not_clobbered_by_write_back(tmp_path, monkeypatch):
    """Agent-scope mirror of the global regression above: `base` is a static dependency of the marked expression `derived` —
    the evaluator's dependency chase re-emits `base` at its compile-time initial value
    in `result`, and reusing evaluate_global_profile means the agent write-back loop
    must apply the SAME expression-only filter or it clobbers the engine-written
    per-agent `base` with that scalar initial on every step.
    """
    env, step = _make_env(tmp_path, _AGENT_DEPENDENCY_PROFILES)
    engine_base = torch.tensor([10.0, 20.0][: env.num_agents])
    _step_with_engine_write(env, step, monkeypatch, "base", engine_base)
    base_value = env.vfs_registry.get("base", reader="engine").reshape(-1)
    derived_value = env.vfs_registry.get("derived", reader="engine").reshape(-1)
    assert torch.allclose(base_value, engine_base)  # static write-back skipped, not clobbered to 1.0
    assert torch.allclose(derived_value, engine_base + 1.0)  # evaluated FROM the engine-written base


_AGENT_SCALAR_EXPRESSION_PROFILES = {
    "variables": {
        "version": "1.0",
        "traits": {},
        "item_profiles": ["default_item"],
        "declarations": [
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "scalar_expr",
                "scope": "agent",
                "type": "scalar",
                "lifetime": "episode",
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 0.0,
                "exposed_to": [],
                "expression": "tick * 2.0",
            }
        ],
    }
}


def test_agent_expression_wrong_shape_raises_naming_variable_and_shapes(tmp_path):
    with pytest.raises(CompilationError, match="scalar_expr.*shape"):
        _make_env(tmp_path, _AGENT_SCALAR_EXPRESSION_PROFILES)


# --- Statics are storage. The deleted eager evaluator rebuilt
# expression context from each static's declared literal, so an expression over an
# engine-written static was permanently stale. Mark-and-sweep is the only path. ---

_STATIC_INPUT_PROFILES = {
    "variables": {
        "version": "1.0",
        "traits": {},
        "item_profiles": ["default_item"],
        "declarations": [
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "stash",
                "scope": "global",
                "type": "scalar",
                "lifetime": "persistent",
                "expression": None,
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 1.0,
                "exposed_to": [],
            },
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "stash_twice",
                "scope": "global",
                "type": "scalar",
                "lifetime": "persistent",
                "semantic_type": "custom",
                "bounds": None,
                "initial_value": 0.0,
                "exposed_to": [],
                "expression": "stash * 2.0",
            },
        ],
    }
}


def test_static_survives_engine_write_and_feeds_dependents_its_runtime_value(tmp_path, monkeypatch):
    """The write-back filter keeps an engine-written static unclobbered, and the expression
    that depends on it reads the written value, never the declared literal 1.0."""
    env, step = _make_env(tmp_path, _STATIC_INPUT_PROFILES)
    _step_with_engine_write(env, step, monkeypatch, "stash", torch.full((env.num_agents,), 7.0))
    assert _global_value(env, "stash") == 7.0
    assert _global_value(env, "stash_twice") == 14.0
