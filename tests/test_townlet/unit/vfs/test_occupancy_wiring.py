"""Config-in/behaviour-out tests for affordance occupancy wiring (hamlet-ef6699ab2a).

compile_vtc_affordance_occupancy existed and passed unit tests, but nothing called
it from the universe pipeline, so no config pack could express bed/queue/capacity
contention end-to-end. These tests pin the whole path: a custom action declared in
actions.yaml with `source_affordance` and a claim write compiles into the
transition schedule with its affordance row resolved, and env.step lands each world's
claim in that world's own affordance row (S1: affordance state is per world, so two worlds
never contend for one bed).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

PRIMARY_LEVEL = "L0_test"

OCCUPIED_BY_VARIABLE = {
    "readable_by": ["engine", "agent"],
    "writable_by": ["engine"],
    "id": "occupied_by",
    "scope": "affordance",
    "type": "scalar",
    "bounds": None,
    "initial_value": -1.0,
    "lifetime": "episode",
    "semantic_type": "custom",
    "exposed_to": [],
    "description": "Agent id currently claiming this affordance, -1 when free",
}


def _declare_claim_action(pack: Path, *, source_affordance: str | None = "SLEEP", variable_id: str = "occupied_by") -> None:
    """Declare the occupancy variable and a CLAIM_BED custom action in the pack."""
    ref_path = pack / "variables.yaml"
    ref = yaml.safe_load(ref_path.read_text())
    ref["variables"]["declarations"].append(OCCUPIED_BY_VARIABLE)
    ref_path.write_text(yaml.safe_dump(ref))

    actions_path = pack / "actions.yaml"
    actions = yaml.safe_load(actions_path.read_text())
    action = {
        "name": "CLAIM_BED",
        "when": "true",
        "description": "Claim the bed if it is free",
        "source_affordance": source_affordance,
        "writes": [
            {
                "variable_id": variable_id,
                "expression": "agent_id",
                "condition": None,
                "composition": "claim_if_free",
                "phase": "resolve_affordance_access_and_occupancy",
                "priority": 0,
                "clamp": None,
                "telemetry_label": "claim_bed_occupancy",
            }
        ],
        "commands": [],
    }
    actions["actions"]["custom_actions"].append(action)
    actions_path.write_text(yaml.safe_dump(actions))
    curriculum_path = pack / "levels" / PRIMARY_LEVEL / "curriculum.yaml"
    curriculum = yaml.safe_load(curriculum_path.read_text())
    curriculum["curriculum"]["enabled_actions"]["custom"].append("CLAIM_BED")
    curriculum_path.write_text(yaml.safe_dump(curriculum))


def test_claim_action_compiles_into_schedule_with_affordance_row(temp_config_pack: Path) -> None:
    """The declared claim write lands in the transition schedule's action-write
    program with its source affordance resolved to a registry row index."""
    _declare_claim_action(temp_config_pack)

    universe = UniverseCompiler().compile(temp_config_pack, primary_level=PRIMARY_LEVEL, use_cache=False)
    level = universe.get_level(PRIMARY_LEVEL)

    sleep_index = universe.metadata.affordance_id_to_index["SLEEP"]
    claim_writes = [w for w in level.transition_schedule.action_write_program.writes if w.action_name == "CLAIM_BED"]
    assert len(claim_writes) == 1
    write = claim_writes[0]
    assert write.source_affordance == "SLEEP"
    assert write.affordance_index == sleep_index
    assert write.composition == "claim_if_free"
    assert write.phase == "resolve_affordance_access_and_occupancy"


def test_each_world_claims_its_own_bed(temp_config_pack: Path) -> None:
    """Both worlds claim SLEEP in the same tick: each world's own row records its agent;
    neither claim reaches the other world, and no other affordance row moves."""
    _declare_claim_action(temp_config_pack)

    universe = UniverseCompiler().compile(temp_config_pack, primary_level=PRIMARY_LEVEL, use_cache=False)
    env, step = start_vector_action_episode(universe, level=PRIMARY_LEVEL, worlds=("a", "b"))

    claim_id = universe.get_level(PRIMARY_LEVEL).runtime_action_space.action_ids["CLAIM_BED"]
    step(torch.tensor([claim_id, claim_id]))

    occupied = env.vfs_registry.get("occupied_by", reader="engine")
    sleep_index = universe.metadata.affordance_id_to_index["SLEEP"]
    assert occupied.shape == (2, universe.metadata.affordance_count)
    assert occupied[:, sleep_index].tolist() == [0.0, 1.0]
    others = [index for index in range(occupied.shape[1]) if index != sleep_index]
    assert bool((occupied[:, others] == -1.0).all())


def test_unknown_source_affordance_fails_at_compile(temp_config_pack: Path) -> None:
    _declare_claim_action(temp_config_pack, source_affordance="NO_SUCH_AFFORDANCE")

    with pytest.raises((CompilationError, ValueError)) as excinfo:
        UniverseCompiler().compile(temp_config_pack, primary_level=PRIMARY_LEVEL, use_cache=False)
    assert "NO_SUCH_AFFORDANCE" in str(excinfo.value)


def test_claim_write_without_source_affordance_fails_at_compile(temp_config_pack: Path) -> None:
    """claim_if_free/capacity_claim target an affordance row; without a source
    affordance the write would silently fall back to non-affordance semantics."""
    _declare_claim_action(temp_config_pack, source_affordance=None)

    with pytest.raises((CompilationError, ValueError)) as excinfo:
        UniverseCompiler().compile(temp_config_pack, primary_level=PRIMARY_LEVEL, use_cache=False)
    assert "source_affordance" in str(excinfo.value)


def test_write_targeting_unknown_variable_fails_at_compile(temp_config_pack: Path) -> None:
    _declare_claim_action(temp_config_pack, variable_id="no_such_variable")

    with pytest.raises((CompilationError, ValueError)) as excinfo:
        UniverseCompiler().compile(temp_config_pack, primary_level=PRIMARY_LEVEL, use_cache=False)
    assert "no_such_variable" in str(excinfo.value)
