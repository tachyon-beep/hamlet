"""The engine's own steps run at their named phases.

Movement, velocity and item actions open ``after_movement``; interaction resolution opens
``resolve_affordance_access_and_occupancy``. So a rule at ``after_movement`` runs after the
agent moved and before this step's interactions resolve, and a rule at a phase before it
runs before movement.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.transition_graph import INTERACTION_PHASE, MOVEMENT_PHASE, TransitionPhaseGraph

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
COLOCATED = CONFIGS / "test" / "meters_fixtures" / "colocated_gate"
COLOCATED_LEVEL = "L0"
WITNESS = CONFIGS / "static_epistemic_access"
WITNESS_LEVEL = "L0_simple"


def _write_rule(rule_id: str, phase: str, variable_id: str, expression: str) -> dict[str, Any]:
    return {
        "id": rule_id,
        "priority": None,
        "phase": phase,
        "condition": None,
        "writes": [
            {
                "variable_id": variable_id,
                "expression": expression,
                "composition": "overwrite",
                "condition": None,
                "clamp": None,
                "phase": None,
                "priority": None,
                "telemetry_label": None,
            }
        ],
    }


def _with_rules(tmp_path: Path, source: Path, name: str, *rules: dict[str, Any]) -> Path:
    pack = tmp_path / name
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    append_rules(pack, list(rules))
    return pack


def _resolved_after_one_interact(pack: Path) -> list[str]:
    """Which co-located affordance each world's INTERACT resolved at, one step from reset."""
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(universe, level=COLOCATED_LEVEL, worlds=("w0", "w1"))
    step("INTERACT")
    by_slot = {slot: name for name, slot in env.affordance_slots.items()}
    return [by_slot.get(int(slot), "none") for slot in env._action_executor.interacted_slot.tolist()]


def test_the_engine_steps_open_action_phases_in_order() -> None:
    phases = TransitionPhaseGraph.default().action_phases
    assert phases.index(MOVEMENT_PHASE) < phases.index(INTERACTION_PHASE)


def test_without_a_rule_the_unaffordable_first_affordance_falls_through(tmp_path: Path) -> None:
    """The fixture's baseline: 0.5 money cannot pay PREMIUM's 0.75, so BASIC resolves."""
    pack = tmp_path / "baseline"
    shutil.copytree(COLOCATED, pack, ignore=shutil.ignore_patterns(".compiled"))
    assert _resolved_after_one_interact(pack) == ["BASIC", "BASIC"]


@pytest.mark.parametrize("phase", ["before_movement", MOVEMENT_PHASE])
def test_a_rule_before_interactions_resolve_is_seen_by_the_cost_gate(tmp_path: Path, phase: str) -> None:
    """A top-up at or before ``after_movement`` commits before the interaction resolves."""
    pack = _with_rules(tmp_path, COLOCATED, f"top_up_{phase}", _write_rule("top_up", phase, "money", "money + 0.5"))
    assert _resolved_after_one_interact(pack) == ["PREMIUM", "PREMIUM"]


@pytest.mark.parametrize("phase", [INTERACTION_PHASE, "after_access", "after_interactions", "after_effects"])
def test_a_rule_once_interactions_resolved_is_not_seen_by_the_cost_gate(tmp_path: Path, phase: str) -> None:
    pack = _with_rules(tmp_path, COLOCATED, f"top_up_{phase}", _write_rule("top_up", phase, "money", "money + 0.5"))
    assert _resolved_after_one_interact(pack) == ["BASIC", "BASIC"]


def test_before_movement_is_the_one_phase_before_movement() -> None:
    phases = TransitionPhaseGraph.default().action_phases
    assert phases[: phases.index(MOVEMENT_PHASE)] == ("before_movement",)


def _witness_with_probes(tmp_path: Path) -> Path:
    pack = _with_rules(
        tmp_path,
        WITNESS,
        "probes",
        _write_rule("before_movement", "before_movement", "energy_before_movement", "energy"),
        _write_rule("after_movement", MOVEMENT_PHASE, "energy_after_movement", "energy"),
        _write_rule("at_interaction", INTERACTION_PHASE, "energy_at_interaction", "energy"),
    )
    path = pack / "variables.yaml"
    payload = yaml.safe_load(path.read_text())
    for variable_id in ("energy_before_movement", "energy_after_movement", "energy_at_interaction"):
        payload["variables"]["declarations"].append(
            {
                "id": variable_id,
                "scope": "agent",
                "type": "scalar",
                "lifetime": "episode",
                "expression": None,
                "semantic_type": "custom",
                "readable_by": ["engine"],
                "writable_by": ["engine"],
                "exposed_to": [],
                "bounds": None,
                "initial_value": 0.0,
            }
        )
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return pack


def test_the_move_cost_rule_commits_with_after_movement(tmp_path: Path) -> None:
    """World 0 moves; world 1 waits. The move cost is the pack's ``after_movement`` rule on
    ``acted_movement()``. A phase's rules all read its entry state and commit together, so a sibling
    rule at ``after_movement`` reads energy before the cost, and the next phase reads it paid."""
    universe = UniverseCompiler().compile(_witness_with_probes(tmp_path), use_cache=False)
    env, step = start_vector_action_episode(universe, level=WITNESS_LEVEL, worlds=("mover", "waiter"))
    masks = env.get_action_masks()
    move = next(a.id for a in env.action_space.actions if a.type == "movement" and bool(masks[0, a.id]))
    start = env.positions.clone()
    entry_energy = env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]].clone()
    step(torch.tensor([move, env.action_ids["WAIT"]]))
    assert not torch.equal(env.positions[0], start[0]) and torch.equal(env.positions[1], start[1])
    before = env.vfs_registry.get("energy_before_movement", reader="engine")
    after = env.vfs_registry.get("energy_after_movement", reader="engine")
    at_interaction = env.vfs_registry.get("energy_at_interaction", reader="engine")
    move_cost = torch.tensor(0.01, dtype=entry_energy.dtype)
    assert torch.equal(before, entry_energy)
    assert torch.equal(after, entry_energy)
    assert torch.equal(at_interaction, torch.stack([entry_energy[0] - move_cost, entry_energy[1]]))
