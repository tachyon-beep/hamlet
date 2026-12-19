"""Tests for VTC transition-rule compilation and execution."""

import pytest
import torch

from townlet.vfs import compile_vtc_transition_rules
from townlet.vfs.schema import VariableScope
from townlet.vfs.vtc import VTCTransitionRuleProgram, VTCWriteRefusalError, VTCWriteTarget


def _target(scope: VariableScope, var_type: str = "scalar") -> VTCWriteTarget:
    return VTCWriteTarget(scope, var_type, (), bounds=None, expression=None)


#: Declared scope and type of every state these rules write or read.
TARGET_SCOPES = {
    "public_reputation": _target(VariableScope.AGENT),
    "pressure": _target(VariableScope.GLOBAL),
    "wear": _target(VariableScope.AFFORDANCE),
    "chosen_action": _target(VariableScope.AGENT),
    "was_observed": _target(VariableScope.AGENT, "bool"),
}


def _compile(rules: list[dict]) -> VTCTransitionRuleProgram:
    return compile_vtc_transition_rules(rules, TARGET_SCOPES)


def test_vtc_transition_rules_compile_agent_affordance_and_conditional_writes() -> None:
    program = _compile(
        [
            {
                "id": "seen_stealing_damages_reputation",
                "priority": None,
                "phase": "after_effects",
                "condition": "was_observed and chosen_action == 7",
                "writes": [
                    {
                        "variable_id": "public_reputation",
                        "phase": None,
                        "priority": None,
                        "telemetry_label": "seen_delta",
                        "expression": "-0.15",
                        "condition": None,
                        "composition": "additive_delta",
                        "clamp": (0.0, 1.0),
                    }
                ],
            },
            {
                "id": "working_wears_affordances",
                "priority": None,
                "phase": "after_effects",
                "condition": None,
                "writes": [
                    {
                        "variable_id": "wear",
                        "phase": None,
                        "priority": None,
                        "telemetry_label": "wear_delta",
                        "condition": None,
                        "expression": "0.20",
                        "composition": "additive_delta",
                        "clamp": (0.0, 1.0),
                    }
                ],
            },
            {
                "id": "ambulance_abuse_social_penalty",
                "priority": None,
                "phase": "after_effects",
                "condition": "chosen_action == 9",
                "writes": [
                    {
                        "variable_id": "public_reputation",
                        "phase": None,
                        "priority": None,
                        "telemetry_label": "reputation_delta",
                        "expression": "-0.10",
                        "condition": None,
                        "composition": "additive_delta",
                        "clamp": (0.0, 1.0),
                    }
                ],
            },
        ]
    )

    assert [rule.telemetry_label for rule in program.rules] == ["seen_delta", "wear_delta", "reputation_delta"]
    assert {rule.phase for rule in program.rules} == {"after_effects"}
    # Derived from the condition AST (the expression is a literal), sorted.
    assert program.rules[0].reads == ("chosen_action", "was_observed")
    assert program.rules[1].reads == ()


def test_vtc_transition_rules_update_agent_variables() -> None:
    # Two writes share public_reputation in one phase, so neither carries a clamp: the commit
    # clamps a bounded target once (an authored clamp there refuses at compile).
    program = _compile(
        [
            {
                "id": "observed_help_raises_reputation",
                "priority": None,
                "phase": "after_effects",
                "condition": "chosen_action == 4",
                "writes": [
                    {
                        "variable_id": "public_reputation",
                        "phase": None,
                        "priority": None,
                        "telemetry_label": "reputation_delta",
                        "condition": "was_observed",
                        "expression": "0.05",
                        "composition": "additive_delta",
                        "clamp": None,
                    },
                ],
            },
            {
                "id": "ambulance_abuse_social_penalty",
                "priority": None,
                "phase": "after_effects",
                "condition": "chosen_action == 9",
                "writes": [
                    {
                        "variable_id": "public_reputation",
                        "phase": None,
                        "priority": None,
                        "telemetry_label": "reputation_delta",
                        "expression": "-0.10",
                        "condition": None,
                        "composition": "additive_delta",
                        "clamp": None,
                    }
                ],
            },
        ]
    )

    updated = program.apply(
        variable_bounds={},
        day_length=None,
        vfs_state={
            "public_reputation": torch.tensor([0.5, 0.5, 0.5]),
            "was_observed": torch.tensor([True, False, False]),
            "chosen_action": torch.tensor([4, 9, 0]),
        },
        active_mask=torch.tensor([True, True, True]),
        device=torch.device("cpu"),
        literals=program.bind_literals(torch.device("cpu")),
        interactions=None,
        draws=None,
    ).values

    assert torch.allclose(updated["public_reputation"], torch.tensor([0.55, 0.4, 0.5]))


def _rule(variable_id: str, *, expression: str = "1.0", composition: str = "additive_delta") -> dict:
    return {
        "id": f"bump_{variable_id}",
        "priority": None,
        "phase": "after_effects",
        "condition": None,
        "writes": [
            {
                "variable_id": variable_id,
                "expression": expression,
                "phase": None,
                "priority": None,
                "telemetry_label": None,
                "clamp": None,
                "condition": None,
                "composition": composition,
            }
        ],
    }


def test_global_target_advances_only_in_worlds_whose_agent_is_active() -> None:
    """A global has one row per world (S1): its rule advances each world by that world's own
    agent's activity, so a done agent's world holds while the other world moves on."""
    program = _compile([_rule("pressure")])
    (rule,) = program.rules
    assert rule.target_scope == VariableScope.GLOBAL

    updated = program.apply(
        variable_bounds={},
        day_length=None,
        vfs_state={"pressure": torch.zeros(2)},
        active_mask=torch.tensor([True, False]),
        device=torch.device("cpu"),
        literals=program.bind_literals(torch.device("cpu")),
        interactions=None,
        draws=None,
    ).values

    assert updated["pressure"].tolist() == [1.0, 0.0]


def test_affordance_target_rows_are_masked_by_their_own_worlds_agent() -> None:
    """Affordance state is per world (S1): a done world's affordance rows are frozen, a live world's advance."""
    program = _compile([_rule("wear")])
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        vfs_state={"wear": torch.zeros(2, 3)},
        active_mask=torch.tensor([False, True]),
        device=torch.device("cpu"),
        literals=program.bind_literals(torch.device("cpu")),
        interactions=None,
        draws=None,
    ).values

    assert updated["wear"].tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]


def test_agent_target_masks_the_done_agent_row() -> None:
    program = _compile([_rule("public_reputation")])
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        vfs_state={"public_reputation": torch.zeros(3)},
        active_mask=torch.tensor([True, False, True]),
        device=torch.device("cpu"),
        literals=program.bind_literals(torch.device("cpu")),
        interactions=None,
        draws=None,
    ).values

    assert updated["public_reputation"].tolist() == [1.0, 0.0, 1.0]


def test_agent_target_without_an_agent_axis_is_an_assertion() -> None:
    """Storage that disagrees with the declared scope is a registry defect, not a shape to guess from."""
    program = _compile([_rule("public_reputation")])
    with pytest.raises(AssertionError, match="public_reputation"):
        program.apply(
            variable_bounds={},
            day_length=None,
            vfs_state={"public_reputation": torch.zeros(5)},
            active_mask=torch.tensor([True, True]),
            device=torch.device("cpu"),
            literals=program.bind_literals(torch.device("cpu")),
            interactions=None,
            draws=None,
        )


def test_unknown_target_refuses_at_compile() -> None:
    with pytest.raises(VTCWriteRefusalError, match="the write target 'missing' names no variable"):
        _compile([_rule("missing")])


RENAMED_PHASES = {
    "ingest_actions": "before_movement",
    "advance_global_time": "before_movement",
    "compute_action_legality_masks": "before_movement",
    "apply_movement_and_wait_costs": "after_movement",
    "apply_action_costs": "after_access",
    "apply_action_effects": "after_interactions",
    "apply_completion_bonuses": "after_completions",
    "apply_passive_depletion": "tick",
    "apply_threshold_cascades": "after_tick",
    "apply_transition_rules": "after_effects",
}


@pytest.mark.parametrize(("old", "new"), sorted(RENAMED_PHASES.items()))
def test_a_rule_at_a_renamed_phase_refuses_naming_the_new_name(old: str, new: str) -> None:
    rule = {**_rule("pressure"), "phase": old}
    with pytest.raises(VTCWriteRefusalError, match=f"unknown phase '{old}', which is not a transition phase; write '{new}'"):
        _compile([rule])


@pytest.mark.parametrize(("old", "new"), sorted(RENAMED_PHASES.items()))
def test_a_rule_write_at_a_renamed_phase_refuses_naming_the_new_name(old: str, new: str) -> None:
    rule = _rule("pressure")
    rule["writes"] = [{**rule["writes"][0], "phase": old}]
    with pytest.raises(VTCWriteRefusalError, match=f"unknown phase '{old}', which is not a transition phase; write '{new}'"):
        _compile([rule])
