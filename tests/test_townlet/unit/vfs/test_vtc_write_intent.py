"""Selected write intent survives no-op composition and excludes inactive rules."""

import pytest
import torch

from tests.test_townlet.unit.vfs.test_vtc_action_writes import _action, _write
from townlet.vfs.schema import VariableScope
from townlet.vfs.vtc import VTCWriteTarget, compile_vtc_action_writes, compile_vtc_transition_rules

STATE_SCOPES = {"state": VTCWriteTarget(VariableScope.AGENT, "scalar", (), bounds=None, expression=None)}


@pytest.mark.parametrize("composition,expression", [("overwrite", "state"), ("additive_delta", "0")])
def test_same_value_write_is_still_an_attempt(composition, expression):
    """A failed affordance claim is the same case: test_affordance_scope_per_world.py."""
    action = _action(
        action_id=2,
        name="ATTEMPT",
        writes=[_write(variable_id="state", expression=expression, condition=None, composition=composition, clamp=None)],
    )
    result = compile_vtc_action_writes([action], STATE_SCOPES).apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([2]),
        vfs_state={"state": torch.tensor([5.0])},
        active_mask=torch.tensor([True]),
        device=torch.device("cpu"),
        draws=None,
    )
    assert result.attempted_targets == frozenset({"state"})
    assert torch.equal(result.values["state"], torch.tensor([5.0]))


@pytest.mark.parametrize("action,active,condition", [(0, True, None), (2, False, None), (2, True, "false")])
def test_unselected_action_write_has_no_intent(action, active, condition):
    config = _action(
        action_id=2,
        name="ATTEMPT",
        writes=[_write(variable_id="state", expression="7", condition=condition, composition="overwrite", clamp=None)],
    )
    result = compile_vtc_action_writes([config], STATE_SCOPES).apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([action]),
        vfs_state={"state": torch.tensor([5.0])},
        active_mask=torch.tensor([active]),
        device=torch.device("cpu"),
        draws=None,
    )
    assert result.attempted_targets == frozenset()
    assert torch.equal(result.values["state"], torch.tensor([5.0]))


@pytest.mark.parametrize("active,condition,attempted", [(True, None, True), (False, None, False), (True, "false", False)])
def test_scalar_social_write_respects_active_selection(active, condition, attempted):
    program = compile_vtc_transition_rules(
        [
            dict(
                id="global",
                priority=None,
                phase="after_effects",
                condition=condition,
                writes=[
                    dict(
                        variable_id="state",
                        expression="state",
                        phase=None,
                        priority=None,
                        telemetry_label=None,
                        clamp=None,
                        condition=None,
                        composition="overwrite",
                    )
                ],
            )
        ],
        {"state": VTCWriteTarget(VariableScope.GLOBAL, "scalar", (), bounds=None, expression=None)},
    )
    # A global holds one row per world (S1): one world here.
    result = program.apply(
        variable_bounds={},
        day_length=None,
        vfs_state={"state": torch.tensor([5.0])},
        active_mask=torch.tensor([active]),
        device=torch.device("cpu"),
        literals=program.bind_literals(torch.device("cpu")),
        interactions=None,
        draws=None,
    )
    assert result.attempted_targets == (frozenset({"state"}) if attempted else frozenset())
    assert torch.equal(result.values["state"], torch.tensor([5.0]))
