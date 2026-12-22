"""Tests for VTC affordance occupancy writes.

Affordance state is per world (S1: storage ``[worlds, affordances, ...]``) and a world has
one agent, so each world's claimant claims its own world's row: there is no cross-world
contention to resolve.
"""

import pytest
import torch

from townlet.environment.action_config import ActionConfig
from townlet.vfs.schema import VariableScope, WriteSpec
from townlet.vfs.vtc import VTCWriteRefusalError, VTCWriteTarget, compile_vtc_affordance_occupancy

OCCUPANCY = VTCWriteTarget(VariableScope.AFFORDANCE, "scalar", (), bounds=None, expression=None)
TWO_SLOTS = VTCWriteTarget(VariableScope.AFFORDANCE, "vecNf", (2,), bounds=None, expression=None)


def _write(
    *,
    variable_id: str,
    expression: str,
    composition: str,
    clamp: tuple[float, float] | None = None,
) -> WriteSpec:
    return WriteSpec(
        variable_id=variable_id,
        expression=expression,
        condition=None,
        composition=composition,
        phase="resolve_affordance_access_and_occupancy",
        priority=0,
        clamp=clamp,
        telemetry_label=f"{variable_id}_{composition}",
    )


def _affordance_action(
    *,
    action_id: int,
    name: str,
    source_affordance: str,
    writes: list[WriteSpec],
) -> ActionConfig:
    return ActionConfig(
        id=action_id,
        name=name,
        type="interaction",
        delta=None,
        enabled=True,
        description=None,
        icon=None,
        source="affordance",
        source_affordance=source_affordance,
        writes=writes,
    )


def test_vtc_affordance_occupancy_claim_if_free_targets_source_affordance_row() -> None:
    sleep = _affordance_action(
        action_id=20,
        name="SLEEP",
        source_affordance="bed",
        writes=[_write(variable_id="occupied_by", expression="agent_id", composition="claim_if_free")],
    )
    work = _affordance_action(
        action_id=21,
        name="WORK",
        source_affordance="job",
        writes=[_write(variable_id="occupied_by", expression="agent_id", composition="claim_if_free")],
    )

    program = compile_vtc_affordance_occupancy([sleep, work], {"occupied_by": OCCUPANCY}, affordance_ids=["bed", "job"])
    free = [-1.0, -1.0]
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([20, 20, 21, 0]),
        # World 1's bed is already held by its agent; the other worlds start free.
        vfs_state={"occupied_by": torch.tensor([free, [1.0, -1.0], free, free])},
        active_mask=torch.tensor([True, True, True, True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    # Each world's claim lands in its own row only: world 0 takes its bed, world 1 keeps
    # its claim, world 2 takes its job, world 3 claimed nothing.
    assert torch.equal(updated["occupied_by"], torch.tensor([[0.0, -1.0], [1.0, -1.0], [-1.0, 2.0], free]))


def _heal_claiming_a_slot() -> ActionConfig:
    return _affordance_action(
        action_id=30,
        name="HEAL",
        source_affordance="hospital",
        writes=[_write(variable_id="slot_owner", expression="agent_id", composition="capacity_claim", clamp=(0.0, 2.0))],
    )


def test_vtc_affordance_capacity_claim_fills_first_free_slots_without_overallocating() -> None:
    heal = _heal_claiming_a_slot()

    program = compile_vtc_affordance_occupancy([heal], {"slot_owner": TWO_SLOTS}, affordance_ids=["bed", "hospital"])
    bed = [-1.0, -1.0]
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([30, 30, 30, 0]),
        vfs_state={"slot_owner": torch.tensor([[bed, [8.0, -1.0]], [bed, [-1.0, -1.0]], [bed, [5.0, 6.0]], [bed, [-1.0, -1.0]]])},
        active_mask=torch.tensor([True, True, True, True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    # One claimant per world takes its world's first free slot; a full world is unchanged
    # and an idle world's slots stay free. The bed is never touched.
    assert torch.equal(
        updated["slot_owner"],
        torch.tensor([[bed, [8.0, 0.0]], [bed, [1.0, -1.0]], [bed, [5.0, 6.0]], [bed, [-1.0, -1.0]]]),
    )


def test_a_capacity_claim_on_a_scalar_is_refused_at_its_write() -> None:
    with pytest.raises(VTCWriteRefusalError) as caught:
        compile_vtc_affordance_occupancy([_heal_claiming_a_slot()], {"slot_owner": OCCUPANCY}, affordance_ids=["bed", "hospital"])
    (refusal,) = caught.value.refusals
    assert (refusal.kind, refusal.origin_key, refusal.origin) == ("type", "actions:HEAL:writes[0]", None)
    assert "capacity_claim on 'slot_owner', a scalar with no slot axis" in refusal.message
    assert "claim_if_free" in refusal.message


def test_constant_affordance_claim_fills_only_the_claimed_rows_elements() -> None:
    action = _affordance_action(
        action_id=20,
        name="CLAIM",
        source_affordance="bed",
        writes=[_write(variable_id="owner", expression="7.0", composition="claim_if_free")],
    )
    target = VTCWriteTarget(VariableScope.AFFORDANCE, "vecNf", (2,), bounds=None, expression=None)
    program = compile_vtc_affordance_occupancy([action], {"owner": target}, affordance_ids=["bed", "job"])
    initial = torch.full((3, 2, 2), -1.0)
    initial[1, 0] = torch.tensor([4.0, 5.0])
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([20, 20, 0]),
        vfs_state={"owner": initial},
        active_mask=torch.ones(3, dtype=torch.bool),
        device=torch.device("cpu"),
        draws=None,
    ).values
    expected = initial.clone()
    expected[0, 0] = 7.0
    assert torch.equal(updated["owner"], expected)
