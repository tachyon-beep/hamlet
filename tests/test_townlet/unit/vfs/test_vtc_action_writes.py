"""Tests for compiling VTC ActionConfig writes into masked tensor updates."""

import pytest
import torch

from townlet.environment.action_config import ActionConfig
from townlet.vfs.schema import VariableScope, WriteSpec
from townlet.vfs.transition_graph import TransitionPhaseGraph
from townlet.vfs.vtc import VTCWriteRefusalError, VTCWriteTarget, compile_vtc_action_writes, compile_vtc_action_writes_with_phase_graph


def _write(
    *,
    variable_id: str,
    expression: str,
    condition: str | None,
    composition: str,
    clamp: tuple[float, float] | None,
) -> WriteSpec:
    return _write_with_metadata(
        variable_id=variable_id,
        expression=expression,
        condition=condition,
        composition=composition,
        phase="after_interactions",
        priority=0,
        clamp=clamp,
        telemetry_label=f"{variable_id}_test_write",
    )


def _write_with_metadata(
    *,
    variable_id: str,
    expression: str,
    condition: str | None,
    composition: str,
    phase: str,
    priority: int,
    clamp: tuple[float, float] | None,
    telemetry_label: str,
) -> WriteSpec:
    return WriteSpec(
        variable_id=variable_id,
        expression=expression,
        condition=condition,
        composition=composition,
        phase=phase,
        priority=priority,
        clamp=clamp,
        telemetry_label=telemetry_label,
    )


def _action(*, action_id: int, name: str, writes: list[WriteSpec]) -> ActionConfig:
    return ActionConfig(
        id=action_id,
        name=name,
        type="passive",
        delta=None,
        enabled=True,
        description=None,
        icon=None,
        source="custom",
        source_affordance=None,
        writes=writes,
    )


def _agent_scopes(action: ActionConfig) -> dict[str, VTCWriteTarget]:
    """Every target in these kernel tests is per-agent float storage."""
    return {write.variable_id: VTCWriteTarget(VariableScope.AGENT, "scalar", (), bounds=None, expression=None) for write in action.writes}


def test_vtc_action_writes_applies_write_only_to_selected_active_agents() -> None:
    action = _action(
        action_id=2,
        name="REST",
        writes=[
            _write(
                variable_id="energy",
                expression="energy + 0.25",
                condition=None,
                composition="overwrite",
                clamp=None,
            )
        ],
    )

    program = compile_vtc_action_writes([action], _agent_scopes(action))
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([2, 0, 2]),
        vfs_state={"energy": torch.tensor([0.1, 0.2, 0.3])},
        active_mask=torch.tensor([True, True, False]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    assert torch.allclose(updated["energy"], torch.tensor([0.35, 0.2, 0.3]))


def test_vtc_action_writes_combines_action_mask_with_condition() -> None:
    action = _action(
        action_id=3,
        name="RECOVER",
        writes=[
            _write(
                variable_id="energy",
                expression="energy + 0.4",
                condition="energy < 0.5",
                composition="overwrite",
                clamp=(0.0, 1.0),
            )
        ],
    )

    program = compile_vtc_action_writes([action], _agent_scopes(action))
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([3, 3, 3]),
        vfs_state={"energy": torch.tensor([0.2, 0.8, 0.4])},
        active_mask=torch.tensor([True, True, True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    assert torch.allclose(updated["energy"], torch.tensor([0.6, 0.8, 0.8]))


def test_vtc_action_writes_can_target_meter_bars() -> None:
    action = _action(
        action_id=11,
        name="REST",
        writes=[
            _write(
                variable_id="energy",
                expression="energy + 0.25",
                condition=None,
                composition="overwrite",
                clamp=(0.0, 1.0),
            )
        ],
    )

    program = compile_vtc_action_writes(
        [action], {"energy": VTCWriteTarget(VariableScope.AGENT, "scalar", (), bounds=(0.0, 1.0), expression=None)}
    )
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([11, 0]),
        vfs_state={"energy": torch.tensor([0.2, 0.3])},
        active_mask=torch.tensor([True, True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    assert torch.allclose(updated["energy"], torch.tensor([0.45, 0.3]))


def test_vtc_action_writes_composes_additive_and_multiplicative_writes() -> None:
    action = _action(
        action_id=4,
        name="STACK",
        writes=[
            _write_with_metadata(
                variable_id="energy",
                expression="0.2",
                condition=None,
                composition="additive_delta",
                phase="after_interactions",
                priority=0,
                clamp=None,
                telemetry_label="energy_add_one",
            ),
            _write_with_metadata(
                variable_id="energy",
                expression="0.15",
                condition=None,
                composition="additive_delta",
                phase="after_interactions",
                priority=1,
                clamp=None,
                telemetry_label="energy_add_two",
            ),
            _write_with_metadata(
                variable_id="fatigue",
                expression="0.5",
                condition=None,
                composition="multiplicative_modifier",
                phase="after_interactions",
                priority=0,
                clamp=None,
                telemetry_label="fatigue_half",
            ),
            _write_with_metadata(
                variable_id="fatigue",
                expression="0.8",
                condition=None,
                composition="multiplicative_modifier",
                phase="after_interactions",
                priority=1,
                clamp=None,
                telemetry_label="fatigue_decay",
            ),
        ],
    )

    program = compile_vtc_action_writes([action], _agent_scopes(action))
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([4, 0]),
        vfs_state={"energy": torch.tensor([0.7, 0.7]), "fatigue": torch.tensor([2.0, 2.0])},
        active_mask=torch.tensor([True, True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    # The two deltas on energy fold onto the snapshot in ascending value order (0.15, then 0.2)
    # and nothing clamps them here: the runner clamps a bounded target once at its commit, and
    # an authored clamp on a shared additive write refuses at compile.
    folded = (torch.tensor(0.7) + torch.tensor(0.15)) + torch.tensor(0.2)
    assert torch.equal(updated["energy"], torch.stack([folded, torch.tensor(0.7)]))
    assert torch.allclose(updated["fatigue"], torch.tensor([0.8, 2.0]))


def test_vtc_action_writes_composes_min_max_and_clamped_overwrite() -> None:
    action = _action(
        action_id=5,
        name="BOUNDS",
        writes=[
            _write(
                variable_id="floor_value",
                expression="0.4",
                condition=None,
                composition="max",
                clamp=None,
            ),
            _write(
                variable_id="cap_value",
                expression="0.7",
                condition=None,
                composition="min",
                clamp=None,
            ),
            _write(
                variable_id="energy",
                expression="energy + 0.5",
                condition=None,
                composition="overwrite",
                clamp=(0.0, 1.0),
            ),
        ],
    )

    program = compile_vtc_action_writes([action], _agent_scopes(action))
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([5, 0]),
        vfs_state={
            "floor_value": torch.tensor([0.2, 0.2]),
            "cap_value": torch.tensor([0.9, 0.9]),
            "energy": torch.tensor([0.8, 0.8]),
        },
        active_mask=torch.tensor([True, True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    assert torch.allclose(updated["floor_value"], torch.tensor([0.4, 0.2]))
    assert torch.allclose(updated["cap_value"], torch.tensor([0.7, 0.9]))
    assert torch.allclose(updated["energy"], torch.tensor([1.0, 0.8]))


@pytest.mark.parametrize("composition", ["claim_if_free", "capacity_claim"])
def test_a_claim_on_an_agent_row_refuses_at_compile(composition: str) -> None:
    """An occupancy claim writes a source-affordance row of affordance-scoped state.

    On an agent row it was a different program: `capacity_claim` counted claims across the
    whole batch, so one world's claim used up another world's capacity (S1).
    """
    action = _action(
        action_id=14,
        name="JOIN_QUEUE",
        writes=[
            _write_with_metadata(
                variable_id="has_queue_slot",
                expression="1.0",
                condition=None,
                composition=composition,
                phase="after_interactions",
                priority=0,
                clamp=(0.0, 2.0),
                telemetry_label="queue_slot_claim",
            )
        ],
    )

    with pytest.raises(VTCWriteRefusalError, match="occupancy claim writes its action's source-affordance row"):
        compile_vtc_action_writes([action], _agent_scopes(action))


def test_vtc_action_writes_resolves_priority_and_ordered_overwrites() -> None:
    action = _action(
        action_id=6,
        name="CONFLICT",
        writes=[
            _write_with_metadata(
                variable_id="winner",
                expression="0.1",
                condition=None,
                composition="priority_write",
                phase="after_interactions",
                priority=10,
                clamp=None,
                telemetry_label="low_priority",
            ),
            _write_with_metadata(
                variable_id="winner",
                expression="0.9",
                condition=None,
                composition="priority_write",
                phase="after_interactions",
                priority=20,
                clamp=None,
                telemetry_label="high_priority",
            ),
            _write_with_metadata(
                variable_id="status",
                expression="0.2",
                condition=None,
                composition="overwrite",
                phase="after_interactions",
                priority=0,
                clamp=None,
                telemetry_label="status_first",
            ),
            _write_with_metadata(
                variable_id="status",
                expression="0.7",
                condition=None,
                composition="overwrite",
                phase="after_interactions",
                priority=10,
                clamp=None,
                telemetry_label="status_last",
            ),
        ],
    )

    program = compile_vtc_action_writes([action], _agent_scopes(action))
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([6, 0]),
        vfs_state={"winner": torch.tensor([0.0, 0.0]), "status": torch.tensor([0.0, 0.0])},
        active_mask=torch.tensor([True, True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    assert torch.allclose(updated["winner"], torch.tensor([0.9, 0.0]))
    assert torch.allclose(updated["status"], torch.tensor([0.7, 0.0]))


def test_vtc_action_writes_reads_phase_snapshot_before_committing_writes() -> None:
    action = _action(
        action_id=7,
        name="ATOMIC",
        writes=[
            _write_with_metadata(
                variable_id="energy",
                expression="energy + 1.0",
                condition=None,
                composition="overwrite",
                phase="after_interactions",
                priority=0,
                clamp=None,
                telemetry_label="energy_increment",
            ),
            _write_with_metadata(
                variable_id="satiation",
                expression="energy * 10.0",
                condition=None,
                composition="overwrite",
                phase="after_interactions",
                priority=1,
                clamp=None,
                telemetry_label="snapshot_reader",
            ),
        ],
    )

    program = compile_vtc_action_writes([action], _agent_scopes(action))
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([7]),
        vfs_state={"energy": torch.tensor([1.0]), "satiation": torch.tensor([0.0])},
        active_mask=torch.tensor([True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    assert torch.allclose(updated["energy"], torch.tensor([2.0]))
    assert torch.allclose(updated["satiation"], torch.tensor([10.0]))


def test_vtc_action_writes_refuses_a_vector_result_on_a_scalar_target_at_compile() -> None:
    action = _action(
        action_id=12,
        name="BAD_SHAPE",
        writes=[
            _write_with_metadata(
                variable_id="energy",
                expression="energy + 1.0",
                condition=None,
                composition="overwrite",
                phase="after_interactions",
                priority=0,
                clamp=None,
                telemetry_label="valid_energy_increment",
            ),
            _write_with_metadata(
                variable_id="energy",
                expression="one_hot(agent_id, 3)",
                condition=None,
                composition="overwrite",
                phase="after_interactions",
                priority=1,
                clamp=None,
                telemetry_label="invalid_status_one_hot",
            ),
        ],
    )

    # one_hot type-checks to a vecNf ([agents, 3]); a scalar target admits int and
    # float only, so the shape mismatch is refused at compile, never at the phase commit.
    with pytest.raises(VTCWriteRefusalError, match="invalid_status_one_hot.*vecNf.*declared scalar"):
        compile_vtc_action_writes([action], _agent_scopes(action))


def test_vtc_action_writes_uses_spec_phase_order_not_lexical_order() -> None:
    action = _action(
        action_id=8,
        name="ORDER",
        writes=[
            _write_with_metadata(
                variable_id="energy",
                expression="energy + 1.0",
                condition=None,
                composition="overwrite",
                phase="before_movement",
                priority=0,
                clamp=None,
                telemetry_label="ingest_increment",
            ),
            _write_with_metadata(
                variable_id="energy",
                expression="energy * 10.0",
                condition=None,
                composition="overwrite",
                phase="after_movement",
                priority=0,
                clamp=None,
                telemetry_label="advance_scale",
            ),
        ],
    )

    program = compile_vtc_action_writes([action], _agent_scopes(action))
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([8]),
        vfs_state={"energy": torch.tensor([1.0])},
        active_mask=torch.tensor([True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    assert torch.allclose(updated["energy"], torch.tensor([20.0]))


def test_vtc_action_writes_accepts_configured_transition_phase_order() -> None:
    action = _action(
        action_id=9,
        name="CUSTOM_ORDER",
        writes=[
            _write_with_metadata(
                variable_id="energy",
                expression="energy + 1.0",
                condition=None,
                composition="overwrite",
                phase="phase_a",
                priority=0,
                clamp=None,
                telemetry_label="phase_a_increment",
            ),
            _write_with_metadata(
                variable_id="energy",
                expression="energy * 10.0",
                condition=None,
                composition="overwrite",
                phase="phase_b",
                priority=0,
                clamp=None,
                telemetry_label="phase_b_scale",
            ),
        ],
    )
    phase_graph = TransitionPhaseGraph(("phase_b", "phase_a"), "phase_a")

    program = compile_vtc_action_writes_with_phase_graph([action], _agent_scopes(action), phase_graph)
    updated = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([9]),
        vfs_state={"energy": torch.tensor([1.0])},
        active_mask=torch.tensor([True]),
        device=torch.device("cpu"),
        draws=None,
    ).values

    assert torch.allclose(updated["energy"], torch.tensor([11.0]))


def test_vtc_action_writes_rejects_unconfigured_transition_phase() -> None:
    action = _action(
        action_id=10,
        name="UNKNOWN_PHASE",
        writes=[
            _write_with_metadata(
                variable_id="energy",
                expression="energy + 1.0",
                condition=None,
                composition="overwrite",
                phase="unconfigured_phase",
                priority=0,
                clamp=None,
                telemetry_label="unknown_phase_increment",
            )
        ],
    )

    with pytest.raises(VTCWriteRefusalError, match="'unconfigured_phase', which is not a transition phase"):
        compile_vtc_action_writes([action], _agent_scopes(action))


def test_vtc_action_writes_refuse_phases_that_run_without_actions() -> None:
    action = _action(
        action_id=11,
        name="LATE",
        writes=[
            _write_with_metadata(
                variable_id="energy",
                expression="energy + 1.0",
                condition=None,
                composition="overwrite",
                phase="tick",
                priority=0,
                clamp=None,
                telemetry_label="late_increment",
            )
        ],
    )

    with pytest.raises(VTCWriteRefusalError, match="runs without the tick's actions") as refusal:
        compile_vtc_action_writes([action], _agent_scopes(action))
    assert [r.origin_key for r in refusal.value.refusals] == ["actions:LATE:writes[0]"]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("ingest_actions", "before_movement"),
        ("advance_global_time", "before_movement"),
        ("compute_action_legality_masks", "before_movement"),
        ("apply_movement_and_wait_costs", "after_movement"),
        ("apply_action_costs", "after_access"),
        ("apply_action_effects", "after_interactions"),
        ("apply_completion_bonuses", "after_completions"),
    ],
)
def test_vtc_action_write_at_a_renamed_phase_refuses_naming_the_new_name(old: str, new: str) -> None:
    action = _action(
        action_id=12,
        name="RENAMED",
        writes=[
            _write_with_metadata(
                variable_id="energy",
                expression="energy + 1.0",
                condition=None,
                composition="overwrite",
                phase=old,
                priority=0,
                clamp=None,
                telemetry_label="renamed_increment",
            )
        ],
    )

    with pytest.raises(VTCWriteRefusalError, match=f"unknown phase '{old}', which is not a transition phase; write '{new}'"):
        compile_vtc_action_writes([action], _agent_scopes(action))


def test_action_compiler_revalidates_typed_writes() -> None:
    write = _write(variable_id="energy", expression="0.25", condition=None, composition="overwrite", clamp=None)
    action = _action(action_id=2, name="REST", writes=[write])
    action.writes[0].composition = "clamp"
    with pytest.raises(ValueError, match="composition"):
        compile_vtc_action_writes([action], _agent_scopes(action))
