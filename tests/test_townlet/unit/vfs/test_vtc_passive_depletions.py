"""Tests for VTC passive depletion rules."""

import pytest
import torch

from townlet.vfs import vtc
from townlet.vfs.vtc_kernels import apply_passive_depletion


def test_compile_vtc_passive_depletions_emits_rule_metadata() -> None:
    """Meter passive depletion should compile into explicit VTC overwrite rules."""
    assert hasattr(vtc, "compile_vtc_passive_depletions"), "VTC passive depletion compiler is required"

    program = vtc.compile_vtc_passive_depletions(
        [
            {
                "name": "energy",
                "recovery": {"natural": 0.0},
                "depletion": {"passive": 0.1},
                "bounds": {"min": 0.0, "max": 1.0},
            }
        ]
    )

    assert len(program.rules) == 1
    rule = program.rules[0]
    assert rule.rule_id == "passive:energy"
    assert rule.kind == "passive_depletion"
    assert rule.source_variable_id == "energy"
    assert rule.variable_id == "energy"
    assert rule.expression == "bar.energy - 0.1 + 0.0"
    assert rule.condition is None
    assert rule.composition == "overwrite"
    assert rule.phase == "apply_passive_depletion"
    assert rule.clamp == (0.0, 1.0)
    assert rule.telemetry_label == "passive_depletion:energy"
    assert rule.passive_rate == 0.1


def test_vtc_passive_depletions_apply_authored_decay_clamp_and_masking() -> None:
    """Passive depletion applies authored rates, clamps, and preserves inactive agents."""
    assert hasattr(vtc, "compile_vtc_passive_depletions"), "VTC passive depletion compiler is required"

    program = vtc.compile_vtc_passive_depletions(
        [
            {"name": "energy", "recovery": {"natural": 0.0}, "depletion": {"passive": 0.1}, "bounds": {"min": 0.0, "max": 1.0}},
            {"name": "health", "recovery": {"natural": 0.0}, "depletion": {"passive": 0.0}, "bounds": {"min": 0.0, "max": 1.0}},
        ]
    )
    bars_state = {
        "energy": torch.tensor([0.5, 0.05, 0.9], dtype=torch.float32),
        "health": torch.tensor([1.0, 0.5, 0.2], dtype=torch.float32),
    }
    active_mask = torch.tensor([True, True, False])

    updated = program.apply(
        bars_state=bars_state,
        active_mask=active_mask,
        device=torch.device("cpu"),
    )

    assert updated["energy"].tolist() == pytest.approx([0.4, 0.0, 0.9])
    assert updated["health"].tolist() == pytest.approx([1.0, 0.5, 0.2])


def test_natural_recovery_and_lane_depletion_share_one_clamp() -> None:
    program = vtc.compile_vtc_passive_depletions(
        [{"name": "energy", "recovery": {"natural": 0.2}, "depletion": {"passive": 0.1}, "bounds": {"min": 0.0, "max": 1.0}}]
    )
    values = torch.tensor([0.95, 0.05, 0.4])
    updated = program.apply(
        bars_state={"energy": values},
        active_mask=torch.tensor([True, True, False]),
        device=values.device,
    )
    torch.testing.assert_close(updated["energy"], torch.tensor([1.0, 0.15, 0.4]))


def _energy_program(*, rate: float = 0.1) -> vtc.VTCPassiveDepletionProgram:
    return vtc.compile_vtc_passive_depletions(
        [{"name": "energy", "recovery": {"natural": 0.0}, "depletion": {"passive": rate}, "bounds": {"min": 0.0, "max": 1.0}}]
    )


def test_vector_refuses_target_bar_with_extra_dimension() -> None:
    bars = {"energy": torch.ones((2, 1))}
    with pytest.raises(ValueError, match="energy.*world"):
        _energy_program().apply(
            bars_state=bars,
            active_mask=torch.ones(2, dtype=torch.bool),
            device=torch.device("cpu"),
        )
    torch.testing.assert_close(bars["energy"], torch.ones((2, 1)))


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int32))
def test_authored_kernel_preserves_rounding_in_active_lanes(dtype) -> None:
    values = torch.tensor([1, 1], dtype=dtype)
    active = torch.tensor([True, False])
    rate = 0.05
    delta = torch.full((2,), rate, dtype=torch.float64)
    target_dtype = dtype if values.is_floating_point() else torch.float32
    expected = torch.where(active, (values - delta.to(target_dtype)).clamp(0, 1), values)
    scripted = torch.jit.script(apply_passive_depletion)
    for kernel in (apply_passive_depletion, scripted):
        torch.testing.assert_close(kernel(values, active, rate, 0.0, 0.0, 1.0), expected, rtol=0, atol=0)
