"""Real composer scale controls; ENV retirement and runtime admission are separate."""

import pytest
import torch

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.drive import (
    authored_drive,
    lethal_terminal,
    pay_every_terminal,
    step_term,
    synthetic_context,
    synthetic_program,
)
from townlet.universe.compilers.rewards import RewardRuntime
from townlet.universe.compilers.terminals import CompiledTerminals

# One lethal terminal: a world whose winner is 0 ends on this step and is paid its 0.0 term.
_TERMINALS = CompiledTerminals((lethal_terminal("energy"),), (0,))


def _engine(base: float, modifier: float) -> RewardRuntime:
    config = authored_drive(
        extrinsic=[step_term("alive", "1.0")],
        intrinsic=declare_intrinsic("rnd", scope="shared", base_weight=base, weight=repr(float(modifier))),
        shaping=[step_term("completed_bed", "0.1", when='completed("Bed")')],
    )
    program = synthetic_program(
        pay_every_terminal(config, _TERMINALS), meters=("energy",), affordances=("Bed",), terminals=_TERMINALS, gamma=0.99
    )
    return program.bind(worlds=2, device=torch.device("cpu"))


def _inputs() -> dict:
    return {
        # Both worlds complete Bed on the step, so the completion bonus pays its 0.1 on every live lane.
        "context": None,
        "winner": torch.tensor([-1, -1]),
        "active": torch.tensor([True, True]),
        "intrinsic_raw": torch.tensor([2.0, 2.0], dtype=torch.float32),
        "runtime_intrinsic_scale": torch.tensor([0.5, 0.25], dtype=torch.float32),
    }


def _apply(engine: RewardRuntime, inputs: dict):
    context = synthetic_context(engine.program, worlds=2, meters={"energy": torch.full((2,), 0.8)}, completed={"Bed": (True, True)})
    step = engine.apply(context, draws=lambda: None, phi_entry=None, **{name: value for name, value in inputs.items() if name != "context"})
    return step.delivered, step.intrinsic_weight, step.components


def _end(inputs: dict, lane: int) -> None:
    """``lane`` ends on this step at the lethal terminal."""
    inputs["winner"][lane] = 0


# Breaks caught: ignored/doubled scale, folded drive base, bypassed compiled modifier,
# or scale incorrectly applied to real extrinsic/shaping. Expectations are hand-derived.
@pytest.mark.parametrize(
    ("raw", "scale", "base", "modifier", "want_intrinsic", "want_total", "want_raw_base"),
    [
        (2.0, 0.5, 0.25, 2.0, 0.5, 1.6, 0.5),
        (2.0, 0.0, 0.25, 2.0, 0.0, 1.1, 0.5),
        (2.0, 1.0, 0.25, 2.0, 1.0, 2.1, 0.5),
        (2.0, 0.5, 0.5, 2.0, 1.0, 2.1, 1.0),
        (2.0, 0.5, 0.25, 1.0, 0.25, 1.35, 0.5),
        (1.0, 0.5, 0.25, 2.0, 0.25, 1.35, 0.25),
    ],
)
def test_real_program_composes_independent_factors(raw, scale, base, modifier, want_intrinsic, want_total, want_raw_base):
    inputs = _inputs()
    inputs["intrinsic_raw"].fill_(raw)
    inputs["runtime_intrinsic_scale"].fill_(scale)
    total, weights, components = _apply(_engine(base, modifier), inputs)

    torch.testing.assert_close(total, torch.full((2,), want_total))
    torch.testing.assert_close(weights, torch.full((2,), modifier))
    torch.testing.assert_close(components["extrinsic"], torch.ones(2).double())
    torch.testing.assert_close(components["shaping"], torch.full((2,), 0.1).double())
    torch.testing.assert_close(components["intrinsic"], torch.full((2,), want_intrinsic).double())
    torch.testing.assert_close(components["intrinsic_raw"], torch.full((2,), want_raw_base))
    torch.testing.assert_close(components["provider_intrinsic_raw"], torch.full((2,), raw))
    torch.testing.assert_close(components["runtime_intrinsic_scale"], torch.full((2,), scale))


# Breaks caught: using one scalar/mean scale for the population or masking provenance
# as though a terminal winner established ENV retirement/inactive-entry behavior.
@pytest.mark.parametrize("terminal", [False, True])
def test_full_population_scale_and_terminal_diagnostics(terminal):
    inputs = _inputs()
    inputs["runtime_intrinsic_scale"] = torch.tensor([0.5, 0.0])
    if terminal:
        _end(inputs, 1)
    total, weights, components = _apply(_engine(0.25, 2.0), inputs)

    torch.testing.assert_close(total, torch.tensor([1.6, 0.0 if terminal else 1.1]))
    torch.testing.assert_close(components["intrinsic"], torch.tensor([0.5, 0.0]).double())
    torch.testing.assert_close(components["extrinsic"], torch.tensor([1.0, 0.0 if terminal else 1.0]).double())
    torch.testing.assert_close(components["shaping"], torch.tensor([0.1, 0.0 if terminal else 0.1]).double())
    torch.testing.assert_close(weights, torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(components["intrinsic_raw"], torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(components["provider_intrinsic_raw"], torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(components["runtime_intrinsic_scale"], torch.tensor([0.5, 0.0]))


def test_done_masks_nonzero_intrinsic_without_erasing_diagnostics():
    inputs = _inputs()
    _end(inputs, 1)
    total, weights, components = _apply(_engine(0.25, 2.0), inputs)

    torch.testing.assert_close(total, torch.tensor([1.6, 0.0]))
    torch.testing.assert_close(components["intrinsic"], torch.tensor([0.5, 0.0]).double())
    torch.testing.assert_close(components["runtime_intrinsic_scale"], torch.tensor([0.5, 0.25]))
    torch.testing.assert_close(components["provider_intrinsic_raw"], torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(components["intrinsic_raw"], torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(weights, torch.tensor([2.0, 2.0]))


# Break caught: restoring an implicit old-caller default instead of requiring scale.
def test_scale_is_required_at_the_composer_entry():
    inputs = _inputs()
    del inputs["runtime_intrinsic_scale"]
    with pytest.raises(TypeError, match="runtime_intrinsic_scale"):
        _apply(_engine(0.25, 2.0), inputs)


# Breaks caught: broadcasting malformed scale, coercion, nonfinite/negative acceptance,
# or computing on the wrong device. Meta supplies a CPU-host-independent mismatch.
@pytest.mark.parametrize(
    ("scale", "error"),
    [
        pytest.param(0.5, TypeError, id="python-scalar"),
        pytest.param([0.5, 0.5], TypeError, id="python-list"),
        pytest.param(None, TypeError, id="none"),
        pytest.param(torch.tensor(0.5), ValueError, id="rank-zero"),
        pytest.param(torch.tensor([0.5]), ValueError, id="short"),
        pytest.param(torch.tensor([0.5, 0.5, 0.5]), ValueError, id="long"),
        pytest.param(torch.tensor([[0.5], [0.5]]), ValueError, id="rank-two"),
        pytest.param(torch.ones(2, dtype=torch.float64), TypeError, id="float64"),
        pytest.param(torch.ones(2, dtype=torch.int64), TypeError, id="integer"),
        pytest.param(torch.ones(2, dtype=torch.bool), TypeError, id="bool"),
        pytest.param(torch.tensor([float("nan"), 0.5]), ValueError, id="nan"),
        pytest.param(torch.tensor([0.5, float("inf")]), ValueError, id="positive-infinity"),
        pytest.param(torch.tensor([float("-inf"), 0.5]), ValueError, id="negative-infinity"),
        pytest.param(torch.tensor([0.5, -0.01]), ValueError, id="negative"),
        pytest.param(torch.empty(2, device="meta"), RuntimeError, id="wrong-device"),
    ],
)
def test_program_rejects_malformed_runtime_scale(scale, error):
    inputs = _inputs()
    inputs["runtime_intrinsic_scale"] = scale
    with pytest.raises(error, match="runtime_intrinsic_scale"):
        _apply(_engine(0.25, 2.0), inputs)


# Breaks caught: input mutation, borrowed provenance storage, or aliased diagnostics
# that let caller/observer writes change another component or the canonical reward.
@pytest.mark.parametrize("provenance", ["provider_intrinsic_raw", "runtime_intrinsic_scale"])
def test_inputs_and_provenance_components_have_owned_storage(provenance):
    inputs = _inputs()
    before = {name: value.clone() for name, value in inputs.items() if name != "context"}
    total, weights, components = _apply(_engine(0.25, 2.0), inputs)
    outputs = {"total": total, "weights": weights, **components}
    saved = {name: value.clone() for name, value in outputs.items()}
    for name, value in before.items():
        torch.testing.assert_close(inputs[name], value)

    inputs["intrinsic_raw"].fill_(31.0)
    inputs["runtime_intrinsic_scale"].fill_(37.0)
    for name, value in outputs.items():
        torch.testing.assert_close(value, saved[name])

    components[provenance].fill_(99.0)
    torch.testing.assert_close(inputs["intrinsic_raw"], torch.full((2,), 31.0))
    torch.testing.assert_close(inputs["runtime_intrinsic_scale"], torch.full((2,), 37.0))
    for name, value in outputs.items():
        if name != provenance:
            torch.testing.assert_close(value, saved[name])


# Breaks caught: detached snapshots used in composition, in-place edits to leaves,
# scale applied twice, or terminal masking that leaks intrinsic gradients.
def test_runtime_scaling_preserves_autograd_and_terminal_mask():
    inputs = _inputs()
    inputs["intrinsic_raw"] = torch.tensor([2.0, 4.0], requires_grad=True)
    inputs["runtime_intrinsic_scale"] = torch.tensor([0.5, 0.25], requires_grad=True)
    _end(inputs, 1)
    total, _, components = _apply(_engine(0.25, 2.0), inputs)
    total.sum().backward()

    torch.testing.assert_close(total, torch.tensor([1.6, 0.0]))
    torch.testing.assert_close(inputs["intrinsic_raw"].grad, torch.tensor([0.25, 0.0]))
    torch.testing.assert_close(inputs["runtime_intrinsic_scale"].grad, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(inputs["intrinsic_raw"], torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(inputs["runtime_intrinsic_scale"], torch.tensor([0.5, 0.25]))
    assert components["provider_intrinsic_raw"].requires_grad
    assert components["runtime_intrinsic_scale"].requires_grad
