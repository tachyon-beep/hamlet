"""Numeric representation boundary for the compiled token artifact.

The observation tensor is float32 and every compiler-owned static feature is a bounded
model input.  Finite Python floats are therefore not sufficient: declarations must
survive float32 tensorization without overflow, underflow, or semantic collapse.
"""

from __future__ import annotations

import math

import pytest

from townlet.config.variables_config import VariableDeclaration
from townlet.universe.dto.token_spec import (
    DESCRIPTOR_BLOCK_WIDTH,
    ENCODING_VERSION,
    PAYLOAD_SCHEMAS,
    TOKEN_TRANSPORT_VERSION,
    ExposedVariable,
    SlotBinding,
    TokenSpec,
    bounds_vector,
    build_token_type,
    describe_variable,
)
from townlet.vfs.schema import NormalizationSpec


def _variable(normalization: NormalizationSpec, *, shape: tuple[int, ...] = (), default: float = 0.0) -> ExposedVariable:
    return ExposedVariable(
        id="world.signal",
        scope="global",
        semantic_type="custom",
        type="scalar" if not shape else "tensor1d",
        lifetime="episode",
        default=default,
        shape=shape,
        normalization=normalization,
        bounds=None,
    )


def test_token_spec_refuses_noncanonical_encoding_version() -> None:
    with pytest.raises(ValueError, match=rf"encoding_version.*{ENCODING_VERSION}"):
        TokenSpec(
            types=(),
            position_rank=0,
            transport_version=TOKEN_TRANSPORT_VERSION,
            traits={},
            encoding_version="token-arbitrary",
        )


def test_slot_context_payloads_are_bounded_model_inputs() -> None:
    binding = SlotBinding(slot_index=0, filler_kind="static", filler_ref="EAT", scope=None)
    payload = [0.0] * len(PAYLOAD_SCHEMAS["affordance"])
    payload[PAYLOAD_SCHEMAS["affordance"].index("duration_ticks")] = 1.000001

    with pytest.raises(ValueError, match=r"context payload.*\[-1, 1\]"):
        build_token_type(
            "affordance",
            (binding,),
            slot_context_payloads=(tuple(payload),),
            effect_catalog_contexts=(),
        )


def test_slot_context_payloads_are_canonical_float32_values() -> None:
    binding = SlotBinding(slot_index=0, filler_kind="static", filler_ref="EAT", scope=None)
    payload = [0.0] * len(PAYLOAD_SCHEMAS["affordance"])
    feature_index = PAYLOAD_SCHEMAS["affordance"].index("duration_ticks")
    payload[feature_index] = 0.1

    schema = build_token_type(
        "affordance",
        (binding,),
        slot_context_payloads=(tuple(payload),),
        effect_catalog_contexts=(),
    )

    assert schema.slot_context_payloads[0][feature_index] == pytest.approx(0.1)
    assert schema.slot_context_payloads[0][feature_index] != 0.1


def test_variable_descriptor_saturates_authored_magnitudes_and_element_count() -> None:
    variable = _variable(
        NormalizationSpec(kind="minmax", min=-1.0e20, max=1.0e20, clip=True),
        shape=(1_000_000_000,),
    )

    descriptor = describe_variable(variable, element_index=0, owner_capacity=None)

    assert len(descriptor) == DESCRIPTOR_BLOCK_WIDTH
    assert all(-1.0 <= feature <= 1.0 for feature in descriptor)


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    (
        pytest.param(1.0, 1.00000001, id="ordered-bounds-collapse"),
        pytest.param(-3.0e38, 3.0e38, id="span-overflows"),
    ),
)
def test_variable_refuses_normalization_ranges_whose_float32_arithmetic_is_not_finite_and_ordered(
    minimum: float,
    maximum: float,
) -> None:
    normalization = NormalizationSpec(kind="minmax", min=minimum, max=maximum, clip=True)

    with pytest.raises(ValueError, match=r"float32"):
        describe_variable(_variable(normalization, default=minimum), element_index=0, owner_capacity=None)


@pytest.mark.parametrize(("bounds", "reason"), (((1.0, 1.00000001), "collapse to one value"), ((0.0, 1.0e39), "overflow")))
def test_variable_refuses_bounds_that_change_meaning_in_float32(bounds: tuple[float, float], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        VariableDeclaration(**_bounded_declaration(initial_value=bounds[0], bounds=bounds))


def test_variable_refuses_an_authored_interior_initial_that_collapses_to_a_bound() -> None:
    with pytest.raises(ValueError, match=r"strictly inside its bounds.*float32"):
        VariableDeclaration(**_bounded_declaration(initial_value=1.00000001, bounds=(1.0, 2.0)))
    VariableDeclaration(**_bounded_declaration(initial_value=1.0, bounds=(1.0, 2.0)))


def _bounded_declaration(*, initial_value: float, bounds: tuple[float, float]) -> dict[str, object]:
    return {
        "id": "energy",
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "semantic_type": "custom",
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "initial_value": initial_value,
        "bounds": bounds,
    }


@pytest.mark.parametrize(
    "normalization",
    (
        pytest.param(NormalizationSpec(kind="binary", threshold=1.0e300), id="binary-overflow"),
        pytest.param(NormalizationSpec(kind="cyclical_sin_cos", period=1.0e-50), id="period-underflow"),
        pytest.param(NormalizationSpec(kind="cyclical_sin_cos", period=1.0e-38), id="period-factor-overflow"),
    ),
)
def test_exposed_normalization_refuses_values_not_representable_as_float32(
    normalization: NormalizationSpec,
) -> None:
    with pytest.raises(ValueError, match=r"float32"):
        describe_variable(_variable(normalization), element_index=0, owner_capacity=None)


def test_normalization_range_refuses_bounds_that_collapse_in_float32() -> None:
    normalization = NormalizationSpec(kind="minmax", min=1.0e-50, max=2.0e-50, clip=True)

    with pytest.raises(ValueError, match=r"float32"):
        describe_variable(_variable(normalization, default=1.5e-50), element_index=0, owner_capacity=None)


def test_variable_normalization_refuses_values_not_representable_as_float32() -> None:
    variable = _variable(NormalizationSpec(kind="binary", threshold=1.0e300))

    with pytest.raises(ValueError, match=r"float32"):
        describe_variable(variable, element_index=0, owner_capacity=None)


@pytest.mark.parametrize("bad_default", (1.0e39, -1.0e39, 1.0e-50, -1.0e-50))
def test_exposed_variable_refuses_defaults_that_change_meaning_in_float32(bad_default: float) -> None:
    variable = ExposedVariable(
        id="world.signal",
        scope="global",
        semantic_type="custom",
        type="scalar",
        lifetime="episode",
        default=bad_default,
        shape=(),
        normalization=NormalizationSpec(kind="minmax", min=-1.0, max=1.0, clip=True),
        bounds=None,
    )

    with pytest.raises(ValueError, match=r"default.*float32"):
        describe_variable(variable, element_index=0, owner_capacity=None)


@pytest.mark.parametrize("bounds", ((-3.0e38, 3.0e38), (-1.0e-30, 1.0e-30), (0.0, 1.0)))
def test_bounds_lanes_are_finite_and_bounded_float32(bounds: tuple[float, float]) -> None:
    lanes = bounds_vector(bounds)

    assert all(math.isfinite(feature) and -1.0 <= feature <= 1.0 for feature in lanes)
    assert lanes[0] <= lanes[1]
