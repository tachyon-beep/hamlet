"""Affordance DTO stages must match the paths ActionExecutor can execute."""

from __future__ import annotations

from collections import UserDict

import pytest

from townlet.config.affordances_v2_config import AffordanceParamConfig


def _affordance(
    interaction_type: str,
    *,
    interactions: dict[str, list[dict]] | None = None,
) -> AffordanceParamConfig:
    return AffordanceParamConfig(
        name="TEST",
        interaction_type=interaction_type,
        duration_ticks=None if interaction_type == "instant" else 2,
        interactions={
            "on_start": [],
            "per_tick": [],
            "on_completion": [],
            **({} if interactions is None else interactions),
        },
        available_when="true",
        requires="true",
    )


@pytest.mark.parametrize(
    ("interaction_type", "interactions"),
    (
        pytest.param("instant", {"on_completion": [{"modify": "energy", "value": "0.0"}]}, id="instant-completion"),
        pytest.param("multi_tick", {"on_start": [{"modify": "energy", "value": "0.0"}]}, id="multi-start"),
    ),
)
def test_unreachable_stage_declaration_refuses(interaction_type: str, interactions: dict[str, list[dict]]) -> None:
    with pytest.raises(ValueError, match="unreachable|does not execute"):
        _affordance(interaction_type, interactions=interactions)


@pytest.mark.parametrize("stage", ["on_early_exit", "on_failure"])
@pytest.mark.parametrize("mapping_type", [dict, UserDict])
def test_removed_interaction_stage_refuses_even_when_empty(stage: str, mapping_type: type) -> None:
    authored = _affordance("instant").model_dump()
    authored["interactions"] = mapping_type({**authored["interactions"], stage: []})
    with pytest.raises(ValueError, match=f"Extra inputs.*{stage}"):
        AffordanceParamConfig.model_validate(authored)


@pytest.mark.parametrize("interaction_type", ("instant", "multi_tick"))
def test_reachable_stage_matrix_is_admitted(interaction_type: str) -> None:
    interactions: dict[str, list[dict]] = {}
    if interaction_type == "instant":
        interactions["on_start"] = [{"modify": "energy", "value": "0.0"}]
    if interaction_type == "multi_tick":
        interactions["per_tick"] = [{"modify": "energy", "value": "0.0"}]
        interactions["on_completion"] = [{"modify": "energy", "value": "0.0"}]

    result = _affordance(interaction_type, interactions=interactions)

    assert result.interaction_type == interaction_type


@pytest.mark.parametrize("duration_ticks", (0, -1))
def test_multi_tick_duration_must_be_positive_at_authoring_boundary(duration_ticks: int) -> None:
    with pytest.raises(ValueError, match="duration_ticks|greater than 0"):
        AffordanceParamConfig(
            name="TEST",
            interaction_type="multi_tick",
            duration_ticks=duration_ticks,
            interactions={
                "on_start": [],
                "per_tick": [{"modify": "energy", "value": "0.0"}],
                "on_completion": [],
            },
            available_when="true",
            requires="true",
        )
