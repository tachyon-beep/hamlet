"""Focused tests for the public-metadata compiler boundary.

The metadata DTOs carry facts derived from declarations, not inferred from a meter's name.
"""

from __future__ import annotations

import dataclasses

import pytest

from townlet.config.affordances_v2_config import AffordanceParamConfig, AffordancesV2Config
from townlet.config.bars_v2_config import MeterDepletionConfig, MeterRecoveryConfig, ResolvedMeter
from townlet.config.variables_config import VariableDeclaration, VariablesConfig
from townlet.universe.compilers.metadata import MetadataCompiler
from townlet.universe.dto import AffordanceInfo, MeterInfo


def _metadata_compiler() -> MetadataCompiler:
    return MetadataCompiler(
        schema_version="test",
        compiler_version="test",
        get_git_sha=lambda: "sha",
    )


def _affordances(*named_costs: tuple[str, dict[str, float]]) -> AffordancesV2Config:
    return AffordancesV2Config.model_construct(
        affordances=[AffordanceParamConfig.model_construct(name=name, costs=costs) for name, costs in named_costs]
    )


def test_metadata_dtos_carry_no_constant_or_name_derived_fields() -> None:
    assert [f.name for f in dataclasses.fields(AffordanceInfo)] == ["id", "name"]
    assert [f.name for f in dataclasses.fields(MeterInfo)] == ["name", "index", "initial_value", "description"]


def test_affordance_metadata_is_declaration_ordered_identity() -> None:
    metadata = _metadata_compiler().build_affordance_metadata(_affordances(("REST", {}), ("WORK", {"energy": 0.1})))

    assert metadata.affordances == (AffordanceInfo(id="REST", name="REST"), AffordanceInfo(id="WORK", name="WORK"))


def test_affordance_metadata_does_not_depend_on_what_the_currency_meter_is_called() -> None:
    compiler = _metadata_compiler()

    as_money = compiler.build_affordance_metadata(_affordances(("EAT", {"money": 2.5})))
    as_credits = compiler.build_affordance_metadata(_affordances(("EAT", {"credits": 2.5})))

    assert as_money == as_credits


def _meters(**initials: float) -> list[ResolvedMeter]:
    depletion = MeterDepletionConfig(passive=0.0, move=0.0, interact=0.0)
    recovery = MeterRecoveryConfig(natural=0.0)
    return [
        ResolvedMeter(name, value, 0.0, 1.0, depletion, recovery, lethal_min=False, lethal_max=False) for name, value in initials.items()
    ]


def _variables(*names: str) -> VariablesConfig:
    declarations = [VariableDeclaration.model_construct(id=name, profile=None, description=f"{name} meter") for name in names]
    return VariablesConfig.model_construct(declarations=declarations)


def test_meter_metadata_takes_initial_value_and_description_from_the_declared_variable() -> None:
    metadata = _metadata_compiler().build_meter_metadata(_meters(energy=0.9, health=0.5), _variables("health", "energy"))

    assert metadata.meters == (
        MeterInfo(name="energy", index=0, initial_value=0.9, description="energy meter"),
        MeterInfo(name="health", index=1, initial_value=0.5, description="health meter"),
    )


def test_meter_metadata_has_no_silent_description_fallback() -> None:
    with pytest.raises(KeyError, match="health"):
        _metadata_compiler().build_meter_metadata(_meters(energy=0.9, health=0.5), _variables("energy"))
