"""Focused tests for the public-metadata compiler boundary.

The metadata DTOs carry facts derived from declarations, not inferred from a variable's name.
"""

from __future__ import annotations

import dataclasses

from townlet.config.affordances_v2_config import AffordanceParamConfig, AffordancesV2Config
from townlet.universe.compilers.metadata import MetadataCompiler
from townlet.universe.dto import AffordanceInfo


def _metadata_compiler() -> MetadataCompiler:
    return MetadataCompiler(
        schema_version="test",
        compiler_version="test",
        get_git_sha=lambda: "sha",
    )


def _affordances(*named_requirements: tuple[str, str]) -> AffordancesV2Config:
    return AffordancesV2Config.model_construct(
        affordances=[AffordanceParamConfig.model_construct(name=name, requires=requires) for name, requires in named_requirements]
    )


def test_metadata_dtos_carry_no_constant_or_name_derived_fields() -> None:
    assert [f.name for f in dataclasses.fields(AffordanceInfo)] == ["id", "name"]


def test_affordance_metadata_is_declaration_ordered_identity() -> None:
    metadata = _metadata_compiler().build_affordance_metadata(_affordances(("REST", "true"), ("WORK", "energy >= 0.1")))

    assert metadata.affordances == (AffordanceInfo(id="REST", name="REST"), AffordanceInfo(id="WORK", name="WORK"))


def test_affordance_metadata_does_not_depend_on_what_the_currency_meter_is_called() -> None:
    compiler = _metadata_compiler()

    as_money = compiler.build_affordance_metadata(_affordances(("EAT", "money >= 2.5")))
    as_credits = compiler.build_affordance_metadata(_affordances(("EAT", "credits >= 2.5")))

    assert as_money == as_credits
