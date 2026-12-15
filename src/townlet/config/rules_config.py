"""Configuration DTOs for the ``rules`` declaration (a level family with a pack default).

Every behavior is explicit. A nullable priority, write phase, or audit label
uses null to request a documented derivation. The compiler consumes these
models directly, including the distinction between null and a numeric priority.

A rule declares no ``reads``: what it reads is derived from its expression and
condition ASTs at compile time. A rule has no ``kind``: the
family is the general declarative per-tick VFS dynamic, and telemetry identifies
a rule by its id.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from townlet.config.errors import DuplicateIdentifierError
from townlet.vfs.schema import MAX_WRITE_PRIORITY, WritePriority

__all__ = [
    "TransitionRuleConfig",
    "TransitionRuleWriteConfig",
    "RulesConfig",
    "effective_rule_sources",
]


def _nonblank_condition(value: str) -> str:
    if not value.strip():
        raise ValueError("condition must be null or a non-empty expression")
    return value


_Condition = Annotated[str, AfterValidator(_nonblank_condition)] | None


class TransitionRuleWriteConfig(BaseModel):
    """One variable write carried by a transition rule.

    A null phase inherits the rule phase. A null priority adds the write index
    to the rule's effective priority. A null label selects rule_id:variable_id.
    Masking follows the target variable's declared scope: an agent target on each
    active agent's row, a global or affordance target in each world while that world's
    agent is active (the batch is independent single-agent worlds, S1).

    The compiler proves the expression's and condition's shape against the target
    scope: a global target takes scalars, an agent target scalar or agent-shaped
    values, an affordance target scalar or affordance-shaped ones.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, revalidate_instances="always")

    variable_id: str = Field(
        min_length=1,
        description="ID of the VFS variable to write to",
    )

    expression: str = Field(
        min_length=1,
        description="Expression evaluated through the VTC expression runtime",
    )

    composition: Literal[
        "overwrite",
        "additive_delta",
        "multiplicative_modifier",
        "min",
        "max",
        "priority_write",
    ] = Field(
        description=(
            "How to compose this write with other writes targeting the same variable in the same phase. "
            "The occupancy claims (claim_if_free, capacity_claim) are action-write only."
        ),
    )

    condition: _Condition = Field(
        description="Optional predicate gating this write, combined with the rule-level condition. Pass null for unconditional writes.",
    )

    clamp: tuple[float, float] | None = Field(
        description="Optional inclusive post-write bounds. Pass null when no clamp applies.",
    )

    phase: str | None = Field(
        min_length=1,
        description="Transition phase override, or null to inherit the rule phase.",
    )

    priority: WritePriority | None = Field(
        description="Ordering key, or null for the rule priority plus this write's zero-based index.",
    )

    telemetry_label: str | None = Field(
        json_schema_extra={"identity": False},
        min_length=1,
        description="Diagnostic label, or null to derive rule_id:variable_id.",
    )

    @field_validator("clamp")
    @classmethod
    def validate_clamp(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and value[0] > value[1]:
            raise ValueError("clamp lower bound must be <= upper bound")
        return value


class TransitionRuleConfig(BaseModel):
    """One declarative per-tick transition rule: condition-gated writes to VFS variables."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, revalidate_instances="always")

    id: str = Field(
        min_length=1,
        description="Unique rule identifier, carried into telemetry labels",
    )

    phase: str = Field(
        min_length=1,
        description="Transition phase inherited by writes whose phase is null.",
    )

    condition: _Condition = Field(
        description="Optional rule-level predicate combined with each write's condition. Pass null for unconditional rules.",
    )

    writes: tuple[TransitionRuleWriteConfig, ...] = Field(
        min_length=1,
        description="Variable writes this rule performs",
    )

    priority: WritePriority | None = Field(
        description="Ordering key, or null for this rule's zero-based declaration index.",
    )

    @model_validator(mode="after")
    def validate_rule(self) -> TransitionRuleConfig:
        if self.priority is not None:
            for index, write in enumerate(self.writes):
                if write.priority is None and self.priority + index > MAX_WRITE_PRIORITY:
                    raise ValueError(f"Rule {self.id!r} write {index} derives a priority above {MAX_WRITE_PRIORITY}")
        return self


class RulesConfig(BaseModel):
    """Top-level schema for the ``rules`` declaration.

    ``rules`` is a level family with a pack default: a pack-scope declaration applies to
    every level that does not declare its own, and a level's declaration replaces the
    pack's whole, with no merge. The declaration uses its required ``rules:`` wrapper (see
    ``townlet.universe.declarations``); ``version`` is a structural header that fragments
    must agree on.
    """

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = Field(description="Config schema version")

    rules: tuple[TransitionRuleConfig, ...] = Field(
        description="Declarative transition rules compiled into the transition schedule",
    )

    @model_validator(mode="after")
    def validate_unique_rule_ids(self) -> RulesConfig:
        seen: set[str] = set()
        for rule in self.rules:
            if rule.id in seen:
                raise DuplicateIdentifierError(f"Duplicate transition rule id '{rule.id}'")
            seen.add(rule.id)
        return self


def effective_rule_sources(rules: RulesConfig | None) -> tuple[TransitionRuleConfig, ...]:
    """The level's own rules, the inherited pack declaration, or none when undeclared."""
    if rules is None:
        return ()
    return rules.rules
