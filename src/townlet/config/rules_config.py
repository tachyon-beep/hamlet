"""Configuration DTOs for the ``rules`` declaration (a level family with a pack default).

This is the parse-time gate in front of the VTC transition-rule compiler
(townlet.vfs.vtc.compile_vtc_transition_rules). The compiler validates rule
semantics; this layer enforces the authoring contract: extra="forbid" so a stray
or typo'd key fails at parse instead of silently changing behaviour, and
nullable behavioural fields (condition, clamp, effect) that must be set
explicitly per the No-Defaults Principle. Fields the compiler derives when
absent (write-level phase/priority/telemetry_label, rule-level priority) are
computed values and may be omitted.

A rule declares no ``reads``: what it reads is derived from its expression and
condition ASTs at compile time (VFS round-2 S8). A rule has no ``kind``: the
family is the general declarative per-tick VFS dynamic, and telemetry identifies
a rule by its id.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "TransitionRuleConfig",
    "TransitionRuleWriteConfig",
    "RulesConfig",
    "effective_rule_sources",
]


class TransitionRuleWriteConfig(BaseModel):
    """One variable write carried by a transition rule.

    Mirrors townlet.vfs.schema.WriteSpec's grammar, with two differences the
    transition-rule compiler defines: phase/priority/telemetry_label are derived
    from the owning rule when omitted, and effect labels the write for telemetry.
    Masking follows the target variable's declared scope: an agent target on each
    active agent's row, a global or affordance target in each world while that world's
    agent is active (the batch is independent single-agent worlds, S1).

    The compiler proves the expression's and condition's shape against the target
    scope: a global target takes scalars, an agent target scalar or agent-shaped
    values, an affordance target scalar or affordance-shaped ones.
    """

    model_config = ConfigDict(extra="forbid")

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
        "clamp",
        "priority_write",
        "last_write_wins",
    ] = Field(
        description=(
            "How to compose this write with other writes targeting the same variable in the same phase. "
            "The occupancy claims (claim_if_free, capacity_claim) are action-write only."
        ),
    )

    condition: str | None = Field(
        description="Optional predicate gating this write, combined with the rule-level condition. Pass null for unconditional writes.",
    )

    clamp: tuple[float, float] | None = Field(
        description="Optional inclusive post-write bounds. Pass null when no clamp applies.",
    )

    effect: str | None = Field(
        json_schema_extra={"identity": False},
        description="Effect label (e.g. trust_delta), used in derived telemetry labels. Pass null when unlabelled.",
    )

    phase: str | None = Field(
        default=None,
        description="Transition phase override; inherits the rule's phase when omitted (computed)",
    )

    priority: int | None = Field(
        default=None,
        ge=0,
        description="Ordering key override within the phase; derived from the rule when omitted (computed)",
    )

    telemetry_label: str | None = Field(
        json_schema_extra={"identity": False},
        default=None,
        min_length=1,
        description="Audit label override; derived as rule_id:effect (or rule_id:variable_id) when omitted (computed)",
    )

    @model_validator(mode="after")
    def validate_write(self) -> TransitionRuleWriteConfig:
        if self.condition is not None and not self.condition.strip():
            raise ValueError("condition must be null or a non-empty expression")
        if self.clamp is not None:
            low, high = self.clamp
            if low > high:
                raise ValueError("clamp lower bound must be <= upper bound")
        return self


class TransitionRuleConfig(BaseModel):
    """One declarative per-tick transition rule: condition-gated writes to VFS variables."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        min_length=1,
        description="Unique rule identifier, carried into telemetry labels",
    )

    phase: str = Field(
        min_length=1,
        description="Transition phase the rule's writes default to (canonically after_effects)",
    )

    condition: str | None = Field(
        description="Optional rule-level predicate combined with each write's condition. Pass null for unconditional rules.",
    )

    writes: tuple[TransitionRuleWriteConfig, ...] = Field(
        min_length=1,
        description="Variable writes this rule performs",
    )

    priority: int | None = Field(
        default=None,
        ge=0,
        description="Ordering key within the phase; derived from declaration order when omitted (computed)",
    )

    @model_validator(mode="after")
    def validate_rule(self) -> TransitionRuleConfig:
        if self.condition is not None and not self.condition.strip():
            raise ValueError("condition must be null or a non-empty expression")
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
                raise ValueError(f"Duplicate transition rule id '{rule.id}'")
            seen.add(rule.id)
        return self

    def rule_sources(self) -> tuple[dict[str, Any], ...]:
        """Compiler-facing dump for compile_vtc_transition_rules.

        Computed fields are omitted rather than passed as None: the compiler
        stringifies a present-but-None phase, so absence is the only correct
        encoding for "derive this".
        """
        return tuple(rule.model_dump(exclude_none=True) for rule in self.rules)


def effective_rule_sources(rules: RulesConfig | None) -> tuple[dict[str, Any], ...]:
    """A level's effective rules (its own declaration, or the pack's) as the compiler takes them; none when undeclared."""
    if rules is None:
        return ()
    return rules.rule_sources()
