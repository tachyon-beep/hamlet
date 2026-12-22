"""BAC reward program identified by the selected brain.

A drive names its ``id``, the transition scope for ``novelty``, the final ``delivery``
expression and two ordered lists of terms, ``extrinsic`` and ``shaping``. Each list
contributes to its own ledger column. Ordinary and terminal terms contribute
``value * weight`` where ``when`` holds. The term's ``kind`` determines eligibility.

- ``step``: every live transition or only continuing transitions, as declared;
- ``terminal``: the transition on which the named authored terminal wins;
- ``potential`` (shaping only): every transition of a world live on entry, paying
  ``gamma * Phi(s') - Phi(s)`` with ``Phi(s') := 0`` when a terminal fired. ``value`` is Phi, a
  function of state alone. A potential has no ``when`` or independent weight. Gamma is the level learner's
  ``learner.algorithm.gamma``, bound by the compiler.

The compiler lowers each level's drive to its reward program
(``universe/compilers/rewards.py``). Every name and type is checked there, at the term's origin.
No field has a default.
"""

from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ModelWrapValidatorHandler, ValidationError, model_validator
from pydantic_core import InitErrorDetails

from townlet.config.errors import located_error
from townlet.config.terminals_config import TERMINAL_ID_PATTERN

TERM_ID_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"

Expression = Annotated[str, Field(min_length=1)]


class _Drive(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class StepTerm(_Drive):
    """Pays the weighted value where the authored transition scope and predicate hold."""

    kind: Literal["step"]
    eligibility: Literal["live", "continuing"]
    id: str = Field(pattern=TERM_ID_PATTERN)
    when: Expression
    value: Expression
    weight: Expression


class TerminalTerm(_Drive):
    """Pays ``value`` where ``when`` holds, on the transition the authored terminal ``terminal`` wins."""

    kind: Literal["terminal"]
    id: str = Field(pattern=TERM_ID_PATTERN)
    terminal: str = Field(pattern=TERMINAL_ID_PATTERN)
    when: Expression
    value: Expression
    weight: Expression


class PotentialTerm(_Drive):
    """Pays ``gamma * Phi(s') - Phi(s)`` on every transition of a live world, ``Phi(s') := 0`` on an ending one.

    ``value`` is Phi. It has no ``when``: gating belongs inside Phi (``where(...)``), so that Phi
    stays a function of state. Shaping only.
    """

    kind: Literal["potential"]
    id: str = Field(pattern=TERM_ID_PATTERN)
    value: Expression

    @model_validator(mode="wrap")
    @classmethod
    def _no_gate(cls, data: Any, validate: ModelWrapValidatorHandler[Self]) -> Self:
        if not isinstance(data, Mapping) or "when" not in data:
            return validate(data)
        error = ValueError(
            "a potential term has no `when`: Phi must be a function of state, paid on every transition. "
            "Put the gate inside Phi, for example value: 'where(<condition>, <phi>, 0.0)'."
        )
        issues: list[InitErrorDetails] = [{"type": "value_error", "loc": ("when",), "input": data["when"], "ctx": {"error": error}}]
        # Validate the other fields too, without a second generic extra-key error for the gate.
        try:
            validate({key: value for key, value in data.items() if key != "when"})
        except ValidationError as exc:
            issues.extend(located_error(issue, issue["loc"]) for issue in exc.errors(include_url=False))
        raise ValidationError.from_exception_data(cls.__name__, issues)


# A potential is shaping only: in ``extrinsic`` its kind is not one of this union's tags.
ExtrinsicTerm = Annotated[StepTerm | TerminalTerm, Field(discriminator="kind")]
ShapingTerm = Annotated[StepTerm | TerminalTerm | PotentialTerm, Field(discriminator="kind")]
DriveTerm = StepTerm | TerminalTerm | PotentialTerm


class DriveConfig(_Drive):
    """Ordered contributions and the VFS calculation applied to their subtotal."""

    id: str = Field(pattern=TERM_ID_PATTERN)
    delivery: Expression
    novelty: Literal["live", "continuing"]
    extrinsic: list[ExtrinsicTerm]
    shaping: list[ShapingTerm]
