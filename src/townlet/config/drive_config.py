"""The drive declaration: a level's reward as authored terms.

A drive is two ordered lists of terms, ``extrinsic`` and ``shaping``, each booked to the ledger
column it names. A term is a checked expression pair:
``when`` gates it (``"true"`` for unconditional) and ``value`` is what it pays. ``kind`` says on
which transitions it may pay:

- ``step``: every transition of a world live on entry on which no terminal fired;
- ``terminal``: the transition on which the named authored terminal wins;
- ``potential`` (shaping only): every transition of a world live on entry, paying
  ``gamma * Phi(s') - Phi(s)`` with ``Phi(s') := 0`` when a terminal fired. ``value`` is Phi, a
  function of state alone, so a potential has no ``when``; gamma is the level learner's
  ``learner.algorithm.gamma``, bound by the compiler.

The compiler lowers each level's drive to its reward program
(``universe/compilers/rewards.py``); every name and type is checked there, at the term's origin.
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
    """Pays ``value`` where ``when`` holds, on every transition of a live world that no terminal ended."""

    kind: Literal["step"]
    id: str = Field(pattern=TERM_ID_PATTERN)
    when: Expression
    value: Expression


class TerminalTerm(_Drive):
    """Pays ``value`` where ``when`` holds, on the transition the authored terminal ``terminal`` wins."""

    kind: Literal["terminal"]
    id: str = Field(pattern=TERM_ID_PATTERN)
    terminal: str = Field(pattern=TERMINAL_ID_PATTERN)
    when: Expression
    value: Expression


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
    """A level's extrinsic and shaping terms, each list summed in authored order.

    Example::

        drive:
          extrinsic:
          - {id: alive, kind: step, when: "true", value: "0.01 + 0.5 * energy"}
          - {id: arrived, kind: terminal, terminal: goal, when: "true", value: "1.0"}
          shaping:
          - {id: slept, kind: step, when: 'completed("SLEEP")', value: "0.1"}
          - {id: toward_eat, kind: potential, value: '-distance_to_affordance("EAT")'}
    """

    extrinsic: list[ExtrinsicTerm]
    shaping: list[ShapingTerm]
