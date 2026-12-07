"""The drive declaration: a level's reward as authored terms.

A drive is two ordered lists of terms, ``extrinsic`` and ``shaping``, each booked to the ledger
column it names, plus the intrinsic (curiosity) strategy. A term is a checked expression pair:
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

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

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

    @model_validator(mode="before")
    @classmethod
    def _no_gate(cls, data: Any) -> Any:
        if isinstance(data, dict) and "when" in data:
            raise ValueError(
                "a potential term has no `when`: Phi must be a function of state, paid on every transition. "
                "Put the gate inside Phi, for example value: 'where(<condition>, <phi>, 0.0)'."
            )
        return data


# A potential is shaping only: in ``extrinsic`` its kind is not one of this union's tags.
ExtrinsicTerm = Annotated[StepTerm | TerminalTerm, Field(discriminator="kind")]
ShapingTerm = Annotated[StepTerm | TerminalTerm | PotentialTerm, Field(discriminator="kind")]
DriveTerm = StepTerm | TerminalTerm | PotentialTerm


class IntrinsicConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class RndProviderConfig(IntrinsicConfigModel):
    feature_dim: Annotated[int, Field(gt=0)]
    learning_rate: Annotated[float, Field(gt=0)]
    predictor_batch_size: Annotated[int, Field(gt=0)]


class AdaptiveAnnealingConfig(IntrinsicConfigModel):
    threshold: Annotated[float, Field(gt=0)]
    decay_rate: Annotated[float, Field(gt=0, lt=1)]
    min_weight: Annotated[float, Field(ge=0, le=1)]
    min_survival_fraction: Annotated[float, Field(gt=0, lt=1)]
    survival_window: Annotated[int, Field(ge=2)]


class IcmProviderConfig(IntrinsicConfigModel):
    feature_dim: Annotated[int, Field(gt=0)]
    hidden_dim: Annotated[int, Field(gt=0)]
    learning_rate: Annotated[float, Field(gt=0)]
    inverse_weight: Annotated[float, Field(ge=0)]
    forward_weight: Annotated[float, Field(ge=0)]
    predictor_batch_size: Annotated[int, Field(gt=0)]


class CountProviderConfig(IntrinsicConfigModel):
    quantization_width: Annotated[float, Field(gt=0)]
    max_entries: Annotated[int, Field(gt=0)]


class NoIntrinsicConfig(IntrinsicConfigModel):
    strategy: Literal["none"]


CuriosityScope = Literal["shared", "per_world"]


class CuriosityConfig(IntrinsicConfigModel):
    base_weight: Annotated[float, Field(ge=0, le=1)]
    weight: Expression
    """The intrinsic weight, a numeric expression over the successor state (``"1.0"`` for none)."""
    scope: CuriosityScope
    initial_weight: Annotated[float, Field(ge=0)]


class RndIntrinsicConfig(CuriosityConfig):
    strategy: Literal["rnd"]
    rnd_config: RndProviderConfig


class AdaptiveRndIntrinsicConfig(CuriosityConfig):
    strategy: Literal["adaptive_rnd"]
    rnd_config: RndProviderConfig
    adaptive_config: AdaptiveAnnealingConfig


class IcmIntrinsicConfig(CuriosityConfig):
    strategy: Literal["icm"]
    icm_config: IcmProviderConfig


class CountIntrinsicConfig(CuriosityConfig):
    strategy: Literal["count_based"]
    count_config: CountProviderConfig


IntrinsicStrategyConfig = Annotated[
    NoIntrinsicConfig | RndIntrinsicConfig | AdaptiveRndIntrinsicConfig | IcmIntrinsicConfig | CountIntrinsicConfig,
    Field(discriminator="strategy"),
]
INTRINSIC_CONFIG_ADAPTER: TypeAdapter[IntrinsicStrategyConfig] = TypeAdapter(IntrinsicStrategyConfig)


class DriveConfig(_Drive):
    """A level's reward: ``(extrinsic + intrinsic) + shaping``, each list summed in authored order.

    Example::

        drive:
          extrinsic:
          - {id: alive, kind: step, when: "true", value: "0.01 + 0.5 * bar.energy"}
          - {id: arrived, kind: terminal, terminal: goal, when: "true", value: "1.0"}
          shaping:
          - {id: slept, kind: step, when: 'completed("SLEEP")', value: "0.1"}
          - {id: toward_eat, kind: potential, value: '-distance_to_affordance("EAT")'}
          intrinsic: {strategy: none}
    """

    extrinsic: list[ExtrinsicTerm]
    shaping: list[ShapingTerm]
    intrinsic: IntrinsicStrategyConfig
