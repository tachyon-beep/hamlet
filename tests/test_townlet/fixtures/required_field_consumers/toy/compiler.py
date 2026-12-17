"""Compile the toy family into the product the runtime executes."""

from dataclasses import dataclass

from toy.declarations import ToyConfig, ToyStepConfig
from toy.hashing import digest

KNOWN_TARGETS = frozenset({"alpha", "beta"})


@dataclass(frozen=True)
class CompiledStep:
    key: str
    delta: float
    order: int
    caption: str
    unused_slot: int


@dataclass(frozen=True)
class Diagnostic:
    """A diagnostic record. Its text is tested while a report is laid out."""

    text: str

    def wraps(self) -> bool:
        if len(self.text) > 80:
            return True
        return False


class ToyRefusalError(ValueError):
    def __init__(self, reasons: tuple[str, ...]) -> None:
        self.reasons = reasons
        super().__init__("; ".join(reasons))


def _resolve(name: str, prefix: str) -> tuple[str | None, str | None]:
    """The target, or the reason there is none."""
    if name in KNOWN_TARGETS:
        return name, None
    return None, f"{prefix}: unknown target"


def compile_steps(config: ToyConfig) -> tuple[tuple[CompiledStep, ...], tuple[Diagnostic, ...]]:
    compiled: list[CompiledStep] = []
    diagnostics: list[Diagnostic] = []
    for step in config.steps:
        label = f"step {step.note}"
        target, refusal = _resolve(step.name, label)
        if refusal is not None:
            raise ToyRefusalError((refusal,))
        if target == "alpha":
            continue
        diagnostics.append(Diagnostic(text=step.hint))
        compiled.append(CompiledStep(key=step.name, delta=step.amount, order=step.rank, caption=step.badge, unused_slot=step.parked))
    return tuple(compiled), tuple(diagnostics)


def step_identity(step: ToyStepConfig) -> str:
    return digest(step.stamp)
