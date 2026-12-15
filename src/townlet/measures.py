"""Read the final values of one batch of worlds without running the simulation again."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from townlet.config.measures_config import FinalVariable, MeasureConfig, TerminalRate
from townlet.config.terminals_config import TerminalOutcome
from townlet.identity import identity
from townlet.training.episode import CompletionReason, completion_success

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse
    from townlet.vfs.registry import VariableRegistry


@dataclass(frozen=True, slots=True)
class WorldEnding:
    world_id: str
    reason: CompletionReason
    terminal_id: str | None
    terminal_outcome: TerminalOutcome | None


@dataclass(frozen=True, slots=True)
class MeasureReading:
    name: str
    declaration: MeasureConfig
    by_lane: tuple[float | None, ...]
    value: float | None
    samples: int


@dataclass(frozen=True, slots=True)
class EpisodeMeasures:
    """An owned reading in the same order as the committed world outcomes."""

    digest: str
    world_ids: tuple[str, ...]
    readings: tuple[MeasureReading, ...]

    def metadata(self) -> dict[str, Any]:
        return {
            "measures_hash": self.digest,
            "measure_declarations": {row.name: row.declaration.model_dump(mode="json") for row in self.readings},
        }

    def aggregates(self) -> dict[str, dict[str, float | int | None]]:
        return {row.name: {"value": row.value, "samples": row.samples} for row in self.readings}

    def attach_worlds(self, worlds: list[dict[str, Any]]) -> None:
        for index, (expected, world) in enumerate(zip(self.world_ids, worlds, strict=True)):
            if world["world_id"] != expected:
                raise ValueError("Measures disagree with the world order of the episode")
            world["measures"] = {row.name: row.by_lane[index] for row in self.readings}


def _aggregate(declaration: MeasureConfig, samples: list[float]) -> float | None:
    if not samples:
        return declaration.empty
    match declaration.aggregate.by:
        case "mean":
            return math.fsum(samples) / len(samples)
        case "min":
            return min(samples)
        case "max":
            return max(samples)


def measure_episode(
    level: CompiledUniverse.LevelMetadata, registry: VariableRegistry, endings: tuple[WorldEnding, ...]
) -> EpisodeMeasures | None:
    """Read each requested scalar once, including frozen rows of worlds that ended early.

    An authored terminal or a cap contributes one sample. External cuts have no
    sample, including for variable sources. No variable expression is re-evaluated.
    """
    if level.measures is None:
        return None
    # The declaration models are frozen, but the enclosing name map can still be edited.
    # Bind the exact entries sampled here to the compiler's wrapper identity.
    declarations = dict(level.measures.measures)
    digest = identity(declarations)
    if digest != level.measures_hash:
        raise ValueError("Measurement declarations disagree with the compiled measures_hash")
    counted = tuple(completion_success(end.reason, end.terminal_id, end.terminal_outcome) is not None for end in endings)
    variables: dict[str, list[float]] = {}
    readings = []
    for name, declaration in declarations.items():
        source = declaration.source
        if isinstance(source, FinalVariable):
            if source.variable not in variables:
                tensor = registry.get(source.variable, reader="engine")
                if tensor.shape != (len(endings),) or tensor.dtype != torch.float32:
                    raise ValueError(f"Measure '{name}' requires one float32 scalar per world from '{source.variable}'")
                variables[source.variable] = tensor.detach().tolist()
            values = variables[source.variable]
        elif isinstance(source, TerminalRate):
            values = [float(end.terminal_id == source.terminal) for end in endings]
        else:
            values = [float(end.terminal_outcome == source.outcome) for end in endings]
        by_lane = tuple(value if include else None for value, include in zip(values, counted, strict=True))
        samples = [value for value in by_lane if value is not None]
        if not all(map(math.isfinite, samples)):
            raise ValueError(f"Measure '{name}' requires finite samples")
        readings.append(MeasureReading(name, declaration, by_lane, _aggregate(declaration, samples), len(samples)))
    return EpisodeMeasures(digest, tuple(end.world_id for end in endings), tuple(readings))
