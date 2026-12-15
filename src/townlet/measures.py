"""Read the final values of one batch of worlds without running the simulation again."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from townlet.config.measures_config import FinalVariable, MeasureConfig, TerminalRate
from townlet.config.terminals_config import TerminalOutcome
from townlet.identity import identity
from townlet.training.episode import CompletionReason, completion_success

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.universe.compiled import CompiledUniverse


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


def checked_measures(level: CompiledUniverse.LevelMetadata) -> tuple[str, dict[str, MeasureConfig]] | None:
    """Snapshot the declared map and verify its stamp, including an absent declaration."""
    selected = level.measures
    if selected is None:
        if level.measures_hash is not None:
            raise ValueError("Missing measurement declarations for the compiled measures_hash")
        return None
    declarations = dict(selected.measures)
    digest = identity(declarations)
    if digest != level.measures_hash:
        raise ValueError("Measurement declarations disagree with the compiled measures_hash")
    return digest, declarations


def measure_episode(
    level: CompiledUniverse.LevelMetadata, env: VectorizedHamletEnv, outcomes: Iterable[WorldEnding]
) -> EpisodeMeasures | None:
    """Read the physical rows in order, including worlds that ended early.

    An authored terminal or a cap contributes one sample. External cuts have no
    sample, including for variable sources. No expression is re-evaluated.
    """
    selected = checked_measures(level)
    if selected is None:
        return None
    digest, declarations = selected
    endings = tuple(outcomes)
    if tuple(end.world_id for end in endings) != env.world_ids:
        raise ValueError("Measure outcomes must match the environment's world order")
    counted = tuple(completion_success(end.reason, end.terminal_id, end.terminal_outcome) is not None for end in endings)
    variables: dict[str, list[float]] = {}
    readings = []
    for name, declaration in declarations.items():
        source = declaration.source
        if isinstance(source, FinalVariable):
            if source.variable not in variables:
                tensor = env.vfs_registry.get(source.variable, reader="engine")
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
    return EpisodeMeasures(digest, env.world_ids, tuple(readings))
