"""Read the final values of one batch of worlds without running the simulation again."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from townlet.config.measures_config import EpisodeLength, FinalVariable, MeasureConfig, TerminalRate
from townlet.config.terminals_config import TerminalOutcome
from townlet.identity import identity
from townlet.training.episode import CompletionReason, LaneOutcome, completion_success

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.universe.compiled import CompiledUniverse


@dataclass(frozen=True, slots=True)
class WorldEnding:
    world_id: str
    reason: CompletionReason
    terminal_id: str | None
    terminal_outcome: TerminalOutcome | None
    live_transitions: int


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


def _variable(env: VectorizedHamletEnv, name: str, source: FinalVariable) -> torch.Tensor:
    tensor = env.vfs_registry.get(source.variable, reader="engine")
    if tensor.shape != (len(env.world_ids),) or tensor.dtype != torch.float32:
        raise ValueError(f"Measure '{name}' requires one float32 scalar per world from '{source.variable}'")
    return tensor.detach()


def _sample(declaration: MeasureConfig, end: WorldEnding, variable: float | None) -> float | None:
    """One scoring rule for the lane at close and the published batch."""
    if completion_success(end.reason, end.terminal_id, end.terminal_outcome) is None:
        return None
    source = declaration.source
    if isinstance(source, FinalVariable):
        assert variable is not None
        return variable
    if isinstance(source, EpisodeLength):
        return float(end.live_transitions)
    if isinstance(source, TerminalRate):
        return float(end.terminal_id == source.terminal)
    return float(end.terminal_outcome == source.outcome)


def lane_progress(
    level: CompiledUniverse.LevelMetadata, env: VectorizedHamletEnv, index: int, end: WorldEnding
) -> tuple[str | None, Literal["higher", "lower"] | None, float | None]:
    """Pin the selected measure alongside the owned terminal and reward readings."""
    name = level.settings.progress_measure
    if name is None:
        return None, None, None
    declaration = level.progress_declaration
    assert declaration is not None
    source = declaration.source
    value = None
    if isinstance(source, FinalVariable) and completion_success(end.reason, end.terminal_id, end.terminal_outcome) is not None:
        value = env.vfs_registry.read_world_scalar(source.variable, world=index, reader="engine")
    return name, declaration.better, _sample(declaration, end, value)


def validate_progress(level: CompiledUniverse.LevelMetadata, batch: EpisodeMeasures | None, events: tuple[LaneOutcome, ...]) -> None:
    """A stale lane reading must not train the schedule or be published under another score."""
    name = level.settings.progress_measure
    if name is None:
        if any(event.progress_measure is not None for event in events):
            raise ValueError("Lane progress disagrees with the unmeasured episode")
        return
    if batch is None:
        raise ValueError(f"Missing progress reading for {name!r}")
    row = next((reading for reading in batch.readings if reading.name == name), None)
    if row is None:
        raise ValueError(f"Missing progress reading for {name!r}")
    direction = row.declaration.better
    for index, event in enumerate(events):
        expected = row.by_lane[index]
        if (event.progress_measure, event.progress_better, event.progress_value) != (name, direction, expected):
            raise ValueError(f"Lane progress disagrees with the measured episode for {event.world_id!r}")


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
    variables: dict[str, list[float]] = {}
    readings = []
    for name, declaration in declarations.items():
        source = declaration.source
        values = None
        if isinstance(source, FinalVariable):
            if source.variable not in variables:
                variables[source.variable] = _variable(env, name, source).tolist()
            values = variables[source.variable]
        by_lane = tuple(_sample(declaration, end, values[i] if values is not None else None) for i, end in enumerate(endings))
        samples = [value for value in by_lane if value is not None]
        if not all(map(math.isfinite, samples)):
            raise ValueError(f"Measure '{name}' requires finite samples")
        readings.append(MeasureReading(name, declaration, by_lane, _aggregate(declaration, samples), len(samples)))
    return EpisodeMeasures(digest, env.world_ids, tuple(readings))
