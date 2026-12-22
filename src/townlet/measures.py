"""Read the final values of one batch of worlds without running the simulation again."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from townlet.config.measures_config import EpisodeLength, FinalExpression, FinalVariable, MeasureConfig, TerminalRate
from townlet.training.episode import CompletionReason, LaneOutcome, eligible_outcome, require_terminal_ending
from townlet.universe.families import FAMILIES, HashContext
from townlet.vfs.namespace import SymbolKind
from townlet.world.expression.checked import Expr
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import BoundLiterals, FoldedEvaluator
from townlet.world.expression.frame import Frame

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.universe.compiled import CompiledUniverse


@dataclass(frozen=True, slots=True)
class WorldEnding:
    world_id: str
    reason: CompletionReason
    terminal_id: str | None
    live_transitions: int

    def __post_init__(self) -> None:
        require_terminal_ending(self.reason, self.terminal_id)
        if type(self.live_transitions) is not int or self.live_transitions < 0:
            raise ValueError("World ending requires a nonnegative number of live transitions")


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
        return {row.name: {"value": row.value, "samples": row.samples, "excluded": len(row.by_lane) - row.samples} for row in self.readings}

    def for_lane(self, lane: int) -> dict[str, Any]:
        return {
            **self.metadata(),
            "world_count": len(self.world_ids),
            "aggregates": self.aggregates(),
            "measures": {row.name: row.by_lane[lane] for row in self.readings},
        }

    def attach_worlds(self, worlds: list[dict[str, Any]]) -> None:
        for index, (expected, world) in enumerate(zip(self.world_ids, worlds, strict=True)):
            if world["world_id"] != expected:
                raise ValueError("Measures disagree with the world order of the episode")
            world["measures"] = {row.name: row.by_lane[index] for row in self.readings}


def aggregate_samples(declaration: MeasureConfig, samples: list[float]) -> float | None:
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
    family = next(family for family in FAMILIES if family.key == "measures")
    try:
        digest = family.hash(selected, HashContext({}, level.level_expressions, level.level_name, None, {}), level=True)
    except (KeyError, ValueError) as error:
        raise ValueError("Invalid measurement declaration for the compiled measures_hash") from error
    if digest is None or digest != level.measures_hash:
        raise ValueError("Measurement declarations disagree with the compiled measures_hash")
    return digest, declarations


def _variable(env: VectorizedHamletEnv, name: str, source: FinalVariable) -> torch.Tensor:
    tensor = env.vfs_registry.get(source.variable, reader="engine")
    if tensor.shape != (len(env.world_ids),) or tensor.dtype != torch.float32:
        raise ValueError(f"Measure '{name}' requires one float32 scalar per world from '{source.variable}'")
    return tensor.detach()


class MeasurementRuntime:
    """Evaluate each filter and selected reading while its actual final state is still available."""

    def __init__(self, level: CompiledUniverse.LevelMetadata, worlds: int, device: torch.device) -> None:
        self.frame = Frame(worlds, ())
        selection = checked_measures(level)
        self.declarations: dict[str, MeasureConfig]
        self.digest: str | None
        if selection is None:
            self.digest, self.declarations = None, {}
        else:
            self.digest, self.declarations = selection
        self.filters: dict[str, Expr] = {}
        self.expressions: dict[str, Expr] = {}
        for name, declaration in self.declarations.items():
            key = f"levels/{level.level_name}/measures:{name}"
            self.filters[name] = level.level_expressions[f"{key}.select"]
            if isinstance(declaration.source, FinalExpression):
                self.expressions[name] = level.level_expressions[f"{key}.source.expression"]
        self.literals = BoundLiterals((expr.ast for expr in (*self.filters.values(), *self.expressions.values())), device=device)
        self.selected = {name: torch.zeros(worlds, device=device, dtype=torch.bool) for name in self.declarations}
        self.values = {name: torch.zeros(worlds, device=device, dtype=torch.float64) for name in self.declarations}
        self.caps_complete = False

    def reset(self) -> None:
        self.caps_complete = False
        for selection in self.selected.values():
            selection.zero_()
        for values in self.values.values():
            values.zero_()

    def _evaluate(self, env: VectorizedHamletEnv, expr: Expr, live: torch.Tensor) -> torch.Tensor:
        reads = {}
        for symbol in expr.reads:
            if symbol.kind == SymbolKind.LOCAL:
                value = env.event_value(symbol.spelling)
            else:
                value = env.vfs_registry.get(symbol.name, reader="engine")
            reads[symbol.spelling] = (symbol, self.frame.place(value, "world", symbol.element_rank))
        context = ExecutionContext(
            self.frame,
            reads,
            env.device,
            None,
            None,
            None,
            None,
            None,
            substrate=None,
            variable_bounds=env.vfs_registry.variable_bounds,
            day_length=env.vfs_registry.day_length,
            interactions=None,
            collection_read=None,
        )
        evaluator = FoldedEvaluator(self.frame, context, self.literals)
        try:
            return evaluator.settled_live(expr.ast, site=expr.origin.pointer, live=live)
        except ExpressionDomainError as error:
            error.add_note(f"phase=measurement site={expr.origin.pointer}")
            raise

    def capture(self, env: VectorizedHamletEnv, closing: torch.Tensor) -> None:
        """Only closing rows can contribute, including for expression domain checks."""
        for name, declaration in self.declarations.items():
            included = closing & self._evaluate(env, self.filters[name], closing)
            source = declaration.source
            if isinstance(source, FinalVariable):
                value = _variable(env, name, source)
            elif isinstance(source, EpisodeLength):
                value = env.step_counts
            elif isinstance(source, TerminalRate):
                value = env.event_value(f"selected.{source.terminal}")
            else:
                value = self._evaluate(env, self.expressions[name], included)
            self.selected[name] |= included
            self.values[name] = torch.where(included, value.double(), self.values[name])

    def finish_caps(self, env: VectorizedHamletEnv, eligible: torch.Tensor) -> None:
        if not self.caps_complete:
            self.capture(env, eligible & ~env.dones)
            self.caps_complete = True


def lane_progress(
    level: CompiledUniverse.LevelMetadata, env: VectorizedHamletEnv, index: int, end: WorldEnding
) -> tuple[str | None, Literal["higher", "lower"] | None, float | None]:
    """Return the same pinned sample as the report, never the aggregate's empty value."""
    name = level.settings.progress_measure
    if name is None:
        return None, None, None
    declaration = level.progress_declaration
    assert declaration is not None and declaration.better is not None
    runtime = env.measurement_runtime
    if end.reason == "cap":
        # The runner's configured time limit closes all still-live worlds in one vector.
        runtime.finish_caps(env, ~env.dones)
    if not eligible_outcome(end.reason, end.terminal_id) or not runtime.selected[name][index]:
        return name, declaration.better, None
    return name, declaration.better, float(runtime.values[name][index])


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

    A selected terminal or cap contributes one sample. External cuts have no
    sample, including for variable sources. No final expression is re-evaluated.
    """
    selected = checked_measures(level)
    if selected is None:
        return None
    digest, declarations = selected
    endings = tuple(outcomes)
    if tuple(end.world_id for end in endings) != env.world_ids:
        raise ValueError("Measure outcomes must match the environment's world order")
    runtime = env.measurement_runtime
    if runtime.digest != digest:
        raise ValueError("Measurement state disagrees with the compiled measures_hash")
    if any(end.reason == "cap" for end in endings):
        runtime.finish_caps(env, torch.tensor([end.reason == "cap" for end in endings], device=env.device))
    eligible = tuple(eligible_outcome(end.reason, end.terminal_id) for end in endings)
    readings = []
    for name, declaration in declarations.items():
        selected_rows = runtime.selected[name].tolist()
        values = runtime.values[name].tolist()
        by_lane = tuple(value if eligible[i] and selected_rows[i] else None for i, value in enumerate(values))
        samples = [value for value in by_lane if value is not None]
        if not all(map(math.isfinite, samples)):
            raise ValueError(f"Measure '{name}' requires finite samples")
        readings.append(MeasureReading(name, declaration, by_lane, aggregate_samples(declaration, samples), len(samples)))
    return EpisodeMeasures(digest, env.world_ids, tuple(readings))
