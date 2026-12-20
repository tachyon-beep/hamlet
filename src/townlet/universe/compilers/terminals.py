"""Lower level terminal declarations and evaluate their world-local decisions."""

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypedDict

import torch

from townlet.config.terminals_config import TERMINAL_ID_PATTERN
from townlet.universe.ast_codec import encode_ast
from townlet.universe.parsed_pack import ParsedLevel
from townlet.vfs.namespace import Symbol
from townlet.vfs.registry import VariableRegistry
from townlet.world.expression.ast_nodes import ASTNode
from townlet.world.expression.checked import Expr
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.evaluator import BoundLiterals, Evaluator, FoldedEvaluator
from townlet.world.expression.frame import Frame


@dataclass(frozen=True)
class AuthoredTerminal:
    id: str
    predicate: ASTNode
    reads: frozenset[Symbol]


@dataclass(frozen=True)
class TerminalDecision:
    winner: torch.Tensor
    fired_all: torch.Tensor


@dataclass(frozen=True)
class CompiledTerminals:
    entries: tuple[AuthoredTerminal, ...]
    stops: tuple[int, ...]
    """Indices in declared priority order. Every condition can be reported."""
    reads: tuple[Symbol, ...] = field(init=False)

    def __post_init__(self) -> None:
        # One binding per referenced declaration, even when several event predicates
        # read it. Rebuild the plan from the checked expressions on artifact load.
        reads = {symbol for event in self.entries for symbol in event.reads}
        object.__setattr__(self, "reads", tuple(sorted(reads, key=lambda symbol: symbol.spelling)))

    @property
    def bindings(self) -> dict[str, tuple[str, int]]:
        return {
            **{f"event.{entry.id}": ("event", i) for i, entry in enumerate(self.entries)},
            **{f"rose.{entry.id}": ("rose", i) for i, entry in enumerate(self.entries)},
            **{f"selected.{self.entries[i].id}": ("selected", i) for i in self.stops},
        }

    def bind_literals(self, device: torch.device) -> BoundLiterals:
        """Every predicate's literals as tensors on ``device``, for ``apply``."""
        return BoundLiterals((entry.predicate for entry in self.entries), device=device)

    def apply(self, *, registry: VariableRegistry, active: torch.Tensor, literals: BoundLiterals) -> TerminalDecision:
        """Decide each world's winning terminal over the registry state.

        ``literals`` is ``bind_literals(device)``, made once by the caller.
        """
        winner = torch.full_like(active, -1, dtype=torch.int64)
        fired_all = torch.zeros((active.shape[0], len(self.entries)), dtype=torch.bool, device=active.device)
        if not self.entries:
            return TerminalDecision(winner, fired_all)
        frame = Frame(active.shape[0], ())
        reads = {
            symbol.spelling: (symbol, frame.place(registry.get(symbol.name, reader="engine"), "world", symbol.element_rank))
            for symbol in self.reads
        }
        evaluator = FoldedEvaluator(
            frame,
            ExecutionContext(
                frame,
                reads,
                active.device,
                None,
                None,
                None,
                None,
                None,
                substrate=None,
                variable_bounds=registry.variable_bounds,
                day_length=registry.day_length,
                interactions=None,
                collection_read=None,
            ),
            literals,
        )
        for index, entry in enumerate(self.entries):
            fired = active & _row_value(evaluator, entry.predicate, active, site=f"terminal {entry.id} predicate")
            fired_all[:, index] = fired
        for index in self.stops:
            winner = torch.where(fired_all[:, index] & (winner < 0), index, winner)
        return TerminalDecision(winner, fired_all)

    def to_plain(self) -> dict[str, object]:
        return {
            "conditions": [{"id": entry.id, "predicate": encode_ast(entry.predicate)} for entry in self.entries],
            "stops": list(self.stops),
        }


def _row_value(evaluator: Evaluator, ast: ASTNode, active: torch.Tensor, *, site: str) -> torch.Tensor:
    value = evaluator.settled_live(ast, site=site, live=active)
    if value.shape == active.shape:
        return value
    raise ValueError(f"Terminal expression returned {tuple(value.shape)}, expected one value per world")


def lower_terminals(level: ParsedLevel, checked: Mapping[str, Expr]) -> CompiledTerminals:
    entries: list[AuthoredTerminal] = []
    stops: tuple[int, ...] = ()
    if level.terminals is not None:
        prefix = f"levels/{level.name}/"
        for index, terminal in enumerate(level.terminals.terminals.conditions):
            expression = checked[f"{prefix}terminals:conditions[{index}].when"]
            entries.append(AuthoredTerminal(terminal.id, expression.ast, expression.reads))
        indices = {entry.id: i for i, entry in enumerate(entries)}
        stops = tuple(indices[name] for name in level.terminals.terminals.stops)
    return CompiledTerminals(tuple(entries), stops)


class EventBatch(TypedDict):
    """One committed successor in portable, independently owned step info."""

    world_ids: tuple[str, ...]
    episode_seqs: tuple[int, ...]
    tick: int
    names: tuple[str, ...]
    winner: torch.Tensor
    fired_all: torch.Tensor


class EventRecord(TypedDict):
    """The actor is local to its world (slot zero under S1)."""

    world_id: str
    world_episode_seq: int
    actor: int
    decision_tick: int
    tick: int
    matched: list[str]
    terminal_id: str | None


def validate_event_record(record: EventRecord) -> None:
    if type(record) is not dict or set(record) != EventRecord.__required_keys__:
        raise ValueError("Expected event world, episode, actor, ticks, matches and selected stop")
    if not isinstance(record["world_id"], str) or not record["world_id"]:
        raise ValueError("Invalid event world ID")
    counts = (record["world_episode_seq"], record["actor"], record["decision_tick"], record["tick"])
    if (
        any(type(value) is not int or value < 0 for value in counts)
        or record["actor"] != 0
        or record["tick"] != record["decision_tick"] + 1
    ):
        raise ValueError("Invalid event actor or tick identity")
    matches = record["matched"]
    if (
        type(matches) is not list
        or any(type(name) is not str or not re.fullmatch(TERMINAL_ID_PATTERN, name) for name in matches)
        or len(matches) != len(set(matches))
        or (record["terminal_id"] is not None and record["terminal_id"] not in matches)
    ):
        raise ValueError("Invalid event matches or selected stop")


def _record(batch: EventBatch, lane: int, indices: list[int], selected: int) -> EventRecord:
    return {
        "world_id": batch["world_ids"][lane],
        "world_episode_seq": batch["episode_seqs"][lane],
        "actor": 0,
        "decision_tick": batch["tick"] - 1,
        "tick": batch["tick"],
        "matched": [batch["names"][i] for i in indices],
        "terminal_id": batch["names"][selected] if selected >= 0 else None,
    }


def event_record(batch: EventBatch, lane: int) -> EventRecord:
    indices = batch["fired_all"][lane].nonzero().flatten().tolist()
    return _record(batch, lane, indices, int(batch["winner"][lane]))


class EventHistory:
    """Pin immutable-by-construction decision masks until a consumer asks for a report."""

    def __init__(self, program: CompiledTerminals, world_ids: tuple[str, ...]) -> None:
        self._names = tuple(entry.id for entry in program.entries)
        self._world_ids = world_ids
        self.reset()

    def reset(self) -> None:
        self._batches: list[EventBatch] = []
        self._records: dict[int, list[EventRecord]] | None = None

    def append(self, decision: TerminalDecision, sequences: tuple[int, ...], tick: int) -> EventBatch:
        batch: EventBatch = {
            "world_ids": self._world_ids,
            "episode_seqs": sequences,
            "tick": tick,
            "names": self._names,
            "winner": decision.winner,
            "fired_all": decision.fired_all,
        }
        if self._names:
            self._batches.append(batch)
            self._records = None
        # Step consumers can mutate their own evidence. Keep the engine's original
        # masks isolated for rising edges, chosen-stop readings and later reports.
        return {**batch, "winner": decision.winner.clone(), "fired_all": decision.fired_all.clone()}

    def records(self, lane: int, *, steps: int) -> tuple[EventRecord, ...]:
        if not self._batches:
            return ()
        if self._records is None:
            self._records = defaultdict(list)
            fired = torch.stack([batch["fired_all"] for batch in self._batches])
            winner = torch.stack([batch["winner"] for batch in self._batches])
            rows = fired.nonzero()
            matches: dict[tuple[int, int, int], list[int]] = defaultdict(list)
            # Copy matches and the actual decision together, once per report.
            for row, world, fact, selected in torch.cat((rows, winner[rows[:, 0], rows[:, 1], None]), dim=1).tolist():
                matches[row, world, selected].append(fact)
            for (row, world, selected), indices in matches.items():
                self._records[world].append(_record(self._batches[row], world, indices, selected))
        return tuple({**record, "matched": list(record["matched"])} for record in self._records[lane] if record["tick"] <= steps)
