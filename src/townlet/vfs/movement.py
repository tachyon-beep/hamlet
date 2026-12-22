"""What an agent's move becomes, and what sees the result, as programs over the whole batch.

Each action attaches one function that turns the action's own vector into the vector to travel, and
at most one that runs once the substrate has decided where that leads. Actions whose functions do
the same work share one program, so a tick costs one run for each distinct program, however many
actions or worlds there are. A program that hands its input back is never run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import torch

from townlet.identity import identity
from townlet.vfs.bounds import world_cells
from townlet.vfs.functions import FunctionLibrary, FunctionProgram
from townlet.vfs.namespace import AFTER_MOVE_FUNCTION, MOVE_FUNCTION, ExpressionSource, Namespace, ReadContext, Symbol, bind_reads
from townlet.vfs.vtc import acted_action_names
from townlet.world.expression.checked import ExpressionCheckError
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import REQUIRES_ACTIONS
from townlet.world.expression.references import ENGINE_AGENT_ID, ENGINE_STRIDE

NO_PROGRAM = -1


@dataclass(frozen=True)
class MovementHook:
    """One hook's distinct programs and the one each action runs."""

    programs: tuple[FunctionProgram, ...]
    #: By action id. ``NO_PROGRAM`` where the author attached null.
    program_of: tuple[int, ...]
    #: The author's function by action id, for messages and inspection.
    names: tuple[str | None, ...] = field(compare=False, metadata={"identity": False})

    def program(self, action: int) -> FunctionProgram | None:
        """What one action runs, or None where the author attached null."""
        index = self.program_of[action]
        return None if index == NO_PROGRAM else self.programs[index]

    def attached(self) -> Iterator[tuple[int, str, FunctionProgram]]:
        """Each action id with the function it attaches and what that runs."""
        for action, (name, index) in enumerate(zip(self.names, self.program_of, strict=True)):
            if name is not None:
                yield action, name, self.programs[index]


@dataclass(frozen=True)
class MovementProgram:
    """A level's two movement hooks."""

    move: MovementHook
    after_move: MovementHook

    @property
    def reads_actions(self) -> bool:
        """Whether a program asks which action was taken."""
        return any(REQUIRES_ACTIONS in program.requires for hook in (self.move, self.after_move) for program in hook.programs)

    @property
    def altered_by(self) -> tuple[str, ...]:
        """The attached functions that can change a move, each once."""
        return tuple(dict.fromkeys(name for _, name, program in self.move.attached() if program.result_input is None))

    def writers(self) -> Iterator[tuple[int, str, str]]:
        """Each action id with a function it attaches and one variable that function writes."""
        for hook in (self.move, self.after_move):
            for action, name, program in hook.attached():
                for variable in program.writes:
                    yield action, name, variable


def lower_movement(
    attached: Sequence[tuple[str, str | None]],
    *,
    action_names: Sequence[str],
    library: FunctionLibrary,
    namespace: Namespace,
    sources: Mapping[str, ExpressionSource],
) -> MovementProgram:
    """Lower each action's ``(move, after_move)`` functions, given in action id order.

    Raises ``ExpressionCheckError`` at the line of a function that its hook cannot run.
    """

    def hook(names: tuple[str | None, ...], context: ReadContext) -> MovementHook:
        lowered: dict[str, int] = {}
        found: dict[str, int] = {}
        programs: list[FunctionProgram] = []
        for name in dict.fromkeys(names):
            if name is None:
                continue
            program = library.lower(name, context=context, namespace=namespace, sources=sources)
            _refuse_unknown_actions(program, action_names)
            key = identity(program)
            if key not in found:
                found[key] = len(programs)
                programs.append(program)
            lowered[name] = found[key]
        return MovementHook(
            tuple(programs),
            tuple(NO_PROGRAM if name is None else lowered[name] for name in names),
            names,
        )

    return MovementProgram(hook(tuple(m for m, _ in attached), MOVE_FUNCTION), hook(tuple(a for _, a in attached), AFTER_MOVE_FUNCTION))


def _refuse_unknown_actions(program: FunctionProgram, action_names: Sequence[str]) -> None:
    for step in program.steps:
        for name in acted_action_names(step.value):
            if name not in action_names:
                message = f"calls acted({name!r}), but this level has no action {name!r}. Name one of: {', '.join(action_names)}."
                raise ExpressionCheckError(step.origin, f"acted({name!r})", [(None, message)], refused=frozenset())


@dataclass(frozen=True)
class HookWrites:
    """What a hook decided to store. Nothing is stored until its caller commits it."""

    values: dict[str, torch.Tensor]
    #: The cells of each value that some live agent's function wrote.
    cells: dict[str, torch.Tensor]


class HookRunner:
    """One hook's programs bound to a device and to the state they read."""

    def __init__(self, hook: MovementHook, context: ReadContext, namespace: Namespace, *, worlds: int, stride: float, device: torch.device):
        self._label = context.label
        self._runs = tuple((index, program) for index, program in enumerate(hook.programs) if program.returned_input is None)
        self._literals = {index: program.bind_literals(device) for index, program in self._runs}
        self._program_of = torch.tensor(hook.program_of, dtype=torch.long, device=device)
        needed = frozenset[str]().union(*(program.reads for _, program in self._runs))
        self._symbols = {name: symbol for name, symbol in namespace.entries(context).items() if name in needed}
        self._engine = {
            ENGINE_AGENT_ID: torch.arange(worlds, device=device),
            ENGINE_STRIDE: torch.full((worlds,), stride, dtype=torch.float32, device=device),
        }
        # When every action runs one program, every live agent runs it and no lookup is needed.
        self._uniform = len(set(hook.program_of)) == 1

    @property
    def idle(self) -> bool:
        """Whether no action here has anything to run."""
        return not self._runs

    def run(
        self,
        actions: torch.Tensor,
        live: torch.Tensor,
        inputs: Sequence[torch.Tensor],
        *,
        read: Callable[[str], torch.Tensor],
        context: Callable[[Frame, dict[str, tuple[Symbol, torch.Tensor]]], ExecutionContext],
    ) -> tuple[torch.Tensor, HookWrites]:
        """Run each program once for the live agents whose action attaches it.

        ``read`` gives a variable's committed value and ``context`` binds the readings to this tick.
        An agent whose program hands its input back keeps the first input. Programs share no agent,
        and a function writes only its own agent, so the order they run in changes nothing.
        """
        frame = Frame(len(actions), ())
        state = {name: read(name) for name in self._symbols if name not in self._engine}
        state.update(self._engine)
        served = context(frame, bind_reads(frame, self._symbols, state))
        chosen = self._program_of[actions]
        result = inputs[0]
        writes = HookWrites({}, {})
        for index, program in self._runs:
            mask = live
            if not self._uniform:
                mask = live & (chosen == index)
            try:
                ran = program.run(served, inputs, mask, literals=self._literals[index])
            except ExpressionDomainError as error:
                error.add_note(f"It ran as {self._label}")
                raise
            if ran.value is not None:
                result = torch.where(mask.unsqueeze(-1), ran.value, result)
            for name, value in ran.written.items():
                served.reads[name] = served.reads[name][0], value
                writes.values[name] = value
                cells = world_cells(mask, value)
                if name in writes.cells:
                    cells = cells | writes.cells[name]
                writes.cells[name] = cells
        return result, writes


class MovementRunner:
    """A level's movement hooks bound to one environment."""

    def __init__(
        self,
        program: MovementProgram,
        namespace: Namespace,
        *,
        vectors: torch.Tensor,
        stride: float,
        worlds: int,
        device: torch.device,
    ) -> None:
        self.program = program
        self.vectors = vectors
        self.move = HookRunner(program.move, MOVE_FUNCTION, namespace, worlds=worlds, stride=stride, device=device)
        self.after_move = HookRunner(program.after_move, AFTER_MOVE_FUNCTION, namespace, worlds=worlds, stride=stride, device=device)
        #: A diagnostic seam (``check``): called with each tick's actions, decided and travelled
        #: vectors and live agents.
        self.observer: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None


__all__ = [
    "NO_PROGRAM",
    "HookRunner",
    "HookWrites",
    "MovementHook",
    "MovementProgram",
    "MovementRunner",
    "lower_movement",
]
