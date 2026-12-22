"""Functions a pack declares once and calls by name.

A pure function means the expression its body works out. ``FunctionLibrary.expand`` puts that
expression in place of each call before the caller is checked, so every consumer of the expression
language can call one and none needs to know it did. An argument or a local used twice is one
shared calculation.

A function that writes is no expression. ``FunctionLibrary.lower`` flattens it, with everything it
calls, into a ``FunctionProgram``: ordered steps over numbered slots, run for a whole batch under a
row mask. The program commits nothing. Its caller stores the final values once, inside their bounds.

Names belong to the author. No name, file or line enters a program's identity.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import torch

from townlet.config.functions_config import CallStatement, FunctionConfig, FunctionsConfig, LetStatement, ModifyStatement, ReturnStatement
from townlet.config.variables_config import VariableDeclaration
from townlet.vfs.namespace import (
    MOVE_FUNCTION,
    PURE_FUNCTION,
    RESERVED_NAMES,
    ExpansionDepthError,
    ExpressionSource,
    Namespace,
    ReadContext,
    SpellingError,
    Symbol,
    SymbolKind,
    bind_expression_reuse,
    substitute_expression_reads,
)
from townlet.vfs.schema import VariableScope, variable_element_shape
from townlet.vfs.storage_dtype import BATCH_ROW_REFERENCE_TYPES, admitted_write_result_types, storage_dtype, to_storage_dtype
from townlet.world.expression.ast_nodes import (
    ASTNode,
    Constant,
    FunctionCall,
    OperatorType,
    UnaryOp,
    Variable,
    children,
    read_paths,
    rewrite,
    walk_nodes,
)
from townlet.world.expression.checked import MAX_EXPRESSION_DEPTH, ExpressionCheckError, Origin, Proof, parse_expr, prove
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import Typed
from townlet.world.expression.evaluator import BoundLiterals, FoldedEvaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FUNCTION_SPECS, number_literal
from townlet.world.expression.proofs import is_constant, world_local_reference
from townlet.world.expression.references import EXPRESSION_KEYWORDS
from townlet.world.expression.sharing import ExpansionLimitError, SharedNodes, bind_reuse
from townlet.world.expression.type_checker import TypeChecker
from townlet.world.expression.types import VectorTypes, element_rank, element_type, vector_type

__all__ = [
    "AuthoredFunction",
    "FunctionLibrary",
    "FunctionProblem",
    "FunctionProgram",
    "FunctionResult",
    "FunctionStep",
    "compile_functions",
]

DECLARATION = "FUNCTION-DECLARATION"
BODY = "FUNCTION-BODY"
CALL = "FUNCTION-CALL"
WRITES = "FUNCTION-WRITES"
RECURSION = "FUNCTION-RECURSION"

WRITING_FUNCTION = replace(MOVE_FUNCTION, label="a function that writes")
"""What every hook that can run a writing function serves. A hook checks the function again in its own context."""

_VECTOR_KINDS = frozenset({"vec2f", "vec3f", "vecNf"})
_LOCAL_KINDS = _VECTOR_KINDS | BATCH_ROW_REFERENCE_TYPES | {"int", "float", "bool"}
_EXACT_FLOAT32_INT = 1 << 24
MAX_PROGRAM_STEPS = 1 << 12
"""Steps one writing function may run once its helpers are flattened."""


class FunctionProblem(NamedTuple):
    code: str
    message: str
    origin: Origin


class _RefusedError(Exception):
    """A statement cannot be used further. Its problems are already recorded."""


@dataclass(frozen=True)
class _Statement:
    """One checked statement of a writing function, over the function's own names."""

    kind: str
    #: The local a ``let`` names or the variable a ``modify`` writes.
    target: str | None
    #: The value, or the call's arguments when the whole statement calls a writing function.
    values: tuple[ASTNode, ...]
    callee: str | None
    #: A value whose int result is stored as a float, as for any scalar.
    widen: bool
    text: str
    origin: Origin


@dataclass(frozen=True)
class AuthoredFunction:
    """One declared function after its own body has been checked."""

    name: str
    parameters: tuple[tuple[str, str], ...]
    returns: str | None
    #: Every variable it writes, through its callees too, with the way to each write.
    writes: Mapping[str, tuple[str, ...]]
    #: The declared functions its body calls directly, in the order it names them.
    calls: tuple[str, ...]
    #: Every state its body reads, through its callees too.
    reads: frozenset[str]
    origin: Origin
    #: What a pure function's call means, over its parameters. None for a function that writes.
    result: ASTNode | None
    statements: tuple[_Statement, ...]

    @property
    def signature(self) -> str:
        return f"{self.name}({', '.join(name for name, _ in self.parameters)})"


# -- the lowered program -------------------------------------------------------------------


@dataclass(frozen=True)
class FunctionStep:
    """Work out one value for the live rows, then keep it in a slot or write it to a variable."""

    slot: int | None
    write: str | None
    value: ASTNode
    origin: Origin = field(compare=False, metadata={"identity": False})


@dataclass(frozen=True)
class FunctionResult:
    """What a run decided. Nothing has been stored."""

    #: One row per world, zero outside the mask. None when the function returns nothing.
    value: torch.Tensor | None
    #: Each written variable's final value in its storage dtype and shape, before its declared bounds apply.
    #: Rows outside the mask hold what the variable held before.
    written: dict[str, torch.Tensor]


def _slot_name(slot: int) -> str:
    return f"${slot}"  # No authored name can hold a dollar sign.


def _slot_symbol(slot: int, kind: str) -> Symbol:
    return Symbol(SymbolKind.LOCAL, _slot_name(slot), kind, None, False, element_rank(kind, ()), False)


@dataclass(frozen=True)
class FunctionProgram:
    """A writing function and everything it calls, as ordered steps over numbered slots.

    The first ``inputs`` slots hold the arguments. A step reads the slots before it and each variable
    as the steps before it left it, so a computed variable is worked out again from the new values.
    """

    inputs: int
    #: Each slot's expression type, arguments first.
    slots: tuple[str, ...]
    steps: tuple[FunctionStep, ...]
    #: A slot read or a literal. None when the function returns nothing.
    result: ASTNode | None
    result_origin: Origin | None = field(compare=False, metadata={"identity": False})

    def bind_literals(self, device: torch.device) -> BoundLiterals:
        """Every literal as a tensor on ``device``, for ``run``. Make it once."""
        values = [step.value for step in self.steps]
        if self.result is not None:
            values.append(self.result)
        return BoundLiterals(values, device=device)

    @property
    def writes(self) -> tuple[str, ...]:
        """Each written variable once, in the order of its first write."""
        return tuple(dict.fromkeys(step.write for step in self.steps if step.write is not None))

    @property
    def reads(self) -> frozenset[str]:
        """Every name ``run`` needs on its context, with the old value of each written variable."""
        own = {_slot_name(slot) for slot in range(len(self.slots))}
        return frozenset({*self.writes}.union(*(read_paths(step.value) for step in self.steps))) - own

    @property
    def write_reads(self) -> dict[str, frozenset[str]]:
        """For each written variable, every name its new value is worked out from, through the slots between."""
        slots: dict[str, frozenset[str]] = {_slot_name(slot): frozenset() for slot in range(self.inputs)}
        found: defaultdict[str, frozenset[str]] = defaultdict(frozenset)
        for step in self.steps:
            reads = frozenset[str]().union(*(slots[name] if name in slots else {name} for name in read_paths(step.value)))
            if step.slot is not None:
                slots[_slot_name(step.slot)] = reads
            if step.write is not None:
                found[step.write] |= reads
        return found

    @property
    def requires(self) -> frozenset[str]:
        """The context services the steps use, such as the starting positions or this step's actions."""
        calls = (node for node in walk_nodes(step.value for step in self.steps) if isinstance(node, FunctionCall))
        return frozenset(requirement for call in calls for requirement in FUNCTION_SPECS[call.function_name].requires)

    @property
    def returned_input(self) -> int | None:
        """The argument this program hands back untouched without doing anything else, or None."""
        if self.steps:
            return None
        return self.result_input

    @property
    def result_input(self) -> int | None:
        """The argument this program hands back untouched, whatever it writes on the way, or None."""
        for slot in range(self.inputs):
            if isinstance(self.result, Variable) and self.result.name == _slot_name(slot):
                return slot
        return None

    def run(
        self, context: ExecutionContext, inputs: Sequence[torch.Tensor], mask: torch.Tensor, *, literals: BoundLiterals
    ) -> FunctionResult:
        """Run for the worlds ``mask`` selects. ``context.reads`` holds the committed state and is left alone.

        A row outside ``mask`` writes nothing and its invalid values raise nothing. An invalid local raises
        only where a write or the result uses it, as the same formula written out in place would.
        """
        frame = context.frame
        if len(inputs) != self.inputs:
            raise ValueError(f"The program takes {self.inputs} inputs, got {len(inputs)}")
        if frame.rows or mask.shape != frame.shape or mask.dtype != torch.bool:
            raise ValueError(f"The program needs one bool per world, got {mask.dtype} of shape {tuple(mask.shape)}")
        reads = dict(context.reads)
        slots: dict[str, Typed] = {}
        for slot, value in enumerate(inputs):
            kind = self.slots[slot]
            rank = element_rank(kind, ())
            slots[_slot_name(slot)] = Typed(frame.place(value, "world", rank), kind, rank, None)
        evaluator = _StepEvaluator(frame, replace(context, reads=reads), literals, slots)
        for step in self.steps:
            if step.write is None:
                assert step.slot is not None
                slots[_slot_name(step.slot)] = evaluator.evaluate(step.value)
                continue
            site = _site(step.origin)
            value = evaluator.settled_live(step.value, site=site, live=mask)
            symbol, old = reads[step.write]
            value = to_storage_dtype(value, old.dtype, site)
            if value.ndim < old.ndim:
                value = value.reshape(*value.shape, *(1,) * (old.ndim - value.ndim))  # A constant fills every element.
            reads[step.write] = symbol, torch.where(_rows_like(mask, old), value, old)
        result = None
        if self.result is not None:
            assert self.result_origin is not None
            value = evaluator.settled_live(self.result, site=_site(self.result_origin), live=mask)
            result = torch.where(_rows_like(mask, value), value, torch.zeros_like(value))
        return FunctionResult(result, {name: reads[name][1] for name in self.writes})


class _StepEvaluator(FoldedEvaluator):
    """Serve each slot as it was worked out, with the rows where it has no value still marked."""

    def __init__(self, frame: Frame, context: ExecutionContext, literals: BoundLiterals, slots: Mapping[str, Typed]) -> None:
        super().__init__(frame, context, literals)
        self.slots = slots

    def visit_variable(self, node: Variable) -> Typed:
        if node.name in self.slots:
            return self.slots[node.name]
        return super().visit_variable(node)


def _site(origin: Origin) -> str:
    return f"{origin.pointer} at {origin.location}"


def _rows_like(mask: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return mask.reshape(-1, *(1,) * (value.ndim - 1))


# -- the library ---------------------------------------------------------------------------


def _mark(root: ASTNode, origin: Origin, text: str) -> ASTNode:
    """Say on every node where it was authored, so that an expansion can still point there."""
    return rewrite(root, lambda operand: _mark(operand, origin, text), origin=origin, source_text=text)


def _as_float(node: ASTNode) -> ASTNode:
    """An int as reading it through a scalar variable gives it. A literal becomes the float an author would write."""
    value = number_literal(node)
    if type(value) is int and abs(value) <= _EXACT_FLOAT32_INT:
        literal = Constant(value=float(abs(value)), origin=node.origin, source_text=node.source_text)
        if value >= 0:
            return literal
        return UnaryOp(op=OperatorType.SUB, operand=literal, origin=node.origin, source_text=node.source_text)
    return UnaryOp(op=OperatorType.STORAGE_FLOAT32, operand=node, origin=node.origin, source_text=node.source_text)


def _listed(names: Iterable[str]) -> str:
    return ", ".join(names)


class FunctionLibrary:
    """Every function a pack declares, checked on its own, and what each call to one means."""

    def __init__(self, rank: int, namespace: Namespace) -> None:
        self.rank = rank
        self.functions: dict[str, AuthoredFunction] = {}
        self.problems: tuple[FunctionProblem, ...] = ()
        self._declared: dict[str, FunctionConfig] = {}
        self._origins: dict[str, Origin] = {}
        self._places: dict[Origin, str] = {}
        self._namespace = namespace.with_functions(self)

    def called_in(self, ast: ASTNode) -> bool:
        return any(isinstance(node, FunctionCall) and node.function_name in self._declared for node in walk_nodes((ast,)))

    def place(self, origin: Origin) -> str:
        """`` (in function 'f' at file:line)`` for a line of a function's body."""
        name = self._places.get(origin)
        return "" if name is None else f" (in function '{name}' at {origin.location})"

    # -- types ---------------------------------------------------------------------

    def _kind(self, declared: str) -> tuple[str, int | None]:
        if declared == "scalar":
            return "float", None
        if declared == "vector":
            return vector_type(self.rank, "float"), self.rank
        return declared, None

    def _described(self, kind: str, width: int | None) -> str:
        if kind == "float":
            return "scalar"
        if kind in VectorTypes:
            elements = "an unknown number of"
            if width is not None:
                elements = str(width)
            return f"vector of {elements} {element_type(kind)}s"
        return kind

    def _fits(self, kind: str, width: int | None, declared: str) -> bool:
        if declared == "scalar":
            return kind in {"int", "float"}
        if declared == "vector":
            return kind in _VECTOR_KINDS and width == self.rank
        return kind == declared

    # -- calls ---------------------------------------------------------------------

    def _arity_refusal(self, function: FunctionConfig, count: int) -> str | None:
        if count == len(function.parameters):
            return None
        return (
            f"does not type-check: Function '{function.name}' needs {len(function.parameters)} argument(s), got {count}: "
            f"write {function.name}({_listed(function.parameters)})"
        )

    def _argument_refusal(self, function: str, parameter: str, declared: str, kind: str, width: int | None) -> str | None:
        if self._fits(kind, width, declared):
            return None
        return (
            f"does not type-check: Function '{function}' takes a {self._described(*self._kind(declared))} as '{parameter}', "
            f"got a {self._described(kind, width)}"
        )

    def expand(
        self, ast: ASTNode, text: str, origin: Origin, context: ReadContext, namespace: Namespace
    ) -> tuple[ASTNode, tuple[ASTNode, ...]]:
        """``ast`` with each call replaced by what it means, and the arguments no function used.

        Raises at the authored text for a call that cannot be made. The caller still checks the
        result: a body may read what this context does not serve.
        """
        shared = SharedNodes(max_depth=MAX_EXPRESSION_DEPTH)
        symbols = namespace.entries(namespace.reduction_context(context))
        types = {name: symbol.type for name, symbol in symbols.items()}
        ranks = {name: symbol.element_rank for name, symbol in symbols.items()}
        widths = dict(namespace.widths)
        problems: list[tuple[str | None, str]] = []
        unused: list[ASTNode] = []

        def visit(node: ASTNode) -> tuple[ASTNode, ASTNode]:
            """The expansion, and the authored node with each call standing as one value of its declared type."""
            pairs = {id(operand): visit(operand) for operand in children(node)}
            if isinstance(node, FunctionCall) and node.function_name in self._declared:
                return call(node, [pairs[id(operand)] for operand in node.arguments])
            return (
                shared.add(rewrite(node, lambda operand: pairs[id(operand)][0])),
                rewrite(node, lambda operand: pairs[id(operand)][1]),
            )

        def call(node: FunctionCall, arguments: list[tuple[ASTNode, ASTNode]]) -> tuple[ASTNode, ASTNode]:
            declared = self._declared[node.function_name]
            standin = Variable(name=f"$call{len(types)}")
            if declared.returns is not None:
                types[standin.name], width = self._kind(declared.returns)
                ranks[standin.name] = element_rank(types[standin.name], ())
                if width is not None:
                    widths[standin.name] = width
            function = self.functions.get(node.function_name)
            if function is None:
                problems.append((CALL, f"calls '{declared.name}', whose own declaration is refused at {self._location(declared.name)}"))
                return shared.add(standin), standin
            if function.writes:
                problems.append(
                    (
                        CALL,
                        f"calls '{function.name}', which writes {_listed(function.writes)}. A function that writes is called only as "
                        "the whole of a statement in another function that writes, or attached as a hook.",
                    )
                )
                return shared.add(standin), standin
            if (refusal := self._arity_refusal(declared, len(arguments))) is not None:
                problems.append((CALL, refusal))
                return shared.add(standin), standin
            values: dict[str, ASTNode] = {}
            refused = len(problems)
            for (parameter, kind), (value, typed) in zip(function.parameters, arguments, strict=True):
                missing = read_paths(typed) - types.keys()
                actual, width, _ = TypeChecker(types).check_all(typed, missing, ranks, widths, namespace.function_facts)
                if actual is None:
                    pass  # The check of the whole expression reports the fault inside the argument.
                elif (refusal := self._argument_refusal(function.name, parameter, kind, actual, width)) is not None:
                    problems.append((CALL, refusal))
                elif kind == "scalar" and actual == "int":
                    value = _hold(shared, _as_float(value))
                values[parameter] = value
            for name in sorted(function.reads & context.locals.keys()):
                problems.append(
                    (
                        CALL,
                        f"calls '{function.name}', whose body reads the variable '{name}'. Here '{name}' names a fact of "
                        f"{context.label}, so the body cannot read its variable.",
                    )
                )
            if len(problems) > refused:
                return shared.add(standin), standin
            assert function.result is not None
            used = read_paths(function.result)
            unused.extend(value for name, value in values.items() if name not in used)
            return shared.substitute(function.result, values), standin

        try:
            expansion, _ = visit(_mark(ast, origin, text))
        except ExpansionLimitError as exc:
            raise ExpressionCheckError(origin, text, [("EXPRESSION-DEPTH", str(exc))], refused=frozenset()) from exc
        if problems:
            raise ExpressionCheckError(origin, text, list(dict.fromkeys(problems)), refused=frozenset())
        return bind_reuse(expansion), tuple(unused)

    def _location(self, name: str) -> str:
        return self._origins[name].location

    # -- lowering ------------------------------------------------------------------

    def lower(self, name: str, *, context: ReadContext, namespace: Namespace, sources: Mapping[str, ExpressionSource]) -> FunctionProgram:
        """Flatten function ``name`` for a hook that serves ``context`` in ``namespace``.

        Every value is checked again there, so a level's own facts apply. Raises
        ``ExpressionCheckError`` at the statement a hook cannot run.
        """
        function = self.functions[name]
        lowering = _Lowering(self, context, namespace, sources)
        arguments: list[ASTNode] = []
        for _, declared in function.parameters:
            arguments.append(lowering.new_slot(*self._kind(declared)))
        try:
            result = lowering.body(function, arguments)
        except ExpansionLimitError as exc:
            raise ExpressionCheckError(function.origin, function.signature, [("EXPRESSION-DEPTH", str(exc))], refused=frozenset()) from exc
        origin = function.origin
        if function.statements:
            origin = function.statements[-1].origin
        return lowering.program(len(arguments), result, origin)

    def programs(self, sources: Mapping[str, ExpressionSource]) -> dict[str, FunctionProgram]:
        """Every writing function lowered against the pack alone, attached to a hook or not.

        ``sources`` holds the pack's computed variables. A hook lowers its function again with its level's facts.
        """
        return {
            name: self.lower(name, context=WRITING_FUNCTION, namespace=self._namespace, sources=sources)
            for name, function in self.functions.items()
            if function.writes
        }


def _hold(shared: SharedNodes, root: ASTNode) -> ASTNode:
    """Hold a small tree whose deeper operands may be held already."""
    return shared.substitute(root, {})


class _Lowering:
    """Flatten one hook's function. Slots are numbered in the order their values are worked out."""

    def __init__(
        self, library: FunctionLibrary, context: ReadContext, namespace: Namespace, sources: Mapping[str, ExpressionSource]
    ) -> None:
        self.library = library
        self.context = context
        self.namespace = namespace
        self.sources = sources
        self.kinds: list[tuple[str, int | None]] = []
        self.steps: list[FunctionStep] = []

    def new_slot(self, kind: str, width: int | None) -> Variable:
        self.kinds.append((kind, width))
        return Variable(name=_slot_name(len(self.kinds) - 1))

    def add(self, step: FunctionStep) -> None:
        if len(self.steps) >= MAX_PROGRAM_STEPS:
            raise ExpansionLimitError(
                f"does more than {MAX_PROGRAM_STEPS} steps with the functions it calls. A helper that calls another twice doubles its work"
            )
        self.steps.append(step)

    def value(self, ast: ASTNode, statement: _Statement, names: Mapping[str, ASTNode], *, widen: bool) -> tuple[ASTNode, Proof]:
        """One statement's value over the slots, checked where it will run and with computed variables written in."""
        text, origin = statement.text, statement.origin
        slots = {_slot_name(slot): _slot_symbol(slot, kind) for slot, (kind, _) in enumerate(self.kinds)}
        widths = {_slot_name(slot): width for slot, (_, width) in enumerate(self.kinds) if width is not None}
        namespace = self.namespace.with_bindings(slots, widths, open_names=frozenset())
        try:
            shared = SharedNodes(max_depth=MAX_EXPRESSION_DEPTH)
            value = shared.substitute(ast, {name: shared.add(leaf) for name, leaf in names.items()})
            if widen:
                value = _hold(shared, _as_float(value))
            proof = prove(bind_reuse(value), text, origin, self.context, namespace, unused=())
            inlined = substitute_expression_reads(proof.ast, self.sources, consumer=self.context.label, enclosing_depth=0)
        except (ExpansionLimitError, SpellingError) as exc:
            code = None
            if isinstance(exc, ExpansionLimitError | ExpansionDepthError):
                code = "EXPRESSION-DEPTH"
            raise ExpressionCheckError(origin, text, [(code, str(exc))], refused=frozenset()) from exc
        return bind_expression_reuse(inlined, self.sources), proof

    def keep(self, ast: ASTNode, statement: _Statement, names: Mapping[str, ASTNode], *, widen: bool) -> ASTNode:
        """Work a value out once and name its slot. A slot read or a literal needs no slot of its own."""
        value, proof = self.value(ast, statement, names, widen=widen)
        if isinstance(value, Constant) or (isinstance(value, Variable) and value.name.startswith("$")):
            return value
        slot = self.new_slot(proof.type, proof.width)
        self.add(FunctionStep(len(self.kinds) - 1, None, value, statement.origin))
        return slot

    def body(self, function: AuthoredFunction, arguments: Sequence[ASTNode]) -> ASTNode | None:
        names = dict(zip((name for name, _ in function.parameters), arguments, strict=True))
        if function.result is not None:
            statement = _Statement("return", None, (function.result,), None, False, function.signature, function.origin)
            return self.keep(function.result, statement, names, widen=False)
        for statement in function.statements:
            result = self.statement(statement, names)
            if statement.kind == "let":
                assert statement.target is not None and result is not None
                names[statement.target] = result
            elif statement.kind == "return":
                return result
        return None

    def statement(self, statement: _Statement, names: Mapping[str, ASTNode]) -> ASTNode | None:
        if statement.callee is not None:
            callee = self.library.functions[statement.callee]
            arguments = [self.keep(argument, statement, names, widen=False) for argument in statement.values]
            result = self.body(callee, arguments)
            if statement.widen:
                assert result is not None
                result = self.keep(result, statement, {}, widen=True)
            if statement.kind == "modify":
                assert statement.target is not None and result is not None
                self.add(FunctionStep(None, statement.target, result, statement.origin))
            return result
        (ast,) = statement.values
        if statement.kind == "modify":
            assert statement.target is not None
            value, _ = self.value(ast, statement, names, widen=False)
            self.add(FunctionStep(None, statement.target, value, statement.origin))
            return None
        return self.keep(ast, statement, names, widen=statement.widen)

    def program(self, inputs: int, result: ASTNode | None, origin: Origin) -> FunctionProgram:
        """Drop every value nothing uses, then number the slots that remain."""
        needed: set[str] = set()
        if result is not None:
            needed |= read_paths(result)
        kept: list[FunctionStep] = []
        for step in reversed(self.steps):
            if step.slot is None or _slot_name(step.slot) in needed:
                needed |= read_paths(step.value)
                kept.append(step)
        kept.reverse()
        order = [*range(inputs), *(step.slot for step in kept if step.slot is not None)]
        numbers = {_slot_name(slot): Variable(name=_slot_name(number)) for number, slot in enumerate(order)}

        def renumber(root: ASTNode) -> ASTNode:
            done: dict[int, ASTNode] = {}

            def visit(node: ASTNode) -> ASTNode:
                if id(node) not in done:
                    if isinstance(node, Variable) and node.name in numbers:
                        done[id(node)] = numbers[node.name]
                    else:
                        done[id(node)] = rewrite(node, visit)
                return done[id(node)]

            return visit(root)

        steps = tuple(
            replace(step, slot=None if step.slot is None else order.index(step.slot), value=renumber(step.value)) for step in kept
        )
        slots = tuple(self.kinds[slot][0] for slot in order)
        if result is None:
            return FunctionProgram(inputs, slots, steps, None, None)
        return FunctionProgram(inputs, slots, steps, renumber(result), origin)


# -- checking declarations -----------------------------------------------------------------


def compile_functions(
    config: FunctionsConfig,
    *,
    namespace: Namespace,
    variables: Mapping[str, VariableDeclaration],
    rank: int,
    locate: Callable[[str], Origin],
    declared_at: Callable[[str], str],
) -> FunctionLibrary:
    """Check every function as far as its declared types allow, whether or not anything calls it.

    ``namespace`` holds the pack's state with no level's own facts. ``locate`` finds a pointer inside
    the ``functions`` family and ``declared_at`` the line of a variable. Problems are collected on the
    result, never raised.
    """
    library = FunctionLibrary(rank, namespace)
    _LibraryCompiler(library, config, variables, locate, declared_at).compile()
    return library


class _LibraryCompiler:
    def __init__(
        self,
        library: FunctionLibrary,
        config: FunctionsConfig,
        variables: Mapping[str, VariableDeclaration],
        locate: Callable[[str], Origin],
        declared_at: Callable[[str], str],
    ) -> None:
        self.library = library
        self.config = config
        self.variables = variables
        self.locate = locate
        self.declared_at = declared_at
        self.problems: list[FunctionProblem] = []
        self.names = {function.name for function in config.functions}
        self.item_state = library._namespace.agreed_item_state()
        self.item_names = library._namespace.item_state_names()
        self.collections = frozenset(spec.path for spec in library._namespace.collections)
        #: Each statement's parsed text, by function, None where it does not parse.
        self.trees: dict[str, list[ASTNode | None]] = {}
        self.writes: dict[str, dict[str, tuple[str, ...]]] = {}

    def refuse(self, name: str, code: str, message: str, pointer: str) -> None:
        self.problems.append(FunctionProblem(code, f"Function '{name}' {message}", self.locate(pointer)))

    def compile(self) -> None:
        library = self.library
        pointers = {function.name: f"functions[{index}]" for index, function in enumerate(self.config.functions)}
        sound: dict[str, FunctionConfig] = {}
        for function in self.config.functions:
            pointer = pointers[function.name]
            library._declared[function.name] = function
            library._origins[function.name] = self.locate(pointer)
            for index, statement in enumerate(function.body):
                library._places[self.locate(f"{pointer}.body[{index}].{_text_field(statement)}")] = function.name
            count = len(self.problems)
            self.declaration(function, pointer)
            self.trees[function.name] = [
                self.parse(function.name, _text(statement), f"{pointer}.body[{index}].{_text_field(statement)}")
                for index, statement in enumerate(function.body)
            ]
            if len(self.problems) == count:
                sound[function.name] = function
        ordered, cyclic = self.order(pointers)
        for name in ordered:
            function = library._declared[name]
            self.writes[name] = self.write_paths(function)
            if name not in sound or name in cyclic or any(callee not in library.functions for callee in self.callees(name)):
                continue  # Its own fault, or its callee's, is already reported.
            self.check_write_list(function, pointers[name])
            try:
                if self.writes[name]:
                    library.functions[name] = self.writing(function, pointers[name])
                else:
                    library.functions[name] = self.pure(function, pointers[name])
            except _RefusedError:
                continue
        library.problems = tuple(dict.fromkeys(self.problems))

    # -- shape -----------------------------------------------------------------------

    def parse(self, name: str, text: str, pointer: str) -> ASTNode | None:
        origin = self.locate(pointer)
        try:
            return _mark(parse_expr(text, origin), origin, text)
        except ExpressionCheckError as exc:
            self.expression_problems(name, exc)
            return None

    def expression_problems(self, name: str, error: ExpressionCheckError) -> None:
        for code, message in error.problems:
            self.problems.append(FunctionProblem(BODY if code is None else code, f"Function '{name}': {message}", error.origin))

    def declaration(self, function: FunctionConfig, pointer: str) -> None:
        name = function.name
        if name in FUNCTION_SPECS:
            self.refuse(name, DECLARATION, "takes the name of a built-in function. Choose another name.", f"{pointer}.name")
        elif name in EXPRESSION_KEYWORDS:
            self.refuse(name, DECLARATION, "takes a word of the expression language. Choose another name.", f"{pointer}.name")
        taken: dict[str, str] = {}
        for parameter, kind in function.parameters.items():
            at = f"{pointer}.parameters.{parameter}"
            self.own_name(name, "parameter", parameter, at, taken)
            if kind == "vector" and self.library.rank == 0:
                self.refuse(name, DECLARATION, f"declares vector parameter '{parameter}', but the stratum is aspatial: it has no axes.", at)
        if function.returns == "vector" and self.library.rank == 0:
            self.refuse(name, DECLARATION, "returns a vector, but the stratum is aspatial: it has no axes.", f"{pointer}.returns")
        last = len(function.body) - 1
        for index, statement in enumerate(function.body):
            at = f"{pointer}.body[{index}]"
            if isinstance(statement, LetStatement):
                self.own_name(name, "local", statement.let, f"{at}.let", taken)
            elif isinstance(statement, ReturnStatement):
                if function.returns is None:
                    self.refuse(name, DECLARATION, "declares returns: null but returns a value.", f"{at}.return")
                elif index < last:
                    self.refuse(name, DECLARATION, "returns before its last statement, so the rest never runs.", f"{at}.return")
        if function.returns is not None and not isinstance(function.body[last], ReturnStatement):
            self.refuse(name, DECLARATION, f"declares returns: {function.returns} but does not end with a return.", f"{pointer}.returns")

    def own_name(self, function: str, noun: str, name: str, pointer: str, taken: dict[str, str]) -> None:
        """A parameter or local belongs to the function, so it may name nothing else a body can spell."""
        if name in taken:
            other = f"the {taken[name]} '{name}' of the same function"
        elif name in self.variables:
            other = f"the variable '{name}' declared at {self.declared_at(name)}"
        elif name in self.item_names:
            other = f"the item state 'item.{name}'"
        elif name in self.collections:
            other = f"the collection '{name}'"
        elif name in self.library._namespace.item_groups:
            other = f"the item group '{name}'"
        elif name in RESERVED_NAMES:
            other = f"the reserved name '{name}'"
        elif name in EXPRESSION_KEYWORDS:
            other = f"the word '{name}' of the expression language"
        elif name in self.names:
            other = f"the function '{name}'"
        elif name in FUNCTION_SPECS:
            other = f"the built-in function '{name}'"
        else:
            taken[name] = noun
            return
        self.refuse(function, DECLARATION, f"declares {noun} '{name}', which is also {other}. Choose another name.", pointer)

    # -- calls and writes ---------------------------------------------------------------

    def callees(self, name: str) -> tuple[str, ...]:
        found: dict[str, None] = {}
        for tree in self.trees[name]:
            if tree is not None:
                for node in walk_nodes((tree,)):
                    if isinstance(node, FunctionCall) and node.function_name in self.names:
                        found[node.function_name] = None
        return tuple(found)

    def order(self, pointers: Mapping[str, str]) -> tuple[list[str], set[str]]:
        """Callees before callers. A cycle is reported once, at the function where the walk met it."""
        ordered: list[str] = []
        cyclic: set[str] = set()
        finished: set[str] = set()
        for start in self.library._declared:
            path: list[str] = []
            pending: list[tuple[str, bool]] = [(start, False)]
            while pending:
                name, done = pending.pop()
                if done:
                    path.pop()
                    finished.add(name)
                    ordered.append(name)
                elif name in path:
                    cycle = [*path[path.index(name) :], name]
                    if not cyclic.issuperset(cycle):
                        self.refuse(
                            name, RECURSION, f"calls itself: {' → '.join(cycle)}. A function must finish.", f"{pointers[name]}.name"
                        )
                    cyclic.update(cycle)
                elif name not in finished:
                    path.append(name)
                    pending.append((name, True))
                    pending.extend((callee, False) for callee in reversed(self.callees(name)))
        return ordered, cyclic

    def writing_callee(self, tree: ASTNode | None) -> str | None:
        if isinstance(tree, FunctionCall) and self.writes.get(tree.function_name):
            return tree.function_name
        return None

    def write_paths(self, function: FunctionConfig) -> dict[str, tuple[str, ...]]:
        """Every variable the body can write, with the calls that lead to it."""
        found: dict[str, tuple[str, ...]] = {}
        for statement, tree in zip(function.body, self.trees[function.name], strict=True):
            if (callee := self.writing_callee(tree)) is not None:
                for variable, path in self.writes[callee].items():
                    if variable not in found:
                        found[variable] = (function.name, *path)
            if isinstance(statement, ModifyStatement):
                found[statement.modify] = (function.name, statement.modify)
        return found

    def check_write_list(self, function: FunctionConfig, pointer: str) -> None:
        actual = self.writes[function.name]
        for index, name in enumerate(function.writes):
            if name in function.writes[:index]:
                self.refuse(function.name, WRITES, f"lists '{name}' twice in writes.", f"{pointer}.writes[{index}]")
            elif name not in actual:
                self.refuse(
                    function.name,
                    WRITES,
                    f"lists '{name}' in writes, but nothing it runs writes it. Remove it.",
                    f"{pointer}.writes[{index}]",
                )
        for name, path in actual.items():
            if name not in function.writes:
                self.refuse(
                    function.name, WRITES, f"writes '{name}' ({' → '.join(path)}), but its writes do not list it.", f"{pointer}.writes"
                )

    # -- bodies ------------------------------------------------------------------------

    def scope(self, function: FunctionConfig, *, pure: bool) -> _Scope:
        scope = _Scope(self.library._namespace, dict(self.item_state) if pure else {}, PURE_FUNCTION if pure else WRITING_FUNCTION)
        for parameter, declared in function.parameters.items():
            scope.name(parameter, *self.library._kind(declared))
        return scope

    def proved(self, function: str, tree: ASTNode | None, text: str, scope: _Scope) -> Proof:
        if tree is None:
            raise _RefusedError
        origin = tree.origin
        assert origin is not None
        try:
            unused: tuple[ASTNode, ...] = ()
            if self.library.called_in(tree):
                tree, unused = self.library.expand(tree, text, origin, scope.context, scope.namespace)
            return prove(tree, text, origin, scope.context, scope.namespace, unused=unused)
        except ExpressionCheckError as exc:
            self.expression_problems(function, exc)
            raise _RefusedError from exc

    def result_value(self, function: FunctionConfig, kind: str, width: int | None, origin: Origin) -> bool:
        """Whether a returned value is an int to store as a scalar. Refuses any other type."""
        assert function.returns is not None
        if not self.library._fits(kind, width, function.returns):
            wanted = self.library._described(*self.library._kind(function.returns))
            message = f"Function '{function.name}' returns a {wanted}, but this value is a {self.library._described(kind, width)}."
            self.problems.append(FunctionProblem(BODY, message, origin))
            raise _RefusedError
        return function.returns == "scalar" and kind == "int"

    def local_kind(self, function: str, name: str, kind: str, origin: Origin) -> None:
        if kind not in _LOCAL_KINDS:
            message = f"Function '{function}' names a {kind} '{name}'. A local holds a number, a truth value, a vector or a reference."
            self.problems.append(FunctionProblem(BODY, message, origin))
            raise _RefusedError

    def pure(self, function: FunctionConfig, pointer: str) -> AuthoredFunction:
        scope = self.scope(function, pure=True)
        shared = SharedNodes(max_depth=MAX_EXPRESSION_DEPTH)
        values: dict[str, ASTNode] = {}
        result: ASTNode | None = None
        if function.returns is None:
            self.refuse(function.name, DECLARATION, "writes nothing and returns nothing, so a call would do nothing.", f"{pointer}.returns")
            raise _RefusedError
        final = scope.namespace
        text, origin = "", self.library._origins[function.name]
        for index, statement in enumerate(function.body):
            at = self.locate(f"{pointer}.body[{index}].{_text_field(statement)}")
            if isinstance(statement, CallStatement):
                self.useless_call(function.name, statement, self.trees[function.name][index], at)
            assert isinstance(statement, LetStatement | ReturnStatement)
            text, origin = _text(statement), at
            proof = self.proved(function.name, self.trees[function.name][index], text, scope)
            value = proof.ast
            if isinstance(statement, ReturnStatement) and self.result_value(function, proof.type, proof.width, at):
                value = _as_float(value)
            try:
                value = shared.substitute(value, values)
            except ExpansionLimitError as exc:
                self.expression_problems(
                    function.name, ExpressionCheckError(at, text, [("EXPRESSION-DEPTH", str(exc))], refused=frozenset())
                )
                raise _RefusedError from exc
            if isinstance(statement, LetStatement):
                self.local_kind(function.name, statement.let, proof.type, at)
                values[statement.let] = value
                scope.name(statement.let, proof.type, proof.width)
            else:
                result = value
        assert result is not None
        # With each local written in, a rule about a literal meets the literal a local held.
        try:
            prove(result, text, origin, scope.context, final, unused=())
        except ExpressionCheckError as exc:
            self.expression_problems(function.name, exc)
            raise _RefusedError from exc
        return self.authored(function, read_paths(result) - function.parameters.keys(), bind_reuse(result), ())

    def authored(
        self, function: FunctionConfig, reads: frozenset[str], result: ASTNode | None, statements: tuple[_Statement, ...]
    ) -> AuthoredFunction:
        return AuthoredFunction(
            name=function.name,
            parameters=tuple(function.parameters.items()),
            returns=function.returns,
            writes=self.writes[function.name],
            calls=self.callees(function.name),
            reads=reads,
            origin=self.library._origins[function.name],
            result=result,
            statements=statements,
        )

    def useless_call(self, function: str, statement: CallStatement, tree: ASTNode | None, origin: Origin) -> None:
        if tree is None:
            raise _RefusedError
        reason = "is not a call to a function of this pack"
        if isinstance(tree, FunctionCall):
            if tree.function_name in self.names:
                reason = f"calls '{tree.function_name}', which writes nothing. Use its value in a let or a return"
            elif tree.function_name in FUNCTION_SPECS:
                reason = f"calls the built-in '{tree.function_name}', which writes nothing"
        self.problems.append(FunctionProblem(BODY, f"Function '{function}': call {statement.call!r} {reason}.", origin))
        raise _RefusedError

    def writing(self, function: FunctionConfig, pointer: str) -> AuthoredFunction:
        scope = self.scope(function, pure=False)
        library = self.library
        statements: list[_Statement] = []
        reads: set[str] = set()
        failed = False
        for index, statement in enumerate(function.body):
            text, origin = _text(statement), self.locate(f"{pointer}.body[{index}].{_text_field(statement)}")
            tree = self.trees[function.name][index]
            try:
                callee = self.writing_callee(tree)
                kind: str | None
                width: int | None = None
                ast: ASTNode | None = None
                if callee is not None:
                    assert isinstance(tree, FunctionCall)
                    values = self.arguments(function.name, tree, text, scope, origin)
                    returns = library._declared[callee].returns
                    kind = None
                    if returns is not None:
                        kind, width = library._kind(returns)
                    reads |= library.functions[callee].reads
                    if kind is None and not isinstance(statement, CallStatement):
                        message = f"Function '{function.name}' uses the value of '{callee}', which returns nothing. Use call."
                        self.problems.append(FunctionProblem(BODY, message, origin))
                        raise _RefusedError
                else:
                    if isinstance(statement, CallStatement):
                        self.useless_call(function.name, statement, tree, origin)
                    proof = self.proved(function.name, tree, text, scope)
                    ast, kind, width = proof.ast, proof.type, proof.width
                    values = (ast,)
                for value in values:
                    reads |= read_paths(value) - scope.own
                target, widen = None, False
                if isinstance(statement, LetStatement):
                    assert kind is not None
                    target = statement.let
                    self.local_kind(function.name, target, kind, origin)
                    scope.name(target, kind, width)
                elif isinstance(statement, ReturnStatement):
                    assert kind is not None
                    widen = self.result_value(function, kind, width, origin)
                elif isinstance(statement, ModifyStatement):
                    assert kind is not None
                    target = statement.modify
                    reason = self.target_refusal(target, scope)
                    if reason is None:
                        reason = self.value_refusal(target, ast, kind, width, scope)
                    if reason is not None:
                        self.refuse(function.name, WRITES, reason, f"{pointer}.body[{index}].modify")
                        raise _RefusedError
                statements.append(_Statement(_text_kind(statement), target, values, callee, widen, text, origin))
            except _RefusedError:
                failed = True
                if isinstance(statement, LetStatement):
                    break  # The statements after it may read a local with no known type.
        if failed:
            raise _RefusedError
        return self.authored(function, frozenset(reads), None, tuple(statements))

    def arguments(self, function: str, call: FunctionCall, text: str, scope: _Scope, origin: Origin) -> tuple[ASTNode, ...]:
        """The checked arguments of a statement that is one call to a writing function."""
        library = self.library
        declared = library._declared[call.function_name]
        problems: list[tuple[str | None, str]] = []
        values: list[ASTNode] = []
        if (refusal := library._arity_refusal(declared, len(call.arguments))) is not None:
            problems.append((CALL, refusal))
        else:
            for (parameter, wanted), argument in zip(declared.parameters.items(), call.arguments, strict=True):
                proof = self.proved(function, argument, text, scope)
                if (refusal := library._argument_refusal(declared.name, parameter, wanted, proof.type, proof.width)) is not None:
                    problems.append((CALL, refusal))
                values.append(_as_float(proof.ast) if wanted == "scalar" and proof.type == "int" else proof.ast)
        if problems:
            self.expression_problems(function, ExpressionCheckError(origin, text, problems, refused=frozenset()))
            raise _RefusedError
        return tuple(values)

    def target_refusal(self, name: str, scope: _Scope) -> str | None:
        if name in scope.own:
            return f"modifies '{name}', its own parameter or local. Use let to name a new value."
        variable = self.variables.get(name)
        if variable is None:
            return f"modifies '{name}', which names no variable of the acting agent."
        if variable.scope != VariableScope.AGENT:
            return (
                f"modifies '{name}', which has {VariableScope(variable.scope).value} scope. A function writes only the acting agent's "
                "own members. Write this one from a transition rule."
            )
        if variable.expression is not None:
            return f"modifies '{name}', which is computed by {variable.expression!r}. Write one of the values that expression reads."
        if "engine" not in variable.writable_by:
            return f"modifies '{name}', which denies the engine's writes. Declare writable_by: [engine]."
        return None

    def value_refusal(self, name: str, ast: ASTNode | None, kind: str, width: int | None, scope: _Scope) -> str | None:
        """Why storage does not admit the value. ``ast`` is None for the result of a writing function."""
        variable = self.variables[name]
        shape = variable_element_shape(variable)
        stored = f"'{name}', declared {variable.type}"
        described = self.library._described(kind, width)
        if shape:
            if variable.type.startswith("vec") and kind.startswith("vec") and len(shape) == 1:
                same_storage = storage_dtype(variable.type) == storage_dtype(kind)
                if not same_storage or width != shape[0]:
                    return (
                        f"stores a {described} in {stored} with {shape[0]} elements. A stored vector needs the same width and element type."
                    )
                return None
            if ast is None or not is_constant(ast) or kind not in admitted_write_result_types(variable.type):
                return (
                    f"stores a {described} in {stored} with {'×'.join(map(str, shape))} elements. Store a vector of that width, "
                    "or a constant number to fill every element."
                )
            return None
        admitted = admitted_write_result_types(variable.type)
        if kind not in admitted:
            return f"stores a {described} in {stored}, which admits {_listed(sorted(admitted))}. Storage never converts a value for you."
        if variable.type in BATCH_ROW_REFERENCE_TYPES:
            schema = {symbol: entry.type for symbol, entry in scope.namespace.entries(scope.context).items()}
            if ast is None or not world_local_reference(ast, variable.type, schema, None):
                return (
                    f"stores a value in {stored} that is not provably an entity of this world. Store -1 (null), a {variable.type} "
                    "this world holds, or a choice between those."
                )
        return None


class _Scope:
    """What the statement being checked can read: the pack's state and the function's names so far."""

    def __init__(self, base: Namespace, symbols: dict[str, Symbol], context: ReadContext) -> None:
        self._base = base
        self._symbols = symbols
        self._widths: dict[str, int] = {}
        self.context = context
        self.own: frozenset[str] = frozenset()

    def name(self, name: str, kind: str, width: int | None) -> None:
        self._symbols[name] = Symbol(SymbolKind.LOCAL, name, kind, None, False, element_rank(kind, ()), False)
        if width is not None:
            self._widths[name] = width
        self.own |= {name}

    @property
    def namespace(self) -> Namespace:
        return self._base.with_bindings(dict(self._symbols), dict(self._widths), open_names=self.own)


def _text(statement: LetStatement | ModifyStatement | CallStatement | ReturnStatement) -> str:
    if isinstance(statement, CallStatement):
        return statement.call
    if isinstance(statement, ReturnStatement):
        return statement.result
    return statement.value


def _text_field(statement: LetStatement | ModifyStatement | CallStatement | ReturnStatement) -> str:
    if isinstance(statement, CallStatement):
        return "call"
    if isinstance(statement, ReturnStatement):
        return "return"
    return "value"


def _text_kind(statement: LetStatement | ModifyStatement | CallStatement | ReturnStatement) -> str:
    if isinstance(statement, LetStatement):
        return "let"
    if isinstance(statement, ModifyStatement):
        return "modify"
    return _text_field(statement)
